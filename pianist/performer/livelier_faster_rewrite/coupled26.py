"""True 60 Hz Full-Coupled 26-DOF (``6 Wrist + 20 Fingers``) Block-Banded Spacetime LM Solver.

Simultaneously optimizes wrist ``(wx, wy, wz, yaw, pitch, roll)`` and all 5 fingers ``(5 x 4 = 20 DOFs)``
across the 60 Hz timeline in a single ``bw = 78`` lower-banded Cholesky Gauss-Newton system with:
  1. Exact wrist-finger cross-block Jacobians (``H[w, q]``)
  2. Exact 3D intra-hand inter-finger phalanx capsule separation inside the ``26 x 26`` coupled Hessian
  3. Exact 3D bimanual hand-capsule clearance (``L <-> R``) with smooth over-hand crossing arcs
  4. Critically-damped ``D1`` (Huber-Charbonnier) + ``D2`` (accel) + ``D3`` (Flash-Hogan minimum-jerk)
  5. Exact monotonic backtracking LM line search matching every objective term 1-to-1
  6. Red-Black two-sweep parallel window dispatch on ``nb_pool.get_outer_pool()`` (zero OpenMP)

Per-frame residual/Jacobian/cost evaluation lives in ``coupled26_eval.py`` and all hand-shape
biomechanical rules live in ``biomechanics.py``. 100% pure CPU, zero OpenMP (``nb_pool``).
"""
import math

import numpy as np
from numba import njit
from scipy.ndimage import convolve1d

from ..arm import ELBOW_FOLLOW
from ..contacts import HandCapsules
from ..kinematics import DIGITS
from ..nb_pool import dispatch_chunks, ensure_compiled, get_outer_pool
from ..posture import KEY_DAMP_CAP_RADIAL, KEY_DAMP_CAP_ULNAR
from .biomechanics import eval_elbow_reach_angle, eval_elbow_vel_guard_res
from .config import (
    ALM_60HZ_ALPHA,
    ALM_60HZ_LAM_CAP_M,
    ALM_60HZ_MIN_DEP_M,
    ALM_60HZ_POLISH_STAGES,
    ALM_60HZ_STAGES,
    ARM_REACH_SOFT_RATIO,
    BIMANUAL_MARGIN_M,
    CAP_INTRA_MARGIN_M,
    ELBOW_VEL_GUARD_K,
    K_BIMANUAL,
    PAD_SMOOTH_TAU,
    PLAY_ROLL_INWARD_DEG,
    PLAY_ROLL_OUTWARD_DEG,
    PREP_ACT_BLEND_GAIN,
    Q_IDLE_D1_MULT,
    Q_IDLE_D2_MULT,
    Q_IDLE_D3_MULT,
    Q_WD1,
    Q_WD2,
    Q_WD3,
    RHO_HIT,
    W_CAP_INTRA,
    W_HOV_XY,
    W_HOV_Z,
    W_PEN_ACT,
    W_PEN_IDL,
    W_SCALES,
    W_STICK_FRICTION,
    W_VKNEE,
    W_WD1,
    W_WD2,
    W_WD3,
    WRIST_YAW_CAP_RADIAL,
    WRIST_YAW_CAP_ULNAR,
)
from .coupled26_eval import (
    assemble_coupled26_frames,
    digit_world_joints_into,
    eval_coupled26_cost,
    prewarm_coupled26_eval,
)
from .kernels import (
    boltzmann_pad_contact_n,
    eval_skin_world_into,
    finger_local_mats_into,
    palm_rot3_into,
)
from .packs import (
    Coupled26RigPack,
    Coupled26Weights,
    Coupled26WindowPack,
    pack_hand_geom,
    pack_heightfield,
)
from .schedule import _gauss_1d


# ==============================================================================
# 3D Phalanx Capsule Geometry & Static-Friction Anchor Preprocessing
# ==============================================================================
def extract_capsule_params(rig, solver, hand):
    """Extract exact measured phalanx capsule radii ``(5, 3)`` and tip lengths ``(5,)`` from ``HandCapsules``."""
    cache = getattr(rig, '_v2_cap_params', None)
    if cache is not None and hand in cache:
        return cache[hand]
    caps = HandCapsules(rig, hand, rig.arms[hand].arm_inverse @ solver.palm(rig.neutral_wrist[hand], 0.0, 0.0))
    radii = np.zeros((5, 3), dtype=np.float64)
    tip_len = np.zeros(5, dtype=np.float64)
    for di, d in enumerate(DIGITS):
        radii[di] = np.asarray(caps.radius[d], dtype=np.float64)
        tip_len[di] = float(caps.tip_length[d])
    if cache is None:
        cache = {}
        setattr(rig, '_v2_cap_params', cache)
    cache[hand] = (radii, tip_len)
    return radii, tip_len


@njit(cache=True, nogil=True)
def _hand_joints_chunk(i0, i1, W6, Q5, cap_tip_len, hg, out):
    R0 = np.empty((3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    for t in range(i0, i1):
        w6 = W6[t]
        palm_rot3_into(R0, w6[3], w6[4], w6[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        t0 = w6[:3]
        for di in range(5):
            q = Q5[t, di]
            finger_local_mats_into(
                m0, m1, m2, di, q[0], q[1], q[2], q[3], True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                hg.child_zero, hg.child_axis, hg.child_sign,
            )
            digit_world_joints_into(out[t, di], m0, m1, m2, R0, t0, cap_tip_len[di])


@njit(cache=True, nogil=True)
def _active_pad_xy_chunk(i0, i1, W6, Q5, act_p, hg, out):
    R0 = np.empty((3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    pts = np.empty((hg.pad_w.shape[1], 3), dtype=np.float64)
    for t in range(i0, i1):
        has_a = False
        for di in range(5):
            if act_p[t, di] >= 21:
                has_a = True
                break
        if not has_a:
            continue
        w6 = W6[t]
        palm_rot3_into(R0, w6[3], w6[4], w6[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        t0 = w6[:3]
        for di in range(5):
            if act_p[t, di] >= 21:
                q = Q5[t, di]
                finger_local_mats_into(
                    m0, m1, m2, di, q[0], q[1], q[2], q[3], True,
                    hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                    hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                    hg.child_zero, hg.child_axis, hg.child_sign,
                )
                nv = eval_skin_world_into(pts, di, m0, m1, m2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                cx, cy, _, _ = boltzmann_pad_contact_n(pts, nv, PAD_SMOOTH_TAU)
                out[t, di, 0] = cx
                out[t, di, 1] = cy


def hand_capsules_60hz(rig, solver, geom, hand, W60, Q60):
    """Compute exact 60 Hz world-space 3D phalanx joint points ``(T, 5, 4, 3)`` and radii ``(5, 3)``."""
    cap_rad, cap_tip_len = extract_capsule_params(rig, solver, hand)
    hg = pack_hand_geom(geom)
    W6 = np.ascontiguousarray(W60, dtype=np.float64)
    Q5 = np.ascontiguousarray(Q60, dtype=np.float64)
    joints60 = np.empty((len(W6), 5, 4, 3), dtype=np.float64)
    dispatch_chunks(_hand_joints_chunk, len(W6), W6, Q5, cap_tip_len, hg, joints60, min_per_chunk=128)
    return joints60, cap_rad


def compute_note_stick_anchors_60hz(W6, Q5, act_p, act_dep, geom):
    """Compute per-note planted ``(stick_xy (T, 5, 2), stick_wx (T, 5), stick_wy (T, 5))`` friction targets."""
    packed = geom.packed
    hg = pack_hand_geom(packed)
    zones = packed['zones']
    bf_y = float(packed['black_front_y'])
    T = W6.shape[0]
    pad_xy = np.zeros((T, 5, 2), dtype=np.float64)
    dispatch_chunks(
        _active_pad_xy_chunk, T,
        np.ascontiguousarray(W6, dtype=np.float64),
        np.ascontiguousarray(Q5, dtype=np.float64),
        act_p, hg, pad_xy, min_per_chunk=128,
    )
    stick_xy = np.zeros((T, 5, 2), dtype=np.float64)
    stick_wx = np.zeros((T, 5), dtype=np.float64)
    stick_wy = np.zeros((T, 5), dtype=np.float64)
    white_top = float(geom.white_top_z)
    keys_raw = packed['keys_raw']
    for di in range(5):
        i = 0
        while i < T:
            p = int(act_p[i, di])
            if p < 21:
                i += 1
                continue
            j = i + 1
            while j < T and int(act_p[j, di]) == p:
                j += 1
            deps = act_dep[i:j, di]
            dmax = float(deps.max())
            core = deps >= 0.85 * max(dmax, 1e-6)
            xs = pad_xy[i:j, di, 0][core] if np.any(core) else pad_xy[i:j, di, 0]
            ys = pad_xy[i:j, di, 1][core] if np.any(core) else pad_xy[i:j, di, 1]
            if len(xs) >= 8:
                trim = max(1, len(xs) // 6)
                xs = xs[trim:-trim]
                ys = ys[trim:-trim]
            ax = float(np.median(xs))
            ay = float(np.median(ys))
            z = zones[di, p - 21]
            y_lo, y_hi = float(z[2]) + 0.0005, float(z[3]) - 0.0005
            # Keep pure-white & long-finger-only white friction anchors out on the wide front apron
            # unless a simultaneous or neighboring (+/-150 ms) short-finger (d1/d5) black key drives the hand IN.
            if float(z[4]) <= white_top + 0.005:
                nb0 = max(0, i - 9)
                nb1 = min(T, j + 9)
                seg_short = act_p[nb0:nb1, (0, 4)]
                seg_v = seg_short[seg_short >= 21]
                has_short_blk = bool(np.any(keys_raw[seg_v - 21, 5] > 0.5)) if len(seg_v) > 0 else False
                if (not has_short_blk) and (bf_y - 0.004 > y_lo + 0.004):
                    y_hi = min(y_hi, bf_y - 0.004)
            ay = float(np.clip(ay, min(y_lo, y_hi), max(y_lo, y_hi)))
            if di > 0:
                t_n = float(np.clip((ay - (bf_y - 0.014)) / 0.011, 0.0, 1.0))
            else:
                t_n = float(np.clip((ay - (bf_y - 0.004)) / 0.008, 0.0, 1.0))
            s_n = t_n * t_n * (3.0 - 2.0 * t_n)
            x_lo = float(z[0]) + s_n * (float(z[5]) - float(z[0])) + 0.0003
            x_hi = float(z[1]) + s_n * (float(z[6]) - float(z[1])) - 0.0003
            ax = float(np.clip(ax, min(x_lo, x_hi), max(x_lo, x_hi)))
            stick_xy[i:j, di, 0] = ax
            stick_xy[i:j, di, 1] = ay
            udx = np.clip(deps / 0.0030, 0.0, 1.0)
            stick_wx[i:j, di] = 0.15 + 0.85 * (udx * udx * (3.0 - 2.0 * udx))
            udy = np.clip(deps / 0.0065, 0.0, 1.0)
            stick_wy[i:j, di] = 0.06 + 0.94 * (udy * udy * (3.0 - 2.0 * udy))
            i = j
    return stick_xy, stick_wx, stick_wy


# ==============================================================================
# Column-Contiguous Banded Cholesky Scatter & Solve (bw = 78, D1 + D2 + Min-Jerk D3)
# ==============================================================================
@njit(cache=True, nogil=True)
def _add_elbow_vel_guard_banded(ab_c, g_out, X, sh_arr, r_soft_lim, dt):
    """Add exact C2 elbow-angle-rate guard gradient & Gauss-Newton Hessian into ``ab_c, g_out``."""
    T = X.shape[0]
    if T < 2 or r_soft_lim <= 1e-6 or ELBOW_VEL_GUARD_K <= 0.0:
        return
    inv_L = ARM_REACH_SOFT_RATIO / r_soft_lim
    inv_dt = 1.0 / dt
    k_el = ELBOW_VEL_GUARD_K * math.sqrt(60.0 * dt)
    J6 = np.empty(6, dtype=np.float64)
    idx6 = np.empty(6, dtype=np.int64)

    dx0 = X[0, 0] - sh_arr[0, 0]
    dy0 = X[0, 1] - sh_arr[0, 1]
    dz0 = X[0, 2] - sh_arr[0, 2]
    th0, sc0 = eval_elbow_reach_angle(dx0, dy0, dz0, inv_L)

    for t in range(T - 1):
        dx1 = X[t + 1, 0] - sh_arr[t + 1, 0]
        dy1 = X[t + 1, 1] - sh_arr[t + 1, 1]
        dz1 = X[t + 1, 2] - sh_arr[t + 1, 2]
        th1, sc1 = eval_elbow_reach_angle(dx1, dy1, dz1, inv_L)

        res, dres_dth1 = eval_elbow_vel_guard_res(th0, th1, inv_dt, k_el)
        if res != 0.0:
            s0 = -dres_dth1 * sc0
            s1 = dres_dth1 * sc1
            J6[0] = s0 * dx0; J6[1] = s0 * dy0; J6[2] = s0 * dz0
            J6[3] = s1 * dx1; J6[4] = s1 * dy1; J6[5] = s1 * dz1
            c0 = t * 26
            c1 = (t + 1) * 26
            idx6[0] = c0; idx6[1] = c0 + 1; idx6[2] = c0 + 2
            idx6[3] = c1; idx6[4] = c1 + 1; idx6[5] = c1 + 2

            for a in range(6):
                ja = J6[a]
                if ja == 0.0:
                    continue
                ia = idx6[a]
                g_out[ia] += ja * res
                for b in range(a, 6):
                    jb = J6[b]
                    if jb != 0.0:
                        ab_c[ia, idx6[b] - ia] += ja * jb

        dx0 = dx1; dy0 = dy1; dz0 = dz1
        th0 = th1; sc0 = sc1


@njit(cache=True, nogil=True)
def _scatter_coupled26_banded_c(H_all, g_all, X, act_blend, still_h, still_d, w_damp_scale, wts):
    """Scatter per-frame ``(26, 26)`` blocks into column-contiguous ``(26*T, 79)`` lower-banded layout + ``D1 + D2 + D3``."""
    T = X.shape[0]
    N = T * 26
    ab_c = np.zeros((N, 79), dtype=np.float64)
    g_out = np.zeros(N, dtype=np.float64)

    for t in range(T):
        c0 = t * 26
        for c in range(26):
            g_out[c0 + c] = g_all[t, c]
            for r in range(c, 26):
                ab_c[c0 + c, r - c] = H_all[t, r, c]

    inv_dt = 1.0 / wts.dt
    inv_dt2 = inv_dt * inv_dt
    inv_dt4 = inv_dt2 * inv_dt2
    inv_dt6 = inv_dt4 * inv_dt2
    scale_w = 60.0 * wts.dt
    idle_extra_d1 = Q_IDLE_D1_MULT - 1.0
    idle_extra_d2 = Q_IDLE_D2_MULT - 1.0
    idle_extra_d3 = Q_IDLE_D3_MULT - 1.0

    for j in range(6):
        wd1_sq = wts.w_wd1[j] * wts.w_wd1[j]
        vk = wts.w_vknee[j]
        mod_j = (j == 1 or j == 2 or j == 4 or j == 5)
        for t in range(T - 1):
            c0 = t * 26 + j
            c1 = (t + 1) * 26 + j
            sm = 0.5 * (still_h[t] + still_h[t + 1])
            boost = 1.0 + (85.0 if j >= 3 else 45.0) * sm
            vk_eff = vk * (1.0 + 4.0 * sm)
            ds1_sq = 1.0
            if mod_j:
                ds1 = 0.5 * (w_damp_scale[t] + w_damp_scale[t + 1])
                ds1_sq = ds1 * ds1
            diff = X[t + 1, j] - X[t, j]
            vel = diff * inv_dt
            r = vel / vk_eff
            a1 = (scale_w * wd1_sq * ds1_sq * boost / math.sqrt(1.0 + r * r)) * inv_dt2
            g_out[c0] -= a1 * diff
            g_out[c1] += a1 * diff
            ab_c[c0, 0] += a1
            ab_c[c1, 0] += a1
            ab_c[c0, 26] -= a1

        wd2_sq = wts.w_wd2[j] * wts.w_wd2[j]
        for t in range(T - 2):
            c0 = t * 26 + j
            c1 = (t + 1) * 26 + j
            c2 = (t + 2) * 26 + j
            sm2 = still_h[t]
            if still_h[t + 1] < sm2:
                sm2 = still_h[t + 1]
            if still_h[t + 2] < sm2:
                sm2 = still_h[t + 2]
            b2 = (scale_w * wd2_sq * (1.0 + 10.0 * sm2)) * inv_dt4
            d2v = X[t, j] - 2.0 * X[t + 1, j] + X[t + 2, j]
            g_out[c0] += b2 * d2v
            g_out[c1] -= 2.0 * b2 * d2v
            g_out[c2] += b2 * d2v
            ab_c[c0, 0] += b2
            ab_c[c0, 26] -= 2.0 * b2
            ab_c[c0, 52] += b2
            ab_c[c1, 0] += 4.0 * b2
            ab_c[c1, 26] -= 2.0 * b2
            ab_c[c2, 0] += b2

        wd3_sq = wts.w_wd3[j] * wts.w_wd3[j]
        if wd3_sq > 0.0:
            for t in range(T - 3):
                c0 = t * 26 + j
                c1 = (t + 1) * 26 + j
                c2 = (t + 2) * 26 + j
                c3 = (t + 3) * 26 + j
                sm3 = still_h[t]
                if still_h[t + 1] < sm3:
                    sm3 = still_h[t + 1]
                if still_h[t + 2] < sm3:
                    sm3 = still_h[t + 2]
                if still_h[t + 3] < sm3:
                    sm3 = still_h[t + 3]
                b3 = (scale_w * wd3_sq * (1.0 + 6.0 * sm3)) * inv_dt6
                d3v = -X[t, j] + 3.0 * X[t + 1, j] - 3.0 * X[t + 2, j] + X[t + 3, j]
                g_out[c0] -= b3 * d3v
                g_out[c1] += 3.0 * b3 * d3v
                g_out[c2] -= 3.0 * b3 * d3v
                g_out[c3] += b3 * d3v
                ab_c[c0, 0] += b3
                ab_c[c0, 26] -= 3.0 * b3
                ab_c[c0, 52] += 3.0 * b3
                ab_c[c0, 78] -= b3
                ab_c[c1, 0] += 9.0 * b3
                ab_c[c1, 26] -= 9.0 * b3
                ab_c[c1, 52] += 3.0 * b3
                ab_c[c2, 0] += 9.0 * b3
                ab_c[c2, 26] -= 3.0 * b3
                ab_c[c3, 0] += b3

    for dof in range(6, 26):
        di = (dof - 6) // 4
        j = (dof - 6) % 4
        qd1_sq = wts.q_wd1[j] * wts.q_wd1[j]
        qd2_sq = wts.q_wd2[j] * wts.q_wd2[j]
        qd3_sq = wts.q_wd3[j] * wts.q_wd3[j]
        for t in range(T - 1):
            a_mid = 0.5 * (act_blend[t, di] + act_blend[t + 1, di])
            s_mid = 0.5 * (still_d[t, di] + still_d[t + 1, di])
            mult = 1.0 + idle_extra_d1 * (1.0 - a_mid) + (18.0 + 14.0 * a_mid) * s_mid
            c0 = t * 26 + dof
            c1 = (t + 1) * 26 + dof
            a1 = (qd1_sq * mult) * inv_dt2
            diff = X[t + 1, dof] - X[t, dof]
            g_out[c0] -= a1 * diff
            g_out[c1] += a1 * diff
            ab_c[c0, 0] += a1
            ab_c[c1, 0] += a1
            ab_c[c0, 26] -= a1

        for t in range(T - 2):
            a_mid2 = (act_blend[t, di] + act_blend[t + 1, di] + act_blend[t + 2, di]) / 3.0
            s_mid2 = still_d[t, di]
            if still_d[t + 1, di] < s_mid2:
                s_mid2 = still_d[t + 1, di]
            if still_d[t + 2, di] < s_mid2:
                s_mid2 = still_d[t + 2, di]
            mult = 1.0 + idle_extra_d2 * (1.0 - a_mid2) + (18.0 + 6.0 * a_mid2) * s_mid2
            c0 = t * 26 + dof
            c1 = (t + 1) * 26 + dof
            c2 = (t + 2) * 26 + dof
            b2 = (qd2_sq * mult) * inv_dt4
            d2v = X[t, dof] - 2.0 * X[t + 1, dof] + X[t + 2, dof]
            g_out[c0] += b2 * d2v
            g_out[c1] -= 2.0 * b2 * d2v
            g_out[c2] += b2 * d2v
            ab_c[c0, 0] += b2
            ab_c[c0, 26] -= 2.0 * b2
            ab_c[c0, 52] += b2
            ab_c[c1, 0] += 4.0 * b2
            ab_c[c1, 26] -= 2.0 * b2
            ab_c[c2, 0] += b2

        if qd3_sq > 0.0:
            for t in range(T - 3):
                a_mid3 = 0.25 * (
                    act_blend[t, di] + act_blend[t + 1, di] + act_blend[t + 2, di] + act_blend[t + 3, di]
                )
                s_mid3 = still_d[t, di]
                if still_d[t + 1, di] < s_mid3:
                    s_mid3 = still_d[t + 1, di]
                if still_d[t + 2, di] < s_mid3:
                    s_mid3 = still_d[t + 2, di]
                if still_d[t + 3, di] < s_mid3:
                    s_mid3 = still_d[t + 3, di]
                mult3 = 1.0 + idle_extra_d3 * (1.0 - a_mid3) + (10.0 + 4.0 * a_mid3) * s_mid3
                c0 = t * 26 + dof
                c1 = (t + 1) * 26 + dof
                c2 = (t + 2) * 26 + dof
                c3 = (t + 3) * 26 + dof
                b3 = (qd3_sq * mult3) * inv_dt6
                d3v = -X[t, dof] + 3.0 * X[t + 1, dof] - 3.0 * X[t + 2, dof] + X[t + 3, dof]
                g_out[c0] -= b3 * d3v
                g_out[c1] += 3.0 * b3 * d3v
                g_out[c2] -= 3.0 * b3 * d3v
                g_out[c3] += b3 * d3v
                ab_c[c0, 0] += b3
                ab_c[c0, 26] -= 3.0 * b3
                ab_c[c0, 52] += 3.0 * b3
                ab_c[c0, 78] -= b3
                ab_c[c1, 0] += 9.0 * b3
                ab_c[c1, 26] -= 9.0 * b3
                ab_c[c1, 52] += 3.0 * b3
                ab_c[c2, 0] += 9.0 * b3
                ab_c[c2, 26] -= 3.0 * b3
                ab_c[c3, 0] += b3

    return ab_c, g_out


@njit(cache=True, nogil=True)
def _copy_damp_and_solve_banded_c(ab_c, h_frame_diag, g_vec, mu, L_buf, x_out):
    """Copy ``ab_c`` into ``L_buf`` with frame-only LM damping ``mu``, factor via lower-banded Cholesky, solve ``L L^T x = -g_vec``.

    Damping ONLY the nonlinear per-frame Gauss-Newton diagonal ``h_frame_diag`` (never the exact
    convex quadratic ``O(dt^-4) ~ 4e9`` temporal D2 diagonal) keeps low-frequency wrist trajectories
    completely unfrozen even when a tight contact frame raises ``mu``.
    """
    n = ab_c.shape[0]
    kd = ab_c.shape[1] - 1
    for j in range(n):
        d0 = ab_c[j, 0]
        df = h_frame_diag[j]
        L_buf[j, 0] = d0 + mu * (df if df > 1.0 else 1.0)
        for i in range(1, kd + 1):
            L_buf[j, i] = ab_c[j, i]
        x_out[j] = -g_vec[j]

    for j in range(n):
        ajj = L_buf[j, 0]
        if ajj <= 0.0:
            return j + 1
        ajj = math.sqrt(ajj)
        L_buf[j, 0] = ajj
        inv = 1.0 / ajj
        m = kd if (n - 1 - j) > kd else (n - 1 - j)
        for i in range(1, m + 1):
            L_buf[j, i] *= inv
        for k in range(1, m + 1):
            lk = L_buf[j, k]
            if lk != 0.0:
                col = j + k
                cnt = m - k + 1
                for i in range(cnt):
                    L_buf[col, i] -= lk * L_buf[j, k + i]

    for j in range(n):
        xj = x_out[j] / L_buf[j, 0]
        x_out[j] = xj
        m = kd if (n - 1 - j) > kd else (n - 1 - j)
        for i in range(1, m + 1):
            x_out[j + i] -= L_buf[j, i] * xj

    for j in range(n - 1, -1, -1):
        s = x_out[j]
        m = kd if (n - 1 - j) > kd else (n - 1 - j)
        for i in range(1, m + 1):
            s -= L_buf[j, i] * x_out[j + i]
        x_out[j] = s / L_buf[j, 0]

    return 0


def _update_alm_multipliers_60hz(lam_cur, gaps_cur, pen_cur, act_p, act_dep):
    """Smooth, collision-damped & capped Augmented Lagrangian contact multiplier update.

    Drives feasible key contacts to sub-mm accuracy independently of soft hand-shape weights while
    smoothing within each note segment (3-tap [0.25, 0.5, 0.25]) so multipliers never induce chatter.
    """
    T = lam_cur.shape[0]
    engaged = (act_p >= 21) & (act_dep >= ALM_60HZ_MIN_DEP_M)
    pen_damp = np.where(pen_cur > 0.0020, 0.25, 1.0)
    step = (ALM_60HZ_ALPHA * pen_damp[:, :, None]) * gaps_cur
    lam_raw = np.where(
        engaged[:, :, None],
        np.clip(lam_cur + step, -ALM_60HZ_LAM_CAP_M, ALM_60HZ_LAM_CAP_M),
        0.0,
    )
    lam_sm = lam_raw.copy()
    if T >= 3:
        for di in range(5):
            same_prev = engaged[1:-1, di] & engaged[:-2, di] & (act_p[1:-1, di] == act_p[:-2, di])
            same_next = engaged[1:-1, di] & engaged[2:, di] & (act_p[1:-1, di] == act_p[2:, di])
            both = same_prev & same_next
            if np.any(both):
                idx = np.flatnonzero(both) + 1
                lam_sm[idx, di] = 0.25 * lam_raw[idx - 1, di] + 0.50 * lam_raw[idx, di] + 0.25 * lam_raw[idx + 1, di]
    return lam_sm


# ==============================================================================
# Windowed 60 Hz 26-DOF Coupled ALM-LM Driver (with Exact Monotonic Backtracking)
# ==============================================================================
def _solve_coupled26_window(X_init, win, rig, wts, hg, hf, n_iters=10, n_alm_stages=1, single_thread=False):
    T = X_init.shape[0]
    lb26 = np.concatenate([rig.w_lb6, rig.q_lb.reshape(20)])
    ub26 = np.concatenate([rig.w_ub6, rig.q_ub.reshape(20)])
    X = np.clip(X_init.copy(), lb26[None, :], ub26[None, :])

    stages = max(1, min(int(n_alm_stages), max(1, int(n_iters) // 3)))
    base_it = int(n_iters) // stages
    rem_it = int(n_iters) - base_it * stages

    N = T * 26
    L_buf = np.empty((N, 79), dtype=np.float64)
    x_buf = np.empty(N, dtype=np.float64)

    win_cur = win
    cost_cur, ce_cur, gaps_cur, pen_cur = eval_coupled26_cost(
        X, win_cur, rig, wts, hg, hf, return_gaps=True, single_thread=single_thread,
    )

    for st_idx in range(stages):
        n_sub = base_it + (1 if st_idx < rem_it else 0)
        mu = 4e-2 if st_idx == 0 else 2e-2
        for it in range(n_sub):
            H_all, g_all, _ = assemble_coupled26_frames(
                X, win_cur, rig, wts, hg, hf, single_thread=single_thread,
            )
            h_frame_diag = np.ascontiguousarray(np.diagonal(H_all, axis1=1, axis2=2).reshape(-1), dtype=np.float64)
            ab_c, g_vec = _scatter_coupled26_banded_c(
                H_all, g_all, X, win_cur.act_blend, win_cur.still_h, win_cur.still_d, win_cur.w_damp_scale, wts,
            )
            if rig.has_sh:
                _add_elbow_vel_guard_banded(ab_c, g_vec, X, win_cur.sh_arr, rig.r_soft_lim, wts.dt)

            accepted = False
            converged = False
            best_step_q = 0.0
            best_step_xyz = 0.0
            for _lm in range(6):
                info = _copy_damp_and_solve_banded_c(ab_c, h_frame_diag, g_vec, mu, L_buf, x_buf)
                if info != 0:
                    mu = min(1e4, mu * 10.0)
                    continue
                dX = x_buf.reshape(T, 26)

                max_xyz = float(np.max(np.abs(dX[:, :3])))
                max_wa = float(np.max(np.abs(dX[:, 3:6])))
                max_q = float(np.max(np.abs(dX[:, 6:])))
                cap_xyz = 0.022 if (st_idx == 0 and it < 2) else 0.015
                cap_wa = 6.0 if (st_idx == 0 and it < 2) else 4.0
                cap_q = 16.0 if (st_idx == 0 and it < 2) else 10.0
                sc = min(1.0, cap_xyz / max(max_xyz, 1e-9), cap_wa / max(max_wa, 1e-9), cap_q / max(max_q, 1e-9))
                dX_cap = sc * dX

                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    X_try = np.clip(X + alpha * dX_cap, lb26[None, :], ub26[None, :])
                    c_try, ce_try, gaps_try, pen_try = eval_coupled26_cost(
                        X_try, win_cur, rig, wts, hg, hf, return_gaps=True, single_thread=single_thread,
                    )
                    if c_try < cost_cur - 1e-9:
                        rel_drop = (cost_cur - c_try) / max(abs(cost_cur), 1.0)
                        diff_X = np.abs(X_try - X)
                        best_step_xyz = float(np.max(diff_X[:, :3]))
                        best_step_q = float(np.max(diff_X[:, 3:]))
                        X = X_try
                        cost_cur = c_try
                        ce_cur = ce_try
                        gaps_cur = gaps_try
                        pen_cur = pen_try
                        mu = max(1e-4, mu * (0.35 if alpha == 1.0 else 0.75))
                        accepted = True
                        if rel_drop < 1.5e-4 and it >= 2 and best_step_xyz < 5e-4 and best_step_q < 0.20:
                            converged = True
                        break
                if accepted:
                    break
                mu = min(1e4, mu * 6.0)
            if (not accepted) or converged or (best_step_xyz < 1.5e-4 and best_step_q < 0.04):
                break

        if st_idx + 1 < stages:
            lam_next = _update_alm_multipliers_60hz(
                win_cur.lam_hit, gaps_cur, pen_cur, win_cur.act_p, win_cur.act_dep,
            )
            win_cur = win_cur._replace(lam_hit=lam_next)
            cost_cur, ce_cur, gaps_cur, pen_cur = eval_coupled26_cost(
                X, win_cur, rig, wts, hg, hf, return_gaps=True, single_thread=single_thread,
            )

    return X, ce_cur


def solve_hand_coupled_26dof_60hz(
    rig, solver, geom, hand, W60_init, Q60_init, sched60, kd128_60, times_60,
    w_lb6, w_ub6, lap_pose6=None, lap_f=None,
    shoulders_60=None, elbows_60=None,
    other_W60=None, other_joints60=None, other_rad=None, other_elbows_60=None,
    n_iters=10, is_polish=False,
):
    """Run true 60 Hz 26-DOF coupled spacetime LM across overlapping 12 s windows with left-overlap anchors."""
    T = len(times_60)
    dt = float(times_60[1] - times_60[0]) if T > 1 else 1.0 / 60.0
    packed = geom.packed
    hg = pack_hand_geom(packed)
    hf = pack_heightfield(packed)
    arm = rig.arms[hand]
    r_soft_lim = ARM_REACH_SOFT_RATIO * float(arm.l1 + arm.l2)
    nw = geom.neutral_wrist
    white_top = float(geom.white_top_z)
    side = geom.side

    z_lo_play = float(sched60.get('z_lo_play', white_top + 0.022))
    y_lo_play = float(nw[1]) - 0.018
    r_lo_play, r_hi_play = (-PLAY_ROLL_OUTWARD_DEG, PLAY_ROLL_INWARD_DEG) if side < 0 else (-PLAY_ROLL_INWARD_DEG, PLAY_ROLL_OUTWARD_DEG)

    cap_rad, cap_tip_len = extract_capsule_params(rig, solver, hand)
    active_mask = (sched60['lap_arc_w'] < 0.45).astype(np.int8)

    act_any = np.asarray(sched60['active_any'], dtype=bool)
    act_idx = np.flatnonzero(act_any)
    if len(act_idx) > 0:
        pos = np.searchsorted(act_idx, np.arange(T))
        left_i = np.clip(pos - 1, 0, len(act_idx) - 1)
        right_i = np.clip(pos, 0, len(act_idx) - 1)
        dl = np.where(pos > 0, (np.arange(T) - act_idx[left_i]) * dt, 99.0)
        dr = np.where(pos < len(act_idx), (act_idx[right_i] - np.arange(T)) * dt, 99.0)
        dist_act = np.minimum(99.0, np.minimum(dl, dr))
    else:
        dist_act = np.full(T, 99.0, dtype=np.float64)

    W_seed = np.clip(W60_init.copy(), w_lb6[None, :], w_ub6[None, :])
    Q_seed = np.clip(Q60_init.copy(), packed['lb'][None, :, :], packed['ub'][None, :, :])
    still_h = sched60['still_hand']
    still_d = sched60['still_digits']
    act_p = sched60['act_pitches']
    if not is_polish:
        ih = 0
        while ih < T:
            if still_h[ih] > 0.35 and np.any(act_p[ih] >= 21):
                p_row = act_p[ih]
                jh = ih + 1
                while jh < T and still_h[jh] > 0.35 and np.array_equal(act_p[jh], p_row):
                    jh += 1
                if jh - ih >= 12:
                    med_w = np.median(W_seed[ih:jh], axis=0)
                    wm_w = np.clip((still_h[ih:jh] - 0.35) / 0.55, 0.0, 1.0)[:, None]
                    W_seed[ih:jh] = (1.0 - wm_w) * W_seed[ih:jh] + wm_w * med_w[None, :]
                ih = jh
            else:
                ih += 1
        for di in range(5):
            i = 0
            while i < T:
                if act_p[i, di] >= 21 and still_d[i, di] > 0.35:
                    p0 = act_p[i, di]
                    j = i + 1
                    while j < T and act_p[j, di] == p0 and still_d[j, di] > 0.35:
                        j += 1
                    if j - i >= 12:
                        med = np.median(Q_seed[i:j, di], axis=0)
                        wm = np.clip((still_d[i:j, di] - 0.35) / 0.55, 0.0, 1.0)[:, None]
                        Q_seed[i:j, di] = (1.0 - wm) * Q_seed[i:j, di] + wm * med[None, :]
                    i = j
                else:
                    i += 1

    act_bin = (act_p >= 21).astype(np.float64)
    hov_w = np.clip(sched60['hover_weights'], 0.0, 1.0)
    act_blend = np.empty((T, 5), dtype=np.float64)
    for di in range(5):
        sm = _gauss_1d(act_bin[:, di], dt, 0.036)
        act_u = np.clip(np.maximum(act_bin[:, di], np.minimum(1.0, sm * 2.0)), 0.0, 1.0)
        act_blend[:, di] = np.maximum(act_u, PREP_ACT_BLEND_GAIN * hov_w[:, di])

    X_out = np.empty((T, 26), dtype=np.float64)
    X_out[:, :6] = W_seed
    X_out[:, 6:] = Q_seed.reshape(T, 20)

    has_sh = shoulders_60 is not None
    has_el = elbows_60 is not None
    sh_arr = np.ascontiguousarray(shoulders_60, dtype=np.float64) if has_sh else np.zeros((T, 3), dtype=np.float64)
    el_arr = np.ascontiguousarray(elbows_60, dtype=np.float64) if has_el else np.zeros((T, 3), dtype=np.float64)

    w_pref_60 = sched60['w_pref'].copy()
    yaw_pref_raw = np.zeros(T, dtype=np.float64)
    sh0_def = arm.pre_upper_world[:3, 3]
    wx_all = w_pref_60[:, 0]
    wy_all = w_pref_60[:, 1]
    if has_el:
        fx_all = wx_all - el_arr[:, 0]
        fy_all = wy_all - el_arr[:, 1]
    elif has_sh:
        rest_ex = sh_arr[:, 0] + side * 0.045
        fx_all = wx_all - (rest_ex + ELBOW_FOLLOW * (wx_all - rest_ex))
        fy_all = wy_all - (sh_arr[:, 1] + 0.055)
    else:
        rest_ex = float(sh0_def[0]) + side * 0.045
        fx_all = wx_all - (rest_ex + ELBOW_FOLLOW * (wx_all - rest_ex))
        fy_all = wy_all - (float(sh0_def[1]) + 0.055)
    lap_m = sched60['lap_arc_w'] > 0.5
    play_m = (~lap_m) & (fy_all > 0.03)
    if np.any(play_m):
        fyaw = np.degrees(np.arctan2(fx_all[play_m], fy_all[play_m]))
        cap = np.where((side != 0.0) & (fyaw * side > 0.0), WRIST_YAW_CAP_RADIAL, WRIST_YAW_CAP_ULNAR)
        a_req = np.abs(fyaw)
        a_eff = cap * np.tanh(0.25 * a_req / np.maximum(cap, 1e-6))
        yaw_pref_raw[play_m] = -np.copysign(np.maximum(0.0, a_req - a_eff), fyaw)
        yb = sched60.get('yaw_bias')
        if yb is not None:
            yaw_pref_raw[play_m] = np.clip(yaw_pref_raw[play_m] + yb[play_m], -40.0, 40.0)
    if np.any(lap_m):
        yaw_pref_raw[lap_m] = sched60['lap_arc_pose'][lap_m, 3]
    w_pref_60[:, 3] = _gauss_1d(yaw_pref_raw, dt, 0.045)

    has_other = (other_W60 is not None) and (other_joints60 is not None) and (other_rad is not None)
    has_other_el = has_other and (other_elbows_60 is not None)
    if has_other:
        sig_o = max(0.5, 0.035 / max(float(dt), 1e-6))
        r_o = max(1, int(math.ceil(3.0 * sig_o)))
        kx_o = np.arange(-r_o, r_o + 1, dtype=np.float64)
        ker_o = np.exp(-0.5 * (kx_o / sig_o) ** 2)
        ker_o /= ker_o.sum()
        ow_sm = np.ascontiguousarray(other_W60, dtype=np.float64).copy()
        if T >= 3:
            ow_sm[:, :3] = convolve1d(ow_sm[:, :3], ker_o, axis=0, mode='nearest')
            oj_sm = np.ascontiguousarray(convolve1d(np.ascontiguousarray(other_joints60, dtype=np.float64), ker_o, axis=0, mode='nearest'))
            oel_sm = np.ascontiguousarray(convolve1d(np.ascontiguousarray(other_elbows_60, dtype=np.float64), ker_o, axis=0, mode='nearest')) if has_other_el else np.zeros((T, 3), dtype=np.float64)
        else:
            oj_sm = np.ascontiguousarray(other_joints60, dtype=np.float64).copy()
            oel_sm = np.ascontiguousarray(other_elbows_60, dtype=np.float64).copy() if has_other_el else np.zeros((T, 3), dtype=np.float64)
        or_arr = np.ascontiguousarray(other_rad, dtype=np.float64)
    else:
        ow_sm = np.zeros((T, 6), dtype=np.float64)
        oj_sm = np.zeros((T, 5, 4, 3), dtype=np.float64)
        oel_sm = np.zeros((T, 3), dtype=np.float64)
        or_arr = np.zeros((5, 3), dtype=np.float64)

    stick_xy, stick_wx, stick_wy = compute_note_stick_anchors_60hz(
        X_out[:, :6], Q_seed, act_p, sched60['act_depths'], geom
    )
    rel_p = sched60.get('rel_pitches', np.full((T, 5), -1, dtype=np.int64))
    rel_blend = sched60.get('rel_blend', np.zeros((T, 5), dtype=np.float64))
    w_pref_boost_60 = np.ascontiguousarray(
        sched60.get('w_pref_boost', np.ones((T, 6), dtype=np.float64)), dtype=np.float64,
    )
    w_damp_scale_60 = np.ascontiguousarray(
        sched60.get('w_damp_scale', np.ones(T, dtype=np.float64)), dtype=np.float64,
    )
    act_env_60 = np.ascontiguousarray(
        sched60.get('act_env', sched60['active_any'].astype(np.float64)), dtype=np.float64,
    )

    rig_pack = Coupled26RigPack(
        w_lb6=w_lb6, w_ub6=w_ub6, q_lb=packed['lb'], q_ub=packed['ub'],
        y_lo_play=y_lo_play, z_lo_play=z_lo_play, r_lo_play=r_lo_play, r_hi_play=r_hi_play,
        nw_y=float(nw[1]), white_top=white_top, side=side,
        has_sh=has_sh, has_el=has_el, r_soft_lim=r_soft_lim,
        other_rad=or_arr, has_other=has_other, has_other_el=has_other_el, cap_rad=cap_rad, cap_tip_len=cap_tip_len,
        web_rest=packed['web_rest'], web_slope=packed['web_slope'], web_wsign=packed['web_wsign'],
    )
    wts_pack = Coupled26Weights(
        dt=dt,
        w_scales=np.array(W_SCALES, dtype=np.float64),
        rho_hit=RHO_HIT, w_pen_act=W_PEN_ACT, w_pen_idl=W_PEN_IDL,
        w_hov_xy=W_HOV_XY, w_hov_z=W_HOV_Z, w_stick=W_STICK_FRICTION,
        w_cap_intra=W_CAP_INTRA, cap_margin=CAP_INTRA_MARGIN_M,
        k_bi=K_BIMANUAL, bi_margin=BIMANUAL_MARGIN_M,
        w_wd1=np.array(W_WD1, dtype=np.float64),
        w_vknee=np.array(W_VKNEE, dtype=np.float64),
        w_wd2=np.array(W_WD2, dtype=np.float64),
        w_wd3=np.array(W_WD3, dtype=np.float64),
        q_wd1=np.array(Q_WD1, dtype=np.float64),
        q_wd2=np.array(Q_WD2, dtype=np.float64),
        q_wd3=np.array(Q_WD3, dtype=np.float64),
    )

    ce_out = np.zeros(T, dtype=np.float64)
    win = 720
    hop = 540
    win_spans = []
    s0 = 0
    while s0 < T:
        s1 = min(T, s0 + win)
        if T - s1 < 180:
            s1 = T
        win_spans.append((s0, s1))
        if s1 >= T:
            break
        s0 += hop

    n_alm = ALM_60HZ_POLISH_STAGES if is_polish else ALM_60HZ_STAGES

    def _make_win_pack(s0, s1, x_anc, w_anc_w, w_anc_q):
        Tw = s1 - s0
        return Coupled26WindowPack(
            active_mask=active_mask[s0:s1], act_p=act_p[s0:s1], act_dep=sched60['act_depths'][s0:s1],
            act_blend=act_blend[s0:s1], hov_p=sched60['hover_pitches'][s0:s1],
            hov_w=sched60['hover_weights'][s0:s1], hov_h=sched60['hover_heights'][s0:s1],
            rel_p=rel_p[s0:s1], rel_blend=rel_blend[s0:s1], kd128=kd128_60[s0:s1],
            stick_xy=stick_xy[s0:s1], stick_wx=stick_wx[s0:s1], stick_wy=stick_wy[s0:s1],
            w_pref=w_pref_60[s0:s1], q_pref=sched60['q_pref'][s0:s1], w_flat=sched60['w_flat'][s0:s1],
            still_h=still_h[s0:s1], still_d=still_d[s0:s1], lap_arc_w=sched60['lap_arc_w'][s0:s1],
            dist_act=dist_act[s0:s1], x_anc=x_anc, w_anc_w=w_anc_w, w_anc_q=w_anc_q,
            sh_arr=sh_arr[s0:s1], el_arr=el_arr[s0:s1], other_w=ow_sm[s0:s1], other_joints=oj_sm[s0:s1],
            other_el=oel_sm[s0:s1], lam_hit=np.zeros((Tw, 5, 3), dtype=np.float64),
            w_pref_boost=w_pref_boost_60[s0:s1], w_damp_scale=w_damp_scale_60[s0:s1],
            act_env=act_env_60[s0:s1],
        )

    X_seed_init = X_out.copy()

    if len(win_spans) <= 2:
        # Short clip / single-window slice: run serial multi-threaded windows to saturate cores.
        prev_s1 = 0
        for s0, s1 in win_spans:
            Tw = s1 - s0
            x_anc = X_out[s0:s1].copy()
            x_in = X_seed_init[s0:s1].copy()
            w_anc_w = np.zeros(Tw, dtype=np.float64)
            w_anc_q = np.zeros(Tw, dtype=np.float64)
            if prev_s1 > s0:
                ov = prev_s1 - s0
                h_ov = ov // 2
                if h_ov > 0:
                    x_in[:h_ov] = X_out[s0 : s0 + h_ov]
                b_len = ov - h_ov
                if b_len > 0:
                    u_b = np.linspace(0.0, 1.0, b_len, dtype=np.float64)
                    wb_b = (u_b * u_b * u_b * (10.0 + u_b * (-15.0 + 6.0 * u_b)))[:, None]
                    x_in[h_ov:ov] = (1.0 - wb_b) * X_out[s0 + h_ov : s0 + ov] + wb_b * X_seed_init[s0 + h_ov : s0 + ov]
                anc_n = min(ov, 100)
                u_a = np.linspace(0.0, 1.0, anc_n, dtype=np.float64)
                ramp = 1.0 - u_a * u_a * (3.0 - 2.0 * u_a)
                w_anc_w[:anc_n] = 10.0 * ramp
                w_anc_q[:anc_n] = 10.0 * ramp
            win_pack = _make_win_pack(s0, s1, x_anc, w_anc_w, w_anc_q)
            x_w, ce_w = _solve_coupled26_window(
                x_in, win_pack, rig_pack, wts_pack, hg, hf,
                n_iters=n_iters, n_alm_stages=n_alm, single_thread=False,
            )
            if prev_s1 > s0:
                ov = prev_s1 - s0
                u = np.linspace(0.0, 1.0, ov, dtype=np.float64)
                wb = (u * u * u * (10.0 + u * (-15.0 + 6.0 * u)))[:, None]
                X_out[s0:prev_s1] = (1.0 - wb) * X_out[s0:prev_s1] + wb * x_w[:ov]
                ce_out[s0:prev_s1] = (1.0 - wb[:, 0]) * ce_out[s0:prev_s1] + wb[:, 0] * ce_w[:ov]
                if s1 > prev_s1:
                    X_out[prev_s1:s1] = x_w[ov:]
                    ce_out[prev_s1:s1] = ce_w[ov:]
            else:
                X_out[s0:s1] = x_w
                ce_out[s0:s1] = ce_w
            prev_s1 = s1
    else:
        # Red-Black two-sweep parallel windows on `nb_pool.get_outer_pool()` (zero OpenMP):
        # Since 2 * hop = 1080 > win = 720, all even windows are pairwise disjoint and all odd windows
        # are pairwise disjoint. Each worker runs 1 full window inline (`single_thread=True`) with hot
        # L1/L2 cache locality and parallelizes banded Cholesky across cores (~4x speedup).
        p_s0, p_s1 = win_spans[0]
        p_n = min(p_s1 - p_s0, 8)
        p_x = X_out[p_s0 : p_s0 + p_n].copy()
        p_z = np.zeros(p_n, dtype=np.float64)
        p_wp = _make_win_pack(p_s0, p_s0 + p_n, p_x, p_z, p_z)
        prewarm_coupled26_eval(p_x, p_wp, rig_pack, wts_pack, hg, hf)
        p_H = np.zeros((p_n, 26, 26), dtype=np.float64)
        p_g = np.zeros((p_n, 26), dtype=np.float64)
        ensure_compiled(
            _scatter_coupled26_banded_c,
            p_H, p_g, p_x, p_wp.act_blend, p_wp.still_h, p_wp.still_d, p_wp.w_damp_scale, wts_pack,
        )
        p_ab = np.zeros((p_n * 26, 79), dtype=np.float64)
        if rig_pack.has_sh:
            ensure_compiled(
                _add_elbow_vel_guard_banded,
                p_ab, np.zeros(p_n * 26, dtype=np.float64), p_x, p_wp.sh_arr, rig_pack.r_soft_lim, wts_pack.dt,
            )
        p_ab[:, 0] = 1.0
        ensure_compiled(
            _copy_damp_and_solve_banded_c,
            p_ab, np.ones(p_n * 26, dtype=np.float64), np.zeros(p_n * 26, dtype=np.float64),
            0.04, np.empty_like(p_ab), np.empty(p_n * 26, dtype=np.float64),
        )

        pool = get_outer_pool()

        def _solve_one(idx_w, x_in_w, x_anc_w, w_anc_w_arr, w_anc_q_arr):
            s0_w, s1_w = win_spans[idx_w]
            wp = _make_win_pack(s0_w, s1_w, x_anc_w, w_anc_w_arr, w_anc_q_arr)
            x_w, ce_w = _solve_coupled26_window(
                x_in_w, wp, rig_pack, wts_pack, hg, hf,
                n_iters=n_iters, n_alm_stages=n_alm, single_thread=True,
            )
            return idx_w, x_w, ce_w

        # Sweep 1 (Even windows: strictly disjoint)
        even_futs = []
        for idx_w in range(0, len(win_spans), 2):
            s0_w, s1_w = win_spans[idx_w]
            Tw = s1_w - s0_w
            x_in_w = X_seed_init[s0_w:s1_w].copy()
            z_anc = np.zeros(Tw, dtype=np.float64)
            even_futs.append(pool.submit(_solve_one, idx_w, x_in_w, x_in_w, z_anc, z_anc))
        for f in even_futs:
            idx_w, x_w, ce_w = f.result()
            s0_w, s1_w = win_spans[idx_w]
            X_out[s0_w:s1_w] = x_w
            ce_out[s0_w:s1_w] = ce_w

        # Sweep 2 (Odd windows: strictly disjoint, smoothly anchored to converged even neighbors on BOTH sides,
        # with C2-quintic blended `x_in_w` across overlap inner halves so zero D3 cliff enters LM!)
        odd_futs = []
        for idx_w in range(1, len(win_spans), 2):
            s0_w, s1_w = win_spans[idx_w]
            Tw = s1_w - s0_w
            x_anc_w = X_out[s0_w:s1_w].copy()
            x_in_w = X_seed_init[s0_w:s1_w].copy()
            w_anc_w_arr = np.zeros(Tw, dtype=np.float64)
            w_anc_q_arr = np.zeros(Tw, dtype=np.float64)
            ov_l = max(0, win_spans[idx_w - 1][1] - s0_w)
            if ov_l > 0:
                h_l = ov_l // 2
                if h_l > 0:
                    x_in_w[:h_l] = X_out[s0_w : s0_w + h_l]
                b_l = ov_l - h_l
                if b_l > 0:
                    u_bl = np.linspace(0.0, 1.0, b_l, dtype=np.float64)
                    wb_bl = (u_bl * u_bl * u_bl * (10.0 + u_bl * (-15.0 + 6.0 * u_bl)))[:, None]
                    x_in_w[h_l:ov_l] = (
                        (1.0 - wb_bl) * X_out[s0_w + h_l : s0_w + ov_l]
                        + wb_bl * X_seed_init[s0_w + h_l : s0_w + ov_l]
                    )
                anc_l = min(ov_l, 100)
                u_l = np.linspace(0.0, 1.0, anc_l, dtype=np.float64)
                ramp_l = 1.0 - u_l * u_l * (3.0 - 2.0 * u_l)
                w_anc_w_arr[:anc_l] = 10.0 * ramp_l
                w_anc_q_arr[:anc_l] = 10.0 * ramp_l
            ov_r = max(0, s1_w - win_spans[idx_w + 1][0]) if (idx_w + 1 < len(win_spans)) else 0
            if ov_r > 0:
                h_r = ov_r // 2
                b_r = ov_r - h_r
                rs0 = Tw - ov_r
                if b_r > 0:
                    u_br = np.linspace(0.0, 1.0, b_r, dtype=np.float64)
                    wb_br = (u_br * u_br * u_br * (10.0 + u_br * (-15.0 + 6.0 * u_br)))[:, None]
                    x_in_w[rs0 : rs0 + b_r] = (
                        (1.0 - wb_br) * X_seed_init[s0_w + rs0 : s0_w + rs0 + b_r]
                        + wb_br * X_out[s0_w + rs0 : s0_w + rs0 + b_r]
                    )
                if h_r > 0:
                    x_in_w[Tw - h_r :] = X_out[s1_w - h_r : s1_w]
                anc_r = min(ov_r, 100)
                u_r = np.linspace(0.0, 1.0, anc_r, dtype=np.float64)
                ramp_r = u_r * u_r * (3.0 - 2.0 * u_r)
                w_anc_w_arr[Tw - anc_r :] = np.maximum(w_anc_w_arr[Tw - anc_r :], 10.0 * ramp_r)
                w_anc_q_arr[Tw - anc_r :] = np.maximum(w_anc_q_arr[Tw - anc_r :], 10.0 * ramp_r)
            odd_futs.append(pool.submit(_solve_one, idx_w, x_in_w, x_anc_w, w_anc_w_arr, w_anc_q_arr))
        for f in odd_futs:
            idx_w, x_w, ce_w = f.result()
            s0_w, s1_w = win_spans[idx_w]
            Tw = s1_w - s0_w
            ov_l = max(0, win_spans[idx_w - 1][1] - s0_w)
            ov_r = max(0, s1_w - win_spans[idx_w + 1][0]) if (idx_w + 1 < len(win_spans)) else 0
            if ov_l > 0:
                u_l = np.linspace(0.0, 1.0, ov_l, dtype=np.float64)
                wb_l = (u_l * u_l * u_l * (10.0 + u_l * (-15.0 + 6.0 * u_l)))[:, None]
                X_out[s0_w : s0_w + ov_l] = (1.0 - wb_l) * X_out[s0_w : s0_w + ov_l] + wb_l * x_w[:ov_l]
                ce_out[s0_w : s0_w + ov_l] = (1.0 - wb_l[:, 0]) * ce_out[s0_w : s0_w + ov_l] + wb_l[:, 0] * ce_w[:ov_l]
            mid_a = ov_l
            mid_b = Tw - ov_r
            if mid_b > mid_a:
                X_out[s0_w + mid_a : s0_w + mid_b] = x_w[mid_a:mid_b]
                ce_out[s0_w + mid_a : s0_w + mid_b] = ce_w[mid_a:mid_b]
            if ov_r > 0:
                u_r = np.linspace(0.0, 1.0, ov_r, dtype=np.float64)
                wb_r = (u_r * u_r * u_r * (10.0 + u_r * (-15.0 + 6.0 * u_r)))[:, None]
                rs0 = s1_w - ov_r
                X_out[rs0:s1_w] = (1.0 - wb_r) * x_w[Tw - ov_r :] + wb_r * X_out[rs0:s1_w]
                ce_out[rs0:s1_w] = (1.0 - wb_r[:, 0]) * ce_w[Tw - ov_r :] + wb_r[:, 0] * ce_out[rs0:s1_w]

    W60 = X_out[:, :6].copy()
    Q60 = X_out[:, 6:].reshape(T, 5, 4).copy()

    if lap_pose6 is not None and np.any(sched60['lap_arc_w'] > 1e-4):
        aw60 = sched60['lap_arc_w'][:, None]
        W60 = (1.0 - aw60) * W60 + aw60 * sched60['lap_arc_pose']
        lb60 = sched60['lap_blend']
        if lap_f is not None and np.any(lb60 > 1e-4):
            Q60 = (1.0 - lb60[:, None, None]) * Q60 + lb60[:, None, None] * lap_f[None, :, :]
        ce_out = np.where(sched60['lap_arc_w'] > 0.5, 0.0, ce_out)

    return W60, Q60, ce_out
