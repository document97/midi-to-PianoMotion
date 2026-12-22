"""Adaptive non-uniform C2 cubic B-spline wrist + envelope-theorem Schur-complement ALM warm-start.

Pure-CPU 30 Hz Pass-1 solver (NumPy, SciPy banded Cholesky, Numba cached ``nogil=True`` kernels
dispatched via ``nb_pool``). Timeline scheduling & B-spline helpers live in ``schedule.py`` (re-exported
here for backwards compatibility), and all shared hand-shape rules live in ``biomechanics.py``.
"""
import math

import numpy as np
from numba import njit
from scipy.interpolate import BSpline
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import eye as sp_eye
from scipy.sparse.linalg import spsolve

from ..arm import ELBOW_FOLLOW, PALM_PITCH
from ..nb_pool import DEFAULT_WORKERS, dispatch_chunks, ensure_compiled, get_pool
from ..posture import damped_palm_yaw
from .biomechanics import (
    eval_digit_arch_walls,
    eval_pip_dip_synergy,
    eval_wrist_corridor_wall,
    eval_wrist_dev_guard,
    eval_wrist_playing_corridor,
    eval_wrist_pref_weight,
    smooth_hinge,
)
from .config import (
    ARM_REACH_GUARD_K,
    ARM_REACH_HARD_DELTA_M,
    ARM_REACH_HARD_K,
    ARM_REACH_HARD_RATIO,
    ARM_REACH_HINGE_DELTA_M,
    ARM_REACH_SOFT_RATIO,
    LONG_REST_LAP_SECONDS,
    PAD_SMOOTH_TAU,
    PASS1_W_WD1,
    PASS1_W_WD2,
    PLAY_PITCH_CEIL_DEG,
    PLAY_ROLL_INWARD_DEG,
    PLAY_ROLL_OUTWARD_DEG,
    PLAY_Z_FLAT_DROP_M,
    W_SCALES,
    W_VKNEE,
    WRIST_YAW_CAP_RADIAL,
    WRIST_YAW_CAP_ULNAR,
)
from .kernels import (
    boltzmann_pad_contact_n,
    chol_4x4_factor,
    chol_4x4_solve_vec,
    eval_idle_hover_contact,
    eval_skin_local_into,
    eval_skin_world_into,
    eval_skin_world_subset_into,
    finger_child_m1_m2_into,
    finger_child_m2_into,
    finger_local_mats_into,
    hf_clearance_penetration_smooth_n,
    hf_clearance_penetration_smooth_shift_n,
    palm_rot3_into,
    smooth_pad_gap_from_contact,
    smooth_pad_to_key_gap_n,
    transform_pts_into,
    transform_pts_subset_into,
)
from .packs import Spacetime30Pack, WristPriors30Pack, pack_hand_geom, pack_heightfield
from .schedule import (  # noqa: F401 (re-exported for backwards compatibility)
    Q_ARCH,
    Q_FLAT,
    Q_POISE,
    Q_RELAXED,
    _build_hand_schedule,
    _build_spline_diff_ops,
    _compute_stillness_weights,
    _gauss_1d,
    _smoothstep,
    build_adaptive_bspline,
    build_key_depths_128,
    clean_hand_notes,
    eval_bspline_curve,
    eval_bspline_support,
)


# ==============================================================================
# Numba-Compiled Exact Per-Finger & Envelope-Theorem Schur ALM Kernels
# ==============================================================================
@njit(cache=True, nogil=True)
def _eval_idle_hover_from_contact(di, cx, cy, cz, pen_in, p_hov, hw, h_height, kd128_row, hg, s_neck_open=1.0):
    """Exact idle hover ``(dx, dy, dz, pen)`` delegating to single-source ``eval_idle_hover_contact``."""
    return eval_idle_hover_contact(
        di, cx, cy, cz, pen_in, p_hov, hw, h_height, -1, 0.0,
        kd128_row, hg.keys_raw, hg.zones, hg.black_front_y, s_neck_open, 0.22, 0.16,
    )


@njit(cache=True, nogil=True)
def _eval_finger_gap_pen_pts(
    di, pts_pad, nv_pad, pts_clr, nv_clr, p_act, dep, p_hov, hw, h_height, kd128_row, kd_zero, hg, hf, s_neck_open=1.0,
):
    """Exact active contact gap / idle hover gap & Heightfield penetration from precomputed world points."""
    if p_act >= 21:
        pi = p_act - 21
        dx, dy, dz, _, _, _, _ = smooth_pad_to_key_gap_n(
            pts_pad, nv_pad, di, pi, dep, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU, s_neck_open,
        )
        if nv_clr > 0:
            pen_h, pen_s = hf_clearance_penetration_smooth_n(
                pts_clr, nv_clr, p_act, kd128_row, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
            )
            pen = pen_h if pen_h > pen_s else pen_s
        else:
            pen = 0.0
        return dx, dy, dz, pen
    cx, cy, cz, _ = boltzmann_pad_contact_n(pts_pad, nv_pad, PAD_SMOOTH_TAU)
    if nv_clr > 0:
        # Idle digits check against UNDEPRESSED key heights (kd_zero) so non-playing neighbors stay
        # cleanly above keys currently depressed by adjacent active fingers.
        pen_h, pen_s = hf_clearance_penetration_smooth_n(
            pts_clr, nv_clr, -1, kd_zero, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
        )
        pen = pen_h if pen_h > pen_s else pen_s
    else:
        pen = 0.0
    return _eval_idle_hover_from_contact(di, cx, cy, cz, pen, p_hov, hw, h_height, kd128_row, hg, s_neck_open)


@njit(cache=True, nogil=True)
def _solve_digit_timeline_30(di, st, hg, hf, n_iters, gap_all):
    """Exact sequential per-digit 4-DOF LM solver across ``t = 0..T-1`` with once-per-digit local scratch."""
    T = st.W6.shape[0]
    nv_pad = hg.pad_n[di]
    nv_clr = hf.clr_n[di]
    rho_hit = st.rho_hit
    rho_n = rho_hit / 44000.0
    if rho_n > 1.0:
        rho_n = 1.0
    s_30 = 0.15 + 0.45 * rho_n
    z_cut = hf.hf_top_max + 0.0005
    lb4 = st.lb54[di]
    ub4 = st.ub54[di]
    w_pen = st.w_pen
    w_hov = st.w_hov
    w_tprev = st.w_tprev

    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    pm0 = np.empty((4, 4), dtype=np.float64)
    pm1 = np.empty((4, 4), dtype=np.float64)
    pm2 = np.empty((4, 4), dtype=np.float64)
    pts_pad = np.empty((nv_pad, 3), dtype=np.float64)
    pts_clr = np.empty((nv_clr, 3), dtype=np.float64)
    pts_pad_p = np.empty((nv_pad, 3), dtype=np.float64)
    pts_clr_p = np.empty((nv_clr, 3), dtype=np.float64)
    low_idx = np.empty(nv_clr, dtype=np.int64)
    J = np.empty((17, 4), dtype=np.float64)
    r0 = np.empty(17, dtype=np.float64)
    H = np.empty((4, 4), dtype=np.float64)
    L_chol = np.empty((4, 4), dtype=np.float64)
    g = np.empty(4, dtype=np.float64)
    step = np.empty(4, dtype=np.float64)
    q = np.empty(4, dtype=np.float64)
    qt = np.empty(4, dtype=np.float64)
    best_q = np.empty(4, dtype=np.float64)
    kd_zero = np.zeros(128, dtype=np.float64)

    for t in range(T):
        if st.active_mask[t] == 0:
            continue
        R_palm = st.R0_all[t]
        t_palm = st.W6[t, :3]
        q4_init = st.Q54[t, di]
        q4_pref = st.q_pref[t, di]
        q4_prev = st.Q54[t - 1, di] if (t > 0 and st.active_mask[t - 1] != 0) else q4_pref
        p_act = st.act_pitches[t, di]
        dep = st.act_depths[t, di]
        p_hov = st.hover_pitches[t, di]
        hw = st.hover_weights[t, di]
        h_height = st.hover_heights[t, di]
        kd128_row = st.kd128[t]
        lam3 = st.lam_hit[t, di]
        s_no = st.s_neck_open[t]
        w_flat_t = st.w_flat[t]
        n_act_c = 0
        for k_c in range(5):
            if st.act_pitches[t, k_c] >= 21:
                n_act_c += 1
        chord_t = 1.0 if n_act_c >= 2 else 0.0
        is_act = (p_act >= 21)
        act_u = 1.0 if is_act else 0.0
        dep_arch = dep if is_act else 0.0
        wt_use = (w_tprev if is_act else w_tprev * 2.8) if t > 0 else 0.0

        for j in range(4):
            best_q[j] = q4_init[j]
        best_cost = 1e30
        best_dx = 0.0; best_dy = 0.0; best_dz = 0.0; best_pen = 0.0
        n_tries = 2 if (is_act and di > 0) else 1

        for trial in range(n_tries):
            if trial == 0:
                for j in range(4):
                    q[j] = q4_init[j]
            else:
                if math.sqrt(best_dx * best_dx + best_dy * best_dy + best_dz * best_dz) <= 0.005 and best_pen <= 0.005:
                    break
                q[0] = best_q[0]; q[1] = -26.0; q[2] = q4_pref[2]; q[3] = q4_pref[3]
            for j in range(4):
                if q[j] < lb4[j]:
                    q[j] = lb4[j]
                elif q[j] > ub4[j]:
                    q[j] = ub4[j]
            mu = 1e-2

            finger_local_mats_into(
                m0, m1, m2, di, q[0], q[1], q[2], q[3], True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                hg.child_zero, hg.child_axis, hg.child_sign,
            )
            eval_skin_world_into(pts_pad, di, m0, m1, m2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            eval_skin_world_into(pts_clr, di, m0, m1, m2, R_palm, t_palm, hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static)
            dx, dy, dz, pen = _eval_finger_gap_pen_pts(
                di, pts_pad, nv_pad, pts_clr, nv_clr, p_act, dep, p_hov, hw, h_height, kd128_row, kd_zero, hg, hf, s_no,
            )
            cost0 = 1e30

            for _ in range(n_iters):
                if is_act:
                    r0[0] = (dx + lam3[0]) * rho_hit
                    r0[1] = (dy + lam3[1]) * rho_hit
                    r0[2] = (dz + lam3[2]) * rho_hit
                else:
                    r0[0] = dx * w_hov; r0[1] = dy * w_hov; r0[2] = dz * w_hov
                r0[3] = pen * w_pen
                ra0, d0, ra1, d1, ra2, d2, ra3, d3, rl, drl, rm, drm, rp, drp, rd, drd = eval_digit_arch_walls(
                    di, q[0], q[1], q[2], q[3], q4_pref[0], q4_pref[1], q4_pref[2], q4_pref[3],
                    dep_arch, act_u, w_flat_t, s_30, s_30, chord_t,
                )
                rsyn, j2_syn, j3_syn = eval_pip_dip_synergy(di, q[2], q[3], act_u, s_30)
                r0[4] = ra0; r0[5] = ra1; r0[6] = ra2; r0[7] = ra3
                for j in range(4):
                    r0[8 + j] = (q[j] - q4_prev[j]) * wt_use
                r0[12] = rl; r0[13] = rp; r0[14] = rd; r0[15] = rm; r0[16] = rsyn
                cost0 = 0.0
                for m in range(17):
                    cost0 += 0.5 * r0[m] * r0[m]

                n_low = 0
                for v in range(nv_clr):
                    if pts_clr[v, 2] <= z_cut:
                        low_idx[n_low] = v
                        n_low += 1

                h_eps = 2e-2
                inv_h = 50.0
                for k in range(4):
                    q0k = q[0]; q1k = q[1]; q2k = q[2]; q3k = q[3]
                    if k == 0:
                        q0k += h_eps
                        finger_local_mats_into(
                            pm0, pm1, pm2, di, q0k, q1k, q2k, q3k, True,
                            hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                            hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                            hg.child_zero, hg.child_axis, hg.child_sign,
                        )
                        eval_skin_world_into(pts_pad_p, di, pm0, pm1, pm2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                        if n_low > 0:
                            eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, pm0, pm1, pm2, R_palm, t_palm, hf.clr_w, hf.clr_loc, hf.clr_static)
                    elif k == 1:
                        q1k += h_eps
                        finger_local_mats_into(
                            pm0, pm1, pm2, di, q0k, q1k, q2k, q3k, True,
                            hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                            hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                            hg.child_zero, hg.child_axis, hg.child_sign,
                        )
                        eval_skin_world_into(pts_pad_p, di, pm0, pm1, pm2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                        if n_low > 0:
                            eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, pm0, pm1, pm2, R_palm, t_palm, hf.clr_w, hf.clr_loc, hf.clr_static)
                    elif k == 2:
                        q2k += h_eps
                        finger_child_m1_m2_into(pm1, pm2, m0, di, q2k, q3k, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                        eval_skin_world_into(pts_pad_p, di, m0, pm1, pm2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                        if n_low > 0:
                            eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, pm1, pm2, R_palm, t_palm, hf.clr_w, hf.clr_loc, hf.clr_static)
                    else:
                        q3k += h_eps
                        finger_child_m2_into(pm2, m1, di, q3k, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                        eval_skin_world_into(pts_pad_p, di, m0, m1, pm2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                        if n_low > 0:
                            eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, m1, pm2, R_palm, t_palm, hf.clr_w, hf.clr_loc, hf.clr_static)

                    ex, ey, ez, epen = _eval_finger_gap_pen_pts(
                        di, pts_pad_p, nv_pad, pts_clr_p, n_low, p_act, dep, p_hov, hw, h_height, kd128_row, kd_zero, hg, hf, s_no,
                    )
                    if is_act:
                        r10 = (ex + lam3[0]) * rho_hit
                        r11 = (ey + lam3[1]) * rho_hit
                        r12 = (ez + lam3[2]) * rho_hit
                    else:
                        r10 = ex * w_hov; r11 = ey * w_hov; r12 = ez * w_hov
                    dpen_dq = (epen - pen) * inv_h
                    if dpen_dq > 0.004:
                        dpen_dq = 0.004
                    elif dpen_dq < -0.004:
                        dpen_dq = -0.004
                    J[0, k] = (r10 - r0[0]) * inv_h
                    J[1, k] = (r11 - r0[1]) * inv_h
                    J[2, k] = (r12 - r0[2]) * inv_h
                    J[3, k] = dpen_dq * w_pen
                    for m in range(4, 17):
                        J[m, k] = 0.0
                    if k == 0:
                        J[4, 0] = d0; J[12, 0] = drl
                    elif k == 1:
                        J[5, 1] = d1; J[15, 1] = drm
                    elif k == 2:
                        J[6, 2] = d2; J[13, 2] = drp; J[16, 2] = j2_syn
                    else:
                        J[7, 3] = d3; J[14, 3] = drd; J[16, 3] = j3_syn
                    J[8 + k, k] = wt_use

                for c in range(4):
                    sg = 0.0
                    for m in range(17):
                        sg += J[m, c] * r0[m]
                    g[c] = sg
                    for r in range(c, 4):
                        sh = 0.0
                        for m in range(17):
                            sh += J[m, r] * J[m, c]
                        H[r, c] = sh
                        H[c, r] = sh
                    d_val = H[c, c]
                    H[c, c] += mu * (d_val if d_val > 1.0 else 1.0)

                if not chol_4x4_factor(H, L_chol):
                    for c in range(4):
                        H[c, c] += 1e-2
                    chol_4x4_factor(H, L_chol)
                chol_4x4_solve_vec(L_chol, g, step)
                for c in range(4):
                    step[c] = -step[c]

                alpha = 1.0
                acc = False
                for _ls in range(5):
                    for j in range(4):
                        v_j = q[j] + alpha * step[j]
                        if v_j < lb4[j]:
                            v_j = lb4[j]
                        elif v_j > ub4[j]:
                            v_j = ub4[j]
                        qt[j] = v_j
                    finger_local_mats_into(
                        pm0, pm1, pm2, di, qt[0], qt[1], qt[2], qt[3], True,
                        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                        hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_pad_p, di, pm0, pm1, pm2, R_palm, t_palm, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    eval_skin_world_into(pts_clr_p, di, pm0, pm1, pm2, R_palm, t_palm, hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static)
                    tx, ty, tz, tpen = _eval_finger_gap_pen_pts(
                        di, pts_pad_p, nv_pad, pts_clr_p, nv_clr, p_act, dep, p_hov, hw, h_height, kd128_row, kd_zero, hg, hf, s_no,
                    )
                    if is_act:
                        e0 = (tx + lam3[0]) * rho_hit; e1 = (ty + lam3[1]) * rho_hit; e2 = (tz + lam3[2]) * rho_hit
                    else:
                        e0 = tx * w_hov; e1 = ty * w_hov; e2 = tz * w_hov
                    e3 = tpen * w_pen
                    ct = 0.5 * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3)
                    ta0, _, ta1, _, ta2, _, ta3, _, tl, _, tm, _, tp, _, td, _ = eval_digit_arch_walls(
                        di, qt[0], qt[1], qt[2], qt[3], q4_pref[0], q4_pref[1], q4_pref[2], q4_pref[3],
                        dep_arch, act_u, w_flat_t, s_30, s_30, chord_t,
                    )
                    tsyn, _, _ = eval_pip_dip_synergy(di, qt[2], qt[3], act_u, s_30)
                    ct += 0.5 * (ta0 * ta0 + ta1 * ta1 + ta2 * ta2 + ta3 * ta3 + tl * tl + tm * tm + tp * tp + td * td + tsyn * tsyn)
                    for j in range(4):
                        et = (qt[j] - q4_prev[j]) * wt_use
                        ct += 0.5 * et * et
                    if ct < cost0 - 1e-12:
                        for j in range(4):
                            q[j] = qt[j]
                        for rr in range(4):
                            for cc in range(4):
                                m0[rr, cc] = pm0[rr, cc]
                                m1[rr, cc] = pm1[rr, cc]
                                m2[rr, cc] = pm2[rr, cc]
                        for v in range(nv_pad):
                            pts_pad[v, 0] = pts_pad_p[v, 0]; pts_pad[v, 1] = pts_pad_p[v, 1]; pts_pad[v, 2] = pts_pad_p[v, 2]
                        for v in range(nv_clr):
                            pts_clr[v, 0] = pts_clr_p[v, 0]; pts_clr[v, 1] = pts_clr_p[v, 1]; pts_clr[v, 2] = pts_clr_p[v, 2]
                        dx = tx; dy = ty; dz = tz; pen = tpen
                        cost0 = ct
                        mu = max(1e-5, mu * 0.4)
                        acc = True
                        break
                    alpha *= 0.5
                if not acc:
                    mu = min(1e3, mu * 4.0)
                max_st = 0.0
                for c in range(4):
                    av = abs(alpha * step[c])
                    if av > max_st:
                        max_st = av
                if max_st < 5e-3:
                    break
            if cost0 < best_cost:
                best_cost = cost0
                for j in range(4):
                    best_q[j] = q[j]
                best_dx = dx; best_dy = dy; best_dz = dz; best_pen = pen

        for j in range(4):
            st.Q54[t, di, j] = best_q[j]
        gap_all[t, di, 0] = best_dx
        gap_all[t, di, 1] = best_dy
        gap_all[t, di, 2] = best_dz
        gap_all[t, di, 3] = best_pen


@njit(cache=True, nogil=True)
def _prep_phase_a_rots(W6, Q54, active_mask_frame, q_pref, hg):
    """Precompute ``(T, 3, 3)`` base palm rotation matrices and initialize inactive frames to ``q_pref``."""
    T = W6.shape[0]
    R0_all = np.empty((T, 3, 3), dtype=np.float64)
    for t in range(T):
        if active_mask_frame[t] == 0:
            for di in range(5):
                for j in range(4):
                    Q54[t, di, j] = q_pref[t, di, j]
        else:
            palm_rot3_into(R0_all[t], W6[t, 3], W6[t, 4], W6[t, 5],
                           hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
    return R0_all


@njit(cache=True, nogil=True)
def _finalize_phase_a_gaps(active_mask_frame, act_pitches, gap_all):
    """Extract active ``raw_gaps (T, 5, 3)`` and worst contact error ``ce_frame (T,)``."""
    T = active_mask_frame.shape[0]
    raw_gaps = np.zeros((T, 5, 3), dtype=np.float64)
    ce_frame = np.zeros(T, dtype=np.float64)
    for t in range(T):
        if active_mask_frame[t] == 0:
            continue
        worst_ce_t = 0.0
        for di in range(5):
            if act_pitches[t, di] >= 21:
                dx = gap_all[t, di, 0]; dy = gap_all[t, di, 1]; dz = gap_all[t, di, 2]
                raw_gaps[t, di, 0] = dx; raw_gaps[t, di, 1] = dy; raw_gaps[t, di, 2] = dz
                ce_d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if ce_d > worst_ce_t:
                    worst_ce_t = ce_d
        ce_frame[t] = worst_ce_t
    return raw_gaps, ce_frame


@njit(cache=True, nogil=True)
def _eval_envelope_phase_b_chunk(i0, i1, st, hg, hf, g_eff, H_eff):
    """GIL-free chunk worker for Phase B Schur-complement assembly on frames ``t in [i0, i1)``."""
    max_pad = hg.pad_w.shape[1]
    max_clr = hf.clr_w.shape[1]
    rho_hit = st.rho_hit
    w_tprev = st.w_tprev

    R_rp = np.empty((3, 3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    pm0 = np.empty((4, 4), dtype=np.float64)
    pm1 = np.empty((4, 4), dtype=np.float64)
    pm2 = np.empty((4, 4), dtype=np.float64)
    pts_pad = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr = np.empty((max_clr, 3), dtype=np.float64)
    pts_pad_loc = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr_loc = np.empty((max_clr, 3), dtype=np.float64)
    pts_pad_p = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr_p = np.empty((max_clr, 3), dtype=np.float64)
    low_idx = np.empty(max_clr, dtype=np.int64)
    r0 = np.empty(17, dtype=np.float64)
    Jw = np.empty((4, 6), dtype=np.float64)
    Jq = np.empty((17, 4), dtype=np.float64)
    Hqq = np.empty((4, 4), dtype=np.float64)
    Lqq = np.empty((4, 4), dtype=np.float64)
    gqd = np.empty(4, dtype=np.float64)
    v_schur = np.empty(4, dtype=np.float64)
    Hwq = np.empty((6, 4), dtype=np.float64)
    X_schur = np.empty((4, 6), dtype=np.float64)
    rhs_col = np.empty(4, dtype=np.float64)
    sol_col = np.empty(4, dtype=np.float64)

    h_xyz = 5e-5
    inv_h_xyz = 20000.0
    h_ang = 2e-2
    inv_h_ang = 50.0
    rho_n = rho_hit / 44000.0
    if rho_n > 1.0:
        rho_n = 1.0
    s_30 = 0.15 + 0.45 * rho_n
    w_pen_wr = st.w_pen * 0.10
    if w_pen_wr > 2000.0:
        w_pen_wr = 2000.0
    z_cut = hf.hf_top_max + 0.0005

    for t in range(i0, i1):
        if st.active_mask[t] == 0:
            continue
        has_act = False
        for di in range(5):
            if st.act_pitches[t, di] >= 21:
                has_act = True
                break
        if not has_act:
            continue

        R0 = st.R0_all[t]
        t0 = st.W6[t, :3]
        s_no = st.s_neck_open[t]
        palm_rot3_into(R_rp[0], st.W6[t, 3] + h_ang, st.W6[t, 4], st.W6[t, 5],
                       hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        palm_rot3_into(R_rp[1], st.W6[t, 3], st.W6[t, 4] + h_ang, st.W6[t, 5],
                       hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        palm_rot3_into(R_rp[2], st.W6[t, 3], st.W6[t, 4], st.W6[t, 5] + h_ang,
                       hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)

        n_act_w = 0
        for k_c in range(5):
            if st.act_pitches[t, k_c] >= 21:
                n_act_w += 1
        chord_w = 1.0 if n_act_w >= 2 else 0.0
        for di in range(5):
            p_act = st.act_pitches[t, di]
            if p_act < 21:
                continue
            pi = p_act - 21
            dep = st.act_depths[t, di]
            q0 = st.Q54[t, di, 0]; q1 = st.Q54[t, di, 1]; q2 = st.Q54[t, di, 2]; q3 = st.Q54[t, di, 3]
            nv_pad = hg.pad_n[di]
            nv_clr = hf.clr_n[di]

            finger_local_mats_into(
                m0, m1, m2, di, q0, q1, q2, q3, True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                hg.child_zero, hg.child_axis, hg.child_sign,
            )
            eval_skin_local_into(pts_pad_loc, di, m0, m1, m2, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            eval_skin_local_into(pts_clr_loc, di, m0, m1, m2, hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static)
            transform_pts_into(pts_pad, pts_pad_loc, nv_pad, R0, t0)
            transform_pts_into(pts_clr, pts_clr_loc, nv_clr, R0, t0)

            dx, dy, dz, cx0, cy0, cz0, zmin0 = smooth_pad_to_key_gap_n(
                pts_pad, nv_pad, di, pi, dep, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU, s_no,
            )
            pen_h, pen_s = hf_clearance_penetration_smooth_n(
                pts_clr, nv_clr, p_act, st.kd128[t], hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
            )
            pen = pen_h if pen_h > pen_s else pen_s

            n_low = 0
            for v in range(nv_clr):
                if pts_clr[v, 2] <= z_cut:
                    low_idx[n_low] = v
                    n_low += 1

            q_prev = st.Q54[t - 1, di] if (t > 0 and st.active_mask[t - 1] != 0) else st.q_pref[t, di]
            wt_use = w_tprev if t > 0 else 0.0
            lam0 = st.lam_hit[t, di, 0]; lam1 = st.lam_hit[t, di, 1]; lam2 = st.lam_hit[t, di, 2]
            r0[0] = (dx + lam0) * rho_hit
            r0[1] = (dy + lam1) * rho_hit
            r0[2] = (dz + lam2) * rho_hit
            r0[3] = pen * w_pen_wr
            ra0, d0, ra1, d1, ra2, d2, ra3, d3, rl, drl, rm, drm, rp, drp, rd, drd = eval_digit_arch_walls(
                di, q0, q1, q2, q3,
                st.q_pref[t, di, 0], st.q_pref[t, di, 1], st.q_pref[t, di, 2], st.q_pref[t, di, 3],
                dep, 1.0, st.w_flat[t], s_30, s_30, chord_w,
            )
            rsyn, j2_syn, j3_syn = eval_pip_dip_synergy(di, q2, q3, 1.0, s_30)
            r0[4] = ra0; r0[5] = ra1; r0[6] = ra2; r0[7] = ra3
            r0[8]  = (q0 - q_prev[0]) * wt_use
            r0[9]  = (q1 - q_prev[1]) * wt_use
            r0[10] = (q2 - q_prev[2]) * wt_use
            r0[11] = (q3 - q_prev[3]) * wt_use
            r0[12] = rl; r0[13] = rp; r0[14] = rd; r0[15] = rm; r0[16] = rsyn

            for k in range(3):
                sx = h_xyz if k == 0 else 0.0
                sy = h_xyz if k == 1 else 0.0
                sz = h_xyz if k == 2 else 0.0
                ex, ey, ez, _, _, _ = smooth_pad_gap_from_contact(
                    cx0 + sx, cy0 + sy, cz0 + sz, zmin0 + sz, di, pi, dep, hg.zones, hg.black_front_y, s_no,
                )
                if n_low > 0:
                    eph, eps = hf_clearance_penetration_smooth_shift_n(
                        pts_clr, low_idx, n_low, sx, sy, sz, p_act, st.kd128[t],
                        hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen = eph if eph > eps else eps
                else:
                    epen = 0.0
                Jw[0, k] = ((ex + lam0) * rho_hit - r0[0]) * inv_h_xyz
                Jw[1, k] = ((ey + lam1) * rho_hit - r0[1]) * inv_h_xyz
                Jw[2, k] = ((ez + lam2) * rho_hit - r0[2]) * inv_h_xyz
                dpen_dw = (epen - pen) * inv_h_xyz
                if dpen_dw > 1.5:
                    dpen_dw = 1.5
                elif dpen_dw < -1.5:
                    dpen_dw = -1.5
                Jw[3, k] = dpen_dw * w_pen_wr

            for k in range(3):
                transform_pts_into(pts_pad_p, pts_pad_loc, nv_pad, R_rp[k], t0)
                ex, ey, ez, _, _, _, _ = smooth_pad_to_key_gap_n(
                    pts_pad_p, nv_pad, di, pi, dep, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU, s_no,
                )
                if n_low > 0:
                    transform_pts_subset_into(pts_clr_p, pts_clr_loc, low_idx, n_low, R_rp[k], t0)
                    eph, eps = hf_clearance_penetration_smooth_n(
                        pts_clr_p, n_low, p_act, st.kd128[t], hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen = eph if eph > eps else eps
                else:
                    epen = 0.0
                Jw[0, 3 + k] = ((ex + lam0) * rho_hit - r0[0]) * inv_h_ang
                Jw[1, 3 + k] = ((ey + lam1) * rho_hit - r0[1]) * inv_h_ang
                Jw[2, 3 + k] = ((ez + lam2) * rho_hit - r0[2]) * inv_h_ang
                dpen_dw = (epen - pen) * inv_h_ang
                if dpen_dw > 0.004:
                    dpen_dw = 0.004
                elif dpen_dw < -0.004:
                    dpen_dw = -0.004
                Jw[3, 3 + k] = dpen_dw * w_pen_wr

            for k in range(4):
                if k == 0:
                    finger_local_mats_into(
                        pm0, pm1, pm2, di, q0 + h_ang, q1, q2, q3, True,
                        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                        hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_pad_p, di, pm0, pm1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, pm0, pm1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)
                elif k == 1:
                    finger_local_mats_into(
                        pm0, pm1, pm2, di, q0, q1 + h_ang, q2, q3, True,
                        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                        hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_pad_p, di, pm0, pm1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, pm0, pm1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)
                elif k == 2:
                    finger_child_m1_m2_into(pm1, pm2, m0, di, q2 + h_ang, q3, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                    eval_skin_world_into(pts_pad_p, di, m0, pm1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, pm1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)
                else:
                    finger_child_m2_into(pm2, m1, di, q3 + h_ang, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                    eval_skin_world_into(pts_pad_p, di, m0, m1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, m1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)

                ex, ey, ez, _, _, _, _ = smooth_pad_to_key_gap_n(
                    pts_pad_p, nv_pad, di, pi, dep, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU, s_no,
                )
                if n_low > 0:
                    eph, eps = hf_clearance_penetration_smooth_n(
                        pts_clr_p, n_low, p_act, st.kd128[t], hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen = eph if eph > eps else eps
                else:
                    epen = 0.0
                Jq[0, k] = ((ex + lam0) * rho_hit - r0[0]) * inv_h_ang
                Jq[1, k] = ((ey + lam1) * rho_hit - r0[1]) * inv_h_ang
                Jq[2, k] = ((ez + lam2) * rho_hit - r0[2]) * inv_h_ang
                dpen_dq = (epen - pen) * inv_h_ang
                if dpen_dq > 0.004:
                    dpen_dq = 0.004
                elif dpen_dq < -0.004:
                    dpen_dq = -0.004
                Jq[3, k] = dpen_dq * w_pen_wr
                for m in range(4, 17):
                    Jq[m, k] = 0.0
                if k == 0:
                    Jq[4, 0] = d0; Jq[12, 0] = drl
                elif k == 1:
                    Jq[5, 1] = d1; Jq[15, 1] = drm
                elif k == 2:
                    Jq[6, 2] = d2; Jq[13, 2] = drp; Jq[16, 2] = j2_syn
                else:
                    Jq[7, 3] = d3; Jq[14, 3] = drd; Jq[16, 3] = j3_syn
                Jq[8 + k, k] = wt_use

            for c in range(4):
                sg = 0.0
                for m in range(17):
                    sg += Jq[m, c] * r0[m]
                gqd[c] = sg
                for r in range(c, 4):
                    sh = 0.0
                    for m in range(17):
                        sh += Jq[m, r] * Jq[m, c]
                    Hqq[r, c] = sh
                    Hqq[c, r] = sh
            for k in range(4):
                qv_k = st.Q54[t, di, k]
                if (qv_k <= st.lb54[di, k] + 1e-4 and gqd[k] > 0.0) or (qv_k >= st.ub54[di, k] - 1e-4 and gqd[k] < 0.0):
                    Hqq[k, k] += 1e8
                else:
                    Hqq[k, k] += 1e-4

            for r in range(6):
                for c in range(4):
                    s_wq = 0.0
                    for m in range(4):
                        s_wq += Jw[m, r] * Jq[m, c]
                    Hwq[r, c] = s_wq

            if not chol_4x4_factor(Hqq, Lqq):
                for k in range(4):
                    Hqq[k, k] += 1e-2
                chol_4x4_factor(Hqq, Lqq)
            chol_4x4_solve_vec(Lqq, gqd, v_schur)
            for col in range(6):
                for r in range(4):
                    rhs_col[r] = Hwq[col, r]
                chol_4x4_solve_vec(Lqq, rhs_col, sol_col)
                for r in range(4):
                    X_schur[r, col] = sol_col[r]

            for r in range(6):
                gw_r = 0.0
                for m in range(4):
                    gw_r += Jw[m, r] * r0[m]
                sv = 0.0
                for k in range(4):
                    sv += Hwq[r, k] * v_schur[k]
                g_eff[t, r] += gw_r - sv
                for c in range(r, 6):
                    hww_rc = 0.0
                    for m in range(4):
                        hww_rc += Jw[m, r] * Jw[m, c]
                    sx = 0.0
                    for k in range(4):
                        sx += Hwq[r, k] * X_schur[k, c]
                    val = hww_rc - sx
                    H_eff[t, r, c] += val
                    if r != c:
                        H_eff[t, c, r] += val


def eval_envelope_wrist_grad_hess(st, hg, hf, n_finger_iters, compute_hess):
    """Parallel zero-alloc Envelope-Theorem / Schur-Complement reduced gradient & Hessian wrt 6-DOF wrist ``w_t``.

    Phase A (5-way GIL-free thread pool): exact per-digit sequential temporal chain ``q_prev = Q54[t-1, di]``.
    Phase B (all-core GIL-free thread pool): Schur-complement assembly reusing cached base FK & local LBS.
    """
    T = st.W6.shape[0]
    gap_all = np.zeros((T, 5, 4), dtype=np.float64)
    pool = get_pool()
    ran_zero = ensure_compiled(_solve_digit_timeline_30, 0, st, hg, hf, n_finger_iters, gap_all)
    start_di = 1 if ran_zero else 0
    futs_a = [pool.submit(_solve_digit_timeline_30, di, st, hg, hf, n_finger_iters, gap_all) for di in range(start_di, 5)]
    for fut in futs_a:
        fut.result()

    raw_gaps, ce_frame = _finalize_phase_a_gaps(st.active_mask, st.act_pitches, gap_all)
    g_eff = np.zeros((T, 6), dtype=np.float64)
    H_eff = np.zeros((T, 6, 6), dtype=np.float64)
    if compute_hess == 0:
        return g_eff, H_eff, raw_gaps, ce_frame

    dispatch_chunks(
        _eval_envelope_phase_b_chunk, T, st, hg, hf, g_eff, H_eff,
        min_per_chunk=16, max_chunks=DEFAULT_WORKERS,
    )
    return g_eff, H_eff, raw_gaps, ce_frame


@njit(cache=True, nogil=True)
def _add_wrist_window_priors_30(W_w, g_w, H_w, pr):
    """Compiled per-frame wrist prior, playing-envelope barrier, shoulder reach, and bimanual separation."""
    Tw = W_w.shape[0]
    w_scales = pr.w_scales
    w_lb6 = pr.w_lb6
    w_ub6 = pr.w_ub6
    side = pr.side
    white_top = pr.white_top
    for t in range(Tw):
        aw_t = pr.aw_w[t]
        act_t = pr.act_any_w[t]
        ae_t = pr.act_env_w[t]
        wf_t = pr.wflat_w[t]
        n_act_t = pr.n_act_w[t]
        chord_t = 1.0 if n_act_t >= 2 else 0.0
        y_floor_t, y_ceil_t, z_floor_t, z_ceil_t, p_floor_t, p_ceil_t, r_lo_t, r_hi_t = eval_wrist_playing_corridor(
            aw_t, ae_t, wf_t,
            pr.y_lo_play, pr.z_lo_play, pr.r_lo_play, pr.r_hi_play, pr.nw_y, white_top, w_lb6, w_ub6, chord_t,
        )
        ov_anc_t = pr.w_ov_anc[t]

        for j in range(6):
            pref_w = eval_wrist_pref_weight(j, aw_t, ae_t, pr.dist_w[t], wf_t, True) * pr.w_pref_boost[t, j]
            if j == 3 and n_act_t >= 2:
                pref_w *= (0.38 if n_act_t == 2 else 0.22)
            sc = pref_w / w_scales[j]
            sc2 = sc * sc
            wv = W_w[t, j]
            g_w[t, j] += (wv - pr.wpref_w[t, j]) * sc2
            H_w[t, j, j] += sc2
            if ov_anc_t > 0.0:
                sa = ov_anc_t / w_scales[j]
                sa2 = sa * sa
                g_w[t, j] += (wv - pr.w_init_fit[t, j]) * sa2
                H_w[t, j, j] += sa2
            lo_j = y_floor_t if j == 1 else (z_floor_t if j == 2 else (p_floor_t if j == 4 else (r_lo_t if j == 5 else w_lb6[j])))
            hi_j = y_ceil_t if j == 1 else (z_ceil_t if j == 2 else (p_ceil_t if j == 4 else (r_hi_t if j == 5 else w_ub6[j])))
            rb, jb = eval_wrist_corridor_wall(j, wv, lo_j, hi_j, w_scales[j])
            if rb != 0.0:
                g_w[t, j] += jb * rb
                H_w[t, j, j] += jb * jb

        if pr.has_sh:
            dv0 = W_w[t, 0] - pr.sh_w[t, 0]
            dv1 = W_w[t, 1] - pr.sh_w[t, 1]
            dv2 = W_w[t, 2] - pr.sh_w[t, 2]
            dist = math.sqrt(dv0 * dv0 + dv1 * dv1 + dv2 * dv2)
            if dist > pr.r_soft_lim and dist > 1e-6:
                inv_d = 1.0 / dist
                u0 = dv0 * inv_d; u1 = dv1 * inv_d; u2 = dv2 * inv_d
                k_soft_arm = ARM_REACH_GUARD_K * (0.05 + 0.95 * ae_t)
                h_r, dh_r = smooth_hinge(dist - pr.r_soft_lim, ARM_REACH_HINGE_DELTA_M)
                r_arm = k_soft_arm * h_r
                j_rad = k_soft_arm * dh_r
                jr_r = j_rad * r_arm
                jr2 = j_rad * j_rad
                g_w[t, 0] += jr_r * u0; g_w[t, 1] += jr_r * u1; g_w[t, 2] += jr_r * u2
                H_w[t, 0, 0] += jr2 * u0 * u0; H_w[t, 0, 1] += jr2 * u0 * u1; H_w[t, 0, 2] += jr2 * u0 * u2
                H_w[t, 1, 0] += jr2 * u1 * u0; H_w[t, 1, 1] += jr2 * u1 * u1; H_w[t, 1, 2] += jr2 * u1 * u2
                H_w[t, 2, 0] += jr2 * u2 * u0; H_w[t, 2, 1] += jr2 * u2 * u1; H_w[t, 2, 2] += jr2 * u2 * u2
                r_hard_lim = pr.r_soft_lim * (ARM_REACH_HARD_RATIO / ARM_REACH_SOFT_RATIO)
                if dist > r_hard_lim:
                    h_rh, dh_rh = smooth_hinge(dist - r_hard_lim, ARM_REACH_HARD_DELTA_M)
                    r_arm_h = ARM_REACH_HARD_K * h_rh
                    j_rh = ARM_REACH_HARD_K * dh_rh
                    jr_rh = j_rh * r_arm_h
                    jr2_h = j_rh * j_rh
                    g_w[t, 0] += jr_rh * u0; g_w[t, 1] += jr_rh * u1; g_w[t, 2] += jr_rh * u2
                    H_w[t, 0, 0] += jr2_h * u0 * u0; H_w[t, 0, 1] += jr2_h * u0 * u1; H_w[t, 0, 2] += jr2_h * u0 * u2
                    H_w[t, 1, 0] += jr2_h * u1 * u0; H_w[t, 1, 1] += jr2_h * u1 * u1; H_w[t, 1, 2] += jr2_h * u1 * u2
                    H_w[t, 2, 0] += jr2_h * u2 * u0; H_w[t, 2, 1] += jr2_h * u2 * u1; H_w[t, 2, 2] += jr2_h * u2 * u2

        if aw_t < 0.35:
            fx = 0.0; fy = 0.0; dfx_dwx = 0.0
            if pr.has_el:
                fx = W_w[t, 0] - pr.el_w[t, 0]
                fy = W_w[t, 1] - pr.el_w[t, 1]
                dfx_dwx = 1.0
            elif pr.has_sh:
                rest_ex = pr.sh_w[t, 0] + side * 0.045
                el_x = rest_ex + ELBOW_FOLLOW * (W_w[t, 0] - rest_ex)
                fx = W_w[t, 0] - el_x
                fy = W_w[t, 1] - (pr.sh_w[t, 1] + 0.055)
                dfx_dwx = 1.0 - ELBOW_FOLLOW
            if fy > 0.03:
                fyaw = math.degrees(math.atan2(fx, fy))
                dev_chord_sc = 1.0 if n_act_t <= 1 else (0.28 if n_act_t == 2 else 0.12)
                r_dev, j_dev = eval_wrist_dev_guard(W_w[t, 3], fyaw, side, dev_chord_sc * (1.0 - 0.35 * wf_t), chord_t)
                if r_dev != 0.0:
                    inv_r2 = (180.0 / math.pi) / (fx * fx + fy * fy)
                    j0 = j_dev * (fy * inv_r2) * dfx_dwx
                    j1 = j_dev * (-fx * inv_r2)
                    j3 = j_dev
                    g_w[t, 0] += j0 * r_dev
                    g_w[t, 1] += j1 * r_dev
                    g_w[t, 3] += j3 * r_dev
                    H_w[t, 0, 0] += j0 * j0
                    H_w[t, 0, 1] += j0 * j1; H_w[t, 1, 0] += j0 * j1
                    H_w[t, 0, 3] += j0 * j3; H_w[t, 3, 0] += j0 * j3
                    H_w[t, 1, 1] += j1 * j1
                    H_w[t, 1, 3] += j1 * j3; H_w[t, 3, 1] += j1 * j3
                    H_w[t, 3, 3] += j3 * j3

        if pr.has_ow and aw_t < 0.35:
            ow0 = pr.ow_w[t, 0]; ow2 = pr.ow_w[t, 2]
            if abs(ow2 - W_w[t, 2]) < 0.095 and ow2 > white_top - 0.015:
                signed_gap = (ow0 - W_w[t, 0]) if side < 0.0 else (W_w[t, 0] - ow0)
                min_sep = 0.165 if act_t else (0.155 if pr.still_h_w[t] > 0.5 else 0.175)
                if signed_gap < min_sep:
                    # Smooth C2 cross-fade between horizontal avoidance and left-over-right crossing lift
                    # (eliminates the binary cliff at signed_gap == 0.055 m that caused 25 mm/frame teleports!)
                    s_cr = 0.0
                    if side < 0.0 and signed_gap < 0.115:
                        u_cr = (0.115 - signed_gap) / 0.080
                        if u_cr >= 1.0:
                            s_cr = 1.0
                        elif u_cr > 0.0:
                            s_cr = u_cr * u_cr * (3.0 - 2.0 * u_cr)
                    if s_cr > 1e-4:
                        z_need = ow2 + 0.044
                        if W_w[t, 2] < z_need:
                            h_z, dh_z = smooth_hinge(z_need - W_w[t, 2], 0.008)
                            kz = 160.0 * s_cr
                            rz = kz * h_z
                            jz = -kz * dh_z
                            g_w[t, 2] += jz * rz
                            H_w[t, 2, 2] += jz * jz
                    h_att = 1.0 - s_cr
                    if h_att > 1e-4:
                        h_x, dh_x = smooth_hinge(min_sep - signed_gap, 0.015)
                        kb = (85.0 if act_t else 55.0) * h_att
                        rx = kb * h_x
                        jx = kb * dh_x * (-side)
                        g_w[t, 0] += jx * rx
                        H_w[t, 0, 0] += jx * jx


@njit(cache=True, nogil=True)
def _assemble_banded_spline_normal_eq(b_start, b_vals, g_w, H_w, K):
    """Assemble exact O(T) lower-banded Hessian ``ab ((24, K*6))`` & gradient ``g_C (K*6,)`` in Numba."""
    T = b_start.shape[0]
    N_c = K * 6
    bw = 23
    ab = np.zeros((bw + 1, N_c), dtype=np.float64)
    g_C = np.zeros(N_c, dtype=np.float64)
    for t in range(T):
        s0 = b_start[t]
        for a in range(4):
            ba = b_vals[t, a]
            if ba == 0.0:
                continue
            ka = s0 + a
            ca0 = ka * 6
            for r in range(6):
                g_C[ca0 + r] += ba * g_w[t, r]
            for b in range(a, 4):
                bb = b_vals[t, b]
                if bb == 0.0:
                    continue
                kb = s0 + b
                bab = ba * bb
                if kb == ka:
                    for c in range(6):
                        for r in range(c, 6):
                            ab[r - c, ca0 + c] += bab * H_w[t, r, c]
                else:
                    off = (kb - ka) * 6
                    for c in range(6):
                        for r in range(6):
                            ab[off + r - c, ca0 + c] += bab * H_w[t, r, c]
    return ab, g_C


@njit(cache=True, nogil=True)
def _add_banded_smoothness(ab, g_C, C, d_grev, w1_quad, c0, c1, c2, w2_quad, wd1_base, v_knee, wd2_base, still_seg, damp_seg):
    """Add exact O(K) Huber/Charbonnier D1 + quadratic D2 smoothness directly into lower-banded ``(ab, g_C)``."""
    K = C.shape[0]
    for j in range(6):
        wd1_sq = wd1_base[j] * wd1_base[j]
        vk = v_knee[j]
        mod_j = (j == 1 or j == 2 or j == 4)
        for k in range(K - 1):
            inv_d = 1.0 / d_grev[k]
            diff = C[k + 1, j] - C[k, j]
            vel = diff * inv_d
            sm_k = still_seg[k]
            vk_eff = vk * (1.0 + 4.0 * sm_k)
            r = vel / vk_eff
            boost_k = 1.0 + 45.0 * sm_k
            ds_sq = (damp_seg[k] * damp_seg[k]) if mod_j else 1.0
            ak = (w1_quad[k] * wd1_sq * ds_sq * boost_k / math.sqrt(1.0 + r * r)) * inv_d * inv_d
            col0 = k * 6 + j
            col1 = (k + 1) * 6 + j
            g_C[col0] -= ak * diff
            g_C[col1] += ak * diff
            ab[0, col0] += ak
            ab[0, col1] += ak
            ab[6, col0] -= ak

        wd2_sq = wd2_base[j] * wd2_base[j]
        for k in range(K - 2):
            sm2 = still_seg[k] if still_seg[k] < still_seg[k + 1] else still_seg[k + 1]
            bk = (w2_quad[k] * wd2_sq) * (1.0 + 3.0 * sm2)
            a0, a1, a2 = c0[k], c1[k], c2[k]
            d2v = a0 * C[k, j] + a1 * C[k + 1, j] + a2 * C[k + 2, j]
            col0 = k * 6 + j
            col1 = (k + 1) * 6 + j
            col2 = (k + 2) * 6 + j
            g_C[col0] += bk * a0 * d2v
            g_C[col1] += bk * a1 * d2v
            g_C[col2] += bk * a2 * d2v
            ab[0, col0] += bk * a0 * a0
            ab[6, col0] += bk * a0 * a1
            ab[12, col0] += bk * a0 * a2
            ab[0, col1] += bk * a1 * a1
            ab[6, col1] += bk * a1 * a2
            ab[0, col2] += bk * a2 * a2


# ==============================================================================
# Main Solver: Adaptive C2 Cubic B-Spline + Exact Schur ALM (30Hz -> 60Hz Polish)
# ==============================================================================
def solve_hand_spacetime_alm(
    rig, geom, hand, cleaned_notes, kd128_30, kd128_60,
    times_30, times_60, lap_pose6=None, lap_f=None,
    shoulders_30=None, elbows_30=None, other_wrist_30=None, other_active_30=None,
    all_hand_intervals=None, long_rest_s=LONG_REST_LAP_SECONDS, coarse_only=False,
    bed_front_y=None, bed_bottom_z=None, draw_back_min=0.0,
    solver=None, use_coupled26=True,
    other_W60=None, other_joints60=None, other_rad=None, other_elbows_30=None,
    coupled_iters=14, warm_W60=None, warm_Q60=None,
    quick_reaches=None, musical_intent=None,
    cached_sched60=None, is_polish=None, other_cleaned=None,
):
    """Solve coupled 6-DOF wrist + 20-DOF finger trajectory for one hand."""
    packed = geom.packed
    hg = pack_hand_geom(packed)
    hf = pack_heightfield(packed)
    arm = rig.arms[hand]
    max_arm = float(arm.l1 + arm.l2)
    r_soft_lim = ARM_REACH_SOFT_RATIO * max_arm
    nw = geom.neutral_wrist
    white_top = float(geom.white_top_z)
    side = geom.side

    # Fast warm-started 60Hz 26-DOF coupled path (reuses converged Pass-1 / prior 60Hz trajectory & cached sched60)
    T60 = len(times_60)
    if (not coarse_only) and use_coupled26 and (solver is not None) and (warm_W60 is not None) and (warm_Q60 is not None):
        from .coupled26 import solve_hand_coupled_26dof_60hz
        if cached_sched60 is not None:
            sched60 = dict(cached_sched60)
            sched60['q_pref'] = cached_sched60['q_pref'].copy()
        else:
            sched60 = _build_hand_schedule(
                geom, cleaned_notes, times_60, lap_pose6, lap_f,
                long_rest_s=long_rest_s, all_hand_intervals=all_hand_intervals,
                bed_front_y=bed_front_y, draw_back_min=draw_back_min,
                quick_reaches=quick_reaches, musical_intent=musical_intent,
                other_cleaned=other_cleaned,
            )
        z_lo_play = float(sched60['z_lo_play'])
        y_lo_play = float(nw[1]) - 0.018
        r_lo_play, r_hi_play = (-PLAY_ROLL_OUTWARD_DEG, PLAY_ROLL_INWARD_DEG) if side < 0 else (-PLAY_ROLL_INWARD_DEG, PLAY_ROLL_OUTWARD_DEG)
        if lap_pose6 is not None:
            z_lo_all = min(z_lo_play, float(lap_pose6[2]) - 0.025)
            y_lo_all = min(y_lo_play, float(lap_pose6[1]) - 0.14)
            p_lo_all = min(-20.0, float(lap_pose6[4]) - 8.0)
            r_lo_all = min(r_lo_play, float(lap_pose6[5]) - 4.0)
            r_hi_all = max(r_hi_play, float(lap_pose6[5]) + 4.0)
        else:
            z_lo_all, y_lo_all, p_lo_all = z_lo_play, y_lo_play, -20.0
            r_lo_all, r_hi_all = r_lo_play, r_hi_play
        p_hi_all = max(float(PLAY_PITCH_CEIL_DEG), float(lap_pose6[4]) + 4.0) if lap_pose6 is not None else float(PLAY_PITCH_CEIL_DEG)
        w_lb6 = np.array([-0.68, y_lo_all, z_lo_all, -42.0, p_lo_all, r_lo_all], dtype=np.float64)
        w_ub6 = np.array([ 0.68, float(nw[1]) + 0.068, white_top + 0.140, 42.0, p_hi_all, r_hi_all], dtype=np.float64)
        sh60 = (np.column_stack([np.interp(times_60, times_30, shoulders_30[:, c]) for c in range(3)])
                if shoulders_30 is not None else None)
        el60 = (np.column_stack([np.interp(times_60, times_30, elbows_30[:, c]) for c in range(3)])
                if elbows_30 is not None else None)
        oel60 = (np.column_stack([np.interp(times_60, times_30, other_elbows_30[:, c]) for c in range(3)])
                 if other_elbows_30 is not None else None)
        W60_in = warm_W60
        if lap_pose6 is not None and np.any(sched60['lap_arc_w'] > 1e-4):
            aw60 = sched60['lap_arc_w'][:, None]
            W60_in = (1.0 - aw60) * warm_W60 + aw60 * sched60['lap_arc_pose']
        if other_W60 is not None:
            signed_gap60 = (other_W60[:, 0] - W60_in[:, 0]) if side < 0 else (W60_in[:, 0] - other_W60[:, 0])
            close_w = _smoothstep((0.230 - signed_gap60) / 0.075)
            tuck_sign = 1.0 if abs(packed['ub'][0, 0]) < abs(packed['lb'][0, 0]) else -1.0
            sched60['q_pref'][:, 0, 0] += tuck_sign * 16.0 * close_w
        eff_polish = True if is_polish is None else bool(is_polish)
        W60, Q60, ce60 = solve_hand_coupled_26dof_60hz(
            rig, solver, geom, hand, W60_in, warm_Q60, sched60, kd128_60, times_60,
            w_lb6, w_ub6, lap_pose6=lap_pose6, lap_f=lap_f,
            shoulders_60=sh60, elbows_60=el60,
            other_W60=other_W60, other_joints60=other_joints60, other_rad=other_rad,
            other_elbows_60=oel60,
            n_iters=coupled_iters, is_polish=eff_polish,
        )
        W30 = np.column_stack([np.interp(times_30, times_60, W60[:, c]) for c in range(6)])
        act_any30 = np.interp(times_30, times_60, sched60['active_any'].astype(np.float64)) > 0.5
        return dict(
            W60=W60, Q60=Q60, W30=W30, ce60=ce60,
            act_pitches60=sched60['act_pitches'],
            act_depths60=sched60['act_depths'],
            lap_blend60=sched60['lap_blend'],
            active_any30=act_any30,
            knots_count=T60,
        )

    # 1. Build 30 Hz schedule & 3-tier idle choreography
    sched30 = _build_hand_schedule(
        geom, cleaned_notes, times_30, lap_pose6, lap_f,
        long_rest_s=long_rest_s, all_hand_intervals=all_hand_intervals,
        bed_front_y=bed_front_y, draw_back_min=draw_back_min,
        quick_reaches=quick_reaches, musical_intent=musical_intent,
        other_cleaned=other_cleaned,
    )
    T30 = len(times_30)
    dt30 = float(times_30[1] - times_30[0]) if T30 > 1 else 1.0 / 30.0

    yaw_pref_raw = np.zeros(T30, dtype=np.float64)
    yb30 = sched30.get('yaw_bias')
    for t in range(T30):
        if sched30['lap_arc_w'][t] > 0.5:
            yaw_pref_raw[t] = sched30['lap_arc_pose'][t, 3]
            continue
        wx_t, wy_t = sched30['w_pref'][t, 0], sched30['w_pref'][t, 1]
        if elbows_30 is not None:
            fx = wx_t - float(elbows_30[t, 0])
            fy = wy_t - float(elbows_30[t, 1])
        elif shoulders_30 is not None:
            rest_ex = float(shoulders_30[t, 0]) + side * 0.045
            el_x = rest_ex + ELBOW_FOLLOW * (wx_t - rest_ex)
            fx = wx_t - el_x
            fy = wy_t - (float(shoulders_30[t, 1]) + 0.055)
        else:
            sh0 = arm.pre_upper_world[:3, 3]
            rest_ex = float(sh0[0]) + side * 0.045
            el_x = rest_ex + ELBOW_FOLLOW * (wx_t - rest_ex)
            fx = wx_t - el_x
            fy = wy_t - (float(sh0[1]) + 0.055)
        if fy > 0.03:
            fyaw = math.degrees(math.atan2(fx, fy))
            cap_y = WRIST_YAW_CAP_RADIAL if (side != 0.0 and fyaw * side > 0.0) else WRIST_YAW_CAP_ULNAR
            a_req = abs(fyaw)
            a_eff = cap_y * math.tanh(0.25 * a_req / max(cap_y, 1e-6))
            yp_t = -math.copysign(max(0.0, a_req - a_eff), fyaw)
            if yb30 is not None:
                yp_t = max(-40.0, min(40.0, yp_t + float(yb30[t])))
            yaw_pref_raw[t] = yp_t
    sched30['w_pref'][:, 3] = _gauss_1d(yaw_pref_raw, dt30, 0.045)

    z_lo_play = float(sched30['z_lo_play'])
    y_lo_play = float(nw[1]) - 0.018
    r_lo_play, r_hi_play = (-PLAY_ROLL_OUTWARD_DEG, PLAY_ROLL_INWARD_DEG) if side < 0 else (-PLAY_ROLL_INWARD_DEG, PLAY_ROLL_OUTWARD_DEG)
    if lap_pose6 is not None:
        z_lo_all = min(z_lo_play, float(lap_pose6[2]) - 0.025)
        y_lo_all = min(y_lo_play, float(lap_pose6[1]) - 0.14)
        p_lo_all = min(-20.0, float(lap_pose6[4]) - 8.0)
        r_lo_all = min(r_lo_play, float(lap_pose6[5]) - 4.0)
        r_hi_all = max(r_hi_play, float(lap_pose6[5]) + 4.0)
    else:
        z_lo_all, y_lo_all, p_lo_all = z_lo_play, y_lo_play, -20.0
        r_lo_all, r_hi_all = r_lo_play, r_hi_play
    p_hi_all = max(float(PLAY_PITCH_CEIL_DEG), float(lap_pose6[4]) + 4.0) if lap_pose6 is not None else float(PLAY_PITCH_CEIL_DEG)
    w_lb6 = np.array([-0.68, y_lo_all, z_lo_all, -42.0, p_lo_all, r_lo_all], dtype=np.float64)
    w_ub6 = np.array([ 0.68, float(nw[1]) + 0.068, white_top + 0.140, 42.0, p_hi_all, r_hi_all], dtype=np.float64)

    wd1_base = np.array(PASS1_W_WD1, dtype=np.float64)
    v_knee   = np.array(W_VKNEE, dtype=np.float64)
    wd2_base = np.array(PASS1_W_WD2, dtype=np.float64)
    w_scales = np.array(W_SCALES, dtype=np.float64)

    act_any30 = sched30['active_any']
    dist_act30 = np.full(T30, 99.0, dtype=np.float64)
    last_a = -9999
    for t in range(T30):
        if act_any30[t]:
            last_a = t
        if last_a >= 0:
            dist_act30[t] = min(dist_act30[t], (t - last_a) * dt30)
    next_a = 999999
    for t in range(T30 - 1, -1, -1):
        if act_any30[t]:
            next_a = t
        if next_a < T30:
            dist_act30[t] = min(dist_act30[t], (next_a - t) * dt30)

    active_mask30 = (sched30['lap_arc_w'] < 0.45).astype(np.int8)

    other_smooth_30 = None
    if other_wrist_30 is not None:
        other_smooth_30 = np.asarray(other_wrist_30, dtype=np.float64).copy()
        other_smooth_30[:, 0] = _gauss_1d(other_smooth_30[:, 0], dt30, 0.14)
        other_smooth_30[:, 2] = _gauss_1d(other_smooth_30[:, 2], dt30, 0.14)

    rho_schedule = (4500.0, 14000.0, 30000.0) if coarse_only else (4500.0, 12000.0, 26000.0, 44000.0)

    def _knot_box_bounds(grev_w, t_rel_w, aw_w, wf_w):
        aw_g = np.interp(grev_w, t_rel_w, aw_w)
        wf_g = np.interp(grev_w, t_rel_w, wf_w)
        s_arc = _smoothstep((aw_g - 0.02) / 0.08)
        c_lb = np.broadcast_to(w_lb6, (len(grev_w), 6)).copy()
        c_ub = np.broadcast_to(w_ub6, (len(grev_w), 6)).copy()
        c_lb[:, 1] = (y_lo_play - 0.028 * wf_g) * (1.0 - s_arc) + y_lo_all * s_arc
        c_ub[:, 1] = (float(nw[1]) + 0.048 + 0.012 * wf_g) * (1.0 - s_arc) + w_ub6[1] * s_arc
        c_lb[:, 2] = (z_lo_play - PLAY_Z_FLAT_DROP_M * wf_g) * (1.0 - s_arc) + z_lo_all * s_arc
        c_ub[:, 4] = (PLAY_PITCH_CEIL_DEG - 5.0 * wf_g) * (1.0 - s_arc) + w_ub6[4] * s_arc
        c_lb[:, 5] = r_lo_play * (1.0 - s_arc) + r_lo_all * s_arc
        c_ub[:, 5] = r_hi_play * (1.0 - s_arc) + r_hi_all * s_arc
        return c_lb, c_ub

    def _solve_wrist_window(s0, s1, prev_w_ov=None):
        tw30 = times_30[s0:s1]
        Tw = len(tw30)
        t0_w = float(tw30[0])
        t_rel_w = tw30 - t0_w
        wx_w = sched30['wx_fill'][s0:s1]
        wpref_w = sched30['w_pref'][s0:s1]
        qpref_w = sched30['q_pref'][s0:s1]
        wflat_w = sched30['w_flat'][s0:s1]
        still_h_w = sched30['still_hand'][s0:s1]
        act_any_w = sched30['active_any'][s0:s1]
        aw_w = sched30['lap_arc_w'][s0:s1]
        act_m_w = active_mask30[s0:s1]
        act_p_w = sched30['act_pitches'][s0:s1]
        act_d_w = sched30['act_depths'][s0:s1]
        hov_p_w = sched30['hover_pitches'][s0:s1]
        hov_w_w = sched30['hover_weights'][s0:s1]
        hov_h_w = sched30['hover_heights'][s0:s1]
        kd_w = kd128_30[s0:s1]
        dist_w = dist_act30[s0:s1]
        sh_w = shoulders_30[s0:s1] if shoulders_30 is not None else None
        el_w = elbows_30[s0:s1] if elbows_30 is not None else None
        ow_w = other_smooth_30[s0:s1] if other_smooth_30 is not None else None

        knots_w, Kw, grev_w = build_adaptive_bspline(tw30, wx_w, dt_calm=0.140, dt_fast=0.052)
        b_s_w, b_v_w = eval_bspline_support(knots_w, Kw, t_rel_w)
        dm_w = BSpline.design_matrix(np.clip(t_rel_w, float(knots_w[3]), float(knots_w[-4])), knots_w, 3).tocsc()
        AtA_w = (dm_w.T @ dm_w).tocsc() + 1e-4 * sp_eye(Kw, format='csc')
        c_lb_w, c_ub_w = _knot_box_bounds(grev_w, t_rel_w, aw_w, wflat_w)
        w_init_fit = wpref_w.copy()
        w_ov_anc = np.zeros(Tw, dtype=np.float64)
        if prev_w_ov is not None and len(prev_w_ov) > 0:
            ov_n = min(len(prev_w_ov), Tw)
            w_init_fit[:ov_n] = prev_w_ov[:ov_n]
            anc_n = min(ov_n, 90)
            u_a = np.linspace(0.0, 1.0, anc_n, dtype=np.float64)
            w_ov_anc[:anc_n] = 3.5 * (1.0 - u_a * u_a * (3.0 - 2.0 * u_a))
        C_w = np.clip(spsolve(AtA_w, dm_w.T @ w_init_fit), c_lb_w, c_ub_w)
        diff_w = _build_spline_diff_ops(grev_w, fps_ref=30.0)
        still_seg_w = np.interp(0.5 * (grev_w[:-1] + grev_w[1:]), t_rel_w, still_h_w)
        damp_w = sched30['w_damp_scale'][s0:s1]
        damp_seg_w = np.interp(0.5 * (grev_w[:-1] + grev_w[1:]), t_rel_w, damp_w)

        priors_pack = WristPriors30Pack(
            aw_w=aw_w, act_any_w=act_any_w, wflat_w=wflat_w, dist_w=dist_w, still_h_w=still_h_w,
            wpref_w=wpref_w, w_ov_anc=w_ov_anc, w_init_fit=w_init_fit,
            w_scales=w_scales, w_lb6=w_lb6, w_ub6=w_ub6,
            z_lo_play=z_lo_play, z_lo_all=z_lo_all, y_lo_play=y_lo_play, y_lo_all=y_lo_all,
            p_lo_all=p_lo_all, r_lo_play=r_lo_play, r_hi_play=r_hi_play, r_lo_all=r_lo_all, r_hi_all=r_hi_all,
            nw_y=float(nw[1]), white_top=white_top, side=side, r_soft_lim=r_soft_lim,
            sh_w=sh_w if sh_w is not None else np.zeros((1, 3), dtype=np.float64), has_sh=(sh_w is not None),
            el_w=el_w if el_w is not None else np.zeros((1, 3), dtype=np.float64), has_el=(el_w is not None),
            ow_w=ow_w if ow_w is not None else np.zeros((1, 6), dtype=np.float64), has_ow=(ow_w is not None),
            w_pref_boost=sched30['w_pref_boost'][s0:s1],
            act_env_w=sched30['act_env'][s0:s1],
            n_act_w=np.sum(act_p_w >= 21, axis=1).astype(np.int64),
        )

        Q_w = qpref_w.copy()
        lam_w = np.zeros((Tw, 5, 3), dtype=np.float64)
        s_neck_w = np.ascontiguousarray(
            _smoothstep((wpref_w[:, 1] - (float(nw[1]) + 0.008)) / 0.012), dtype=np.float64,
        )
        refined_w = False
        for out_it, rho_hit in enumerate(rho_schedule):
            n_inner = (4 if out_it == 0 else (3 if out_it == 1 else 2)) if coarse_only else (5 if out_it == 0 else 4)
            w_pen = 0.68 * rho_hit
            mu = 4.0e-2 if out_it < 2 else 1.5e-2
            n_f_it = 5 if coarse_only else 6
            for _ in range(n_inner):
                W_w = np.clip(eval_bspline_curve(b_s_w, b_v_w, C_w), w_lb6, w_ub6)
                R0_all = _prep_phase_a_rots(W_w, Q_w, act_m_w, qpref_w, hg)
                st_pack = Spacetime30Pack(
                    W6=W_w, Q54=Q_w, R0_all=R0_all, active_mask=act_m_w,
                    act_pitches=act_p_w, act_depths=act_d_w,
                    hover_pitches=hov_p_w, hover_weights=hov_w_w, hover_heights=hov_h_w,
                    kd128=kd_w, q_pref=qpref_w, w_flat=wflat_w,
                    lb54=packed['lb'], ub54=packed['ub'], lam_hit=lam_w, s_neck_open=s_neck_w,
                    rho_hit=rho_hit, w_pen=w_pen, w_hov=18.0, w_tprev=0.095,
                )
                g_w, H_w, raw_gaps, ce_w = eval_envelope_wrist_grad_hess(st_pack, hg, hf, n_f_it, 1)
                _add_wrist_window_priors_30(W_w, g_w, H_w, priors_pack)

                ab, g_C = _assemble_banded_spline_normal_eq(b_s_w, b_v_w, g_w, H_w, Kw)
                _add_banded_smoothness(ab, g_C, C_w, *diff_w, wd1_base, v_knee, wd2_base, still_seg_w, damp_seg_w)
                ab[0, :] += mu * np.maximum(ab[0, :], 1.0)
                chol = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
                dC = -cho_solve_banded((chol, True), g_C, check_finite=False).reshape(Kw, 6)
                max_xyz = float(np.max(np.abs(dC[:, :3])))
                max_ang = float(np.max(np.abs(dC[:, 3:])))
                scale = min(1.0, 0.028 / max(max_xyz, 1e-9), 7.0 / max(max_ang, 1e-9))
                C_w = np.clip(C_w + scale * dC, c_lb_w, c_ub_w)
                if max_xyz * scale < 2.5e-4 and max_ang * scale < 5e-2:
                    break

            W_w = np.clip(eval_bspline_curve(b_s_w, b_v_w, C_w), w_lb6, w_ub6)
            R0_all = _prep_phase_a_rots(W_w, Q_w, act_m_w, qpref_w, hg)
            st_pack = Spacetime30Pack(
                W6=W_w, Q54=Q_w, R0_all=R0_all, active_mask=act_m_w,
                act_pitches=act_p_w, act_depths=act_d_w,
                hover_pitches=hov_p_w, hover_weights=hov_w_w, hover_heights=hov_h_w,
                kd128=kd_w, q_pref=qpref_w, w_flat=wflat_w,
                lb54=packed['lb'], ub54=packed['ub'], lam_hit=lam_w, s_neck_open=s_neck_w,
                rho_hit=rho_hit, w_pen=w_pen, w_hov=18.0, w_tprev=0.095,
            )
            _, _, raw_gaps, ce_w = eval_envelope_wrist_grad_hess(st_pack, hg, hf, 7, 0)
            lam_w = np.clip(lam_w + raw_gaps, -0.024, 0.024)
            ih = 0
            while ih < Tw:
                if still_h_w[ih] > 0.50 and act_m_w[ih] != 0:
                    p_ref = act_p_w[ih]
                    jh = ih + 1
                    while jh < Tw and still_h_w[jh] > 0.50 and np.array_equal(act_p_w[jh], p_ref):
                        jh += 1
                    if jh - ih >= 6:
                        lam_med = np.median(lam_w[ih:jh], axis=0)
                        wm_l = np.clip((still_h_w[ih:jh] - 0.50) / 0.40, 0.0, 1.0)[:, None, None]
                        lam_w[ih:jh] = (1.0 - wm_l) * lam_w[ih:jh] + wm_l * lam_med[None, :, :]
                    ih = jh
                else:
                    ih += 1

            if (not coarse_only) and (not refined_w) and out_it == 1 and float(np.max(ce_w)) > 0.0060:
                refined_w = True
                t_inner = knots_w[3:-3]
                extra = []
                for ki in range(len(t_inner) - 1):
                    ka, kb = float(t_inner[ki]), float(t_inner[ki + 1])
                    if kb - ka <= 0.072:
                        continue
                    i_a = int(np.searchsorted(t_rel_w, ka, side='left'))
                    i_b = int(np.searchsorted(t_rel_w, kb, side='right'))
                    if i_b > i_a and float(np.mean(still_h_w[i_a:i_b])) <= 0.45 and float(np.max(ce_w[i_a:i_b])) > 0.0060:
                        extra.append(0.5 * (ka + kb))
                if extra:
                    t_new = np.sort(np.concatenate([t_inner, np.array(extra, dtype=np.float64)]))
                    dur_k = float(t_inner[-1])
                    knots_w = np.r_[np.zeros(3), t_new, np.full(3, dur_k)]
                    Kw = len(knots_w) - 4
                    grev_w = np.array([(knots_w[k + 1] + knots_w[k + 2] + knots_w[k + 3]) / 3.0 for k in range(Kw)], dtype=np.float64)
                    b_s_w, b_v_w = eval_bspline_support(knots_w, Kw, t_rel_w)
                    dm_n = BSpline.design_matrix(np.clip(t_rel_w, float(knots_w[3]), float(knots_w[-4])), knots_w, 3).tocsc()
                    AtA_n = (dm_n.T @ dm_n).tocsc() + 1e-5 * sp_eye(Kw, format='csc')
                    c_lb_w, c_ub_w = _knot_box_bounds(grev_w, t_rel_w, aw_w, wflat_w)
                    C_w = np.clip(spsolve(AtA_n, dm_n.T @ W_w), c_lb_w, c_ub_w)
                    diff_w = _build_spline_diff_ops(grev_w, fps_ref=30.0)
                    still_seg_w = np.interp(0.5 * (grev_w[:-1] + grev_w[1:]), t_rel_w, still_h_w)
                    damp_seg_w = np.interp(0.5 * (grev_w[:-1] + grev_w[1:]), t_rel_w, damp_w)

        return W_w, Q_w, knots_w, Kw, C_w, t0_w

    # 4. Run 18s overlapping windows (6s C2 quintic crossfade) & evaluate exact analytic C2 W60
    T60 = len(times_60)
    win30 = 540
    hop30 = 360
    if T30 <= win30 + 180:
        W30, Q30, knots_0, K, C_0, t0_w0 = _solve_wrist_window(0, T30)
        b_start60, b_vals60 = eval_bspline_support(knots_0, K, times_60 - t0_w0)
        W60 = np.clip(eval_bspline_curve(b_start60, b_vals60, C_0), w_lb6, w_ub6)
    else:
        W30 = np.zeros((T30, 6), dtype=np.float64)
        Q30 = sched30['q_pref'].copy()
        W60 = np.zeros((T60, 6), dtype=np.float64)
        K = 0
        s0 = 0
        prev_s1 = 0
        prev_t1 = -1e18
        while s0 < T30:
            s1 = min(T30, s0 + win30)
            if T30 - s1 < 180:
                s1 = T30
            prev_ov = W30[s0:prev_s1].copy() if prev_s1 > s0 else None
            Ww, Qw, kn_w, Kw, Cw, t0_w = _solve_wrist_window(s0, s1, prev_w_ov=prev_ov)
            K += int(round(Kw * ((s1 - max(s0, prev_s1)) / max(s1 - s0, 1))))
            t_start_w = float(times_30[s0])
            t_end_w = float(times_30[s1 - 1])
            j0 = 0 if s0 == 0 else int(np.searchsorted(times_60, t_start_w, side='left'))
            j1 = T60 if s1 >= T30 else int(np.searchsorted(times_60, t_end_w, side='right'))
            bs60_w, bv60_w = eval_bspline_support(kn_w, Kw, times_60[j0:j1] - t0_w)
            W60_w = np.clip(eval_bspline_curve(bs60_w, bv60_w, Cw), w_lb6, w_ub6)
            if prev_s1 > s0:
                ov = prev_s1 - s0
                u30 = np.linspace(0.0, 1.0, ov, dtype=np.float64)
                wb30 = (u30 * u30 * u30 * (10.0 + u30 * (-15.0 + 6.0 * u30)))
                W30[s0:prev_s1] = (1.0 - wb30[:, None]) * W30[s0:prev_s1] + wb30[:, None] * Ww[:ov]
                Q30[s0:prev_s1] = (1.0 - wb30[:, None, None]) * Q30[s0:prev_s1] + wb30[:, None, None] * Qw[:ov]
                if s1 > prev_s1:
                    W30[prev_s1:s1] = Ww[ov:]
                    Q30[prev_s1:s1] = Qw[ov:]
                j_ov1 = min(int(np.searchsorted(times_60, prev_t1, side='right')), j1)
                if j_ov1 > j0:
                    u60 = np.clip((times_60[j0:j_ov1] - t_start_w) / max(prev_t1 - t_start_w, 1e-6), 0.0, 1.0)
                    wb60 = (u60 * u60 * u60 * (10.0 + u60 * (-15.0 + 6.0 * u60)))[:, None]
                    W60[j0:j_ov1] = (1.0 - wb60) * W60[j0:j_ov1] + wb60 * W60_w[: j_ov1 - j0]
                if j1 > j_ov1:
                    W60[j_ov1:j1] = W60_w[j_ov1 - j0 :]
            else:
                W30[s0:s1] = Ww
                Q30[s0:s1] = Qw
                W60[j0:j1] = W60_w
            if s1 >= T30:
                break
            prev_s1 = s1
            prev_t1 = t_end_w
            s0 += hop30

    Q60 = np.empty((T60, 5, 4), dtype=np.float64)
    for di in range(5):
        for j in range(4):
            Q60[:, di, j] = np.interp(times_60, times_30, Q30[:, di, j])
    if coarse_only:
        lb60 = np.interp(times_60, times_30, sched30['lap_blend'])
        aw60 = np.interp(times_60, times_30, sched30['lap_arc_w'])
        if lap_pose6 is not None and np.any(aw60 > 1e-4):
            arc60 = np.column_stack([np.interp(times_60, times_30, sched30['lap_arc_pose'][:, j]) for j in range(6)])
            W60 = (1.0 - aw60[:, None]) * W60 + aw60[:, None] * arc60
        return dict(
            W60=W60, Q60=Q60, W30=W30, ce60=np.zeros(T60, dtype=np.float64),
            act_pitches60=np.full((T60, 5), -1, dtype=np.int64),
            act_depths60=np.zeros((T60, 5), dtype=np.float64),
            lap_blend60=lb60, active_any30=sched30['active_any'], knots_count=K,
        )

    sched60 = _build_hand_schedule(
        geom, cleaned_notes, times_60, lap_pose6, lap_f,
        long_rest_s=long_rest_s, all_hand_intervals=all_hand_intervals,
        bed_front_y=bed_front_y, draw_back_min=draw_back_min,
        quick_reaches=quick_reaches, musical_intent=musical_intent,
        other_cleaned=other_cleaned,
    )
    if lap_pose6 is not None and np.any(sched60['lap_arc_w'] > 1e-4):
        aw60 = sched60['lap_arc_w'][:, None]
        W60 = (1.0 - aw60) * W60 + aw60 * sched60['lap_arc_pose']
    ow_for_tuck = other_W60 if other_W60 is not None else (
        np.column_stack([np.interp(times_60, times_30, other_wrist_30[:, c]) for c in range(6)])
        if other_wrist_30 is not None else None
    )
    if ow_for_tuck is not None:
        signed_gap60 = (ow_for_tuck[:, 0] - W60[:, 0]) if side < 0 else (W60[:, 0] - ow_for_tuck[:, 0])
        close_w = _smoothstep((0.230 - signed_gap60) / 0.075)
        tuck_sign = 1.0 if abs(packed['ub'][0, 0]) < abs(packed['lb'][0, 0]) else -1.0
        sched60['q_pref'][:, 0, 0] += tuck_sign * 16.0 * close_w

    if not use_coupled26 or solver is None:
        raise ValueError('solve_hand_spacetime_alm requires `solver` when `coarse_only=False` (coupled26 is the sole 60 Hz solver)')
    from .coupled26 import solve_hand_coupled_26dof_60hz
    sh60 = (np.column_stack([np.interp(times_60, times_30, shoulders_30[:, c]) for c in range(3)])
            if shoulders_30 is not None else None)
    el60 = (np.column_stack([np.interp(times_60, times_30, elbows_30[:, c]) for c in range(3)])
            if elbows_30 is not None else None)
    oel60 = (np.column_stack([np.interp(times_60, times_30, other_elbows_30[:, c]) for c in range(3)])
             if other_elbows_30 is not None else None)
    W60, Q60, ce60 = solve_hand_coupled_26dof_60hz(
        rig, solver, geom, hand, W60, Q60, sched60, kd128_60, times_60,
        w_lb6, w_ub6, lap_pose6=lap_pose6, lap_f=lap_f,
        shoulders_60=sh60, elbows_60=el60,
        other_W60=other_W60, other_joints60=other_joints60, other_rad=other_rad,
        other_elbows_60=oel60,
        n_iters=coupled_iters,
    )
    W30 = np.column_stack([np.interp(times_30, times_60, W60[:, c]) for c in range(6)])
    return dict(
        W60=W60, Q60=Q60, W30=W30, ce60=ce60,
        act_pitches60=sched60['act_pitches'],
        act_depths60=sched60['act_depths'],
        lap_blend60=sched60['lap_blend'],
        active_any30=sched30['active_any'],
        knots_count=K,
    )
