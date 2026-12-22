"""Compiled Numba kernels for elbows.py and motion.py banded active-set least squares.

All kernels are serial ``@njit(cache=True, nogil=True)`` functions dispatched via ``nb_pool``
for large batches, avoiding OpenMP nesting conflicts and keeping 100% disk caching with zero warnings.
Importing this module remains safe under Blender's Python without Numba.
"""
import math
from typing import NamedTuple

import numpy as np

from .arm import ELBOW_BODY, ELBOW_FOLLOW, ELBOW_FOLLOW_MACRO_EXCESS, ELBOW_OUT, ELBOW_SWING_ZONE_RATIO
from .nb_pool import dispatch_chunks, get_outer_pool

njit = None
try:
    from numba import njit as _njit
    njit = _njit
except ImportError:
    njit = None

_ELBOW_OUT_F = float(ELBOW_OUT)
_ELBOW_FOLLOW_F = float(ELBOW_FOLLOW)
_ELBOW_SWING_ZONE_F = float(ELBOW_SWING_ZONE_RATIO)
_ELBOW_MACRO_EXCESS_F = float(ELBOW_FOLLOW_MACRO_EXCESS)
_ELBOW_BODY_F = float(ELBOW_BODY)


class ArmSlimPack(NamedTuple):
    """Minimal arm & palm orientation geometry for compiled elbow/forearm angle evaluation."""
    l1: float
    l2: float
    side: float
    palm_axis: np.ndarray
    palm_forward: np.ndarray
    palm_bake: np.ndarray
    palm_default: np.ndarray


class ElbowProbeHand(NamedTuple):
    """One hand's probe trajectories and scan tables for ``_score_cheap_probes_nb``."""
    S: np.ndarray
    W: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    has_pitch: bool
    depth: np.ndarray
    rise: np.ndarray
    tgt: np.ndarray
    ok: np.ndarray
    arm: ArmSlimPack


def pack_arm_slim(arm):
    return ArmSlimPack(
        l1=float(arm.l1), l2=float(arm.l2), side=float(arm.side),
        palm_axis=np.ascontiguousarray(arm.palm_axis, dtype=np.float64),
        palm_forward=np.ascontiguousarray(arm.palm_forward, dtype=np.float64),
        palm_bake=np.ascontiguousarray(arm.palm_bake, dtype=np.float64),
        palm_default=np.ascontiguousarray(arm.palm, dtype=np.float64),
    )


def get_pool():
    """Return the outer task pool (deadlock-safe for tasks that also invoke leaf Numba chunks)."""
    return get_outer_pool()


def available():
    return njit is not None


def require():
    if njit is None:
        raise ImportError('numba is required (pip install numba): elbows_fast runs compiled with no numpy fallback.')
    return True


if njit is not None:

    @njit(cache=True, fastmath=False, nogil=True)
    def _depth_local(lx, ly, lz, keys, origin, normal, tlo, step):
        """One point's depth in the outline: Trunk.depth for a single point already in the bone's frame."""
        k = int(math.floor((ly - tlo) / step))
        if k < keys[0] or k > keys[-1]:
            return -1.
        n = keys.shape[0]
        lo, hi = 0, n
        while lo < hi:                      # searchsorted(keys, k, 'left')
            mid = (lo + hi) >> 1
            if keys[mid] < k:
                lo = mid + 1
            else:
                hi = mid
        j = lo
        if j > n - 1:
            j = n - 1
        near = j - 1 if j > 0 else 0
        if abs(k - keys[near]) > abs(keys[j] - k):
            near = j
        best = 1e30
        for m in range(origin.shape[1]):
            d = (origin[near, m, 0] - lx) * normal[near, m, 0] + (origin[near, m, 1] - lz) * normal[near, m, 1]
            if d < best:
                best = d
        return best

    @njit(cache=True, fastmath=False, nogil=True)
    def _swing_block_chunk(i0, i1, S, W, R, O, l1, l2, side, rup, rfo, keys, origin, normal, tlo, step,
                           up, fo, cosv, sinv, depth, rise, ok):
        """Fill depth/rise/ok for samples `i0..i1-1`: serial nogil worker for thread-pool dispatch."""
        nang = cosv.shape[0]
        nup, nfo = up.shape[0], fo.shape[0]
        for i in range(i0, i1):
            sx, sy, sz = S[i, 0], S[i, 1], S[i, 2]
            wx, wy, wz = W[i, 0], W[i, 1], W[i, 2]
            dx, dy, dz = wx - sx, wy - sy, wz - sz
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if not (abs(l1 - l2) + 1e-4 < dist < l1 + l2 - 1e-4):
                ok[i] = False
                continue
            ok[i] = True
            ux, uy, uz = dx / dist, dy / dist, dz / dist
            a = (l1 * l1 - l2 * l2 + dist * dist) / (2. * dist)
            radius = math.sqrt(max(0., l1 * l1 - a * a))
            cx, cy, cz = sx + a * ux, sy + a * uy, sz + a * uz
            dn = -uz
            tx, ty, tz = -ux * dn, -uy * dn, -1. - uz * dn
            tn = math.sqrt(tx * tx + ty * ty + tz * tz)
            if tn < .01:
                tx = side - ux * side * ux
                ty = -uy * side * ux
                tz = -uz * side * ux
                tn = math.sqrt(tx * tx + ty * ty + tz * tz)
            tx, ty, tz = tx / tn, ty / tn, tz / tn
            qx = uy * tz - uz * ty
            qy = uz * tx - ux * tz
            qz = ux * ty - uy * tx
            r00, r01, r02 = R[i, 0, 0], R[i, 0, 1], R[i, 0, 2]
            r10, r11, r12 = R[i, 1, 0], R[i, 1, 1], R[i, 1, 2]
            r20, r21, r22 = R[i, 2, 0], R[i, 2, 1], R[i, 2, 2]
            ox, oy, oz = O[i, 0], O[i, 1], O[i, 2]
            for j in range(nang):
                ex = cx + radius * (cosv[j] * tx + sinv[j] * qx)
                ey = cy + radius * (cosv[j] * ty + sinv[j] * qy)
                ez = cz + radius * (cosv[j] * tz + sinv[j] * qz)
                best_u = -1e30
                for k in range(nup):
                    f = up[k]
                    px, py, pz = sx + f * (ex - sx), sy + f * (ey - sy), sz + f * (ez - sz)
                    ddx, ddy, ddz = px - ox, py - oy, pz - oz
                    lx = ddx * r00 + ddy * r10 + ddz * r20
                    ly = ddx * r01 + ddy * r11 + ddz * r21
                    lz = ddx * r02 + ddy * r12 + ddz * r22
                    d = _depth_local(lx, ly, lz, keys, origin, normal, tlo, step)
                    if d > best_u:
                        best_u = d
                best_f = -1e30
                for k in range(nfo):
                    f = fo[k]
                    px, py, pz = ex + f * (wx - ex), ey + f * (wy - ey), ez + f * (wz - ez)
                    ddx, ddy, ddz = px - ox, py - oy, pz - oz
                    lx = ddx * r00 + ddy * r10 + ddz * r20
                    ly = ddx * r01 + ddy * r11 + ddz * r21
                    lz = ddx * r02 + ddy * r12 + ddz * r22
                    d = _depth_local(lx, ly, lz, keys, origin, normal, tlo, step)
                    if d > best_f:
                        best_f = d
                depth[i, j] = max(best_u + rup, best_f + rfo)
                rise[i, j] = ez - wz

    @njit(cache=True, fastmath=False, nogil=True)
    def _elbow_circle_s(sx, sy, sz, wx, wy, wz, l1, l2, side):
        dx = wx - sx; dy = wy - sy; dz = wz - sz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not (abs(l1 - l2) + 1e-4 < dist < l1 + l2 - 1e-4):
            return False, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.
        ux = dx / dist; uy = dy / dist; uz = dz / dist
        a = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
        r2 = l1 * l1 - a * a
        rad = math.sqrt(r2) if r2 > 0.0 else 0.0
        cx = sx + a * ux; cy = sy + a * uy; cz = sz + a * uz
        dn = -uz
        tx = -ux * dn; ty = -uy * dn; tz = -1.0 - uz * dn
        tn = math.sqrt(tx * tx + ty * ty + tz * tz)
        if tn < 0.01:
            tx = side - ux * side * ux
            ty = -uy * side * ux
            tz = -uz * side * ux
            tn = math.sqrt(tx * tx + ty * ty + tz * tz)
        tx /= tn; ty /= tn; tz /= tn
        qx = uy * tz - uz * ty
        qy = uz * tx - ux * tz
        qz = ux * ty - uy * tx
        return True, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz

    @njit(cache=True, fastmath=False, nogil=True)
    def _elbow_cost_s(theta, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz,
                      px, py, pz, wz, side, has_wall, wall):
        ct = math.cos(theta); st = math.sin(theta)
        ex = cx + rad * (ct * tx + st * qx)
        ey = cy + rad * (ct * ty + st * qy)
        ez = cz + rad * (ct * tz + st * qz)
        dx = ex - px; dy = ey - py; dz = ez - pz
        val = 4.5 * dx * dx + dy * dy + 6.8 * dz * dz
        hi_z = ez - wz - 0.015
        if hi_z > 0.0:
            val += 24.0 * hi_z * hi_z
        if has_wall:
            wpen = side * (wall - ex)
            if wpen > 0.0:
                val += _ELBOW_BODY_F * wpen * wpen
        return val, ex, ey, ez

    @njit(cache=True, fastmath=False, nogil=True)
    def _closest_elbow_theta_s(sx, sy, sz, wx, wy, wz, l1, l2, side, has_wall, wall):
        ok, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz = _elbow_circle_s(sx, sy, sz, wx, wy, wz, l1, l2, side)
        if not ok:
            return False, 0.0, 0.0, 0.0, 0.0
        rest_x = sx + side * _ELBOW_OUT_F
        dx_w = wx - rest_x
        adx = abs(dx_w)
        extra = adx - _ELBOW_SWING_ZONE_F * l2
        if extra < 0.0:
            extra = 0.0
        mag_dx = _ELBOW_FOLLOW_F * adx + _ELBOW_MACRO_EXCESS_F * (extra * extra) / (extra + 0.25 * l2)
        px = rest_x + (mag_dx if dx_w >= 0.0 else -mag_dx)
        py = sy + 0.055
        pz = wz - 0.032
        best_c = 1e30
        best_th = -math.pi
        step0 = (2.0 * math.pi) / 80.0
        for g in range(81):
            th = -math.pi + g * step0
            c, _, _, _ = _elbow_cost_s(th, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz, px, py, pz, wz, side, has_wall, wall)
            if c < best_c:
                best_c = c
                best_th = th
        theta = best_th
        step = math.pi / 40.0
        for _ in range(12):
            c_m, _, _, _ = _elbow_cost_s(theta - step, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz, px, py, pz, wz, side, has_wall, wall)
            c_0, _, _, _ = _elbow_cost_s(theta, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz, px, py, pz, wz, side, has_wall, wall)
            c_p, _, _, _ = _elbow_cost_s(theta + step, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz, px, py, pz, wz, side, has_wall, wall)
            if c_m <= c_0 and c_m <= c_p:
                theta = theta - step
            elif c_p < c_0:
                theta = theta + step
            step *= 0.5
        _, ex, ey, ez = _elbow_cost_s(theta, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz, px, py, pz, wz, side, has_wall, wall)
        # Match closest_elbow_angle: atan2((e - c) . q, (e - c) . t)
        edx = ex - cx; edy = ey - cy; edz = ez - cz
        ang = math.atan2(edx * qx + edy * qy + edz * qz, edx * tx + edy * ty + edz * tz)
        return True, ang, ex, ey, ez

    @njit(cache=True, fastmath=False, nogil=True)
    def _closest_elbow_angle_chunk(i0, i1, S, W, mask_ok, l1, l2, side, out_ang, out_ok):
        for i in range(i0, i1):
            if not mask_ok[i]:
                out_ok[i] = False
                out_ang[i] = np.nan
                continue
            ok, ang, _, _, _ = _closest_elbow_theta_s(
                S[i, 0], S[i, 1], S[i, 2], W[i, 0], W[i, 1], W[i, 2], l1, l2, side, False, 0.0,
            )
            out_ok[i] = ok
            out_ang[i] = ang if ok else np.nan

    @njit(cache=True, fastmath=False, nogil=True)
    def _elbow_pos_chunk(i0, i1, S, W, phi, has_phi, l1, l2, side, has_wall, wall, out_el, out_ok):
        for i in range(i0, i1):
            sx, sy, sz = S[i, 0], S[i, 1], S[i, 2]
            wx, wy, wz = W[i, 0], W[i, 1], W[i, 2]
            if has_phi:
                ok, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz = _elbow_circle_s(sx, sy, sz, wx, wy, wz, l1, l2, side)
                if ok:
                    cp = math.cos(phi[i]); sp = math.sin(phi[i])
                    out_el[i, 0] = cx + rad * (tx * cp + qx * sp)
                    out_el[i, 1] = cy + rad * (ty * cp + qy * sp)
                    out_el[i, 2] = cz + rad * (tz * cp + qz * sp)
                    out_ok[i] = True
                else:
                    out_el[i, 0] = sx + side * 0.045
                    out_el[i, 1] = sy + 0.055
                    out_el[i, 2] = sz - 0.18
                    out_ok[i] = False
            else:
                ok, _, ex, ey, ez = _closest_elbow_theta_s(sx, sy, sz, wx, wy, wz, l1, l2, side, has_wall, wall)
                if ok:
                    out_el[i, 0] = ex; out_el[i, 1] = ey; out_el[i, 2] = ez
                    out_ok[i] = True
                else:
                    out_el[i, 0] = sx + side * 0.045
                    out_el[i, 1] = sy + 0.055
                    out_el[i, 2] = sz - 0.18
                    out_ok[i] = False

    @njit(cache=True, fastmath=False, nogil=True)
    def _q_mul_t(w1, x1, y1, z1, w2, x2, y2, z2):
        return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)

    @njit(cache=True, fastmath=False, nogil=True)
    def _q_axis_t(ax, ay, az, deg):
        an = math.sqrt(ax * ax + ay * ay + az * az)
        half = math.radians(deg) * 0.5
        s = math.sin(half) / an
        return math.cos(half), ax * s, ay * s, az * s

    @njit(cache=True, fastmath=False, nogil=True)
    def _palm_forearm_deg_s(wx, wy, wz, ex, ey, ez, yaw, roll, pitch, has_pitch,
                            p_ax, p_ay, p_az, pf_x, pf_y, pf_z,
                            pb_w, pb_x, pb_y, pb_z, pd_w, pd_x, pd_y, pd_z):
        if has_pitch:
            qa_w, qa_x, qa_y, qa_z = _q_axis_t(p_ax, p_ay, p_az, pitch)
            pm_w, pm_x, pm_y, pm_z = _q_mul_t(qa_w, qa_x, qa_y, qa_z, pb_w, pb_x, pb_y, pb_z)
        else:
            pm_w, pm_x, pm_y, pm_z = pd_w, pd_x, pd_y, pd_z
        qr_w, qr_x, qr_y, qr_z = _q_axis_t(pf_x, pf_y, pf_z, roll)
        q1_w, q1_x, q1_y, q1_z = _q_mul_t(qr_w, qr_x, qr_y, qr_z, pm_w, pm_x, pm_y, pm_z)
        hy = math.radians(yaw) * 0.5
        qy_w = math.cos(hy); qy_z = math.sin(hy)
        qw, qx, qy, qz = _q_mul_t(qy_w, 0.0, 0.0, qy_z, q1_w, q1_x, q1_y, q1_z)
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw /= qn; qx /= qn; qy /= qn; qz /= qn
        # Column 1 of q_mat3(q):
        px = 2.0 * (qx * qy - qz * qw)
        py = 1.0 - 2.0 * (qx * qx + qz * qz)
        pz = 2.0 * (qy * qz + qx * qw)
        fx = wx - ex; fy = wy - ey; fz = wz - ez
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        if fn < 1e-9:
            fn = 1e-9
        dot = (px * fx + py * fy + pz * fz) / fn
        if dot < -1.0:
            dot = -1.0
        elif dot > 1.0:
            dot = 1.0
        return 180.0 - math.degrees(math.acos(dot))

    @njit(cache=True, fastmath=False, nogil=True)
    def _palm_forearm_deg_arm(wx, wy, wz, ex, ey, ez, yaw, roll, pitch, has_pitch, arm):
        pax = arm.palm_axis; pf = arm.palm_forward; pb = arm.palm_bake; pd = arm.palm_default
        return _palm_forearm_deg_s(
            wx, wy, wz, ex, ey, ez, yaw, roll, pitch, has_pitch,
            pax[0], pax[1], pax[2], pf[0], pf[1], pf[2],
            pb[0], pb[1], pb[2], pb[3], pd[0], pd[1], pd[2], pd[3],
        )

    @njit(cache=True, fastmath=False, nogil=True)
    def _rendered_batch_chunk(i0, i1, S, W, yaw, roll, pitch, has_pitch, phi, arm, out):
        for i in range(i0, i1):
            ok, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz = _elbow_circle_s(
                S[i, 0], S[i, 1], S[i, 2], W[i, 0], W[i, 1], W[i, 2], arm.l1, arm.l2, arm.side,
            )
            if not ok:
                out[i] = np.nan
                continue
            cp = math.cos(phi[i]); sp = math.sin(phi[i])
            ex = cx + rad * (tx * cp + qx * sp)
            ey = cy + rad * (ty * cp + qy * sp)
            ez = cz + rad * (tz * cp + qz * sp)
            out[i] = _palm_forearm_deg_arm(
                W[i, 0], W[i, 1], W[i, 2], ex, ey, ez,
                yaw[i], roll[i], pitch[i] if has_pitch else 0.0, has_pitch, arm,
            )

    @njit(cache=True, fastmath=False, nogil=True)
    def _near_s(angle, anchor):
        return angle + 2.0 * math.pi * round((anchor - angle) / (2.0 * math.pi))

    @njit(cache=True, fastmath=False, nogil=True)
    def _shift_interval_s(lo, hi, anchor):
        span = hi - lo
        mid = lo + 0.5 * span
        base_k = round((anchor - mid) / (2.0 * math.pi))
        best_a = 0.0; best_b = 0.0
        best_d = 1e30; best_m = 1e30
        for dk in (-1, 0, 1):
            sh = 2.0 * math.pi * (base_k + dk)
            a = lo + sh; b = hi + sh
            d = a - anchor
            if anchor - b > d:
                d = anchor - b
            if d < 0.0:
                d = 0.0
            dm = abs(0.5 * (a + b) - anchor)
            if d < best_d or (d == best_d and dm < best_m):
                best_d = d; best_m = dm; best_a = a; best_b = b
        return best_a, best_b

    @njit(cache=True, fastmath=False, nogil=True)
    def _choose_from_free_s(free, ang, angle_step_rad, target, has_prev, prev_lo, prev_hi):
        """Exact equivalent of `_choose(_runs(free, ang), target, prev)` with zero heap allocations."""
        n = free.shape[0]
        # Find first False
        s = 0
        for idx in range(n):
            if not free[idx]:
                s = idx
                break
        # Collect runs into tiny stack arrays (at most n//2 + 1 <= 64 runs on 120-angle circle)
        r_lo = np.empty(64, dtype=np.float64)
        r_hi = np.empty(64, dtype=np.float64)
        nr = 0
        i = 0
        while i < n:
            if free[(i + s) % n]:
                j = i
                while j < n and free[(j + s) % n]:
                    j += 1
                lo_v = ang[(i + s) % n]
                r_lo[nr] = lo_v
                r_hi[nr] = lo_v + (j - i - 1) * angle_step_rad
                nr += 1
                i = j
            else:
                i += 1

        fin_t = math.isfinite(target)
        anchor = 0.5 * (prev_lo + prev_hi) if has_prev else (target if fin_t else 0.0)
        two_pi = 2.0 * math.pi

        if has_prev:
            c_a = np.empty(64, dtype=np.float64)
            c_b = np.empty(64, dtype=np.float64)
            nc = 0
            for k in range(nr):
                lo_v = r_lo[k]; hi_v = r_hi[k]
                a_ov = prev_lo + ((lo_v - prev_lo) % two_pi)
                b_ov = lo_v + ((prev_lo - lo_v) % two_pi)
                if a_ov <= prev_hi + 1e-9 or b_ov <= hi_v + 1e-9:
                    sa, sb = _shift_interval_s(lo_v, hi_v, anchor)
                    c_a[nc] = sa; c_b[nc] = sb
                    nc += 1
            if nc > 0:
                if nc == 1 or not fin_t:
                    return c_a[0], c_b[0]
                best_k = 0
                best_d = 1e30
                for k in range(nc):
                    t_u = _near_s(target, 0.5 * (c_a[k] + c_b[k]))
                    d = c_a[k] - t_u
                    if t_u - c_b[k] > d:
                        d = t_u - c_b[k]
                    if d < 0.0:
                        d = 0.0
                    if d < best_d:
                        best_d = d; best_k = k
                return c_a[best_k], c_b[best_k]

        best_a = 0.0; best_b = 0.0
        best_cost = 1e30
        has_best = False
        for k in range(nr):
            sa, sb = _shift_interval_s(r_lo[k], r_hi[k], anchor)
            if fin_t:
                t_u = _near_s(target, 0.5 * (sa + sb))
                d = sa - t_u
                if t_u - sb > d:
                    d = t_u - sb
                if d < 0.0:
                    d = 0.0
            else:
                d = 0.0
            if (not has_best) or d < best_cost:
                has_best = True; best_cost = d; best_a = sa; best_b = sb
        return best_a, best_b

    @njit(cache=True, fastmath=False, nogil=True)
    def _scan_classify_nb(
        todo, S, W, reach, depths, rises, tgt_all, tgt_ok,
        limit, clearance, rise_limit, wrist_rise_max, ang,
        rise_caps, deep_min, tight, status,
    ):
        """Classify each sample in `todo`:
          status[i] = 0: fast path ready (free.any() with current depths/rises)
          status[i] = 1: free.all() ready (unbounded)
          status[i] = 2: needs slow fallback (not reach, dist > limit, not tgt_ok, or not free.any())
        """
        nang = ang.shape[0]
        nt = todo.shape[0]
        n_slow = 0
        for m in range(nt):
            i = todo[m]
            tight[i] = False
            if (not reach[i]) or (not tgt_ok[i]):
                status[i] = 2
                n_slow += 1
                continue
            dx = W[i, 0] - S[i, 0]; dy = W[i, 1] - S[i, 1]; dz = W[i, 2] - S[i, 2]
            if math.sqrt(dx * dx + dy * dy + dz * dz) > limit:
                status[i] = 2
                n_slow += 1
                continue
            tgt_i = tgt_all[i]
            # argmin(abs(ang - tgt_i)) and min(rise) and min(deep)
            best_j = 0
            best_ad = abs(ang[0] - tgt_i)
            r_min = rises[i, 0]
            d_min = depths[i, 0]
            for j in range(1, nang):
                ad = abs(ang[j] - tgt_i)
                if ad < best_ad:
                    best_ad = ad; best_j = j
                rv = rises[i, j]
                if rv < r_min:
                    r_min = rv
                dv = depths[i, j]
                if dv < d_min:
                    d_min = dv
            rc_a = rises[i, best_j] + rise_limit
            rc_b = wrist_rise_max if wrist_rise_max > (r_min + 0.015) else (r_min + 0.015)
            rc = rc_a if rc_a < rc_b else rc_b
            rise_caps[i] = rc
            deep_min[i] = d_min

            n_free = 0
            for j in range(nang):
                if depths[i, j] <= -clearance and rises[i, j] <= rc:
                    n_free += 1
            if n_free == nang:
                status[i] = 1
                continue
            if n_free > 0:
                status[i] = 0
                continue
            # Try zero margin
            n_free0 = 0
            any_d0 = False
            for j in range(nang):
                if depths[i, j] <= 0.0:
                    any_d0 = True
                    if rises[i, j] <= rc:
                        n_free0 += 1
            if n_free0 > 0:
                tight[i] = True
                status[i] = 1 if n_free0 == nang else 0
                continue
            if any_d0:
                rc_rel_a = rc + 0.015
                rc_rel_b = (wrist_rise_max + 0.010) if (wrist_rise_max + 0.010) > (r_min + 0.020) else (r_min + 0.020)
                rc_rel = rc_rel_a if rc_rel_a < rc_rel_b else rc_rel_b
                n_fr = 0
                for j in range(nang):
                    if depths[i, j] <= 0.0 and rises[i, j] <= rc_rel:
                        n_fr += 1
                if n_fr > 0:
                    rise_caps[i] = rc_rel
                    tight[i] = True
                    status[i] = 1 if n_fr == nang else 0
                    continue
            status[i] = 2
            n_slow += 1
        return n_slow

    @njit(cache=True, fastmath=False, nogil=True)
    def _scan_resolve_fast_nb(
        todo, fresh, st_have, status, depths, rises, rise_caps, tgt_all, tight,
        clearance, ang, angle_step_rad,
        raw_lo, raw_hi, raw_target, fine, required, necessary,
    ):
        """Sequential prev-chain bound resolution for all fast-path samples (`status != 2`).
        Only invoked when `n_slow == 0` (the common 95%+ case) to stay 100% in machine code."""
        nang = ang.shape[0]
        nt = todo.shape[0]
        free = np.empty(nang, dtype=np.bool_)
        has_prev = False
        prev_lo = 0.0; prev_hi = 0.0
        prev_idx = -2
        for m in range(nt):
            i = todo[m]
            if i != prev_idx + 1:
                has_prev = False
                if (not fresh) and i > 0 and fine[i - 1] and st_have[i - 1] and math.isfinite(raw_lo[i - 1]) and math.isfinite(raw_hi[i - 1]):
                    has_prev = True
                    prev_lo = raw_lo[i - 1]
                    prev_hi = raw_hi[i - 1]
            prev_idx = i
            required[i] = 1.0
            necessary[i] = 0.0
            anchor = 0.5 * (prev_lo + prev_hi) if has_prev else 0.0
            tgt_i = tgt_all[i]
            if status[i] == 1:
                raw_lo[i] = -np.inf
                raw_hi[i] = np.inf
                raw_target[i] = _near_s(tgt_i, anchor) if has_prev else tgt_i
                fine[i] = False
                has_prev = False
                continue
            rc = rise_caps[i]
            thr = 0.0 if tight[i] else -clearance
            for j in range(nang):
                free[j] = (depths[i, j] <= thr) and (rises[i, j] <= rc)
            blo, bhi = _choose_from_free_s(free, ang, angle_step_rad, tgt_i, has_prev, prev_lo, prev_hi)
            raw_lo[i] = blo
            raw_hi[i] = bhi
            raw_target[i] = _near_s(tgt_i, 0.5 * (blo + bhi))
            has_prev = True
            prev_lo = blo; prev_hi = bhi
            fine[i] = True

    @njit(cache=True, fastmath=False, nogil=True)
    def _interp_circle_deg(ang_rad, arr, angle_step_deg):
        """O(1) circular linear interpolation on uniform [-180, 180) grid of length `nang`."""
        nang = arr.shape[0]
        deg = -180.0 + ((math.degrees(ang_rad) + 180.0) % 360.0)
        u = (deg + 180.0) / angle_step_deg
        if u <= 0.0:
            return arr[0]
        if u >= nang:
            return arr[0]
        idx = int(u)
        f = u - idx
        nxt = idx + 1
        if nxt == nang:
            nxt = 0
        return arr[idx] * (1.0 - f) + arr[nxt] * f

    @njit(cache=True, fastmath=False, nogil=True)
    def _verified_s(smooth, true_v, depth, rise, rise_cap, angle_step_deg, intrude_ok, rise_ok):
        nang = depth.shape[0]
        if not math.isfinite(rise_cap):
            return smooth
        for j in range(nang):
            if (not math.isfinite(depth[j])) or (not math.isfinite(rise[j])):
                return smooth
        span = true_v - smooth
        lim_d = _interp_circle_deg(true_v, depth, angle_step_deg) + intrude_ok
        lim_r = _interp_circle_deg(true_v, rise, angle_step_deg) + rise_ok
        if rise_cap < lim_r:
            lim_r = rise_cap
        if (_interp_circle_deg(smooth, depth, angle_step_deg) <= lim_d
                and _interp_circle_deg(smooth, rise, angle_step_deg) <= lim_r):
            return smooth
        a = 0.0; b = 1.0
        for _ in range(8):
            m = 0.5 * (a + b)
            cand = smooth + span * m
            if (_interp_circle_deg(cand, depth, angle_step_deg) > lim_d
                    or _interp_circle_deg(cand, rise, angle_step_deg) > lim_r):
                a = m
            else:
                b = m
        return smooth + span * b

    @njit(cache=True, fastmath=False, nogil=True)
    def _relax_and_verify_nb(
        grid, lo, hi, target, fine, ws, depths, rises, rise_caps,
        raw_lo, raw_hi, raw_target, r0, r1, W,
        curve_step, smooth_tau, track_rate, angle_step_deg, intrude_ok, rise_ok,
    ):
        """Exact compiled replacement for `elbows._relax` + `elbows._verified`."""
        n = grid.shape[0]
        tau = np.empty(n, dtype=np.float64)
        if n <= 1:
            for i in range(n):
                tau[i] = smooth_tau
        else:
            d_spd = np.empty(n - 1, dtype=np.float64)
            inv_step = 1.0 / curve_step
            for i in range(n - 1):
                dx = ws[i + 1, 0] - ws[i, 0]
                dy = ws[i + 1, 1] - ws[i, 1]
                dz = ws[i + 1, 2] - ws[i, 2]
                d_spd[i] = math.sqrt(dx * dx + dy * dy + dz * dz) * inv_step
            for i in range(n):
                if i == 0:
                    sp = d_spd[0]
                elif i == n - 1:
                    sp = d_spd[n - 2]
                else:
                    a = d_spd[i - 1]; b = d_spd[i]
                    if math.isnan(a):
                        sp = b
                    elif math.isnan(b):
                        sp = a
                    else:
                        sp = a if a > b else b
                if math.isfinite(sp):
                    tau[i] = smooth_tau / (1.0 + sp / track_rate)
                else:
                    tau[i] = smooth_tau

        seg = np.full(n, -1, dtype=np.int64)
        cur_seg = -1
        prev_bar = True
        for i in range(n):
            bar = (not fine[i]) or (not math.isfinite(raw_lo[i])) or (not math.isfinite(raw_hi[i])) or (not math.isfinite(raw_target[i]))
            if not bar:
                if i == 0 or prev_bar:
                    cur_seg += 1
                seg[i] = cur_seg
            prev_bar = bar

        for k in range(3):
            bounds = k < 2
            true_arr = raw_lo if k == 0 else (raw_hi if k == 1 else raw_target)
            out_arr = lo if k == 0 else (hi if k == 1 else target)
            for i in range(r0, r1):
                out_arr[i] = true_arr[i]
            for i in range(r0, r1):
                si = seg[i]
                if si < 0 or (bounds and (not fine[i])) or (not math.isfinite(true_arr[i])):
                    continue
                j0 = i - W
                if j0 < 0:
                    j0 = 0
                j1 = i + W + 1
                if j1 > n:
                    j1 = n
                inv_2t2 = -0.5 / (tau[i] * tau[i])
                gi = grid[i]
                num = 0.0
                den = 0.0
                for j in range(j0, j1):
                    near = (seg[j] == si) and (fine[j] if bounds else math.isfinite(true_arr[j]))
                    if j == i:
                        near = True
                    if near:
                        dt = grid[j] - gi
                        w = math.exp(dt * dt * inv_2t2)
                        num += true_arr[j] * w
                        den += w
                out_arr[i] = num / den
            if bounds:
                for i in range(r0, r1):
                    if seg[i] < 0 or (not fine[i]) or out_arr[i] == true_arr[i]:
                        continue
                    out_arr[i] = _verified_s(
                        out_arr[i], true_arr[i], depths[i], rises[i], rise_caps[i],
                        angle_step_deg, intrude_ok, rise_ok,
                    )

    @njit(cache=True, fastmath=False, nogil=True)
    def _rate_limit_bidir_nb(arr, lim):
        n = arr.shape[0]
        for i in range(1, n):
            d = arr[i] - arr[i - 1]
            if d > lim:
                arr[i] = arr[i - 1] + lim
            elif d < -lim:
                arr[i] = arr[i - 1] - lim
        for i in range(n - 2, -1, -1):
            d = arr[i] - arr[i + 1]
            if d > lim:
                arr[i] = arr[i + 1] + lim
            elif d < -lim:
                arr[i] = arr[i + 1] - lim

    @njit(cache=True, fastmath=False, nogil=True)
    def _score_cheap_probes_nb(
        hand_L, hand_R, ang, angle_step_rad, clearance, rise_limit, floor_deg,
        out_valid, out_cost, out_swL, out_swR,
    ):
        """Evaluate exact cheap() forecast ``(cost, swL, swR)`` for all probes in one compiled pass."""
        m = hand_L.S.shape[0]
        nang = ang.shape[0]
        free = np.empty(nang, dtype=np.bool_)
        for p in range(m):
            if (not hand_L.ok[p]) or (not hand_R.ok[p]):
                out_valid[p] = False
                continue
            ok_all = True
            cost = 0.0
            swL = 0.0; swR = 0.0
            for hi in range(2):
                hp = hand_L if hi == 0 else hand_R
                sx, sy, sz = hp.S[p, 0], hp.S[p, 1], hp.S[p, 2]
                wx, wy, wz = hp.W[p, 0], hp.W[p, 1], hp.W[p, 2]
                yw, rl = hp.yaw[p], hp.roll[p]
                pt = hp.pitch[p] if hp.has_pitch else 0.0
                dep = hp.depth[p]; ris = hp.rise[p]; tgth = hp.tgt[p]
                arm = hp.arm

                best_j = 0; best_ad = abs(ang[0] - tgth)
                for j in range(1, nang):
                    ad = abs(ang[j] - tgth)
                    if ad < best_ad:
                        best_ad = ad; best_j = j
                cap2 = ris[best_j] + rise_limit
                nf = 0
                for j in range(nang):
                    ok_j = (dep[j] <= -clearance) and (ris[j] <= cap2)
                    free[j] = ok_j
                    if ok_j:
                        nf += 1
                if nf == 0:
                    for j in range(nang):
                        ok_j = (dep[j] <= 0.0) and (ris[j] <= cap2)
                        free[j] = ok_j
                        if ok_j:
                            nf += 1
                if nf == 0:
                    ok_all = False
                    break
                if nf == nang:
                    realized2 = tgth
                else:
                    lo2, hi2 = _choose_from_free_s(free, ang, angle_step_rad, tgth, False, 0.0, 0.0)
                    tgth_u = _near_s(tgth, 0.5 * (lo2 + hi2))
                    realized2 = lo2 if tgth_u < lo2 else (hi2 if tgth_u > hi2 else tgth_u)
                    tgth = tgth_u

                ok_c, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz = _elbow_circle_s(
                    sx, sy, sz, wx, wy, wz, arm.l1, arm.l2, arm.side,
                )
                if not ok_c:
                    ok_all = False
                    break
                cr = math.cos(realized2); sr = math.sin(realized2)
                ex = cx + rad * (tx * cr + qx * sr)
                ey = cy + rad * (ty * cr + qy * sr)
                ez = cz + rad * (tz * cr + qz * sr)
                a_deg = _palm_forearm_deg_arm(wx, wy, wz, ex, ey, ez, yw, rl, pt, hp.has_pitch, arm)
                br = floor_deg - a_deg
                if br > 0.0:
                    cost += br * br
                if hi == 0:
                    swL = realized2 - tgth
                else:
                    swR = realized2 - tgth
            out_valid[p] = ok_all
            out_cost[p] = cost
            out_swL[p] = swL
            out_swR[p] = swR

    @njit(cache=True, fastmath=False, nogil=True)
    def _bounded_lsq_banded_nb(H_lo, c, lo, hi, u, max_iter):
        """Exact primal active-set banded QP solver matching `motion.bounded_lsq`.

        `H_lo` has shape `(m, u + 1)` with `H_lo[col, d] = H[col + d, col]` for `0 <= d <= u`.
        Returns `(x, ok)`; if `ok == False`, caller falls back to `scipy.optimize.lsq_linear`.
        """
        m = c.shape[0]
        x = np.empty(m, dtype=np.float64)
        state = np.empty(m, dtype=np.int8)
        for i in range(m):
            if hi[i] - lo[i] <= 1e-12:
                x[i] = lo[i]
                state[i] = 3
            else:
                v = 0.0
                if v < lo[i]:
                    v = lo[i]
                elif v > hi[i]:
                    v = hi[i]
                x[i] = v
                if v <= lo[i]:
                    state[i] = 1
                elif v >= hi[i]:
                    state[i] = 2
                else:
                    state[i] = 0

        scale = 1.0
        for i in range(m):
            ac = abs(c[i])
            if ac > scale:
                scale = ac
            for d in range(u + 1):
                if i + d < m:
                    ah = abs(H_lo[i, d])
                    if ah > scale:
                        scale = ah
        tol = 1e-12 * scale

        idx = np.empty(m, dtype=np.int64)
        rhs = np.empty(m, dtype=np.float64)
        z = np.empty(m, dtype=np.float64)
        g = np.empty(m, dtype=np.float64)
        L = np.empty((m, u + 1), dtype=np.float64)

        for _it in range(max_iter):
            nf = 0
            for i in range(m):
                if state[i] == 0:
                    idx[nf] = i
                    nf += 1

            if nf > 0:
                k_bw = u if u < nf - 1 else (nf - 1)
                # Build rhs[a] = c[ia] - sum_{j: state[j]!=0, |j-ia|<=u} H[ia,j]*x[j]
                for a in range(nf):
                    ia = idx[a]
                    s_val = c[ia]
                    j0 = ia - u
                    if j0 < 0:
                        j0 = 0
                    j1 = ia + u + 1
                    if j1 > m:
                        j1 = m
                    for j in range(j0, j1):
                        if state[j] != 0:
                            if j >= ia:
                                s_val -= H_lo[ia, j - ia] * x[j]
                            else:
                                s_val -= H_lo[j, ia - j] * x[j]
                    rhs[a] = s_val

                # Build lower-banded submatrix L[a, off] = H[idx[a+off], idx[a]]
                for a in range(nf):
                    ia = idx[a]
                    L[a, 0] = H_lo[ia, 0]
                    for off in range(1, k_bw + 1):
                        if a + off < nf:
                            diff = idx[a + off] - ia
                            L[a, off] = H_lo[ia, diff] if diff <= u else 0.0
                        else:
                            L[a, off] = 0.0

                # In-place lower-banded Cholesky factorization
                pd_ok = True
                for j in range(nf):
                    s_d = L[j, 0]
                    k0 = j - k_bw
                    if k0 < 0:
                        k0 = 0
                    for p in range(k0, j):
                        v = L[p, j - p]
                        s_d -= v * v
                    if s_d <= 0.0:
                        pd_ok = False
                        break
                    ljj = math.sqrt(s_d)
                    L[j, 0] = ljj
                    inv_ljj = 1.0 / ljj
                    r_max = j + k_bw + 1
                    if r_max > nf:
                        r_max = nf
                    for r in range(j + 1, r_max):
                        s_o = L[j, r - j]
                        p0 = r - k_bw
                        if p0 < 0:
                            p0 = 0
                        for p in range(p0, j):
                            s_o -= L[p, r - p] * L[p, j - p]
                        L[j, r - j] = s_o * inv_ljj
                if not pd_ok:
                    return x, False

                # Forward solve L y = rhs
                for i in range(nf):
                    s_v = rhs[i]
                    p0 = i - k_bw
                    if p0 < 0:
                        p0 = 0
                    for p in range(p0, i):
                        s_v -= L[p, i - p] * z[p]
                    z[i] = s_v / L[i, 0]

                # Backward solve L^T z = y
                for i in range(nf - 1, -1, -1):
                    s_v = z[i]
                    r_max = i + k_bw + 1
                    if r_max > nf:
                        r_max = nf
                    for r in range(i + 1, r_max):
                        s_v -= L[i, r - i] * z[r]
                    z[i] = s_v / L[i, 0]

                # Check bounds
                any_viol = False
                a_min = 1.0
                for a in range(nf):
                    ia = idx[a]
                    za = z[a]
                    if za < lo[ia]:
                        any_viol = True
                        step_a = za - x[ia]
                        if step_a != 0.0:
                            t_a = (lo[ia] - x[ia]) / step_a
                            if t_a < a_min:
                                a_min = t_a
                    elif za > hi[ia]:
                        any_viol = True
                        step_a = za - x[ia]
                        if step_a != 0.0:
                            t_a = (hi[ia] - x[ia]) / step_a
                            if t_a < a_min:
                                a_min = t_a
                if any_viol:
                    if a_min < 0.0:
                        a_min = 0.0
                    elif a_min > 1.0:
                        a_min = 1.0
                    for a in range(nf):
                        ia = idx[a]
                        za = z[a]
                        step_a = za - x[ia]
                        low_a = za < lo[ia]
                        high_a = za > hi[ia]
                        hit_a = False
                        if low_a and step_a != 0.0:
                            if ((lo[ia] - x[ia]) / step_a) <= a_min + 1e-15:
                                hit_a = True
                        elif high_a and step_a != 0.0:
                            if ((hi[ia] - x[ia]) / step_a) <= a_min + 1e-15:
                                hit_a = True
                        x[ia] += a_min * step_a
                        if hit_a:
                            if low_a:
                                x[ia] = lo[ia]; state[ia] = 1
                            else:
                                x[ia] = hi[ia]; state[ia] = 2
                    continue
                for a in range(nf):
                    x[idx[a]] = z[a]

            # Banded gradient g = H @ x - c
            best_j = -1
            best_w = -1e30
            for i in range(m):
                gi = -c[i]
                j0 = i - u
                if j0 < 0:
                    j0 = 0
                j1 = i + u + 1
                if j1 > m:
                    j1 = m
                for j in range(j0, j1):
                    if j >= i:
                        gi += H_lo[i, j - i] * x[j]
                    else:
                        gi += H_lo[j, i - j] * x[j]
                g[i] = gi
                if state[i] == 1:
                    w_i = -gi
                    if w_i > best_w:
                        best_w = w_i; best_j = i
                elif state[i] == 2:
                    w_i = gi
                    if w_i > best_w:
                        best_w = w_i; best_j = i
            if best_j < 0 or best_w <= tol:
                return x, True
            state[best_j] = 0

        return x, False

    @njit(cache=True, fastmath=False, nogil=True)
    def _chunk_normal_eq_nb(indptr, indices, data, b, row_idx, i0, m, u):
        """Assemble symmetric lower-banded `H_lo (m, u+1)` and `c (m,)` directly from CSR rows."""
        H_lo = np.zeros((m, u + 1), dtype=np.float64)
        c = np.zeros(m, dtype=np.float64)
        nr = row_idx.shape[0]
        for k in range(nr):
            r = row_idx[k]
            p0 = indptr[r]; p1 = indptr[r + 1]
            br = b[r]
            for pa in range(p0, p1):
                ca = indices[pa] - i0
                va = data[pa]
                c[ca] += va * br
                for pb in range(pa, p1):
                    cb = indices[pb] - i0
                    vb = data[pb]
                    if cb >= ca:
                        H_lo[ca, cb - ca] += va * vb
                    else:
                        H_lo[cb, ca - cb] += va * vb
        return H_lo, c


def _dispatch_chunks(fn, n, args_tail, min_parallel=64):
    dispatch_chunks(fn, n, *args_tail, min_per_chunk=max(16, int(min_parallel) // 4))


def pack(trunk):
    """The outline's arrays for the kernel, built once per Trunk (the owner keeps it)."""
    require()
    return dict(keys=np.ascontiguousarray(trunk.keys, dtype=np.int64),
                origin=np.ascontiguousarray(trunk.origin, dtype=np.float64),
                normal=np.ascontiguousarray(trunk.normal, dtype=np.float64),
                lo=float(trunk.lo), step=float(trunk.step))


def swing_block(packed, S, W, R, O, l1, l2, side, rup, rfo, cosv, sinv, up, fo, allow_parallel=True):
    """(depth, rise, ok) for every sample: depth (n, angles), rise (n, angles), the elbow's rise above the wrist."""
    require()
    S = np.ascontiguousarray(S, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    O = np.ascontiguousarray(O, dtype=np.float64)
    n, nang = len(S), len(cosv)
    depth = np.full((n, nang), np.nan, dtype=np.float64)
    rise = np.full((n, nang), np.nan, dtype=np.float64)
    ok = np.zeros(n, dtype=np.bool_)
    args_tail = (
        S, W, R, O, float(l1), float(l2), float(side), float(rup), float(rfo),
        packed['keys'], packed['origin'], packed['normal'], packed['lo'], packed['step'],
        np.ascontiguousarray(up, dtype=np.float64), np.ascontiguousarray(fo, dtype=np.float64),
        np.ascontiguousarray(cosv, dtype=np.float64), np.ascontiguousarray(sinv, dtype=np.float64),
        depth, rise, ok,
    )
    if allow_parallel:
        _dispatch_chunks(_swing_block_chunk, n, args_tail, min_parallel=64)
    else:
        _swing_block_chunk(0, n, *args_tail)
    return depth, rise, ok


def closest_elbow_angle_batch(S, W, mask_ok, l1, l2, side, allow_parallel=True):
    """Compiled batch replacement for `arm.closest_elbow_angle`."""
    require()
    S = np.ascontiguousarray(S, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    mask_ok = np.ascontiguousarray(mask_ok, dtype=np.bool_)
    n = len(S)
    out_ang = np.full(n, np.nan, dtype=np.float64)
    out_ok = np.zeros(n, dtype=np.bool_)
    args_tail = (S, W, mask_ok, float(l1), float(l2), float(side), out_ang, out_ok)
    if allow_parallel:
        _dispatch_chunks(_closest_elbow_angle_chunk, n, args_tail, min_parallel=256)
    else:
        _closest_elbow_angle_chunk(0, n, *args_tail)
    return out_ang, out_ok


def elbow_pos_batch(S, W, phi, l1, l2, side, wall=None, allow_parallel=True):
    """Compiled batch elbow 3D position for `driver._eval_body_30` and callers."""
    require()
    S = np.ascontiguousarray(S, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    n = len(S)
    has_phi = phi is not None
    phi_a = np.ascontiguousarray(phi, dtype=np.float64) if has_phi else np.zeros(1, dtype=np.float64)
    has_wall = wall is not None
    wall_v = float(wall) if has_wall else 0.0
    out_el = np.empty((n, 3), dtype=np.float64)
    out_ok = np.zeros(n, dtype=np.bool_)
    args_tail = (S, W, phi_a, has_phi, float(l1), float(l2), float(side), has_wall, wall_v, out_el, out_ok)
    if allow_parallel:
        _dispatch_chunks(_elbow_pos_chunk, n, args_tail, min_parallel=512)
    else:
        _elbow_pos_chunk(0, n, *args_tail)
    return out_el, out_ok


def rendered_batch(S, W_xyz, yaw, roll, pitch, phi, arm, allow_parallel=True):
    """Compiled batch palm-vs-forearm angle (deg) matching ``elbows._rendered``."""
    require()
    S = np.ascontiguousarray(S, dtype=np.float64)
    W_xyz = np.ascontiguousarray(W_xyz, dtype=np.float64)
    yaw = np.ascontiguousarray(yaw, dtype=np.float64)
    roll = np.ascontiguousarray(roll, dtype=np.float64)
    has_pitch = pitch is not None
    pit = np.ascontiguousarray(pitch, dtype=np.float64) if has_pitch else np.zeros(1, dtype=np.float64)
    phi = np.ascontiguousarray(phi, dtype=np.float64)
    n = len(S)
    out = np.full(n, np.nan, dtype=np.float64)
    arm_p = pack_arm_slim(arm)
    args_tail = (S, W_xyz, yaw, roll, pit, has_pitch, phi, arm_p, out)
    if allow_parallel:
        _dispatch_chunks(_rendered_batch_chunk, n, args_tail, min_parallel=1024)
    else:
        _rendered_batch_chunk(0, n, *args_tail)
    return out


def rate_limit_bidir(arr, lim):
    """Compiled bidirectional rate limiter matching `elbows._damped`."""
    require()
    a = np.ascontiguousarray(arr, dtype=np.float64)
    _rate_limit_bidir_nb(a, float(lim))
    return a


def bounded_lsq_csr(indptr, indices, data, b, row_idx, i0, m, lo, hi, u):
    """Compiled banded active-set QP directly from CSR normal equations."""
    require()
    H_lo, c = _chunk_normal_eq_nb(indptr, indices, data, b, row_idx, int(i0), int(m), int(u))
    return _bounded_lsq_banded_nb(H_lo, c, np.ascontiguousarray(lo, dtype=np.float64),
                                  np.ascontiguousarray(hi, dtype=np.float64), int(u), 20 * int(m) + 50)
