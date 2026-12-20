"""Compiled Numba kernels for torso curve synthesis and batch spine/shoulder kinematics.

Accelerates ``torso.Torso._curves``, ``Torso.eval_kin_batch``, and ``Torso.pose_batch`` with exact
numerical equivalence to the single-frame Python/NumPy formulas, zero OpenMP nesting (serial
``nogil=True`` chunk workers dispatched via ``nb_pool``), and 100% disk caching.
Importing this module remains safe under Blender's Python without Numba.
"""
import math
from typing import NamedTuple

import numpy as np

from .nb_pool import dispatch_chunks

njit = None
try:
    from numba import njit as _njit
    njit = _njit
except ImportError:
    njit = None


class TorsoCurvesPack(NamedTuple):
    """Uniformly-sampled torso & collar trajectories evaluated in compiled kernels."""
    t0: float
    inv_step: float
    waist: np.ndarray
    tilt: np.ndarray
    yaw: np.ndarray
    slide: np.ndarray
    ep: np.ndarray
    es: np.ndarray
    ey: np.ndarray
    br: np.ndarray
    pro_L: np.ndarray
    elv_L: np.ndarray
    pro_R: np.ndarray
    elv_R: np.ndarray


class ShoulderPack(NamedTuple):
    """Per-side clavicle/shoulder geometry for compiled torso evaluation."""
    has_sh: bool
    head: np.ndarray
    side: float
    pre_inv3: np.ndarray
    world3: np.ndarray
    ref_m: np.ndarray


class TorsoRigPack(NamedTuple):
    """Rig spine/neck geometry, anatomical limits, and both shoulders."""
    has_slide_ret: bool
    sr0: float
    sr1: float
    slide_0: float
    slide_max: float
    first_t: float
    last_t: float
    waist_trans_max: float
    heads: np.ndarray
    spine_pre_inv3: np.ndarray
    spine_world3: np.ndarray
    n_sp: int
    neck_head: np.ndarray
    neck_pre_inv3: np.ndarray
    neck_world3: np.ndarray
    head_steady: float
    sc_w: np.ndarray
    side_w: np.ndarray
    yaw_w: np.ndarray
    pitch_w: np.ndarray
    breath_w: np.ndarray
    h_eff: float
    tilt_arm: float
    height: float
    sc_lim: float
    tilt_lim: float
    lean_lim: float
    fwd_lean_deg: float
    lag_max: float
    breath_rad: float
    sh_L: ShoulderPack
    sh_R: ShoulderPack
    spine0_world: np.ndarray


def available():
    return njit is not None


if njit is not None:

    @njit(cache=True, nogil=True)
    def _smooth_s(x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))

    @njit(cache=True, nogil=True)
    def _interp_uniform(t, t0, inv_step, arr):
        n = arr.shape[0]
        if n <= 1:
            return arr[0] if n == 1 else 0.0
        u = (t - t0) * inv_step
        if u <= 0.0:
            return arr[0]
        if u >= n - 1:
            return arr[n - 1]
        i = int(u)
        f = u - i
        return arr[i] + f * (arr[i + 1] - arr[i])

    @njit(cache=True, nogil=True)
    def _curves_events_nb(
        times, st, sdx, shs, srch, eff_w, lean_des, swx,
        win_erg, sig_erg, sig_cl, lean_shift, ref_x_L, ref_x_R, hcap_L, hcap_R,
    ):
        """Two-pointer O(n + M_win) sliding-window kernel for Torso._curves() section 1."""
        n = times.shape[0]
        m = st.shape[0]
        erg_shift = np.zeros(n, dtype=np.float64)
        corridor_lo = np.full(n, -lean_shift, dtype=np.float64)
        corridor_hi = np.full(n, lean_shift, dtype=np.float64)
        reach_L = np.zeros(n, dtype=np.float64)
        reach_R = np.zeros(n, dtype=np.float64)
        cross_l = np.zeros(n, dtype=np.float64)

        inv_2s_erg = -0.5 / (sig_erg * sig_erg)
        inv_2s_r = -0.5 / (0.45 * 0.45)
        inv_2s_cl = -0.5 / (sig_cl * sig_cl)

        lo_ptr = 0
        hi_ptr = 0
        for i in range(n):
            t = times[i]
            t_lo = t - win_erg
            t_hi = t + win_erg
            while lo_ptr < m and st[lo_ptr] <= t_lo:
                lo_ptr += 1
            while hi_ptr < m and st[hi_ptr] < t_hi:
                hi_ptr += 1
            if lo_ptr >= hi_ptr:
                continue

            num_sh = 0.0
            den_sh = 0.42
            has_L_near = False
            min_wx_L = 1e30
            has_R_near = False
            max_wx_R = -1e30
            has_L = False
            max_rL = -1e30
            max_cL = -1e30
            has_R = False
            max_rR = -1e30

            for j in range(lo_ptr, hi_ptr):
                dt = st[j] - t
                dt2 = dt * dt
                w_m = eff_w[j] * math.exp(dt2 * inv_2s_erg)
                num_sh += lean_des[j] * w_m
                den_sh += w_m

                hs_j = shs[j]
                wx_j = swx[j]
                if dt > -0.42 and dt < 0.42:
                    if hs_j < 0.0:
                        if not has_L_near or wx_j < min_wx_L:
                            min_wx_L = wx_j
                            has_L_near = True
                    elif hs_j > 0.0:
                        if not has_R_near or wx_j > max_wx_R:
                            max_wx_R = wx_j
                            has_R_near = True

                if hs_j < 0.0:
                    val_r = srch[j] * math.exp(dt2 * inv_2s_r)
                    if not has_L or val_r > max_rL:
                        max_rL = val_r
                    val_c = ((wx_j - 0.06) / 0.10) * math.exp(dt2 * inv_2s_cl)
                    if not has_L or val_c > max_cL:
                        max_cL = val_c
                    has_L = True
                elif hs_j > 0.0:
                    val_r = srch[j] * math.exp(dt2 * inv_2s_r)
                    if not has_R or val_r > max_rR:
                        max_rR = val_r
                    has_R = True

            raw_sh = num_sh / den_sh
            lo_c = -lean_shift
            hi_c = lean_shift
            if has_L_near:
                cand_hi = (min_wx_L + hcap_L) - ref_x_L
                if cand_hi < hi_c:
                    hi_c = cand_hi
            if has_R_near:
                cand_lo = (max_wx_R - hcap_R) - ref_x_R
                if cand_lo > lo_c:
                    lo_c = cand_lo
            if lo_c > hi_c:
                mid = 0.5 * (lo_c + hi_c)
                if mid < -lean_shift:
                    mid = -lean_shift
                elif mid > lean_shift:
                    mid = lean_shift
                lo_c = mid
                hi_c = mid
            corridor_lo[i] = lo_c
            corridor_hi[i] = hi_c
            if raw_sh < lo_c:
                raw_sh = lo_c
            elif raw_sh > hi_c:
                raw_sh = hi_c
            erg_shift[i] = raw_sh

            if has_L:
                reach_L[i] = max_rL
                if max_cL < 0.0:
                    max_cL = 0.0
                elif max_cL > 1.0:
                    max_cL = 1.0
                cross_l[i] = max_cL
            if has_R:
                reach_R[i] = max_rR

        return erg_shift, corridor_lo, corridor_hi, reach_L, reach_R, cross_l

    @njit(cache=True, nogil=True)
    def _curves_rows_nb(times, rt, rl, rw):
        n = times.shape[0]
        m = rt.shape[0]
        erg_shift = np.zeros(n, dtype=np.float64)
        inv_2s = -0.5 / (0.38 * 0.38)
        lo_ptr = 0
        hi_ptr = 0
        for i in range(n):
            t = times[i]
            while lo_ptr < m and rt[lo_ptr] <= t - 0.9:
                lo_ptr += 1
            while hi_ptr < m and rt[hi_ptr] < t + 0.9:
                hi_ptr += 1
            if lo_ptr >= hi_ptr:
                continue
            num = 0.0
            den = 0.25
            for j in range(lo_ptr, hi_ptr):
                dt = rt[j] - t
                w_m = math.exp(dt * dt * inv_2s) * rw[j]
                num += rl[j] * w_m
                den += w_m
            erg_shift[i] = num / den
        return erg_shift

    @njit(cache=True, nogil=True)
    def _curves_reach_nb(times, rt, rv):
        n = times.shape[0]
        m = rt.shape[0]
        out = np.zeros(n, dtype=np.float64)
        inv_2s = -0.5 / (0.38 * 0.38)
        lo_ptr = 0
        hi_ptr = 0
        for i in range(n):
            t = times[i]
            while lo_ptr < m and rt[lo_ptr] <= t - 0.9:
                lo_ptr += 1
            while hi_ptr < m and rt[hi_ptr] < t + 0.9:
                hi_ptr += 1
            if lo_ptr >= hi_ptr:
                continue
            best = -1e30
            for j in range(lo_ptr, hi_ptr):
                dt = rt[j] - t
                v = rv[j] * math.exp(dt * dt * inv_2s)
                if v > best:
                    best = v
            out[i] = best
        return out

    @njit(cache=True, nogil=True)
    def _curves_slide_ask_nb(times, st, sdx, srch, trig_reach, slide_max):
        n = times.shape[0]
        m = st.shape[0]
        slide_ask = np.zeros(n, dtype=np.float64)
        inv_2s = -0.5 / (0.90 * 0.90)
        lo_ptr = 0
        hi_ptr = 0
        for i in range(n):
            t = times[i]
            while lo_ptr < m and st[lo_ptr] <= t - 1.6:
                lo_ptr += 1
            while hi_ptr < m and st[hi_ptr] < t + 1.6:
                hi_ptr += 1
            if lo_ptr >= hi_ptr:
                continue
            has_over = False
            num = 0.0
            den = 0.18
            for j in range(lo_ptr, hi_ptr):
                if srch[j] > trig_reach:
                    has_over = True
                    ov = (srch[j] - trig_reach) / 0.14
                    if ov < 0.0:
                        ov = 0.0
                    elif ov > 1.0:
                        ov = 1.0
                    over = ov ** 1.4
                    dt = st[j] - t
                    gf = math.exp(dt * dt * inv_2s) * over
                    dx_j = sdx[j]
                    ax = abs(dx_j) * 0.28
                    if ax > slide_max:
                        ax = slide_max
                    want_x = ax if dx_j > 0.0 else (-ax if dx_j < 0.0 else 0.0)
                    num += want_x * gf
                    den += gf
            if has_over:
                ask = num / den
                if ask < -slide_max:
                    ask = -slide_max
                elif ask > slide_max:
                    ask = slide_max
                slide_ask[i] = ask
        return slide_ask

    @njit(cache=True, nogil=True)
    def _percentile_sorted(buf, m, q):
        pos = (m - 1) * (q * 0.01)
        lo = int(math.floor(pos))
        hi = lo + 1
        if hi >= m:
            hi = m - 1
        frac = pos - lo
        return buf[lo] * (1.0 - frac) + buf[hi] * frac

    @njit(cache=True, nogil=True)
    def _curves_slide_env_nb(sustained, corridor_lo, corridor_hi, back_n, ahead_n, slide_max, corridor_margin):
        n = sustained.shape[0]
        raw_s = np.zeros(n, dtype=np.float64)
        max_w = back_n + ahead_n + 2
        buf = np.empty(max_w, dtype=np.float64)
        for i in range(n):
            i0 = i - back_n
            if i0 < 0:
                i0 = 0
            i1 = i + ahead_n + 1
            if i1 > n:
                i1 = n
            m = i1 - i0
            for k in range(m):
                buf[k] = sustained[i0 + k]
            buf[:m].sort()
            pos = _percentile_sorted(buf, m, 80.0) if buf[m - 1] > 0.0 else 0.0
            neg = _percentile_sorted(buf, m, 20.0) if buf[0] < 0.0 else 0.0
            val = pos if abs(pos) >= abs(neg) else neg

            for k in range(m):
                buf[k] = corridor_lo[i0 + k]
            buf[:m].sort()
            s_lo = _percentile_sorted(buf, m, 85.0) - corridor_margin
            if s_lo < -slide_max:
                s_lo = -slide_max

            for k in range(m):
                buf[k] = corridor_hi[i0 + k]
            buf[:m].sort()
            s_hi = _percentile_sorted(buf, m, 15.0) + corridor_margin
            if s_hi > slide_max:
                s_hi = slide_max

            if s_lo > s_hi:
                mid = 0.5 * (s_lo + s_hi)
                if mid < -slide_max:
                    mid = -slide_max
                elif mid > slide_max:
                    mid = slide_max
                s_lo = mid
                s_hi = mid
            if val < s_lo:
                val = s_lo
            elif val > s_hi:
                val = s_hi
            raw_s[i] = val
        return raw_s

    @njit(cache=True, nogil=True)
    def _curves_energy_nb(times, ev_on, ev_vel, ev_wx):
        n = times.shape[0]
        m = ev_on.shape[0]
        energy = np.zeros(n, dtype=np.float64)
        density = np.zeros(n, dtype=np.float64)
        recent_onset = np.zeros(n, dtype=np.float64)
        centroid_x = np.zeros(n, dtype=np.float64)

        inv_2se = -0.5 / (0.85 * 0.85)
        inv_2sd = -0.5 / (0.45 * 0.45)
        inv_2sc = -0.5 / (1.40 * 1.40)

        lo_ptr = 0
        hi_ptr = 0
        for i in range(n):
            t = times[i]
            while lo_ptr < m and ev_on[lo_ptr] <= t - 2.2:
                lo_ptr += 1
            while hi_ptr < m and ev_on[hi_ptr] < t + 2.2:
                hi_ptr += 1
            if lo_ptr >= hi_ptr:
                continue
            e_num = 0.0
            e_den = 0.65
            d_sum = 0.0
            c_num = 0.0
            c_den = 0.3
            has_rec = False
            for j in range(lo_ptr, hi_ptr):
                dt = ev_on[j] - t
                dt2 = dt * dt
                g_e = math.exp(dt2 * inv_2se)
                vn = (ev_vel[j] - 25.0) / 85.0
                if vn < 0.0:
                    vn = 0.0
                elif vn > 1.2:
                    vn = 1.2
                e_num += vn * g_e
                e_den += g_e
                d_sum += math.exp(dt2 * inv_2sd)
                g_c = math.exp(dt2 * inv_2sc) * (0.3 + vn)
                c_num += ev_wx[j] * g_c
                c_den += g_c
                if dt >= -1.1 and dt <= 0.15:
                    has_rec = True
            energy[i] = e_num / e_den
            dens = d_sum / 5.5
            if dens > 1.0:
                dens = 1.0
            density[i] = dens
            centroid_x[i] = c_num / c_den
            if has_rec:
                recent_onset[i] = 1.0
        return energy, density, recent_onset, centroid_x

    @njit(cache=True, nogil=True)
    def _curves_pulses_nb(times, t0, inv_step, sorted_on, ev_on, ev_vel, ev_hs):
        n = times.shape[0]
        inhale = np.zeros(n, dtype=np.float64)
        dip_raw = np.zeros(n, dtype=np.float64)
        drop_L = np.zeros(n, dtype=np.float64)
        drop_R = np.zeros(n, dtype=np.float64)

        inv_2s_in = -0.5 / (0.28 * 0.28)
        m_on = sorted_on.shape[0]
        for k in range(m_on):
            gap = (sorted_on[k] - sorted_on[k - 1]) if k > 0 else 2.0
            if gap >= 0.70:
                t_in = sorted_on[k] - 0.50
                # Exact Gaussian contribution for |t - t_in| <= 2.4s (exp(-36.7) < 1e-16)
                i0 = int(math.floor((t_in - 2.4 - t0) * inv_step))
                i1 = int(math.ceil((t_in + 2.4 - t0) * inv_step)) + 1
                if i0 < 0:
                    i0 = 0
                if i1 > n:
                    i1 = n
                for i in range(i0, i1):
                    dt = times[i] - t_in
                    inhale[i] += math.exp(dt * dt * inv_2s_in)

        inv_2s_pre = -0.5 / (0.055 * 0.055)
        inv_2s_post = -0.5 / (0.28 * 0.28)
        m_ev = ev_on.shape[0]
        for k in range(m_ev):
            vel = ev_vel[k]
            if vel >= 86.0:
                a = (vel - 82.0) / 36.0
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0
                amp = a ** 1.3
                t_pk = ev_on[k] + 0.05
                i0 = int(math.floor((t_pk - 0.10 - t0) * inv_step))
                i1 = int(math.ceil((t_pk + 2.5 - t0) * inv_step)) + 1
                if i0 < 0:
                    i0 = 0
                if i1 > n:
                    i1 = n
                is_L = ev_hs[k] < 0.0
                for i in range(i0, i1):
                    dt_c = times[i] - t_pk
                    if dt_c >= -0.10:
                        if dt_c < 0.0:
                            val = amp * math.exp(dt_c * dt_c * inv_2s_pre)
                        else:
                            val = amp * math.exp(dt_c * dt_c * inv_2s_post)
                        if val > dip_raw[i]:
                            dip_raw[i] = val
                        if is_L:
                            if val > drop_L[i]:
                                drop_L[i] = val
                        else:
                            if val > drop_R[i]:
                                drop_R[i] = val
        return inhale, dip_raw, drop_L, drop_R

    @njit(cache=True, nogil=True)
    def _rot_yzx_33(s_ang, y_ang, p_ang, out3):
        """R = Ry(s_ang) @ Rz(y_ang) @ Rx(p_ang), matching kinematics.axis_matrix exact product."""
        cs = math.cos(s_ang); ss = math.sin(s_ang)
        cy = math.cos(y_ang); sy = math.sin(y_ang)
        cp = math.cos(p_ang); sp = math.sin(p_ang)
        # First Ry @ Rz:
        # Ry = [[cs, 0, ss], [0, 1, 0], [-ss, 0, cs]]
        # Rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
        a00 = cs * cy;  a01 = -cs * sy; a02 = ss
        a10 = sy;       a11 = cy;       a12 = 0.0
        a20 = -ss * cy; a21 = ss * sy;  a22 = cs
        # Then (Ry @ Rz) @ Rx, where Rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]:
        out3[0, 0] = a00
        out3[0, 1] = a01 * cp + a02 * sp
        out3[0, 2] = -a01 * sp + a02 * cp
        out3[1, 0] = a10
        out3[1, 1] = a11 * cp + a12 * sp
        out3[1, 2] = -a11 * sp + a12 * cp
        out3[2, 0] = a20
        out3[2, 1] = a21 * cp + a22 * sp
        out3[2, 2] = -a21 * sp + a22 * cp

    @njit(cache=True, nogil=True)
    def _mat3_to_q_into(m, out_q):
        """Exact equivalent of kinematics.mat3_q(m) -> unit quaternion (w, x, y, z) with w >= 0."""
        # Column-normalize 3x3
        n0 = math.sqrt(m[0, 0] * m[0, 0] + m[1, 0] * m[1, 0] + m[2, 0] * m[2, 0])
        n1 = math.sqrt(m[0, 1] * m[0, 1] + m[1, 1] * m[1, 1] + m[2, 1] * m[2, 1])
        n2 = math.sqrt(m[0, 2] * m[0, 2] + m[1, 2] * m[1, 2] + m[2, 2] * m[2, 2])
        m00 = m[0, 0] / n0; m10 = m[1, 0] / n0; m20 = m[2, 0] / n0
        m01 = m[0, 1] / n1; m11 = m[1, 1] / n1; m21 = m[2, 1] / n1
        m02 = m[0, 2] / n2; m12 = m[1, 2] / n2; m22 = m[2, 2] / n2

        tr = m00 + m11 + m22
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (m21 - m12) / s
            qy = (m02 - m20) / s
            qz = (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
            qw = (m21 - m12) / s
            qx = 0.25 * s
            qy = (m01 + m10) / s
            qz = (m02 + m20) / s
        elif m11 > m22:
            s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
            qw = (m02 - m20) / s
            qx = (m01 + m10) / s
            qy = 0.25 * s
            qz = (m12 + m21) / s
        else:
            s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
            qw = (m10 - m01) / s
            qx = (m02 + m20) / s
            qy = (m12 + m21) / s
            qz = 0.25 * s
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        inv_n = 1.0 / qn
        if qw < 0.0:
            inv_n = -inv_n
        out_q[0] = qw * inv_n
        out_q[1] = qx * inv_n
        out_q[2] = qy * inv_n
        out_q[3] = qz * inv_n

    @njit(cache=True, nogil=True)
    def _spine_chain_at(
        t, cap, y_val, sy_val, sw_val,
        curves, rig,
        chain_R, chain_t, out_offset, out_pitch_sum,
    ):
        """Compute exact spine chain ``(chain_R[n_sp,3,3], chain_t[n_sp,3])``, seat ``out_offset[3]``,
        and total pitch sum ``out_pitch_sum[0]`` at time ``t``."""
        c_t0 = curves.t0
        c_inv_step = curves.inv_step
        wt = _interp_uniform(t, c_t0, c_inv_step, curves.waist)
        tl = _interp_uniform(t, c_t0, c_inv_step, curves.tilt)
        yw = _interp_uniform(t, c_t0, c_inv_step, curves.yaw)

        sl = 0.0
        slide_max = rig.slide_max
        if slide_max > 0.0:
            sl = _interp_uniform(t, c_t0, c_inv_step, curves.slide)
            if rig.has_slide_ret and t > rig.sr0:
                denom = rig.sr1 - rig.sr0
                if denom < 1e-6:
                    denom = 1e-6
                w_r = _smooth_s((t - rig.sr0) / denom)
                sl = sl * (1.0 - w_r) + rig.slide_0 * w_r
            if sy_val != 0.0:
                env = _smooth_s((t - rig.first_t + 0.85) / 0.65) * (1.0 - _smooth_s((t - rig.last_t) / 0.7))
                lim_s = slide_max * 0.35
                if lim_s > 0.015:
                    lim_s = 0.015
                sv = sy_val
                if sv < -lim_s:
                    sv = -lim_s
                elif sv > lim_s:
                    sv = lim_s
                sl += sv * env
            if sl < -slide_max:
                sl = -slide_max
            elif sl > slide_max:
                sl = slide_max

        yv = 0.0
        if y_val != 0.0:
            env_y = _smooth_s((t - rig.first_t + 0.85) / 0.65) * (1.0 - _smooth_s((t - rig.last_t) / 0.7))
            vy = y_val * 0.45
            if vy < -0.020:
                vy = -0.020
            elif vy > 0.020:
                vy = 0.020
            yv = vy * env_y

        shift = wt * cap + yv
        wt_lim = rig.waist_trans_max * 1.15
        if shift < -wt_lim:
            shift = -wt_lim
        elif shift > wt_lim:
            shift = wt_lim
        tilt = tl * cap
        yaw = yw * cap

        out_offset[0] = sl
        out_offset[1] = 0.0
        out_offset[2] = 0.0

        n_sp = rig.n_sp
        if n_sp >= 2:
            sc_lim = rig.sc_lim
            tilt_lim = rig.tilt_lim
            theta_sc = sc_lim * math.tanh((shift / rig.h_eff) / (sc_lim if sc_lim > 1e-6 else 1e-6))
            theta_tilt = tilt_lim * math.tanh(tilt / (tilt_lim if tilt_lim > 1e-6 else 1e-6))
        else:
            h_d = rig.height if rig.height > 0.05 else 0.05
            s_ratio = shift / h_d
            if s_ratio < -1.0:
                s_ratio = -1.0
            elif s_ratio > 1.0:
                s_ratio = 1.0
            lean_lim = rig.lean_lim
            base_ang = lean_lim * math.tanh(math.asin(s_ratio) / (lean_lim if lean_lim > 1e-6 else 1e-6)) + tilt
            if base_ang < -lean_lim:
                base_ang = -lean_lim
            elif base_ang > lean_lim:
                base_ang = lean_lim
            theta_sc = base_ang
            theta_tilt = 0.0

        base_pitch_rad = math.radians(-rig.fwd_lean_deg + sw_val)

        cR00 = 1.0; cR01 = 0.0; cR02 = 0.0
        cR10 = 0.0; cR11 = 1.0; cR12 = 0.0
        cR20 = 0.0; cR21 = 0.0; cR22 = 1.0
        ct0 = sl; ct1 = 0.0; ct2 = 0.0

        r_tmp = np.empty((3, 3), dtype=np.float64)
        p_sum = 0.0
        denom_lag = float(n_sp - 1) if n_sp > 1 else 1.0
        heads = rig.heads
        sc_w = rig.sc_w; side_w = rig.side_w; yaw_w = rig.yaw_w
        pitch_w = rig.pitch_w; breath_w = rig.breath_w

        for bi in range(n_sp):
            ti = t - (rig.lag_max * (bi / denom_lag) if n_sp > 1 else 0.0)
            ep = _interp_uniform(ti, c_t0, c_inv_step, curves.ep)
            es = _interp_uniform(ti, c_t0, c_inv_step, curves.es) * cap
            ey = _interp_uniform(ti, c_t0, c_inv_step, curves.ey) * cap
            br = _interp_uniform(ti, c_t0, c_inv_step, curves.br)

            per_p = ep * pitch_w[bi] - rig.breath_rad * br * breath_w[bi]
            per_s = es * side_w[bi]
            per_y = ey * yaw_w[bi]

            p_ang = base_pitch_rad * pitch_w[bi] - per_p
            p_sum += p_ang
            if n_sp >= 2:
                s_ang = theta_sc * sc_w[bi] + theta_tilt * side_w[bi] + per_s
            else:
                s_ang = theta_sc + per_s
            y_ang = yaw * yaw_w[bi] + per_y

            _rot_yzx_33(s_ang, y_ang, p_ang, r_tmp)

            hx = heads[bi, 0]; hy = heads[bi, 1]; hz = heads[bi, 2]
            here0 = cR00 * hx + cR01 * hy + cR02 * hz + ct0
            here1 = cR10 * hx + cR11 * hy + cR12 * hz + ct1
            here2 = cR20 * hx + cR21 * hy + cR22 * hz + ct2

            nR00 = r_tmp[0, 0] * cR00 + r_tmp[0, 1] * cR10 + r_tmp[0, 2] * cR20
            nR01 = r_tmp[0, 0] * cR01 + r_tmp[0, 1] * cR11 + r_tmp[0, 2] * cR21
            nR02 = r_tmp[0, 0] * cR02 + r_tmp[0, 1] * cR12 + r_tmp[0, 2] * cR22
            nR10 = r_tmp[1, 0] * cR00 + r_tmp[1, 1] * cR10 + r_tmp[1, 2] * cR20
            nR11 = r_tmp[1, 0] * cR01 + r_tmp[1, 1] * cR11 + r_tmp[1, 2] * cR21
            nR12 = r_tmp[1, 0] * cR02 + r_tmp[1, 1] * cR12 + r_tmp[1, 2] * cR22
            nR20 = r_tmp[2, 0] * cR00 + r_tmp[2, 1] * cR10 + r_tmp[2, 2] * cR20
            nR21 = r_tmp[2, 0] * cR01 + r_tmp[2, 1] * cR11 + r_tmp[2, 2] * cR21
            nR22 = r_tmp[2, 0] * cR02 + r_tmp[2, 1] * cR12 + r_tmp[2, 2] * cR22

            dt0 = ct0 - here0; dt1 = ct1 - here1; dt2 = ct2 - here2
            nt0 = here0 + r_tmp[0, 0] * dt0 + r_tmp[0, 1] * dt1 + r_tmp[0, 2] * dt2
            nt1 = here1 + r_tmp[1, 0] * dt0 + r_tmp[1, 1] * dt1 + r_tmp[1, 2] * dt2
            nt2 = here2 + r_tmp[2, 0] * dt0 + r_tmp[2, 1] * dt1 + r_tmp[2, 2] * dt2

            cR00 = nR00; cR01 = nR01; cR02 = nR02
            cR10 = nR10; cR11 = nR11; cR12 = nR12
            cR20 = nR20; cR21 = nR21; cR22 = nR22
            ct0 = nt0; ct1 = nt1; ct2 = nt2

            chain_R[bi, 0, 0] = cR00; chain_R[bi, 0, 1] = cR01; chain_R[bi, 0, 2] = cR02
            chain_R[bi, 1, 0] = cR10; chain_R[bi, 1, 1] = cR11; chain_R[bi, 1, 2] = cR12
            chain_R[bi, 2, 0] = cR20; chain_R[bi, 2, 1] = cR21; chain_R[bi, 2, 2] = cR22
            chain_t[bi, 0] = ct0; chain_t[bi, 1] = ct1; chain_t[bi, 2] = ct2

        out_pitch_sum[0] = p_sum

    @njit(cache=True, nogil=True)
    def _eval_shoulder_mat(
        t, top_R, top_t, c_t0, c_inv_step, c_pro, c_elv, sh,
        need_mat, need_collar,
        out_pos, out_mat4, out_collar_q,
    ):
        if sh.has_sh:
            pro = _interp_uniform(t, c_t0, c_inv_step, c_pro)
            elv = _interp_uniform(t, c_t0, c_inv_step, c_elv)
            cp = math.cos(sh.side * pro); sp = math.sin(sh.side * pro)
            ce = math.cos(-sh.side * elv); se = math.sin(-sh.side * elv)
            r00 = cp * ce;  r01 = -sp; r02 = cp * se
            r10 = sp * ce;  r11 = cp;  r12 = sp * se
            r20 = -se;      r21 = 0.0; r22 = ce
            hx = sh.head[0]; hy = sh.head[1]; hz = sh.head[2]
            tx = hx - (r00 * hx + r01 * hy + r02 * hz)
            ty = hy - (r10 * hx + r11 * hy + r12 * hz)
            tz = hz - (r20 * hx + r21 * hy + r22 * hz)
            if need_collar:
                m_c = np.empty((3, 3), dtype=np.float64)
                t_c = np.empty((3, 3), dtype=np.float64)
                sh_w3 = sh.world3; sh_pi3 = sh.pre_inv3
                for c in range(3):
                    w0 = sh_w3[0, c]; w1 = sh_w3[1, c]; w2 = sh_w3[2, c]
                    t_c[0, c] = r00 * w0 + r01 * w1 + r02 * w2
                    t_c[1, c] = r10 * w0 + r11 * w1 + r12 * w2
                    t_c[2, c] = r20 * w0 + r21 * w1 + r22 * w2
                for r in range(3):
                    p0 = sh_pi3[r, 0]; p1 = sh_pi3[r, 1]; p2 = sh_pi3[r, 2]
                    for c in range(3):
                        m_c[r, c] = p0 * t_c[0, c] + p1 * t_c[1, c] + p2 * t_c[2, c]
                _mat3_to_q_into(m_c, out_collar_q)
        else:
            r00 = 1.0; r01 = 0.0; r02 = 0.0
            r10 = 0.0; r11 = 1.0; r12 = 0.0
            r20 = 0.0; r21 = 0.0; r22 = 1.0
            tx = 0.0; ty = 0.0; tz = 0.0

        ref_m = sh.ref_m
        mx = ref_m[0, 3]; my = ref_m[1, 3]; mz = ref_m[2, 3]
        px = r00 * mx + r01 * my + r02 * mz + tx
        py = r10 * mx + r11 * my + r12 * mz + ty
        pz = r20 * mx + r21 * my + r22 * mz + tz
        wx = top_R[0, 0] * px + top_R[0, 1] * py + top_R[0, 2] * pz + top_t[0]
        wy = top_R[1, 0] * px + top_R[1, 1] * py + top_R[1, 2] * pz + top_t[1]
        wz = top_R[2, 0] * px + top_R[2, 1] * py + top_R[2, 2] * pz + top_t[2]
        out_pos[0] = wx; out_pos[1] = wy; out_pos[2] = wz

        if need_mat:
            a00 = top_R[0, 0] * r00 + top_R[0, 1] * r10 + top_R[0, 2] * r20
            a01 = top_R[0, 0] * r01 + top_R[0, 1] * r11 + top_R[0, 2] * r21
            a02 = top_R[0, 0] * r02 + top_R[0, 1] * r12 + top_R[0, 2] * r22
            a10 = top_R[1, 0] * r00 + top_R[1, 1] * r10 + top_R[1, 2] * r20
            a11 = top_R[1, 0] * r01 + top_R[1, 1] * r11 + top_R[1, 2] * r21
            a12 = top_R[1, 0] * r02 + top_R[1, 1] * r12 + top_R[1, 2] * r22
            a20 = top_R[2, 0] * r00 + top_R[2, 1] * r10 + top_R[2, 2] * r20
            a21 = top_R[2, 0] * r01 + top_R[2, 1] * r11 + top_R[2, 2] * r21
            a22 = top_R[2, 0] * r02 + top_R[2, 1] * r12 + top_R[2, 2] * r22
            for c in range(3):
                v0 = ref_m[0, c]; v1 = ref_m[1, c]; v2 = ref_m[2, c]
                out_mat4[0, c] = a00 * v0 + a01 * v1 + a02 * v2
                out_mat4[1, c] = a10 * v0 + a11 * v1 + a12 * v2
                out_mat4[2, c] = a20 * v0 + a21 * v1 + a22 * v2
            out_mat4[0, 3] = wx; out_mat4[1, 3] = wy; out_mat4[2, 3] = wz
            out_mat4[3, 0] = 0.0; out_mat4[3, 1] = 0.0; out_mat4[3, 2] = 0.0; out_mat4[3, 3] = 1.0

    @njit(cache=True, nogil=True)
    def _eval_kin_chunk(
        i0, i1, ts, cap_arr, y_arr, sy_arr, sw_arr,
        curves, rig, need_pre, need_trunk,
        out_SL, out_SR, out_preL, out_preR, out_trunk,
    ):
        n_sp = rig.n_sp
        chain_R = np.empty((n_sp, 3, 3), dtype=np.float64)
        chain_t = np.empty((n_sp, 3), dtype=np.float64)
        off3 = np.empty(3, dtype=np.float64)
        p_sum = np.empty(1, dtype=np.float64)
        dummy_q = np.empty(4, dtype=np.float64)
        top_idx = n_sp - 1
        spine0_world = rig.spine0_world

        for idx in range(i0, i1):
            t = ts[idx]
            _spine_chain_at(
                t, cap_arr[idx], y_arr[idx], sy_arr[idx], sw_arr[idx],
                curves, rig, chain_R, chain_t, off3, p_sum,
            )
            _eval_shoulder_mat(
                t, chain_R[top_idx], chain_t[top_idx], curves.t0, curves.inv_step,
                curves.pro_L, curves.elv_L, rig.sh_L,
                need_pre, False,
                out_SL[idx], out_preL[idx] if need_pre else out_preL[0], dummy_q,
            )
            _eval_shoulder_mat(
                t, chain_R[top_idx], chain_t[top_idx], curves.t0, curves.inv_step,
                curves.pro_R, curves.elv_R, rig.sh_R,
                need_pre, False,
                out_SR[idx], out_preR[idx] if need_pre else out_preR[0], dummy_q,
            )
            if need_trunk:
                for r in range(3):
                    r0 = chain_R[0, r, 0]; r1 = chain_R[0, r, 1]; r2 = chain_R[0, r, 2]
                    for c in range(3):
                        out_trunk[idx, r, c] = r0 * spine0_world[0, c] + r1 * spine0_world[1, c] + r2 * spine0_world[2, c]
                    out_trunk[idx, r, 3] = (r0 * spine0_world[0, 3] + r1 * spine0_world[1, 3]
                                            + r2 * spine0_world[2, 3] + chain_t[0, r])
                out_trunk[idx, 3, 0] = 0.0; out_trunk[idx, 3, 1] = 0.0
                out_trunk[idx, 3, 2] = 0.0; out_trunk[idx, 3, 3] = 1.0

    @njit(cache=True, nogil=True)
    def _eval_pose_chunk(
        i0, i1, ts, cap_arr, y_arr, sy_arr, sw_arr,
        curves, rig,
        out_spine_q, out_neck_q, out_preL, out_preR, out_colL, out_colR, out_slide, out_neck_w,
    ):
        n_sp = rig.n_sp
        chain_R = np.empty((n_sp, 3, 3), dtype=np.float64)
        chain_t = np.empty((n_sp, 3), dtype=np.float64)
        off3 = np.empty(3, dtype=np.float64)
        p_sum = np.empty(1, dtype=np.float64)
        tmp3a = np.empty((3, 3), dtype=np.float64)
        tmp3b = np.empty((3, 3), dtype=np.float64)
        steady_R = np.empty((3, 3), dtype=np.float64)
        lean3 = np.empty((3, 3), dtype=np.float64)
        pos_tmp = np.empty(3, dtype=np.float64)
        top_idx = n_sp - 1
        spine_pre_inv3 = rig.spine_pre_inv3
        spine_world3 = rig.spine_world3
        neck_head = rig.neck_head
        neck_pre_inv3 = rig.neck_pre_inv3
        neck_world3 = rig.neck_world3

        for idx in range(i0, i1):
            t = ts[idx]
            _spine_chain_at(
                t, cap_arr[idx], y_arr[idx], sy_arr[idx], sw_arr[idx],
                curves, rig, chain_R, chain_t, off3, p_sum,
            )
            out_slide[idx, 0] = off3[0]
            out_slide[idx, 1] = off3[1]
            out_slide[idx, 2] = off3[2]

            for bi in range(n_sp):
                if bi == 0:
                    for r in range(3):
                        for c in range(3):
                            tmp3a[r, c] = (chain_R[0, r, 0] * spine_world3[0, 0, c]
                                           + chain_R[0, r, 1] * spine_world3[0, 1, c]
                                           + chain_R[0, r, 2] * spine_world3[0, 2, c])
                else:
                    for r in range(3):
                        for c in range(3):
                            tmp3b[r, c] = (chain_R[bi - 1, 0, r] * chain_R[bi, 0, c]
                                           + chain_R[bi - 1, 1, r] * chain_R[bi, 1, c]
                                           + chain_R[bi - 1, 2, r] * chain_R[bi, 2, c])
                    for r in range(3):
                        for c in range(3):
                            tmp3a[r, c] = (tmp3b[r, 0] * spine_world3[bi, 0, c]
                                           + tmp3b[r, 1] * spine_world3[bi, 1, c]
                                           + tmp3b[r, 2] * spine_world3[bi, 2, c])
                for r in range(3):
                    p0 = spine_pre_inv3[bi, r, 0]
                    p1 = spine_pre_inv3[bi, r, 1]
                    p2 = spine_pre_inv3[bi, r, 2]
                    for c in range(3):
                        tmp3b[r, c] = p0 * tmp3a[0, c] + p1 * tmp3a[1, c] + p2 * tmp3a[2, c]
                _mat3_to_q_into(tmp3b, out_spine_q[idx, bi])

            cp = math.cos(-p_sum[0]); sp = math.sin(-p_sum[0])
            for r in range(3):
                t0 = chain_R[top_idx, r, 0]; t1 = chain_R[top_idx, r, 1]; t2 = chain_R[top_idx, r, 2]
                lean3[r, 0] = t0
                lean3[r, 1] = t1 * cp + t2 * sp
                lean3[r, 2] = -t1 * sp + t2 * cp
            tr_l = (lean3[0, 0] + lean3[1, 1] + lean3[2, 2] - 1.0) * 0.5
            ax = lean3[2, 1] - lean3[1, 2]
            ay = lean3[0, 2] - lean3[2, 0]
            az = lean3[1, 0] - lean3[0, 1]
            an = math.sqrt(ax * ax + ay * ay + az * az)
            ang_l = math.atan2(0.5 * an, tr_l)
            if ang_l < 1e-9 or an < 1e-12:
                steady_R[0, 0] = 1.0; steady_R[0, 1] = 0.0; steady_R[0, 2] = 0.0
                steady_R[1, 0] = 0.0; steady_R[1, 1] = 1.0; steady_R[1, 2] = 0.0
                steady_R[2, 0] = 0.0; steady_R[2, 1] = 0.0; steady_R[2, 2] = 1.0
            else:
                ax /= an; ay /= an; az /= an
                ang_s = -ang_l * rig.head_steady
                cs = math.cos(ang_s); ss = math.sin(ang_s); omc = 1.0 - cs
                steady_R[0, 0] = omc * ax * ax + cs
                steady_R[0, 1] = omc * ax * ay - ss * az
                steady_R[0, 2] = omc * ax * az + ss * ay
                steady_R[1, 0] = omc * ax * ay + ss * az
                steady_R[1, 1] = omc * ay * ay + cs
                steady_R[1, 2] = omc * ay * az - ss * ax
                steady_R[2, 0] = omc * ax * az - ss * ay
                steady_R[2, 1] = omc * ay * az + ss * ax
                steady_R[2, 2] = omc * az * az + cs

            for r in range(3):
                for c in range(3):
                    tmp3a[r, c] = (steady_R[r, 0] * chain_R[top_idx, 0, c]
                                   + steady_R[r, 1] * chain_R[top_idx, 1, c]
                                   + steady_R[r, 2] * chain_R[top_idx, 2, c])
            nx = neck_head[0]; ny = neck_head[1]; nz = neck_head[2]
            nm0 = chain_R[top_idx, 0, 0] * nx + chain_R[top_idx, 0, 1] * ny + chain_R[top_idx, 0, 2] * nz + chain_t[top_idx, 0]
            nm1 = chain_R[top_idx, 1, 0] * nx + chain_R[top_idx, 1, 1] * ny + chain_R[top_idx, 1, 2] * nz + chain_t[top_idx, 1]
            nm2 = chain_R[top_idx, 2, 0] * nx + chain_R[top_idx, 2, 1] * ny + chain_R[top_idx, 2, 2] * nz + chain_t[top_idx, 2]
            dn0 = chain_t[top_idx, 0] - nm0
            dn1 = chain_t[top_idx, 1] - nm1
            dn2 = chain_t[top_idx, 2] - nm2
            for r in range(3):
                for c in range(3):
                    out_neck_w[idx, r, c] = tmp3a[r, c]
                out_neck_w[idx, r, 3] = nm0 if r == 0 else (nm1 if r == 1 else nm2)
                out_neck_w[idx, r, 3] += steady_R[r, 0] * dn0 + steady_R[r, 1] * dn1 + steady_R[r, 2] * dn2
            out_neck_w[idx, 3, 0] = 0.0; out_neck_w[idx, 3, 1] = 0.0
            out_neck_w[idx, 3, 2] = 0.0; out_neck_w[idx, 3, 3] = 1.0

            for r in range(3):
                for c in range(3):
                    tmp3b[r, c] = (chain_R[top_idx, 0, r] * tmp3a[0, c]
                                   + chain_R[top_idx, 1, r] * tmp3a[1, c]
                                   + chain_R[top_idx, 2, r] * tmp3a[2, c])
            for r in range(3):
                for c in range(3):
                    tmp3a[r, c] = (tmp3b[r, 0] * neck_world3[0, c]
                                   + tmp3b[r, 1] * neck_world3[1, c]
                                   + tmp3b[r, 2] * neck_world3[2, c])
            for r in range(3):
                for c in range(3):
                    tmp3b[r, c] = (neck_pre_inv3[r, 0] * tmp3a[0, c]
                                   + neck_pre_inv3[r, 1] * tmp3a[1, c]
                                   + neck_pre_inv3[r, 2] * tmp3a[2, c])
            _mat3_to_q_into(tmp3b, out_neck_q[idx])

            _eval_shoulder_mat(
                t, chain_R[top_idx], chain_t[top_idx], curves.t0, curves.inv_step,
                curves.pro_L, curves.elv_L, rig.sh_L,
                True, rig.sh_L.has_sh,
                pos_tmp, out_preL[idx], out_colL[idx],
            )
            _eval_shoulder_mat(
                t, chain_R[top_idx], chain_t[top_idx], curves.t0, curves.inv_step,
                curves.pro_R, curves.elv_R, rig.sh_R,
                True, rig.sh_R.has_sh,
                pos_tmp, out_preR[idx], out_colR[idx],
            )


def _dispatch_chunks(fn, n, args_tail, min_parallel=1024):
    """Run chunked serial ``nogil=True`` kernel via the shared ``nb_pool`` dispatcher."""
    dispatch_chunks(fn, n, *args_tail, min_per_chunk=max(256, int(min_parallel) // 4))
