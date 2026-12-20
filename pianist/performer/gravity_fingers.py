"""Continuous 3D gravity-torque + wrist-tenodesis + unilateral-contact finger dynamics for intro and outro.

Replaces fixed-height / fixed-angle threshold tucks with analytical Lagrangian mechanics:
  - Per-phalanx 3D gravitational potential U_g(v) = -sum_k m_k (r_cm_k(v) . g_eff(t)),
    where g_eff(t) = (0, 0, -g) - beta_acc * a_wrist(t) includes vertical/3D wrist inertia
    so lifting the hand creates authentic fingertip follow-through and cresting softens it;
  - Generalized gravity torques tau_g = -dU_g/dv computed directly via exact rig forward kinematics
    (model-agnostic, zero fixed angle threshold, exact cos(phi_world) projection in 3D);
  - Physiological passive myotendinous stiffness + wrist tenodesis (wrist extension gently recruits
    passive flexor tone; wrist flexion slackens it) with natural index->pinky cascade;
  - Smooth unilateral thigh-surface normal support U_thigh(v) >= 0 so resting fingers lie flush on
    the thigh with zero penetration, begin softening immediately on the very first millimetre of peel,
    and unfold naturally as they kiss the thigh during the closing return;
  - Optional smooth keybed-lip clearance potential U_bed(v) during the closing arc;
  - Second-order viscoelastic ODE integration with proximal-to-distal phase lag (MCP -> PIP -> DIP)
    for organic, C2-smooth motion curves.
"""
import math
import numpy as np

from .kinematics import DIGITS, FLOAT

_njit = None
try:
    from numba import njit as _njit
except ImportError:
    _njit = None

G_ACCEL = 9.81                     # m/s^2 standard gravity
INERTIA_SHARE = 0.42               # fraction of wrist acceleration entering g_eff = g - beta * a_wrist
ACC_CLAMP = 5.0                    # m/s^2 cap on wrist acceleration feeding inertial drag

# Normalized phalanx mass shares (proximal, middle, distal) matching human anatomical volume taper
PHALANX_MASS = np.array([0.54, 0.30, 0.16], dtype=float)

# Physiological passive tendon resting cascade (deg; negative MCP lift = downward flexion, positive PIP/DIP = flexion)
# Natural ulnar progression: index (2) is lightest/most open, pinky (5) carries deepest resting flexor tone.
PASSIVE_CASCADE = {
    1: np.array([0.0,  -3.0,  6.0,  4.0], dtype=float),
    2: np.array([0.0,  -7.0,  9.0,  6.0], dtype=float),
    3: np.array([0.0, -10.5, 13.0,  8.5], dtype=float),
    4: np.array([0.0, -14.0, 17.0, 11.0], dtype=float),
    5: np.array([0.0, -17.5, 21.0, 13.5], dtype=float),
}

# Wrist tenodesis coupling (deg finger flexion per deg palm pitch relative to neutral 0 deg):
# wrist extension (+pitch) tightens flexor tendons; wrist flexion (-pitch) slackens them.
TENODESIS_GAIN = {
    1: np.array([0.0, -0.06, 0.08, 0.05], dtype=float),
    2: np.array([0.0, -0.14, 0.16, 0.10], dtype=float),
    3: np.array([0.0, -0.17, 0.20, 0.13], dtype=float),
    4: np.array([0.0, -0.20, 0.23, 0.15], dtype=float),
    5: np.array([0.0, -0.22, 0.26, 0.17], dtype=float),
}

# Generalized joint stiffness K (torque units per radian) balancing m*g*L gravity torque.
# Calibrated so horizontal palm gravity produces ~12-22 deg natural MCP droop and ~8-16 deg PIP/DIP drape,
# scaling smoothly with exact phalanx length and palm 3D orientation (zero fixed threshold).
# Index is slightly stiffer/straighter; pinky is softer/more compliant.
JOINT_STIFFNESS = {
    1: np.array([1.0, 1.35, 0.95, 0.80], dtype=float),
    2: np.array([1.0, 0.90, 0.56, 0.42], dtype=float),
    3: np.array([1.0, 0.80, 0.50, 0.37], dtype=float),
    4: np.array([1.0, 0.74, 0.46, 0.34], dtype=float),
    5: np.array([1.0, 0.68, 0.42, 0.31], dtype=float),
}

# 2nd-order viscoelastic natural frequencies (rad/s) and damping ratios per joint:
# proximal MCP responds first, middle PIP and distal DIP trail gently (organic overlapping wave).
OMEGA_N = np.array([18.0, 15.5, 12.5, 10.5], dtype=float)
ZETA_DAMP = np.array([0.95, 0.90, 0.86, 0.84], dtype=float)

# Unilateral thigh support & keybed avoidance compliance
THIGH_CONTACT_K = 9.0e4            # strong unilateral normal reaction (prevents thigh penetration)
THIGH_SOFT_BAND = 0.0025           # m smooth onset band right above thigh surface (C1 soft-max)
KEYBED_REPEL_K = 1.4e4             # smooth repulsive torque if closing fingertips approach keybed edge
KEYBED_MARGIN = 0.008              # m safety margin in front of keybed front_y


def _smooth_relu(x, eps=0.002):
    """C-infinity smooth positive part max(0, x) with transition width ``eps``."""
    z = np.clip(x / eps, -40.0, 40.0)
    return eps * np.log1p(np.exp(z))


def _gauss1d(arr, dt, tau):
    if len(arr) < 3 or tau <= dt * 0.25:
        return arr.copy()
    r = max(1, min(len(arr) - 1, int(round(tau / dt * 2.2))))
    k = np.arange(-r, r + 1) * dt
    w = np.exp(-0.5 * (k / tau) ** 2)
    w /= w.sum()
    if arr.ndim == 1:
        pad = np.concatenate([arr[0] + (arr[0] - arr[1]) * np.arange(r, 0, -1), arr,
                              arr[-1] + (arr[-1] - arr[-2]) * np.arange(1, r + 1)])
        return np.convolve(pad, w, mode='valid')
    out = np.empty_like(arr)
    for c in range(arr.shape[1]):
        out[:, c] = _gauss1d(arr[:, c], dt, tau)
    return out


def _finger_kinematics(finger, palm_world, v, tip_len):
    """Return world positions of (p_mcp, p_pip, p_dip, p_tip) and phalanx centers of mass (3, 3)."""
    lms = finger.local_matrices(v.astype(FLOAT))
    R = palm_world[:3, :3]
    t = palm_world[:3, 3]
    p0 = R @ lms[0][:3, 3] + t
    p1 = R @ lms[1][:3, 3] + t
    p2 = R @ lms[2][:3, 3] + t
    u2 = R @ lms[2][:3, 1]
    u2n = float(np.linalg.norm(u2))
    if u2n > 1e-9:
        u2 = u2 / u2n
    p3 = p2 + u2 * tip_len
    cms = np.stack([0.5 * (p0 + p1), 0.5 * (p1 + p2), 0.5 * (p2 + p3)], axis=0)
    pts = np.stack([p0, p1, p2, p3], axis=0)
    return pts, cms


def _measure_tip_length(rig, hand, digit):
    """Distal phalanx length (m) from DIP head to fingertip along bone +Y, measured directly from rig geometry."""
    finger = rig.fingers[hand][digit]
    lms = finger.local_matrices(np.zeros(4, dtype=FLOAT))
    p1 = lms[1][:3, 3]
    p2 = lms[2][:3, 3]
    l2 = float(np.linalg.norm(p2 - p1))
    return max(0.014, 0.78 * l2)


if _njit is not None:

    @_njit(cache=True, nogil=True)
    def _gf_axis_mat3_s(ax, ay, az, rad):
        c = math.cos(rad); s = math.sin(rad); t = 1.0 - c
        return (
            t * ax * ax + c,      t * ax * ay - s * az, t * ax * az + s * ay,
            t * ax * ay + s * az, t * ay * ay + c,      t * ay * az - s * ax,
            t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c,
        )

    @_njit(cache=True, nogil=True)
    def _gf_euler_xyz_s(rx, ry, rz):
        cx = math.cos(rx); sx = math.sin(rx)
        cy = math.cos(ry); sy = math.sin(ry)
        cz = math.cos(rz); sz = math.sin(rz)
        return (
            cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz,
            cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz,
            -sy,     sx * cy,                cx * cy,
        )

    @_njit(cache=True, nogil=True)
    def _gf_mul33_s(a00, a01, a02, a10, a11, a12, a20, a21, a22,
                    b00, b01, b02, b10, b11, b12, b20, b21, b22):
        return (
            a00 * b00 + a01 * b10 + a02 * b20, a00 * b01 + a01 * b11 + a02 * b21, a00 * b02 + a01 * b12 + a02 * b22,
            a10 * b00 + a11 * b10 + a12 * b20, a10 * b01 + a11 * b11 + a12 * b21, a10 * b02 + a11 * b12 + a12 * b22,
            a20 * b00 + a21 * b10 + a22 * b20, a20 * b01 + a21 * b11 + a22 * b21, a20 * b02 + a21 * b12 + a22 * b22,
        )

    @_njit(cache=True, nogil=True)
    def _gf_affine_pre(out, A, loc, r00, r01, r02, r10, r11, r12, r20, r21, r22, sc):
        s0, s1, s2 = sc[0], sc[1], sc[2]
        t00 = r00 * s0; t01 = r01 * s1; t02 = r02 * s2; t03 = loc[0]
        t10 = r10 * s0; t11 = r11 * s1; t12 = r12 * s2; t13 = loc[1]
        t20 = r20 * s0; t21 = r21 * s1; t22 = r22 * s2; t23 = loc[2]
        for r in range(3):
            a0 = A[r, 0]; a1 = A[r, 1]; a2 = A[r, 2]; a3 = A[r, 3]
            out[r, 0] = a0 * t00 + a1 * t10 + a2 * t20
            out[r, 1] = a0 * t01 + a1 * t11 + a2 * t21
            out[r, 2] = a0 * t02 + a1 * t12 + a2 * t22
            out[r, 3] = a0 * t03 + a1 * t13 + a2 * t23 + a3

    @_njit(cache=True, nogil=True)
    def _gf_affine_chain(out, M, L, loc, r00, r01, r02, r10, r11, r12, r20, r21, r22, sc):
        s0, s1, s2 = sc[0], sc[1], sc[2]
        t00 = r00 * s0; t01 = r01 * s1; t02 = r02 * s2; t03 = loc[0]
        t10 = r10 * s0; t11 = r11 * s1; t12 = r12 * s2; t13 = loc[1]
        t20 = r20 * s0; t21 = r21 * s1; t22 = r22 * s2; t23 = loc[2]
        for r in range(3):
            m0 = M[r, 0]; m1 = M[r, 1]; m2 = M[r, 2]; m3 = M[r, 3]
            a0 = m0 * L[0, 0] + m1 * L[1, 0] + m2 * L[2, 0]
            a1 = m0 * L[0, 1] + m1 * L[1, 1] + m2 * L[2, 1]
            a2 = m0 * L[0, 2] + m1 * L[1, 2] + m2 * L[2, 2]
            a3 = m0 * L[0, 3] + m1 * L[1, 3] + m2 * L[2, 3] + m3
            out[r, 0] = a0 * t00 + a1 * t10 + a2 * t20
            out[r, 1] = a0 * t01 + a1 * t11 + a2 * t21
            out[r, 2] = a0 * t02 + a1 * t12 + a2 * t22
            out[r, 3] = a0 * t03 + a1 * t13 + a2 * t23 + a3

    @_njit(cache=True, nogil=True, inline='never')
    def _gf_kin_pts(v0, v1, v2, v3, palm_R, palm_t, f_geo, f_vec, f_art, m0, m1, m2, pts, cms):
        # f_geo: (3, 3, 4) -> [pre, link0, link1]
        # f_vec: (12, 3) -> [root_loc, root_scale, cloc0, cloc1, csc0, csc1, nm0, nm1, nm2, base, normal, lift]
        # f_art: (10,) -> [cz0(3), cz1(3), ca0, ca1, cs0, cs1] ... plus tip_len=f_art[10], f_twist=f_art[11]
        tip_len = f_art[10]
        f_twist = f_art[11]
        l00, l01, l02, l10, l11, l12, l20, l21, l22 = _gf_axis_mat3_s(f_vec[11, 0], f_vec[11, 1], f_vec[11, 2], math.radians(v1))
        b0, b1, b2 = f_vec[9, 0], f_vec[9, 1], f_vec[9, 2]
        ax0 = l00 * b0 + l01 * b1 + l02 * b2
        ax1 = l10 * b0 + l11 * b1 + l12 * b2
        ax2 = l20 * b0 + l21 * b1 + l22 * b2
        n00, n01, n02, n10, n11, n12, n20, n21, n22 = _gf_axis_mat3_s(f_vec[10, 0], f_vec[10, 1], f_vec[10, 2], math.radians(v0))
        bx = n00 * ax0 + n01 * ax1 + n02 * ax2
        by = n10 * ax0 + n11 * ax1 + n12 * ax2
        bz = n20 * ax0 + n21 * ax1 + n22 * ax2
        kx = b1 * bz - b2 * by
        ky = b2 * bx - b0 * bz
        kz = b0 * by - b1 * bx
        sine = math.sqrt(kx * kx + ky * ky + kz * kz)
        if sine < 1e-12:
            r00, r01, r02 = f_vec[6, 0], f_vec[6, 1], f_vec[6, 2]
            r10, r11, r12 = f_vec[7, 0], f_vec[7, 1], f_vec[7, 2]
            r20, r21, r22 = f_vec[8, 0], f_vec[8, 1], f_vec[8, 2]
        else:
            dot = b0 * bx + b1 * by + b2 * bz
            inv_s = 1.0 / sine
            a00, a01, a02, a10, a11, a12, a20, a21, a22 = _gf_axis_mat3_s(kx * inv_s, ky * inv_s, kz * inv_s, math.atan2(sine, dot))
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = _gf_mul33_s(
                a00, a01, a02, a10, a11, a12, a20, a21, a22,
                f_vec[6, 0], f_vec[6, 1], f_vec[6, 2],
                f_vec[7, 0], f_vec[7, 1], f_vec[7, 2],
                f_vec[8, 0], f_vec[8, 1], f_vec[8, 2],
            )
        if f_twist != 0.0:
            tw_deg = f_twist * v0
            if tw_deg != 0.0:
                bn = math.sqrt(bx * bx + by * by + bz * bz)
                t00, t01, t02, t10, t11, t12, t20, t21, t22 = _gf_axis_mat3_s(bx / bn, by / bn, bz / bn, math.radians(tw_deg))
                r00, r01, r02, r10, r11, r12, r20, r21, r22 = _gf_mul33_s(
                    t00, t01, t02, t10, t11, t12, t20, t21, t22,
                    r00, r01, r02, r10, r11, r12, r20, r21, r22,
                )
        _gf_affine_pre(m0, f_geo[0], f_vec[0], r00, r01, r02, r10, r11, r12, r20, r21, r22, f_vec[1])

        e00, e01, e02 = f_art[0], f_art[1], f_art[2]
        d0 = f_art[8] * math.radians(v2)
        ca0 = int(f_art[6])
        if ca0 == 0:
            e00 += d0
        elif ca0 == 1:
            e01 += d0
        else:
            e02 += d0
        c00, c01, c02, c10, c11, c12, c20, c21, c22 = _gf_euler_xyz_s(e00, e01, e02)
        _gf_affine_chain(m1, m0, f_geo[1], f_vec[2], c00, c01, c02, c10, c11, c12, c20, c21, c22, f_vec[4])

        e10, e11, e12 = f_art[3], f_art[4], f_art[5]
        d1 = f_art[9] * math.radians(v3)
        ca1 = int(f_art[7])
        if ca1 == 0:
            e10 += d1
        elif ca1 == 1:
            e11 += d1
        else:
            e12 += d1
        d00, d01, d02, d10, d11, d12, d20, d21, d22 = _gf_euler_xyz_s(e10, e11, e12)
        _gf_affine_chain(m2, m1, f_geo[2], f_vec[3], d00, d01, d02, d10, d11, d12, d20, d21, d22, f_vec[5])

        for r in range(3):
            r0 = palm_R[r, 0]; r1 = palm_R[r, 1]; r2 = palm_R[r, 2]; tr = palm_t[r]
            pts[0, r] = r0 * m0[0, 3] + r1 * m0[1, 3] + r2 * m0[2, 3] + tr
            pts[1, r] = r0 * m1[0, 3] + r1 * m1[1, 3] + r2 * m1[2, 3] + tr
            pts[2, r] = r0 * m2[0, 3] + r1 * m2[1, 3] + r2 * m2[2, 3] + tr
        u0 = palm_R[0, 0] * m2[0, 1] + palm_R[0, 1] * m2[1, 1] + palm_R[0, 2] * m2[2, 1]
        u1 = palm_R[1, 0] * m2[0, 1] + palm_R[1, 1] * m2[1, 1] + palm_R[1, 2] * m2[2, 1]
        u2 = palm_R[2, 0] * m2[0, 1] + palm_R[2, 1] * m2[1, 1] + palm_R[2, 2] * m2[2, 1]
        un = math.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
        if un > 1e-9:
            u0 /= un; u1 /= un; u2 /= un
        pts[3, 0] = pts[2, 0] + u0 * tip_len
        pts[3, 1] = pts[2, 1] + u1 * tip_len
        pts[3, 2] = pts[2, 2] + u2 * tip_len
        for r in range(3):
            cms[0, r] = 0.5 * (pts[0, r] + pts[1, r])
            cms[1, r] = 0.5 * (pts[1, r] + pts[2, r])
            cms[2, r] = 0.5 * (pts[2, r] + pts[3, r])

    @_njit(cache=True, nogil=True, inline='never')
    def _gf_energy(
        v, palm_R, palm_t, g_eff, pitch_deg, tone_i, has_act, act_row,
        params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms,
    ):
        # params4: (7, 4) -> [lo, hi, rest_v, cas, teno, k_stiff, offs]
        # env_p: (8,) -> [g_scale, thigh_ref_y, thigh_ref_z, thigh_slope_rise, has_bed, bed_y, bed_lo, bed_hi]
        _gf_kin_pts(v[0], v[1], v[2], v[3], palm_R, palm_t, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
        g0, g1, g2 = g_eff[0], g_eff[1], g_eff[2]
        u_g = -(0.54 * (cms[0, 0] * g0 + cms[0, 1] * g1 + cms[0, 2] * g2)
                + 0.30 * (cms[1, 0] * g0 + cms[1, 1] * g1 + cms[1, 2] * g2)
                + 0.16 * (cms[2, 0] * g0 + cms[2, 1] * g1 + cms[2, 2] * g2)) * env_p[0]
        p_eff = pitch_deg
        if p_eff < -35.0:
            p_eff = -35.0
        elif p_eff > 30.0:
            p_eff = 30.0
        vp1 = params4[3, 1] + params4[4, 1] * p_eff
        vp2 = params4[3, 2] + params4[4, 2] * p_eff
        vp3 = params4[3, 3] + params4[4, 3] * p_eff
        if tone_i > 1e-4 and has_act:
            omt = 1.0 - tone_i
            vt1 = vp1 * omt + act_row[1] * tone_i
            vt2 = vp2 * omt + act_row[2] * tone_i
            vt3 = vp3 * omt + act_row[3] * tone_i
            kmul = 1.0 + 10.0 * tone_i
            u_g *= (1.0 - 0.85 * tone_i)
        else:
            vt1 = vp1; vt2 = vp2; vt3 = vp3
            kmul = 1.0
        d2r = math.pi / 180.0
        dv1 = (v[1] - vt1) * d2r
        dv2 = (v[2] - vt2) * d2r
        dv3 = (v[3] - vt3) * d2r
        u_el = 0.5 * kmul * (params4[5, 1] * dv1 * dv1 + params4[5, 2] * dv2 * dv2 + params4[5, 3] * dv3 * dv3)

        u_th = 0.0
        t_ry = env_p[1]; t_rz = env_p[2]; t_sl = env_p[3]
        for k in range(1, 4):
            dy = t_ry - pts[k, 1]
            if dy < 0.0:
                dy = 0.0
            pen = t_rz + dy * t_sl + params4[6, k] - pts[k, 2]
            if pen > 0.0:
                u_th += 0.5 * 9.0e4 * pen * pen

        u_bed = 0.0
        if env_p[4] > 0.5 and tone_i < 0.75:
            # Smooth tone fade-in once voluntary playing tone relaxes (no discontinuous jump at 0.85)
            u_t = (tone_i - 0.15) / 0.60
            if u_t < 0.0:
                u_t = 0.0
            elif u_t > 1.0:
                u_t = 1.0
            g_tone = 1.0 - (u_t * u_t * (3.0 - 2.0 * u_t))
            bed_y = env_p[5]; bed_lo = env_p[6]; bed_hi = env_p[7]
            for k in range(1, 4):
                pz = pts[k, 2]
                # C1 smooth vertical window strictly on the physical keybed front fascia
                # (ramps smoothly to 0 at white_top_z so fingers hovering ABOVE the keys never spasm!)
                if (bed_lo - 0.018) < pz < (bed_hi - 0.002):
                    ul = (pz - (bed_lo - 0.018)) / 0.014
                    if ul > 1.0:
                        ul = 1.0
                    wl = ul * ul * (3.0 - 2.0 * ul)
                    uh = ((bed_hi - 0.002) - pz) / 0.014
                    if uh > 1.0:
                        uh = 1.0
                    wh = uh * uh * (3.0 - 2.0 * uh)
                    wz = wl * wh * g_tone
                    if wz > 1e-4:
                        over_y = pts[k, 1] - (bed_y - 0.008)
                        if over_y > -0.008:
                            z = over_y / 0.004
                            if z < -40.0:
                                z = -40.0
                            elif z > 40.0:
                                z = 40.0
                            sb = 0.004 * math.log1p(math.exp(z))
                            u_bed += 0.5 * 1.4e4 * wz * sb * sb
        return u_g + u_el + u_th + u_bed

    @_njit(cache=True, nogil=True)
    def _solve_digit_gravity_nb(
        n, dt, palm_Rs, palm_ts, acc, pitches, tone, has_act, act_d,
        params4, env_p, omega_n, zeta_damp, f_geo, f_vec, f_art,
    ):
        lo = params4[0]; hi = params4[1]; rest_v = params4[2]; offs = params4[6]
        t_ry = env_p[1]; t_rz = env_p[2]; t_sl = env_p[3]

        m0 = np.empty((3, 4), dtype=np.float64)
        m1 = np.empty((3, 4), dtype=np.float64)
        m2 = np.empty((3, 4), dtype=np.float64)
        pts = np.empty((4, 3), dtype=np.float64)
        cms = np.empty((3, 3), dtype=np.float64)
        g_eff = np.empty(3, dtype=np.float64)
        v_eq = np.empty((n, 4), dtype=np.float64)
        cur = np.empty(4, dtype=np.float64)
        cand = np.empty(4, dtype=np.float64)
        grad = np.empty(3, dtype=np.float64)
        hess = np.empty(3, dtype=np.float64)
        step = np.empty(3, dtype=np.float64)

        for j in range(4):
            v = act_d[0, j] if (has_act and tone[0] > 0.5) else rest_v[j]
            if v < lo[j]:
                v = lo[j]
            elif v > hi[j]:
                v = hi[j]
            cur[j] = v

        eps_deg = 0.25
        for i in range(n):
            g_eff[0] = -0.42 * acc[i, 0]
            g_eff[1] = -0.42 * acc[i, 1]
            g_eff[2] = -9.81 - 0.42 * acc[i, 2]
            pR = palm_Rs[i]; pt = palm_ts[i]
            pit_i = pitches[i]; t_i = tone[i]
            act_row = act_d[i] if has_act else rest_v
            cur[0] = rest_v[0] * (1.0 - t_i) + act_row[0] * t_i

            for _it in range(5):
                e0 = _gf_energy(cur, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                for m_idx in range(3):
                    j = m_idx + 1
                    vp = cur[j] + eps_deg
                    if vp > hi[j]:
                        vp = hi[j]
                    vm = cur[j] - eps_deg
                    if vm < lo[j]:
                        vm = lo[j]
                    hp = vp - cur[j]
                    hm = cur[j] - vm
                    grad[m_idx] = 0.0
                    hess[m_idx] = 0.0
                    for c_j in range(4):
                        cand[c_j] = cur[c_j]
                    if hp > 1e-4 and hm > 1e-4:
                        cand[j] = vp
                        ep = _gf_energy(cand, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                        params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                        cand[j] = vm
                        em = _gf_energy(cand, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                        params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                        hs = hp + hm
                        grad[m_idx] = (ep - em) / hs
                        hv = (ep - 2.0 * e0 + em) / (0.25 * hs * hs)
                        hess[m_idx] = hv if hv > 1e-5 else 1e-5
                    elif hp > 1e-4:
                        cand[j] = vp
                        ep = _gf_energy(cand, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                        params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                        gv = (ep - e0) / hp
                        grad[m_idx] = gv
                        hv = abs(gv) / 4.0
                        hess[m_idx] = hv if hv > 1e-4 else 1e-4
                    elif hm > 1e-4:
                        cand[j] = vm
                        em = _gf_energy(cand, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                        params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                        gv = (e0 - em) / hm
                        grad[m_idx] = gv
                        hv = abs(gv) / 4.0
                        hess[m_idx] = hv if hv > 1e-4 else 1e-4
                max_st = 0.0
                for m_idx in range(3):
                    sv = -grad[m_idx] / (hess[m_idx] + 1e-4)
                    if sv < -6.0:
                        sv = -6.0
                    elif sv > 6.0:
                        sv = 6.0
                    step[m_idx] = sv
                    if abs(sv) > max_st:
                        max_st = abs(sv)
                cand[0] = cur[0]
                for scale_s in (1.0, 0.4):
                    for m_idx in range(3):
                        j = m_idx + 1
                        v = cur[j] + scale_s * step[m_idx]
                        if v < lo[j]:
                            v = lo[j]
                        elif v > hi[j]:
                            v = hi[j]
                        cand[j] = v
                    ec = _gf_energy(cand, pR, pt, g_eff, pit_i, t_i, has_act, act_row,
                                    params4, env_p, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                    if ec <= e0 + 1e-9:
                        for c_j in range(4):
                            cur[c_j] = cand[c_j]
                        break
                if max_st < 0.04:
                    break
            for c_j in range(4):
                v_eq[i, c_j] = cur[c_j]

        v_dyn = np.empty((n, 4), dtype=np.float64)
        y_st = np.empty(4, dtype=np.float64)
        yd_st = np.zeros(4, dtype=np.float64)
        for j in range(4):
            y_st[j] = v_eq[0, j]
        sub = int(math.ceil(dt / 0.004))
        if sub < 1:
            sub = 1
        h_sub = dt / sub
        for i in range(n):
            pR = palm_Rs[i]; pt = palm_ts[i]
            for _s in range(sub):
                for j in range(4):
                    w_j = omega_n[j]
                    ydd = (w_j * w_j) * (v_eq[i, j] - y_st[j]) - 2.0 * zeta_damp[j] * w_j * yd_st[j]
                    yd_st[j] += ydd * h_sub
                    yn = y_st[j] + yd_st[j] * h_sub
                    if yn < lo[j]:
                        yn = lo[j]
                    elif yn > hi[j]:
                        yn = hi[j]
                    y_st[j] = yn
            _gf_kin_pts(y_st[0], y_st[1], y_st[2], y_st[3], pR, pt, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
            worst_pen = -1e9
            for k in range(1, 4):
                dy = t_ry - pts[k, 1]
                if dy < 0.0:
                    dy = 0.0
                pen = t_rz + dy * t_sl + offs[k] - pts[k, 2]
                if pen > worst_pen:
                    worst_pen = pen
            if worst_pen > 0.0005:
                ok_al = False
                for al_i in range(4):
                    alpha = 0.25 * (al_i + 1)
                    oma = 1.0 - alpha
                    for j in range(4):
                        cand[j] = y_st[j] * oma + v_eq[i, j] * alpha
                    _gf_kin_pts(cand[0], cand[1], cand[2], cand[3], pR, pt, f_geo, f_vec, f_art, m0, m1, m2, pts, cms)
                    wp2 = -1e9
                    for k in range(1, 4):
                        dy = t_ry - pts[k, 1]
                        if dy < 0.0:
                            dy = 0.0
                        pen = t_rz + dy * t_sl + offs[k] - pts[k, 2]
                        if pen > wp2:
                            wp2 = pen
                    if wp2 <= 0.0005:
                        for j in range(4):
                            y_st[j] = cand[j]
                        ok_al = True
                        break
                if not ok_al:
                    for j in range(4):
                        y_st[j] = v_eq[i, j]
                for j in range(4):
                    yd_st[j] *= 0.5
            for j in range(4):
                v_dyn[i, j] = y_st[j]
        return v_dyn


def solve_gravity_sequence(rig, hand, times, wrist_vecs, pitches, rest_vals,
                           thigh_ref_y, thigh_ref_z, thigh_slope_rise,
                           active_tone=None, active_vals=None, keybed=None,
                           rest_skin_offsets=None):
    """Solve continuous 2nd-order gravity-torque + tenodesis + unilateral-thigh-support trajectories.

    Parameters
    ----------
    rig : Rig
    hand : 'L' or 'R'
    times : (N,) monotonic float timestamps (s)
    wrist_vecs : (N, 5) world (x, y, z, yaw, roll)
    pitches : (N,) palm pitch (deg) matching arm.pose
    rest_vals : {digit: (4,)} fitted resting finger joint angles on the thigh (deg)
    thigh_ref_y, thigh_ref_z : reference point on the fitted resting thigh plane (m)
    thigh_slope_rise : tan(thigh_slope) >= 0 (thigh rises by this per metre moved backward in -Y)
    active_tone : optional (N,) array in [0, 1] weighting voluntary playing muscle tone toward ``active_vals``
                  (1 = fully active playing pose, 0 = completely relaxed gravity/tenodesis drape)
    active_vals : optional {digit: (4,)} or {digit: (N, 4)} active muscle target when ``active_tone > 0``
    keybed : optional dict(front_y, bottom_z, top_z) for smooth closing keybed-edge avoidance
    rest_skin_offsets : optional {digit: (4,)} per-joint vertical skin thickness offset (m) measured at rest
                        so thigh support matches the exact fitted ``lap_pose`` with 0.0 mm gap and 0.0 mm clip.

    Returns
    -------
    {digit: (N, 4)} float32 joint-angle curves (deg).
    """
    from .pose import PoseSolver

    times = np.asarray(times, dtype=float)
    n = len(times)
    if n == 0:
        return {d: np.zeros((0, 4), dtype=FLOAT) for d in DIGITS}
    dt = float(np.median(np.diff(times))) if n > 1 else 1. / 120.
    wrist_vecs = np.asarray(wrist_vecs, dtype=float)
    pitches = np.asarray(pitches, dtype=float)
    tone = np.zeros(n, dtype=float) if active_tone is None else np.clip(np.asarray(active_tone, dtype=float), 0.0, 1.0)

    # Smooth wrist acceleration a_wrist(t) for inertial follow-through in g_eff(t)
    pos_s = _gauss1d(wrist_vecs[:, :3], dt, 0.045)
    vel = np.gradient(pos_s, dt, axis=0) if n > 2 else np.zeros_like(pos_s)
    acc = np.gradient(vel, dt, axis=0) if n > 2 else np.zeros_like(pos_s)
    acc = np.clip(_gauss1d(acc, dt, 0.045), -ACC_CLAMP, ACC_CLAMP)

    arm = rig.arms[hand]
    solver = PoseSolver(rig, hand)

    # Precompute palm world matrices across the time grid
    palms = [solver.palm(wrist_vecs[i, :3].astype(FLOAT), float(wrist_vecs[i, 3]),
                         float(wrist_vecs[i, 4]), float(pitches[i])) for i in range(n)]

    # Measure exact reference thigh clearance of each joint/tip in the fitted lap rest pose so the
    # unilateral thigh plane matches the real ray-cast thigh surface to 0.0 mm at rest!
    tip_lens = {d: _measure_tip_length(rig, hand, d) for d in DIGITS}
    rest_v = {d: np.asarray(rest_vals[d], dtype=float) for d in DIGITS}

    def thigh_z_at(y):
        return float(thigh_ref_z) + max(0.0, float(thigh_ref_y) - float(y)) * max(0.0, float(thigh_slope_rise))

    # Calibrate per-digit joint-to-thigh height offsets at the fitted lap pose (index 0 for intro or -1 for outro)
    # Using the lower-z endpoint (the actual resting pose on the thigh).
    ref_idx = 0 if wrist_vecs[0, 2] <= wrist_vecs[-1, 2] else (n - 1)
    joint_floor_offset = {}
    for d in DIGITS:
        if rest_skin_offsets is not None and d in rest_skin_offsets:
            joint_floor_offset[d] = np.asarray(rest_skin_offsets[d], dtype=float)
        else:
            pts0, _ = _finger_kinematics(rig.fingers[hand][d], palms[ref_idx], rest_v[d], tip_lens[d])
            offs = np.array([pts0[k, 2] - thigh_z_at(pts0[k, 1]) for k in range(4)], dtype=float)
            joint_floor_offset[d] = offs

    # Scale gravitational torque uniformly by finger scale (~0.065 m typical total finger length)
    # so JOINT_STIFFNESS stays model-agnostic across different character heights.
    bed_y = float(keybed['front_y']) if keybed is not None else None
    bed_lo = float(keybed['bottom_z']) if keybed is not None else None
    bed_hi = float(keybed['top_z']) if keybed is not None else None

    out = {}
    eps_deg = 0.25
    deg2rad = math.pi / 180.0
    if _njit is not None:
        palm_Rs = np.ascontiguousarray(np.array([p[:3, :3] for p in palms], dtype=np.float64))
        palm_ts = np.ascontiguousarray(np.array([p[:3, 3] for p in palms], dtype=np.float64))
        acc_c = np.ascontiguousarray(acc, dtype=np.float64)
        pits_c = np.ascontiguousarray(pitches, dtype=np.float64)
        tone_c = np.ascontiguousarray(tone, dtype=np.float64)
        has_bed = bed_y is not None
        by_v = float(bed_y) if has_bed else 0.0
        blo_v = float(bed_lo) if has_bed else 0.0
        bhi_v = float(bed_hi) if has_bed else 0.0
        tslope = max(0.0, float(thigh_slope_rise))

    for d in DIGITS:
        finger = rig.fingers[hand][d]
        lo = finger.lower.astype(float).copy()
        lo[2:] = np.minimum(lo[2:], 0.0)    # relaxed fingers have no playing-only 14 deg DIP hook floor
        hi = finger.upper.astype(float).copy()
        # Keep passive drape anatomically graceful (never clenching into a tight joint-limit fist)
        if d != 1:
            lo[1] = max(lo[1], -38.0)
            hi[2] = min(hi[2], 52.0)
            hi[3] = min(hi[3], 34.0)
        else:
            # Keep passive/outro thumb beside index rather than folding inward into a curled d2 during keybed avoidance
            lo[1] = max(lo[1], -9.0)
            hi[2] = min(hi[2], 18.0)
            hi[3] = min(hi[3], 14.0)

        tlen = tip_lens[d]
        offs = joint_floor_offset[d]
        k_stiff = JOINT_STIFFNESS[d]
        cas = PASSIVE_CASCADE[d]
        teno = TENODESIS_GAIN[d]

        # Measure this finger's length to keep torque-to-stiffness ratio invariant to avatar scale
        lms0 = finger.local_matrices(np.zeros(4, dtype=FLOAT))
        l_tot = (float(np.linalg.norm(lms0[1][:3, 3] - lms0[0][:3, 3]))
                 + float(np.linalg.norm(lms0[2][:3, 3] - lms0[1][:3, 3])) + tlen)
        g_scale = 0.072 / max(l_tot, 0.03)

        # Optional per-frame active target
        act_d = None
        if active_vals is not None and d in active_vals:
            av = np.asarray(active_vals[d], dtype=float)
            act_d = av if av.ndim == 2 else np.broadcast_to(av[None, :], (n, 4))

        if _njit is not None:
            row_f = finger.row
            jnames = row_f.get('child_joint_names', ('MCP', 'IP'))
            jart = row_f.get('joint_articulation', {})
            cz_l, ca_l, cs_l = [], [], []
            for j_ci in range(2):
                spec = jart.get(jnames[j_ci])
                if spec is None:
                    cz_l.append(np.array(row_f['base_child_euler'][j_ci], dtype=np.float64))
                    ca_l.append(0)
                    cs_l.append(float(row_f['sign']))
                else:
                    cz_l.append(np.array(spec['zero_euler'], dtype=np.float64))
                    ca_l.append(int(spec['axis']))
                    cs_l.append(float(spec['flexion_sign']))
            act_c = np.ascontiguousarray(act_d, dtype=np.float64) if act_d is not None else np.zeros((1, 4), dtype=np.float64)
            params4 = np.ascontiguousarray(np.vstack([lo, hi, rest_v[d], cas, teno, k_stiff, offs]), dtype=np.float64)
            env_p = np.array([g_scale, float(thigh_ref_y), float(thigh_ref_z), tslope,
                              1.0 if has_bed else 0.0, by_v, blo_v, bhi_v], dtype=np.float64)
            f_geo = np.ascontiguousarray(np.stack([finger.pre[:3, :4], finger.links[0][:3, :4], finger.links[1][:3, :4]], axis=0), dtype=np.float64)
            f_vec = np.ascontiguousarray(np.vstack([
                finger.root_loc, finger.root_scale, finger.child_loc[0], finger.child_loc[1],
                finger.child_scale[0], finger.child_scale[1],
                finger.neutral_matrix[0], finger.neutral_matrix[1], finger.neutral_matrix[2],
                finger.base, finger.normal, finger.lift,
            ]), dtype=np.float64)
            f_art = np.array([cz_l[0][0], cz_l[0][1], cz_l[0][2], cz_l[1][0], cz_l[1][1], cz_l[1][2],
                              float(ca_l[0]), float(ca_l[1]), cs_l[0], cs_l[1], float(tlen), float(finger.twist)], dtype=np.float64)
            v_dyn = _solve_digit_gravity_nb(
                n, float(dt), palm_Rs, palm_ts, acc_c, pits_c, tone_c, act_d is not None, act_c,
                params4, env_p,
                np.ascontiguousarray(OMEGA_N, dtype=np.float64), np.ascontiguousarray(ZETA_DAMP, dtype=np.float64),
                f_geo, f_vec, f_art,
            )
            if n > 8:
                sm = _gauss1d(v_dyn, dt, 0.020)
                k_pin = min(6, n // 4)
                if k_pin >= 2:
                    r = np.linspace(0.0, 1.0, k_pin + 1)[:, None]
                    r = r * r * r * (10.0 + r * (-15.0 + 6.0 * r))
                    sm[:k_pin + 1] = v_dyn[:k_pin + 1] * (1.0 - r) + sm[:k_pin + 1] * r
                    sm[-(k_pin + 1):] = v_dyn[-(k_pin + 1):] * (1.0 - r[::-1]) + sm[-(k_pin + 1):] * r[::-1]
                v_dyn = np.clip(sm, lo, hi)
            out[d] = v_dyn.astype(FLOAT)
            continue

        def energy(v_deg, palm_w, g_eff, pitch_deg, tone_i, act_i):
            pts, cms = _finger_kinematics(finger, palm_w, v_deg, tlen)
            # 1. Exact 3D gravitational potential energy (scaled to dimensionless torque units)
            u_g = -float(np.sum(PHALANX_MASS * (cms @ g_eff))) * g_scale
            # 2. Passive tendon tone + wrist tenodesis target (continuous function of palm pitch)
            #    Blends smoothly from rest_v sideways angle + cascade + tenodesis
            p_eff = float(np.clip(pitch_deg, -35.0, 30.0))
            v_pass = rest_v[d].copy()
            v_pass[1:] = cas[1:] + teno[1:] * p_eff
            # Blend passive target with voluntary active playing target when tone_i > 0
            if tone_i > 1e-4 and act_i is not None:
                v_tgt = v_pass * (1.0 - tone_i) + act_i * tone_i
                k_eff = k_stiff * (1.0 + 10.0 * tone_i)
                u_g *= (1.0 - 0.85 * tone_i)
            else:
                v_tgt = v_pass
                k_eff = k_stiff
            dv_rad = (v_deg[1:] - v_tgt[1:]) * deg2rad
            u_el = 0.5 * float(np.sum(k_eff[1:] * dv_rad * dv_rad))
            # 3. Exact C1 unilateral thigh-surface support potential: strictly zero force above thigh
            #    (so resting fingers never bounce upward at pen=0), quadratic upward normal reaction on contact.
            u_th = 0.0
            for k in (1, 2, 3):
                z_floor = thigh_z_at(pts[k, 1]) + offs[k]
                pen = z_floor - pts[k, 2]
                if pen > 0.0:
                    u_th += 0.5 * THIGH_CONTACT_K * pen * pen
            # 4. Optional smooth keybed-lip repulsion strictly on physical front fascia (< white_top_z)
            u_bed = 0.0
            if bed_y is not None and tone_i < 0.75:
                u_t = min(1.0, max(0.0, (tone_i - 0.15) / 0.60))
                g_tone = 1.0 - (u_t * u_t * (3.0 - 2.0 * u_t))
                for k in (1, 2, 3):
                    pz = float(pts[k, 2])
                    if (bed_lo - 0.018) < pz < (bed_hi - 0.002):
                        ul = min(1.0, (pz - (bed_lo - 0.018)) / 0.014)
                        uh = min(1.0, ((bed_hi - 0.002) - pz) / 0.014)
                        wz = (ul * ul * (3.0 - 2.0 * ul)) * (uh * uh * (3.0 - 2.0 * uh)) * g_tone
                        if wz > 1e-4:
                            over_y = pts[k, 1] - (bed_y - KEYBED_MARGIN)
                            if over_y > -0.008:
                                sb = _smooth_relu(over_y, 0.004)
                                u_bed += 0.5 * KEYBED_REPEL_K * wz * sb * sb
            return u_g + u_el + u_th + u_bed

        # Step 1: Compute continuous quasi-static equilibrium curve v_eq(t) (warm-started frame to frame)
        v_eq = np.empty((n, 4), dtype=float)
        cur = (act_d[0].copy() if (act_d is not None and tone[0] > 0.5) else rest_v[d].copy())
        cur = np.clip(cur, lo, hi)

        for i in range(n):
            g_eff = np.array([0.0, 0.0, -G_ACCEL], dtype=float) - INERTIA_SHARE * acc[i]
            palm_w = palms[i]
            pit_i = pitches[i]
            t_i = tone[i]
            a_i = None if act_d is None else act_d[i]
            # Keep sideways swing smooth between rest_v[0] and active[0]
            cur[0] = rest_v[d][0] * (1.0 - t_i) + (a_i[0] if a_i is not None else rest_v[d][0]) * t_i
            # Fast coordinate-wise / damped Newton minimization on joints (1, 2, 3)
            for _ in range(5):
                e0 = energy(cur, palm_w, g_eff, pit_i, t_i, a_i)
                grad = np.zeros(3, dtype=float)
                hess = np.zeros(3, dtype=float)
                for m_idx, j in enumerate((1, 2, 3)):
                    vp = cur.copy(); vp[j] = min(hi[j], cur[j] + eps_deg)
                    vm = cur.copy(); vm[j] = max(lo[j], cur[j] - eps_deg)
                    h_p = vp[j] - cur[j]
                    h_m = cur[j] - vm[j]
                    if h_p > 1e-4 and h_m > 1e-4:
                        ep = energy(vp, palm_w, g_eff, pit_i, t_i, a_i)
                        em = energy(vm, palm_w, g_eff, pit_i, t_i, a_i)
                        grad[m_idx] = (ep - em) / (h_p + h_m)
                        hess[m_idx] = max(1e-5, (ep - 2.0 * e0 + em) / (0.25 * (h_p + h_m) ** 2))
                    elif h_p > 1e-4:
                        ep = energy(vp, palm_w, g_eff, pit_i, t_i, a_i)
                        grad[m_idx] = (ep - e0) / h_p
                        hess[m_idx] = max(1e-4, abs(grad[m_idx]) / 4.0)
                    elif h_m > 1e-4:
                        em = energy(vm, palm_w, g_eff, pit_i, t_i, a_i)
                        grad[m_idx] = (e0 - em) / h_m
                        hess[m_idx] = max(1e-4, abs(grad[m_idx]) / 4.0)
                step = np.clip(-grad / (hess + 1e-4), -6.0, 6.0)
                cand = cur.copy()
                cand[1:] = np.clip(cur[1:] + step, lo[1:], hi[1:])
                if energy(cand, palm_w, g_eff, pit_i, t_i, a_i) <= e0 + 1e-9:
                    cur = cand
                else:
                    cand[1:] = np.clip(cur[1:] + 0.4 * step, lo[1:], hi[1:])
                    if energy(cand, palm_w, g_eff, pit_i, t_i, a_i) <= e0 + 1e-9:
                        cur = cand
                if float(np.abs(step).max()) < 0.04:
                    break
            v_eq[i] = cur

        # Step 2: Integrate 2nd-order viscoelastic muscle-tendon ODE along time for silky organic motion curves
        # with authentic proximal-to-distal follow-through (MCP leads -> PIP -> DIP trails).
        v_dyn = np.empty_like(v_eq)
        y_st = v_eq[0].copy()
        yd_st = np.zeros(4, dtype=float)
        sub = max(1, int(math.ceil(dt / 0.004)))
        h_sub = dt / sub
        for i in range(n):
            tgt = v_eq[i]
            for _ in range(sub):
                ydd = (OMEGA_N ** 2) * (tgt - y_st) - 2.0 * ZETA_DAMP * OMEGA_N * yd_st
                yd_st = yd_st + ydd * h_sub
                y_st = np.clip(y_st + yd_st * h_sub, lo, hi)
            # Unilateral safety clamp against thigh surface: dynamic overshoot must never dip into thigh!
            pts_i, _ = _finger_kinematics(finger, palms[i], y_st, tlen)
            worst_pen = max(thigh_z_at(pts_i[k, 1]) + offs[k] - pts_i[k, 2] for k in (1, 2, 3))
            if worst_pen > 0.0005:
                # Blend smoothly toward thigh-safe v_eq[i] (which already satisfies unilateral support)
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    yt = y_st * (1.0 - alpha) + tgt * alpha
                    pt, _ = _finger_kinematics(finger, palms[i], yt, tlen)
                    if max(thigh_z_at(pt[k, 1]) + offs[k] - pt[k, 2] for k in (1, 2, 3)) <= 0.0005:
                        y_st = yt
                        break
                else:
                    y_st = tgt.copy()
                yd_st *= 0.5
            v_dyn[i] = y_st

        # Light C2 polish while preserving exact endpoints (e.g., exact rest pose on thigh!)
        if n > 8:
            sm = _gauss1d(v_dyn, dt, 0.020)
            k_pin = min(6, n // 4)
            if k_pin >= 2:
                r = np.linspace(0.0, 1.0, k_pin + 1)[:, None]
                r = r * r * r * (10.0 + r * (-15.0 + 6.0 * r))
                sm[:k_pin + 1] = v_dyn[:k_pin + 1] * (1.0 - r) + sm[:k_pin + 1] * r
                sm[-(k_pin + 1):] = v_dyn[-(k_pin + 1):] * (1.0 - r[::-1]) + sm[-(k_pin + 1):] * r[::-1]
            v_dyn = np.clip(sm, lo, hi)
        out[d] = v_dyn.astype(FLOAT)
    return out
