"""Numba-compiled 6-DOF palm + 5-finger kinematics, Boltzmann smooth-support contact, and fast solvers.

All kernels operate in float64 for clean Jacobian conditioning and match `kinematics.Rig` to < 1e-5 m.
"""
import math
import numpy as np
from numba import njit

from .config import PAD_SMOOTH_TAU, THUMB_CMC_TWIST_CAP_DEG, THUMB_CMC_TWIST_RATIO


@njit(cache=True, nogil=True)
def _q_mul_t(w1, x1, y1, z1, w2, x2, y2, z2):
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


@njit(cache=True, nogil=True)
def _q_axis_t(ax, ay, az, deg):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    inv = 1.0 / n if n > 1e-12 else 0.0
    half = math.radians(deg) * 0.5
    s = math.sin(half) * inv
    return math.cos(half), ax * s, ay * s, az * s


@njit(cache=True, nogil=True)
def _q_mul(a, b):
    out = np.empty(4, dtype=np.float64)
    w, x, y, z = _q_mul_t(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])
    out[0] = w; out[1] = x; out[2] = y; out[3] = z
    return out


@njit(cache=True, nogil=True)
def _q_axis(ax, ay, az, deg):
    out = np.empty(4, dtype=np.float64)
    w, x, y, z = _q_axis_t(ax, ay, az, deg)
    out[0] = w; out[1] = x; out[2] = y; out[3] = z
    return out


@njit(cache=True, nogil=True)
def _q_mat3_into(R, w0, x0, y0, z0):
    n = math.sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0)
    inv = 1.0 / n if n > 1e-12 else 1.0
    w, x, y, z = w0 * inv, x0 * inv, y0 * inv, z0 * inv
    R[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[0, 1] = 2.0 * (x * y - z * w)
    R[0, 2] = 2.0 * (x * z + y * w)
    R[1, 0] = 2.0 * (x * y + z * w)
    R[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[1, 2] = 2.0 * (y * z - x * w)
    R[2, 0] = 2.0 * (x * z - y * w)
    R[2, 1] = 2.0 * (y * z + x * w)
    R[2, 2] = 1.0 - 2.0 * (x * x + y * y)


@njit(cache=True, nogil=True)
def _q_mat3(q):
    R = np.empty((3, 3), dtype=np.float64)
    _q_mat3_into(R, q[0], q[1], q[2], q[3])
    return R


@njit(cache=True, nogil=True)
def _axis_mat3_s(ax, ay, az, rad):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12 or abs(rad) < 1e-12:
        return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / n
    x, y, z = ax * inv, ay * inv, az * inv
    c = math.cos(rad)
    s = math.sin(rad)
    t = 1.0 - c
    return (
        t * x * x + c, t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c, t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c,
    )


@njit(cache=True, nogil=True)
def _euler_xyz_s(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz,
        cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx,
        -sy, cy * sx, cx * cy,
    )


@njit(cache=True, nogil=True)
def _mul33_s(a00, a01, a02, a10, a11, a12, a20, a21, a22,
             b00, b01, b02, b10, b11, b12, b20, b21, b22):
    return (
        a00 * b00 + a01 * b10 + a02 * b20,
        a00 * b01 + a01 * b11 + a02 * b21,
        a00 * b02 + a01 * b12 + a02 * b22,
        a10 * b00 + a11 * b10 + a12 * b20,
        a10 * b01 + a11 * b11 + a12 * b21,
        a10 * b02 + a11 * b12 + a12 * b22,
        a20 * b00 + a21 * b10 + a22 * b20,
        a20 * b01 + a21 * b11 + a22 * b21,
        a20 * b02 + a21 * b12 + a22 * b22,
    )


@njit(cache=True, nogil=True)
def _affine_pre_into(out, P, loc, r00, r01, r02, r10, r11, r12, r20, r21, r22, sc):
    """Compute `out = P @ compose4(loc, R, sc)` for affine 4x4 `P` with zero heap allocs."""
    sx, sy, sz = sc[0], sc[1], sc[2]
    lx, ly, lz = loc[0], loc[1], loc[2]
    c00 = r00 * sx; c01 = r01 * sy; c02 = r02 * sz
    c10 = r10 * sx; c11 = r11 * sy; c12 = r12 * sz
    c20 = r20 * sx; c21 = r21 * sy; c22 = r22 * sz
    for r in range(3):
        p0, p1, p2, p3 = P[r, 0], P[r, 1], P[r, 2], P[r, 3]
        out[r, 0] = p0 * c00 + p1 * c10 + p2 * c20
        out[r, 1] = p0 * c01 + p1 * c11 + p2 * c21
        out[r, 2] = p0 * c02 + p1 * c12 + p2 * c22
        out[r, 3] = p0 * lx + p1 * ly + p2 * lz + p3
    out[3, 0] = 0.0; out[3, 1] = 0.0; out[3, 2] = 0.0; out[3, 3] = 1.0


@njit(cache=True, nogil=True)
def _affine_chain_into(out, A, L, loc, r00, r01, r02, r10, r11, r12, r20, r21, r22, sc):
    """Compute `out = A @ L @ compose4(loc, R, sc)` for affine 4x4 `A, L` with zero heap allocs."""
    sx, sy, sz = sc[0], sc[1], sc[2]
    lx, ly, lz = loc[0], loc[1], loc[2]
    c00 = r00 * sx; c01 = r01 * sy; c02 = r02 * sz
    c10 = r10 * sx; c11 = r11 * sy; c12 = r12 * sz
    c20 = r20 * sx; c21 = r21 * sy; c22 = r22 * sz
    # First T = L @ C (3x4 in registers)
    l00, l01, l02, l03 = L[0, 0], L[0, 1], L[0, 2], L[0, 3]
    l10, l11, l12, l13 = L[1, 0], L[1, 1], L[1, 2], L[1, 3]
    l20, l21, l22, l23 = L[2, 0], L[2, 1], L[2, 2], L[2, 3]
    t00 = l00 * c00 + l01 * c10 + l02 * c20
    t01 = l00 * c01 + l01 * c11 + l02 * c21
    t02 = l00 * c02 + l01 * c12 + l02 * c22
    t03 = l00 * lx  + l01 * ly  + l02 * lz  + l03
    t10 = l10 * c00 + l11 * c10 + l12 * c20
    t11 = l10 * c01 + l11 * c11 + l12 * c21
    t12 = l10 * c02 + l11 * c12 + l12 * c22
    t13 = l10 * lx  + l11 * ly  + l12 * lz  + l13
    t20 = l20 * c00 + l21 * c10 + l22 * c20
    t21 = l20 * c01 + l21 * c11 + l22 * c21
    t22 = l20 * c02 + l21 * c12 + l22 * c22
    t23 = l20 * lx  + l21 * ly  + l22 * lz  + l23
    for r in range(3):
        a0, a1, a2, a3 = A[r, 0], A[r, 1], A[r, 2], A[r, 3]
        out[r, 0] = a0 * t00 + a1 * t10 + a2 * t20
        out[r, 1] = a0 * t01 + a1 * t11 + a2 * t21
        out[r, 2] = a0 * t02 + a1 * t12 + a2 * t22
        out[r, 3] = a0 * t03 + a1 * t13 + a2 * t23 + a3
    out[3, 0] = 0.0; out[3, 1] = 0.0; out[3, 2] = 0.0; out[3, 3] = 1.0


@njit(cache=True, nogil=True)
def _axis_mat3(ax, ay, az, rad):
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _axis_mat3_s(ax, ay, az, rad)
    R = np.empty((3, 3), dtype=np.float64)
    R[0, 0] = r00; R[0, 1] = r01; R[0, 2] = r02
    R[1, 0] = r10; R[1, 1] = r11; R[1, 2] = r12
    R[2, 0] = r20; R[2, 1] = r21; R[2, 2] = r22
    return R


@njit(cache=True, nogil=True)
def _euler_xyz_mat3(rx, ry, rz):
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _euler_xyz_s(rx, ry, rz)
    R = np.empty((3, 3), dtype=np.float64)
    R[0, 0] = r00; R[0, 1] = r01; R[0, 2] = r02
    R[1, 0] = r10; R[1, 1] = r11; R[1, 2] = r12
    R[2, 0] = r20; R[2, 1] = r21; R[2, 2] = r22
    return R


@njit(cache=True, nogil=True)
def _compose4(loc, R, scale):
    M = np.zeros((4, 4), dtype=np.float64)
    for r in range(3):
        M[r, 0] = R[r, 0] * scale[0]
        M[r, 1] = R[r, 1] * scale[1]
        M[r, 2] = R[r, 2] * scale[2]
        M[r, 3] = loc[r]
    M[3, 3] = 1.0
    return M


@njit(cache=True, nogil=True)
def palm_rot3_into(out_R, yaw_deg, pitch_deg, roll_deg, palm_bake, palm_axis, palm_forward, palm_scale):
    """Zero-alloc exact 3x3 world wrist linear transform (rotation * wrist_scale) matching `Arm.pose`."""
    wp, xp, yp, zp = _q_axis_t(palm_axis[0], palm_axis[1], palm_axis[2], pitch_deg)
    w1, x1, y1, z1 = _q_mul_t(wp, xp, yp, zp, palm_bake[0], palm_bake[1], palm_bake[2], palm_bake[3])
    wr, xr, yr, zr = _q_axis_t(palm_forward[0], palm_forward[1], palm_forward[2], roll_deg)
    w2, x2, y2, z2 = _q_mul_t(wr, xr, yr, zr, w1, x1, y1, z1)
    wy, xy, yy, zy = _q_axis_t(0.0, 0.0, 1.0, yaw_deg)
    w3, x3, y3, z3 = _q_mul_t(wy, xy, yy, zy, w2, x2, y2, z2)
    _q_mat3_into(out_R, w3, x3, y3, z3)
    sx, sy, sz = palm_scale[0], palm_scale[1], palm_scale[2]
    for r in range(3):
        out_R[r, 0] *= sx
        out_R[r, 1] *= sy
        out_R[r, 2] *= sz


@njit(cache=True, nogil=True)
def palm_rot3(yaw_deg, pitch_deg, roll_deg, palm_bake, palm_axis, palm_forward, palm_scale):
    """Exact 3x3 world wrist linear transform (rotation * wrist_scale) matching `Arm.pose` to 0.000 mm."""
    R = np.empty((3, 3), dtype=np.float64)
    palm_rot3_into(R, yaw_deg, pitch_deg, roll_deg, palm_bake, palm_axis, palm_forward, palm_scale)
    return R


@njit(cache=True, nogil=True)
def finger_child_m2_into(m2, m1, di, ip, links, child_loc, child_scale, child_zero, child_axis, child_sign):
    """Zero-alloc update of distal bone `m2` given cached `m1` (for `q3`/DIP perturbations)."""
    e10, e11, e12 = child_zero[di, 1, 0], child_zero[di, 1, 1], child_zero[di, 1, 2]
    d1 = child_sign[di, 1] * math.radians(ip)
    a1 = child_axis[di, 1]
    if a1 == 0:
        e10 += d1
    elif a1 == 1:
        e11 += d1
    else:
        e12 += d1
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _euler_xyz_s(e10, e11, e12)
    _affine_chain_into(m2, m1, links[di, 1], child_loc[di, 1],
                       r00, r01, r02, r10, r11, r12, r20, r21, r22, child_scale[di, 1])


@njit(cache=True, nogil=True)
def finger_child_m1_m2_into(m1, m2, m0, di, mcp, ip, links, child_loc, child_scale, child_zero, child_axis, child_sign):
    """Zero-alloc update of middle+distal bones `(m1, m2)` given cached `m0` (for `q2`/PIP perturbations)."""
    e00, e01, e02 = child_zero[di, 0, 0], child_zero[di, 0, 1], child_zero[di, 0, 2]
    d0 = child_sign[di, 0] * math.radians(mcp)
    a0 = child_axis[di, 0]
    if a0 == 0:
        e00 += d0
    elif a0 == 1:
        e01 += d0
    else:
        e02 += d0
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _euler_xyz_s(e00, e01, e02)
    _affine_chain_into(m1, m0, links[di, 0], child_loc[di, 0],
                       r00, r01, r02, r10, r11, r12, r20, r21, r22, child_scale[di, 0])
    finger_child_m2_into(m2, m1, di, ip, links, child_loc, child_scale, child_zero, child_axis, child_sign)


@njit(cache=True, nogil=True)
def finger_local_mats_into(m0, m1, m2, di, lateral, lift, mcp, ip, use_thumb_twist,
                           pre, links, root_loc, root_scale, child_loc, child_scale,
                           neutral_mat, base_vec, normal_vec, lift_vec,
                           child_zero, child_axis, child_sign):
    """Zero-alloc register-level `(m0, m1, m2)` 4x4 bone matrices in wrist local frame for digit `di`."""
    l00, l01, l02, l10, l11, l12, l20, l21, l22 = _axis_mat3_s(
        lift_vec[di, 0], lift_vec[di, 1], lift_vec[di, 2], math.radians(lift)
    )
    b0, b1, b2 = base_vec[di, 0], base_vec[di, 1], base_vec[di, 2]
    ax0 = l00 * b0 + l01 * b1 + l02 * b2
    ax1 = l10 * b0 + l11 * b1 + l12 * b2
    ax2 = l20 * b0 + l21 * b1 + l22 * b2

    n00, n01, n02, n10, n11, n12, n20, n21, n22 = _axis_mat3_s(
        normal_vec[di, 0], normal_vec[di, 1], normal_vec[di, 2], math.radians(lateral)
    )
    bx = n00 * ax0 + n01 * ax1 + n02 * ax2
    by = n10 * ax0 + n11 * ax1 + n12 * ax2
    bz = n20 * ax0 + n21 * ax1 + n22 * ax2

    kx = b1 * bz - b2 * by
    ky = b2 * bx - b0 * bz
    kz = b0 * by - b1 * bx
    sine = math.sqrt(kx * kx + ky * ky + kz * kz)
    nm = neutral_mat[di]
    if sine < 1e-12:
        r00, r01, r02 = nm[0, 0], nm[0, 1], nm[0, 2]
        r10, r11, r12 = nm[1, 0], nm[1, 1], nm[1, 2]
        r20, r21, r22 = nm[2, 0], nm[2, 1], nm[2, 2]
    else:
        dot = b0 * bx + b1 * by + b2 * bz
        inv_s = 1.0 / sine
        a00, a01, a02, a10, a11, a12, a20, a21, a22 = _axis_mat3_s(
            kx * inv_s, ky * inv_s, kz * inv_s, math.atan2(sine, dot)
        )
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mul33_s(
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            nm[0, 0], nm[0, 1], nm[0, 2],
            nm[1, 0], nm[1, 1], nm[1, 2],
            nm[2, 0], nm[2, 1], nm[2, 2],
        )

    if use_thumb_twist and di == 0:
        raw_tw = THUMB_CMC_TWIST_RATIO * lateral
        tw_deg = THUMB_CMC_TWIST_CAP_DEG * math.tanh(raw_tw / THUMB_CMC_TWIST_CAP_DEG)
        if abs(tw_deg) > 1e-9:
            t00, t01, t02, t10, t11, t12, t20, t21, t22 = _axis_mat3_s(bx, by, bz, math.radians(tw_deg))
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mul33_s(
                t00, t01, t02, t10, t11, t12, t20, t21, t22,
                r00, r01, r02, r10, r11, r12, r20, r21, r22,
            )

    _affine_pre_into(m0, pre[di], root_loc[di],
                     r00, r01, r02, r10, r11, r12, r20, r21, r22, root_scale[di])
    finger_child_m1_m2_into(m1, m2, m0, di, mcp, ip, links, child_loc, child_scale, child_zero, child_axis, child_sign)


@njit(cache=True, nogil=True)
def finger_local_mats(di, lateral, lift, mcp, ip, use_thumb_twist,
                      pre, links, root_loc, root_scale, child_loc, child_scale,
                      neutral_mat, base_vec, normal_vec, lift_vec,
                      child_zero, child_axis, child_sign):
    """Return `(m0, m1, m2)` 4x4 bone matrices in wrist local frame for digit index `di` (0..4)."""
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    finger_local_mats_into(
        m0, m1, m2, di, lateral, lift, mcp, ip, use_thumb_twist,
        pre, links, root_loc, root_scale, child_loc, child_scale,
        neutral_mat, base_vec, normal_vec, lift_vec,
        child_zero, child_axis, child_sign,
    )
    return m0, m1, m2


@njit(cache=True, nogil=True)
def eval_skin_local_into(out_loc, di, m0, m1, m2, n_arr, w_arr, loc_arr, st_arr):
    """Zero-alloc wrist-local LBS skinning into `out_loc[:nv, 3]` (reusable across palm rotations)."""
    nv = n_arr[di]
    for v in range(nv):
        w0, w1, w2 = w_arr[di, v, 0], w_arr[di, v, 1], w_arr[di, v, 2]
        px = st_arr[di, v, 0]
        py = st_arr[di, v, 1]
        pz = st_arr[di, v, 2]
        if w0 > 0.0:
            lx, ly, lz = loc_arr[di, 0, v, 0], loc_arr[di, 0, v, 1], loc_arr[di, 0, v, 2]
            px += w0 * (m0[0, 0] * lx + m0[0, 1] * ly + m0[0, 2] * lz + m0[0, 3])
            py += w0 * (m0[1, 0] * lx + m0[1, 1] * ly + m0[1, 2] * lz + m0[1, 3])
            pz += w0 * (m0[2, 0] * lx + m0[2, 1] * ly + m0[2, 2] * lz + m0[2, 3])
        if w1 > 0.0:
            lx, ly, lz = loc_arr[di, 1, v, 0], loc_arr[di, 1, v, 1], loc_arr[di, 1, v, 2]
            px += w1 * (m1[0, 0] * lx + m1[0, 1] * ly + m1[0, 2] * lz + m1[0, 3])
            py += w1 * (m1[1, 0] * lx + m1[1, 1] * ly + m1[1, 2] * lz + m1[1, 3])
            pz += w1 * (m1[2, 0] * lx + m1[2, 1] * ly + m1[2, 2] * lz + m1[2, 3])
        if w2 > 0.0:
            lx, ly, lz = loc_arr[di, 2, v, 0], loc_arr[di, 2, v, 1], loc_arr[di, 2, v, 2]
            px += w2 * (m2[0, 0] * lx + m2[0, 1] * ly + m2[0, 2] * lz + m2[0, 3])
            py += w2 * (m2[1, 0] * lx + m2[1, 1] * ly + m2[1, 2] * lz + m2[1, 3])
            pz += w2 * (m2[2, 0] * lx + m2[2, 1] * ly + m2[2, 2] * lz + m2[2, 3])
        out_loc[v, 0] = px
        out_loc[v, 1] = py
        out_loc[v, 2] = pz
    return nv


@njit(cache=True, nogil=True)
def transform_pts_into(out_w, pts_loc, nv, R_palm, t_palm):
    """Zero-alloc world transform `out_w[:nv] = pts_loc[:nv] @ R_palm.T + t_palm`."""
    r00, r01, r02 = R_palm[0, 0], R_palm[0, 1], R_palm[0, 2]
    r10, r11, r12 = R_palm[1, 0], R_palm[1, 1], R_palm[1, 2]
    r20, r21, r22 = R_palm[2, 0], R_palm[2, 1], R_palm[2, 2]
    tx, ty, tz = t_palm[0], t_palm[1], t_palm[2]
    for v in range(nv):
        px, py, pz = pts_loc[v, 0], pts_loc[v, 1], pts_loc[v, 2]
        out_w[v, 0] = r00 * px + r01 * py + r02 * pz + tx
        out_w[v, 1] = r10 * px + r11 * py + r12 * pz + ty
        out_w[v, 2] = r20 * px + r21 * py + r22 * pz + tz


@njit(cache=True, nogil=True)
def transform_pts_subset_into(out_w, pts_loc, idx_arr, n_sub, R_palm, t_palm):
    """Zero-alloc world transform for ONLY the `n_sub` active/low vertex indices `idx_arr[:n_sub]`."""
    r00, r01, r02 = R_palm[0, 0], R_palm[0, 1], R_palm[0, 2]
    r10, r11, r12 = R_palm[1, 0], R_palm[1, 1], R_palm[1, 2]
    r20, r21, r22 = R_palm[2, 0], R_palm[2, 1], R_palm[2, 2]
    tx, ty, tz = t_palm[0], t_palm[1], t_palm[2]
    for k in range(n_sub):
        v = idx_arr[k]
        px, py, pz = pts_loc[v, 0], pts_loc[v, 1], pts_loc[v, 2]
        out_w[k, 0] = r00 * px + r01 * py + r02 * pz + tx
        out_w[k, 1] = r10 * px + r11 * py + r12 * pz + ty
        out_w[k, 2] = r20 * px + r21 * py + r22 * pz + tz


@njit(cache=True, nogil=True)
def eval_skin_world_into(out_w, di, m0, m1, m2, R_palm, t_palm, n_arr, w_arr, loc_arr, st_arr):
    """Zero-alloc fused LBS + world transform into `out_w[:nv, 3]`."""
    nv = n_arr[di]
    r00, r01, r02 = R_palm[0, 0], R_palm[0, 1], R_palm[0, 2]
    r10, r11, r12 = R_palm[1, 0], R_palm[1, 1], R_palm[1, 2]
    r20, r21, r22 = R_palm[2, 0], R_palm[2, 1], R_palm[2, 2]
    tx, ty, tz = t_palm[0], t_palm[1], t_palm[2]
    for v in range(nv):
        w0, w1, w2 = w_arr[di, v, 0], w_arr[di, v, 1], w_arr[di, v, 2]
        px = st_arr[di, v, 0]
        py = st_arr[di, v, 1]
        pz = st_arr[di, v, 2]
        if w0 > 0.0:
            lx, ly, lz = loc_arr[di, 0, v, 0], loc_arr[di, 0, v, 1], loc_arr[di, 0, v, 2]
            px += w0 * (m0[0, 0] * lx + m0[0, 1] * ly + m0[0, 2] * lz + m0[0, 3])
            py += w0 * (m0[1, 0] * lx + m0[1, 1] * ly + m0[1, 2] * lz + m0[1, 3])
            pz += w0 * (m0[2, 0] * lx + m0[2, 1] * ly + m0[2, 2] * lz + m0[2, 3])
        if w1 > 0.0:
            lx, ly, lz = loc_arr[di, 1, v, 0], loc_arr[di, 1, v, 1], loc_arr[di, 1, v, 2]
            px += w1 * (m1[0, 0] * lx + m1[0, 1] * ly + m1[0, 2] * lz + m1[0, 3])
            py += w1 * (m1[1, 0] * lx + m1[1, 1] * ly + m1[1, 2] * lz + m1[1, 3])
            pz += w1 * (m1[2, 0] * lx + m1[2, 1] * ly + m1[2, 2] * lz + m1[2, 3])
        if w2 > 0.0:
            lx, ly, lz = loc_arr[di, 2, v, 0], loc_arr[di, 2, v, 1], loc_arr[di, 2, v, 2]
            px += w2 * (m2[0, 0] * lx + m2[0, 1] * ly + m2[0, 2] * lz + m2[0, 3])
            py += w2 * (m2[1, 0] * lx + m2[1, 1] * ly + m2[1, 2] * lz + m2[1, 3])
            pz += w2 * (m2[2, 0] * lx + m2[2, 1] * ly + m2[2, 2] * lz + m2[2, 3])
        out_w[v, 0] = r00 * px + r01 * py + r02 * pz + tx
        out_w[v, 1] = r10 * px + r11 * py + r12 * pz + ty
        out_w[v, 2] = r20 * px + r21 * py + r22 * pz + tz
    return nv


@njit(cache=True, nogil=True)
def eval_skin_world_subset_into(out_w, idx_arr, n_sub, di, m0, m1, m2, R_palm, t_palm, w_arr, loc_arr, st_arr):
    """Zero-alloc fused LBS + world transform for ONLY the `n_sub` vertex indices `idx_arr[:n_sub]`."""
    r00, r01, r02 = R_palm[0, 0], R_palm[0, 1], R_palm[0, 2]
    r10, r11, r12 = R_palm[1, 0], R_palm[1, 1], R_palm[1, 2]
    r20, r21, r22 = R_palm[2, 0], R_palm[2, 1], R_palm[2, 2]
    tx, ty, tz = t_palm[0], t_palm[1], t_palm[2]
    for k in range(n_sub):
        v = idx_arr[k]
        w0, w1, w2 = w_arr[di, v, 0], w_arr[di, v, 1], w_arr[di, v, 2]
        px = st_arr[di, v, 0]
        py = st_arr[di, v, 1]
        pz = st_arr[di, v, 2]
        if w0 > 0.0:
            lx, ly, lz = loc_arr[di, 0, v, 0], loc_arr[di, 0, v, 1], loc_arr[di, 0, v, 2]
            px += w0 * (m0[0, 0] * lx + m0[0, 1] * ly + m0[0, 2] * lz + m0[0, 3])
            py += w0 * (m0[1, 0] * lx + m0[1, 1] * ly + m0[1, 2] * lz + m0[1, 3])
            pz += w0 * (m0[2, 0] * lx + m0[2, 1] * ly + m0[2, 2] * lz + m0[2, 3])
        if w1 > 0.0:
            lx, ly, lz = loc_arr[di, 1, v, 0], loc_arr[di, 1, v, 1], loc_arr[di, 1, v, 2]
            px += w1 * (m1[0, 0] * lx + m1[0, 1] * ly + m1[0, 2] * lz + m1[0, 3])
            py += w1 * (m1[1, 0] * lx + m1[1, 1] * ly + m1[1, 2] * lz + m1[1, 3])
            pz += w1 * (m1[2, 0] * lx + m1[2, 1] * ly + m1[2, 2] * lz + m1[2, 3])
        if w2 > 0.0:
            lx, ly, lz = loc_arr[di, 2, v, 0], loc_arr[di, 2, v, 1], loc_arr[di, 2, v, 2]
            px += w2 * (m2[0, 0] * lx + m2[0, 1] * ly + m2[0, 2] * lz + m2[0, 3])
            py += w2 * (m2[1, 0] * lx + m2[1, 1] * ly + m2[1, 2] * lz + m2[1, 3])
            pz += w2 * (m2[2, 0] * lx + m2[2, 1] * ly + m2[2, 2] * lz + m2[2, 3])
        out_w[k, 0] = r00 * px + r01 * py + r02 * pz + tx
        out_w[k, 1] = r10 * px + r11 * py + r12 * pz + ty
        out_w[k, 2] = r20 * px + r21 * py + r22 * pz + tz


@njit(cache=True, nogil=True)
def eval_skin_world(di, m0, m1, m2, R_palm, t_palm, n_arr, w_arr, loc_arr, st_arr):
    """Evaluate world skin points (nv, 3) for digit `di` under palm `(R_palm, t_palm)`."""
    nv = n_arr[di]
    pts = np.empty((nv, 3), dtype=np.float64)
    eval_skin_world_into(pts, di, m0, m1, m2, R_palm, t_palm, n_arr, w_arr, loc_arr, st_arr)
    return pts


@njit(cache=True, nogil=True)
def boltzmann_pad_contact_n(pts, nv, tau=PAD_SMOOTH_TAU):
    """C-infinity smooth-support contact centroid `(cx, cy, cz, z_min)` over `pts[:nv]`."""
    z_min = pts[0, 2]
    for i in range(1, nv):
        if pts[i, 2] < z_min:
            z_min = pts[i, 2]
    w_sum = 0.0
    cx = 0.0
    cy = 0.0
    cz = 0.0
    inv_tau = 1.0 / tau
    for i in range(nv):
        dz = (pts[i, 2] - z_min) * inv_tau
        if dz > 40.0:
            dz = 40.0
        wi = math.exp(-dz)
        w_sum += wi
        cx += wi * pts[i, 0]
        cy += wi * pts[i, 1]
        cz += wi * pts[i, 2]
    inv = 1.0 / w_sum
    return cx * inv, cy * inv, cz * inv, z_min


@njit(cache=True, nogil=True)
def boltzmann_pad_contact(pts, tau=PAD_SMOOTH_TAU):
    """C-infinity smooth-support contact centroid `(cx, cy, cz)` and smooth min height `z_min_soft`."""
    return boltzmann_pad_contact_n(pts, pts.shape[0], tau)


@njit(cache=True, nogil=True)
def smooth_pad_gap_from_contact(cx, cy, cz, z_min, di, pitch_idx, depth_m, zones, black_front_y, s_neck_open=1.0):
    """Exact contact residual `(dx, dy, dz, cx, cy, z_bot)` from precomputed bottom-patch contact."""
    x_lo = zones[di, pitch_idx, 0]
    x_hi = zones[di, pitch_idx, 1]
    y_lo = zones[di, pitch_idx, 2]
    y_hi = zones[di, pitch_idx, 3]
    z_tgt = zones[di, pitch_idx, 4] - depth_m
    nx_lo = zones[di, pitch_idx, 5]
    nx_hi = zones[di, pitch_idx, 6]

    # Dynamic white-key Y corridor: keep physically-fitting white necks gently accessible (wide
    # single-neighbor necks C/E/F/B open to +20 mm; fitted dual-neighbor necks D/G/A open to +8 mm)
    # so the coupled 26-DOF solver NEVER shoves the entire wrist backward between adjacent notes,
    # while Heightfield + the X centering funnel still enforce exact 0.0 mm black-key sidewall clearance.
    if s_neck_open < 1.0 and di > 0 and y_lo < black_front_y and y_hi > black_front_y:
        nw_gap = nx_hi - nx_lo
        if nw_gap > 0.0030:
            y_hi_out = black_front_y + 0.020
        elif nw_gap > 0.0008:
            y_hi_out = black_front_y + 0.008
        else:
            y_hi_out = black_front_y - 0.0020
        if y_hi_out < y_hi:
            y_hi = y_hi_out + s_neck_open * (y_hi - y_hi_out)

    # Advance the narrow-channel X centering funnel BEFORE black_front_y for long fingers (d2..d5)
    # so the leading fingertip aligns dead-center between adjacent black keys before entering the gap.
    if di > 0 and cy > black_front_y - 0.014:
        t_n = (cy - (black_front_y - 0.014)) / 0.011
        if t_n > 1.0:
            t_n = 1.0
        s = t_n * t_n * (3.0 - 2.0 * t_n)
        x_lo = x_lo + s * (nx_lo - x_lo)
        x_hi = x_hi + s * (nx_hi - x_hi)
    elif di == 0 and cy > black_front_y - 0.004:
        t_n = (cy - (black_front_y - 0.004)) / 0.008
        if t_n > 1.0:
            t_n = 1.0
        s = t_n * t_n * (3.0 - 2.0 * t_n)
        x_lo = x_lo + s * (nx_lo - x_lo)
        x_hi = x_hi + s * (nx_hi - x_hi)

    dx = 0.0
    if cx < x_lo:
        dx = cx - x_lo
    elif cx > x_hi:
        dx = cx - x_hi

    dy = 0.0
    if cy < y_lo:
        dy = cy - y_lo
    elif cy > y_hi:
        dy = cy - y_hi

    z_bot = 0.85 * z_min + 0.15 * cz
    dz = z_bot - z_tgt
    if z_min < z_tgt - 0.0004:
        dz += 2.5 * (z_min - (z_tgt - 0.0004))

    return dx, dy, dz, cx, cy, z_bot


@njit(cache=True, nogil=True)
def eval_idle_hover_contact(
    di, cx, cy, cz, pen_in, p_hov, hw, h_height, p_rel, u_rel,
    kd128_row, keys_raw, zones, black_front_y, s_neck_open, dx_gain, dy_gain,
):
    """Single-source idle-finger hover & smooth release floor residual ``(dx, dy, dz, pen)``.

    Shared by both 30 Hz Pass-1 (`spacetime_core.py`) and 60 Hz 26-DOF (`coupled26_eval.py`)
    so idle-floor, narrow-channel funneling, and hover Y targets never drift across solvers.
    """
    pen = pen_in
    # Smoothly raise idle floor over the black-key zone (+11.8 mm) so non-playing fingers
    # maintain ~12 mm visual clearance above both white and black keys instead of hovering
    # flush or sinking into raised black keys.
    t_blk_z = (cy - (black_front_y - 0.016)) / 0.016
    if t_blk_z < 0.0:
        t_blk_z = 0.0
    elif t_blk_z > 1.0:
        t_blk_z = 1.0
    s_blk_z = t_blk_z * t_blk_z * (3.0 - 2.0 * t_blk_z)
    idle_floor = keys_raw[0, 4] + 0.012 + 0.0118 * s_blk_z
    if p_hov >= 21 and hw > 0.05:
        s_h = (hw - 0.05) / 0.50
        if s_h > 1.0:
            s_h = 1.0
        s_h = s_h * s_h * (3.0 - 2.0 * s_h)
        tgt_floor = (keys_raw[p_hov - 21, 4] - kd128_row[p_hov]) + 0.0008
        if tgt_floor < idle_floor:
            idle_floor = idle_floor + s_h * (tgt_floor - idle_floor)
    if p_rel >= 21 and u_rel > 0.0:
        rel_floor = (keys_raw[p_rel - 21, 4] - kd128_row[p_rel]) + 0.0015
        if rel_floor < idle_floor:
            idle_floor = idle_floor + u_rel * (rel_floor - idle_floor)
    floor_pen = idle_floor - cz
    if floor_pen > pen:
        pen = floor_pen
    dx = 0.0
    dy = 0.0
    dz = 0.0
    if p_hov >= 21 and hw > 0.0:
        pi = p_hov - 21
        x_lo_h = zones[di, pi, 0]
        x_hi_h = zones[di, pi, 1]
        if di > 0 and cy > black_front_y - 0.014:
            t_nh = (cy - (black_front_y - 0.014)) / 0.011
            if t_nh > 1.0:
                t_nh = 1.0
            s_nh = t_nh * t_nh * (3.0 - 2.0 * t_nh)
            x_lo_h = x_lo_h + s_nh * (zones[di, pi, 5] - x_lo_h)
            x_hi_h = x_hi_h + s_nh * (zones[di, pi, 6] - x_hi_h)
        kx = 0.5 * (x_lo_h + x_hi_h)
        is_blk = zones[di, pi, 4] > keys_raw[0, 4] + 0.005
        if is_blk:
            ky = zones[di, pi, 2] + 0.012
            if ky > zones[di, pi, 3]:
                ky = zones[di, pi, 3]
            dy_raw = cy - ky
        else:
            # White-key hover uses a comfortable Y band instead of pinning to a single razor line,
            # so hovering preparation digits never yank the wrist in-and-out along Y!
            ky_lo = zones[di, pi, 2] + 0.004
            ky_hi_full = zones[di, pi, 3] - 0.004
            ky_hi_cap = black_front_y + (0.010 if di > 0 else -0.004)
            if ky_hi_cap > ky_hi_full:
                ky_hi_cap = ky_hi_full
            u_no = (s_neck_open - 0.10) / 0.30
            if u_no < 0.0:
                u_no = 0.0
            elif u_no > 1.0:
                u_no = 1.0
            s_no_w = u_no * u_no * (3.0 - 2.0 * u_no)
            ky_hi = ky_hi_cap + s_no_w * (ky_hi_full - ky_hi_cap)
            if ky_hi < ky_lo:
                ky_hi = ky_lo
            if cy < ky_lo:
                dy_raw = cy - ky_lo
            elif cy > ky_hi:
                dy_raw = cy - ky_hi
            else:
                dy_raw = 0.0
        kz = (keys_raw[pi, 4] - kd128_row[p_hov]) + h_height
        max_h = 0.032 if di == 0 else 0.045
        adx = abs(cx - kx)
        if adx <= max_h:
            h_att = 1.0
        else:
            h_att = (max_h + max_h * math.tanh((adx - max_h) / max_h)) / adx
        dx = (cx - kx) * hw * dx_gain * h_att
        dy = dy_raw * hw * dy_gain * h_att
        dz = (cz - kz) * hw
    return dx, dy, dz, pen


@njit(cache=True, nogil=True)
def smooth_pad_to_key_gap_n(pts, nv, di, pitch_idx, depth_m, zones, black_front_y, tau=PAD_SMOOTH_TAU, s_neck_open=1.0):
    """Zero-alloc bottom-support contact returning `(dx, dy, dz, cx, cy, cz, z_min)` over `pts[:nv]`."""
    cx, cy, cz, z_min = boltzmann_pad_contact_n(pts, nv, tau)
    dx, dy, dz, _, _, _ = smooth_pad_gap_from_contact(
        cx, cy, cz, z_min, di, pitch_idx, depth_m, zones, black_front_y, s_neck_open,
    )
    return dx, dy, dz, cx, cy, cz, z_min


@njit(cache=True, nogil=True)
def smooth_pad_to_key_gap(pts, di, pitch_idx, depth_m, zones, black_front_y, tau=PAD_SMOOTH_TAU):
    """C-infinity Boltzmann BOTTOM-support contact residual `(dx, dy, dz, cx, cy, cz)`."""
    cx, cy, cz, z_min = boltzmann_pad_contact_n(pts, pts.shape[0], tau)
    return smooth_pad_gap_from_contact(cx, cy, cz, z_min, di, pitch_idx, depth_m, zones, black_front_y)


@njit(cache=True, nogil=True)
def neighbor_key_penetration_n(pts, nv, own_pitch_idx, keys_raw, margin_xy=-0.0010, margin_z=0.0010):
    """Maximum penetration (m >= 0) of `pts[:nv]` into adjacent RAISED black keys."""
    own_is_black = keys_raw[own_pitch_idx, 5] > 0.5
    if own_is_black:
        return 0.0
    worst = 0.0
    for dp in (-1, 1):
        pi = own_pitch_idx + dp
        if pi < 0 or pi >= 88:
            continue
        if keys_raw[pi, 5] <= 0.5:
            continue
        x0 = keys_raw[pi, 0] + margin_xy
        x1 = keys_raw[pi, 1] - margin_xy
        y0 = keys_raw[pi, 2] + margin_xy
        y1 = keys_raw[pi, 3] - margin_xy
        tz = keys_raw[pi, 4] - margin_z
        for v in range(nv):
            px, py, pz = pts[v, 0], pts[v, 1], pts[v, 2]
            if px > x0 and px < x1 and py > y0 and py < y1 and pz < tz:
                dx_in = px - x0 if (px - x0) < (x1 - px) else (x1 - px)
                dy_in = py - y0 if (py - y0) < (y1 - py) else (y1 - py)
                dz_in = tz - pz
                pen = dx_in if dx_in < dy_in else dy_in
                if dz_in < pen:
                    pen = dz_in
                if pen > worst:
                    worst = pen
    return worst


@njit(cache=True, nogil=True)
def neighbor_key_penetration_shift_n(pts, nv, sx, sy, sz, own_pitch_idx, keys_raw, margin_xy=-0.0010, margin_z=0.0010):
    """Exact shifted `neighbor_key_penetration_n` for `pts[:nv] + (sx, sy, sz)` with zero array copies."""
    own_is_black = keys_raw[own_pitch_idx, 5] > 0.5
    if own_is_black:
        return 0.0
    worst = 0.0
    for dp in (-1, 1):
        pi = own_pitch_idx + dp
        if pi < 0 or pi >= 88:
            continue
        if keys_raw[pi, 5] <= 0.5:
            continue
        x0 = keys_raw[pi, 0] + margin_xy
        x1 = keys_raw[pi, 1] - margin_xy
        y0 = keys_raw[pi, 2] + margin_xy
        y1 = keys_raw[pi, 3] - margin_xy
        tz = keys_raw[pi, 4] - margin_z
        for v in range(nv):
            px = pts[v, 0] + sx
            py = pts[v, 1] + sy
            pz = pts[v, 2] + sz
            if px > x0 and px < x1 and py > y0 and py < y1 and pz < tz:
                dx_in = px - x0 if (px - x0) < (x1 - px) else (x1 - px)
                dy_in = py - y0 if (py - y0) < (y1 - py) else (y1 - py)
                dz_in = tz - pz
                pen = dx_in if dx_in < dy_in else dy_in
                if dz_in < pen:
                    pen = dz_in
                if pen > worst:
                    worst = pen
    return worst


@njit(cache=True, nogil=True)
def neighbor_key_penetration(pts, own_pitch_idx, keys_raw, margin_xy=-0.0010, margin_z=0.0010):
    """Maximum penetration (m >= 0) of pad/clearance points into adjacent RAISED black keys."""
    return neighbor_key_penetration_n(pts, pts.shape[0], own_pitch_idx, keys_raw, margin_xy, margin_z)


def unpack_args(packed):
    """Return the ordered tuple of Numba arrays expected by the kinematics and spacetime kernels."""
    return (
        packed['palm_bake'], packed['palm_axis'], packed['palm_forward'], packed['palm_scale'],
        packed['pre'], packed['links'], packed['root_loc'], packed['root_scale'],
        packed['child_loc'], packed['child_scale'],
        packed['neutral_mat'], packed['base_vec'], packed['normal_vec'], packed['lift_vec'],
        packed['child_zero'], packed['child_axis'], packed['child_sign'],
        packed['pad_n'], packed['pad_w'], packed['pad_loc'], packed['pad_static'],
        packed['keys_raw'], packed['zones'], packed['black_front_y'],
    )


def unpack_hf_args(packed):
    """Additional Numba arrays for exact Heightfield clearance evaluation on full `clearance_points`."""
    return (
        packed['clr_n'], packed['clr_w'], packed['clr_loc'], packed['clr_static'],
        packed['hf_top'], packed['hf_bottom'], packed['hf_pitch'], packed['hf_origin'],
    )


@njit(cache=True, nogil=True)
def hf_clearance_penetration_n(pts, nv, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, hf_origin,
                               hf_top_max, own_tol=0.0006, brush_cap=0.0020):
    """Exact 1 mm Heightfield penetration over `pts[:nv]` with `hf_top_max` Z early-exit."""
    nx = hf_top.shape[0]
    ny = hf_top.shape[1]
    ox = hf_origin[0]
    oy = hf_origin[1]
    hard = 0.0
    soft = 0.0
    for v in range(nv):
        pz = pts[v, 2]
        if pz >= hf_top_max:
            continue
        ix = int(math.floor((pts[v, 0] - ox) * 1000.0))
        iy = int(math.floor((pts[v, 1] - oy) * 1000.0))
        if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
            continue
        top_z = hf_top[ix, iy]
        if top_z < -1e8 or pz >= top_z or pz < hf_bottom[ix, iy]:
            continue
        p = int(hf_pitch[ix, iy])
        dep = key_depths_128[p] if (0 <= p < 128) else 0.0
        pen = (top_z - dep) - pz
        if pen <= 0.0:
            continue
        if own_pitch < 0:
            if pen > hard:
                hard = pen
        elif p == own_pitch:
            p_own = pen - own_tol
            if p_own > hard:
                hard = p_own
        elif dep > 1e-6:
            if pen > hard:
                hard = pen
        else:
            if pen > soft:
                soft = pen
            excess = pen - brush_cap
            if excess > hard:
                hard = excess
    return hard, soft


@njit(cache=True, nogil=True)
def hf_clearance_penetration_shift_n(pts, idx_arr, n_sub, sx, sy, sz, own_pitch, key_depths_128,
                                     hf_top, hf_bottom, hf_pitch, hf_origin, hf_top_max,
                                     own_tol=0.0006, brush_cap=0.0020):
    """Exact 1 mm Heightfield penetration for shifted subset `pts[idx_arr[:n_sub]] + (sx, sy, sz)`."""
    nx = hf_top.shape[0]
    ny = hf_top.shape[1]
    ox = hf_origin[0]
    oy = hf_origin[1]
    hard = 0.0
    soft = 0.0
    for k in range(n_sub):
        v = idx_arr[k]
        pz = pts[v, 2] + sz
        if pz >= hf_top_max:
            continue
        ix = int(math.floor((pts[v, 0] + sx - ox) * 1000.0))
        iy = int(math.floor((pts[v, 1] + sy - oy) * 1000.0))
        if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
            continue
        top_z = hf_top[ix, iy]
        if top_z < -1e8 or pz >= top_z or pz < hf_bottom[ix, iy]:
            continue
        p = int(hf_pitch[ix, iy])
        dep = key_depths_128[p] if (0 <= p < 128) else 0.0
        pen = (top_z - dep) - pz
        if pen <= 0.0:
            continue
        if own_pitch < 0:
            if pen > hard:
                hard = pen
        elif p == own_pitch:
            p_own = pen - own_tol
            if p_own > hard:
                hard = p_own
        elif dep > 1e-6:
            if pen > hard:
                hard = pen
        else:
            if pen > soft:
                soft = pen
            excess = pen - brush_cap
            if excess > hard:
                hard = excess
    return hard, soft


@njit(cache=True, nogil=True)
def hf_clearance_penetration(pts, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, hf_origin,
                             own_tol=0.0006, brush_cap=0.0020):
    """Exact 1 mm Heightfield penetration of `clearance_points` matching `checks.Heightfield.split/penetration`."""
    return hf_clearance_penetration_n(
        pts, pts.shape[0], own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, hf_origin,
        1e9, own_tol, brush_cap,
    )


@njit(cache=True, nogil=True)
def _hf_cell_pen(ix, iy, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap):
    """Single heightfield cell penetration ``(hard, soft)`` with bounds and Z checks."""
    if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
        return 0.0, 0.0
    top_z = hf_top[ix, iy]
    if top_z < -1e8 or pz >= top_z or pz < hf_bottom[ix, iy]:
        return 0.0, 0.0
    p = int(hf_pitch[ix, iy])
    dep = key_depths_128[p] if (0 <= p < 128) else 0.0
    pen = (top_z - dep) - pz
    if pen <= 0.0:
        return 0.0, 0.0
    if own_pitch < 0:
        return pen, 0.0
    if p == own_pitch:
        p_own = pen - own_tol
        return (p_own if p_own > 0.0 else 0.0), 0.0
    if dep > 1e-6:
        return pen, 0.0
    excess = pen - brush_cap
    return (excess if excess > 0.0 else 0.0), pen


@njit(cache=True, nogil=True)
def hf_clearance_penetration_smooth_n(pts, nv, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, hf_origin,
                                      hf_top_max, own_tol=0.0006, brush_cap=0.0020):
    """Bilinearly smoothed 1 mm Heightfield penetration over ``pts[:nv]`` with continuous horizontal gradients."""
    nx = hf_top.shape[0]
    ny = hf_top.shape[1]
    ox = hf_origin[0]
    oy = hf_origin[1]
    hard = 0.0
    soft = 0.0
    for v in range(nv):
        pz = pts[v, 2]
        if pz >= hf_top_max:
            continue
        fx = (pts[v, 0] - ox) * 1000.0 - 0.5
        fy = (pts[v, 1] - oy) * 1000.0 - 0.5
        ix0 = int(math.floor(fx))
        iy0 = int(math.floor(fy))
        if ix0 < -1 or iy0 < -1 or ix0 >= nx or iy0 >= ny:
            continue
        tx = fx - ix0
        ty = fy - iy0
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty
        h00, s00 = _hf_cell_pen(ix0, iy0, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h10, s10 = _hf_cell_pen(ix0 + 1, iy0, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h01, s01 = _hf_cell_pen(ix0, iy0 + 1, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h11, s11 = _hf_cell_pen(ix0 + 1, iy0 + 1, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        hv = w00 * h00 + w10 * h10 + w01 * h01 + w11 * h11
        sv = w00 * s00 + w10 * s10 + w01 * s01 + w11 * s11
        if hv > hard:
            hard = hv
        if sv > soft:
            soft = sv
    return hard, soft


@njit(cache=True, nogil=True)
def hf_clearance_penetration_smooth_shift_n(pts, idx_arr, n_sub, sx, sy, sz, own_pitch, key_depths_128,
                                            hf_top, hf_bottom, hf_pitch, hf_origin, hf_top_max,
                                            own_tol=0.0006, brush_cap=0.0020):
    """Bilinearly smoothed 1 mm Heightfield penetration for shifted subset ``pts[idx_arr[:n_sub]] + (sx, sy, sz)``."""
    nx = hf_top.shape[0]
    ny = hf_top.shape[1]
    ox = hf_origin[0]
    oy = hf_origin[1]
    hard = 0.0
    soft = 0.0
    for k in range(n_sub):
        v = idx_arr[k]
        pz = pts[v, 2] + sz
        if pz >= hf_top_max:
            continue
        fx = (pts[v, 0] + sx - ox) * 1000.0 - 0.5
        fy = (pts[v, 1] + sy - oy) * 1000.0 - 0.5
        ix0 = int(math.floor(fx))
        iy0 = int(math.floor(fy))
        if ix0 < -1 or iy0 < -1 or ix0 >= nx or iy0 >= ny:
            continue
        tx = fx - ix0
        ty = fy - iy0
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty
        h00, s00 = _hf_cell_pen(ix0, iy0, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h10, s10 = _hf_cell_pen(ix0 + 1, iy0, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h01, s01 = _hf_cell_pen(ix0, iy0 + 1, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        h11, s11 = _hf_cell_pen(ix0 + 1, iy0 + 1, nx, ny, pz, own_pitch, key_depths_128, hf_top, hf_bottom, hf_pitch, own_tol, brush_cap)
        hv = w00 * h00 + w10 * h10 + w01 * h01 + w11 * h11
        sv = w00 * s00 + w10 * s10 + w01 * s01 + w11 * s11
        if hv > hard:
            hard = hv
        if sv > soft:
            soft = sv
    return hard, soft


@njit(cache=True, nogil=True)
def chol_4x4_factor(A, L):
    """In-place zero-alloc 4x4 SPD lower Cholesky factorization `A = L @ L.T`; returns True if SPD."""
    for i in range(4):
        for j in range(i):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = s / L[j, j]
        s = A[i, i]
        for k in range(i):
            s -= L[i, k] * L[i, k]
        if s <= 1e-18:
            return False
        L[i, i] = math.sqrt(s)
        for j in range(i + 1, 4):
            L[i, j] = 0.0
    return True


@njit(cache=True, nogil=True)
def chol_4x4_solve_vec(L, b, x):
    """Zero-alloc solve `L @ L.T @ x = b` for 4-vectors `b, x`."""
    y0 = b[0] / L[0, 0]
    y1 = (b[1] - L[1, 0] * y0) / L[1, 1]
    y2 = (b[2] - L[2, 0] * y0 - L[2, 1] * y1) / L[2, 2]
    y3 = (b[3] - L[3, 0] * y0 - L[3, 1] * y1 - L[3, 2] * y2) / L[3, 3]
    x3 = y3 / L[3, 3]
    x2 = (y2 - L[3, 2] * x3) / L[2, 2]
    x1 = (y1 - L[2, 1] * x2 - L[3, 1] * x3) / L[1, 1]
    x0 = (y0 - L[1, 0] * x1 - L[2, 0] * x2 - L[3, 0] * x3) / L[0, 0]
    x[0] = x0; x[1] = x1; x[2] = x2; x[3] = x3


@njit(cache=True, nogil=True)
def seg_seg_dist(ax0, ay0, az0, ax1, ay1, az1, bx0, by0, bz0, bx1, by1, bz1):
    """Exact closest 3D Euclidean distance between segments A(0..1) and B(0..1) (zero heap alloc)."""
    d1x = ax1 - ax0; d1y = ay1 - ay0; d1z = az1 - az0
    d2x = bx1 - bx0; d2y = by1 - by0; d2z = bz1 - bz0
    rx = ax0 - bx0;  ry = ay0 - by0;  rz = az0 - bz0
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    b = d1x * d2x + d1y * d2y + d1z * d2z
    c = d1x * rx  + d1y * ry  + d1z * rz
    f = d2x * rx  + d2y * ry  + d2z * rz
    denom = a * e - b * b
    if denom > 1e-12 * a * e:
        s = (b * f - c * e) / denom
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
    else:
        s = 0.0
    t = (b * s + f) / (e if e > 1e-12 else 1e-12)
    t_clip = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    if t != t_clip:
        s = (b * t_clip - c) / (a if a > 1e-12 else 1e-12)
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
    dx = (ax0 + d1x * s) - (bx0 + d2x * t_clip)
    dy = (ay0 + d1y * s) - (by0 + d2y * t_clip)
    dz = (az0 + d1z * s) - (bz0 + d2z * t_clip)
    return math.sqrt(dx * dx + dy * dy + dz * dz)
