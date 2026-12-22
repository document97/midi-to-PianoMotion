"""Compiled multi-threaded frame baking kernels for ``livelier_faster_rewrite/driver.py`` Stage 5 (``bake_frames``).

Replaces the 15,000-frame single-threaded Python bake loop (arm IK, dual swing-twist,
finger local rotations, pad key-depth clamping, 3D capsule geometry & overlap checks,
heightfield penetration/brush checks, and bimanual hand/forearm clearances) with serial
``@njit(cache=True, nogil=True)`` chunk workers dispatched via ``nb_pool``.
Exact numerical parity with ``Arm.pose``, ``Finger.local_rotations``, ``HandCapsules``, and ``Heightfield``.
"""
import math

import numpy as np
from numba import njit

from ..arm import FOREARM_TWIST_LIMIT_DEG, FOREARM_TWIST_SHARE, UPPER_TWIST_SHARE
from ..checks import BRUSH_MIN_SPAN, OWN_KEY_TOLERANCE
from ..elbows_fast import _closest_elbow_theta_s, _elbow_circle_s
from ..nb_pool import dispatch_chunks
from .config import THUMB_CMC_TWIST_CAP_DEG, THUMB_CMC_TWIST_RATIO
from .kernels import (
    _affine_chain_into,
    _affine_pre_into,
    _axis_mat3_s,
    _euler_xyz_s,
    _mul33_s,
    _q_axis_t,
    _q_mul_t,
    eval_skin_world_into,
    seg_seg_dist,
)
from .packs import BakeHandIn, BakeHandOut, pack_arm_rig, pack_hand_geom, pack_heightfield

_UPPER_TW_SHARE = float(UPPER_TWIST_SHARE)
_FORE_TW_SHARE = float(FOREARM_TWIST_SHARE)
_FORE_TW_LIM_RAD = math.radians(float(FOREARM_TWIST_LIMIT_DEG))
_THUMB_TW_RATIO = float(THUMB_CMC_TWIST_RATIO)
_THUMB_TW_CAP = float(THUMB_CMC_TWIST_CAP_DEG)
_OWN_KEY_TOL = float(OWN_KEY_TOLERANCE)
_BRUSH_SPAN = int(BRUSH_MIN_SPAN)


@njit(cache=True, nogil=True)
def _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22):
    """Exact equivalent of `kinematics.mat3_q` returning unit `(w, x, y, z)` with `w >= 0`."""
    n0 = math.sqrt(m00 * m00 + m10 * m10 + m20 * m20)
    n1 = math.sqrt(m01 * m01 + m11 * m11 + m21 * m21)
    n2 = math.sqrt(m02 * m02 + m12 * m12 + m22 * m22)
    m00 /= n0; m10 /= n0; m20 /= n0
    m01 /= n1; m11 /= n1; m21 /= n1
    m02 /= n2; m12 /= n2; m22 /= n2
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
    return qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n


@njit(cache=True, nogil=True)
def _q_mat3_s(qw, qx, qy, qz):
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw /= qn; qx /= qn; qy /= qn; qz /= qn
    return (
        1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw),
        2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw),
        2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy),
    )


@njit(cache=True, nogil=True)
def _inv33_s(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    """Exact 3x3 matrix inverse via cofactors (handles arbitrary non-unit bone scales)."""
    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12
    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c10 + a02 * c20
    inv_d = 1.0 / det
    return (
        c00 * inv_d, c01 * inv_d, c02 * inv_d,
        c10 * inv_d, c11 * inv_d, c12 * inv_d,
        c20 * inv_d, c21 * inv_d, c22 * inv_d,
    )


@njit(cache=True, nogil=True)
def _swing_twist_y_t(qw, qx, qy, qz):
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qn > 1e-12:
        qw /= qn; qx /= qn; qy /= qn; qz /= qn
    n = math.hypot(qw, qy)
    if n <= 1e-8:
        return qw, qx, qy, qz, 0.0
    tw_w = qw / n; tw_y = qy / n
    if tw_w < 0.0:
        tw_w = -tw_w; tw_y = -tw_y
    theta = 2.0 * math.atan2(tw_y, tw_w)
    sw_w, sw_x, sw_y, sw_z = _q_mul_t(qw, qx, qy, qz, tw_w, 0.0, -tw_y, 0.0)
    return sw_w, sw_x, sw_y, sw_z, theta


@njit(cache=True, nogil=True)
def _basis_s(hx, hy, hz, fx, fy, fz):
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    yx = fx / fn; yy = fy / fn; yz = fz / fn
    dot = hx * yx + hy * yy + hz * yz
    xx = hx - yx * dot; xy = hy - yy * dot; xz = hz - yz * dot
    xn = math.sqrt(xx * xx + xy * xy + xz * xz)
    xx /= xn; xy /= xn; xz /= xn
    zx = xy * yz - xz * yy
    zy = xz * yx - xx * yz
    zz = xx * yy - xy * yx
    zn = math.sqrt(zx * zx + zy * zy + zz * zz)
    zx /= zn; zy /= zn; zz /= zn
    return xx, yx, zx, xy, yy, zy, xz, yz, zz


@njit(cache=True, nogil=True, inline='never')
def _arm_pose_one(
    arm, wx, wy, wz, yaw, roll, pitch, sh_pre, phi_use, has_phi,
    out_q4, out_utw_q, out_el, out_palm_R,
):
    """Exact compiled equivalent of ``Arm.pose(...)`` returning ``(ok, palm_deg)``."""
    sx = sh_pre[0, 3]; sy = sh_pre[1, 3]; sz = sh_pre[2, 3]
    ok, cx, cy, cz, rad, tx, ty, tz, qx, qy, qz = _elbow_circle_s(sx, sy, sz, wx, wy, wz, arm.l1, arm.l2, arm.side)
    if not ok:
        return False, 180.0
    if has_phi:
        cp = math.cos(phi_use); sp = math.sin(phi_use)
        rx = tx * cp + qx * sp; ry = ty * cp + qy * sp; rz = tz * cp + qz * sp
        ex = cx + rad * rx; ey = cy + rad * ry; ez = cz + rad * rz
    else:
        _, theta, ex, ey, ez = _closest_elbow_theta_s(
            sx, sy, sz, wx, wy, wz, arm.l1, arm.l2, arm.side, arm.has_wall, arm.wall,
        )
        ct = math.cos(theta); st = math.sin(theta)
        rx = tx * ct + qx * st; ry = ty * ct + qy * st; rz = tz * ct + qz * st

    out_el[0] = ex; out_el[1] = ey; out_el[2] = ez

    ux = wx - sx; uy = wy - sy; uz = wz - sz
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux /= un; uy /= un; uz /= un

    udx = ex - sx; udy = ey - sy; udz = ez - sz
    udn = math.sqrt(udx * udx + udy * udy + udz * udz)
    udx /= udn; udy /= udn; udz /= udn

    fdx = wx - ex; fdy = wy - ey; fdz = wz - ez
    fdn = math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
    fdx /= fdn; fdy /= fdn; fdz /= fdn

    hx = ry * uz - rz * uy
    hy = rz * ux - rx * uz
    hz = rx * uy - ry * ux
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    if hn < 1e-12:
        hn = 1e-12
    hx = (hx / hn) * arm.polarity; hy = (hy / hn) * arm.polarity; hz = (hz / hn) * arm.polarity

    rest_ub = arm.rest_ub; rest_uq = arm.rest_uq
    b00, b01, b02, b10, b11, b12, b20, b21, b22 = _basis_s(hx, hy, hz, udx, udy, udz)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
        rest_ub[0, 0], rest_ub[1, 0], rest_ub[2, 0],
        rest_ub[0, 1], rest_ub[1, 1], rest_ub[2, 1],
        rest_ub[0, 2], rest_ub[1, 2], rest_ub[2, 2],
    )
    qu0, qu1, qu2, qu3 = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)
    uq_w, uq_x, uq_y, uq_z = _q_mul_t(qu0, qu1, qu2, qu3, rest_uq[0], rest_uq[1], rest_uq[2], rest_uq[3])

    rest_eb = arm.rest_eb; rest_eq = arm.rest_eq
    b00, b01, b02, b10, b11, b12, b20, b21, b22 = _basis_s(hx, hy, hz, fdx, fdy, fdz)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
        rest_eb[0, 0], rest_eb[1, 0], rest_eb[2, 0],
        rest_eb[0, 1], rest_eb[1, 1], rest_eb[2, 1],
        rest_eb[0, 2], rest_eb[1, 2], rest_eb[2, 2],
    )
    qe0, qe1, qe2, qe3 = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)
    eq_w, eq_x, eq_y, eq_z = _q_mul_t(qe0, qe1, qe2, qe3, rest_eq[0], rest_eq[1], rest_eq[2], rest_eq[3])

    sc_u = arm.sc_u; sc_e = arm.sc_e; sc_w = arm.sc_w
    u00, u01, u02, u10, u11, u12, u20, u21, u22 = _q_mat3_s(uq_w, uq_x, uq_y, uq_z)
    u00 *= sc_u[0]; u10 *= sc_u[0]; u20 *= sc_u[0]
    u01 *= sc_u[1]; u11 *= sc_u[1]; u21 *= sc_u[1]
    u02 *= sc_u[2]; u12 *= sc_u[2]; u22 *= sc_u[2]

    f00, f01, f02, f10, f11, f12, f20, f21, f22 = _q_mat3_s(eq_w, eq_x, eq_y, eq_z)
    f00 *= sc_e[0]; f10 *= sc_e[0]; f20 *= sc_e[0]
    f01 *= sc_e[1]; f11 *= sc_e[1]; f21 *= sc_e[1]
    f02 *= sc_e[2]; f12 *= sc_e[2]; f22 *= sc_e[2]

    pi00, pi01, pi02, pi10, pi11, pi12, pi20, pi21, pi22 = _inv33_s(
        sh_pre[0, 0], sh_pre[0, 1], sh_pre[0, 2],
        sh_pre[1, 0], sh_pre[1, 1], sh_pre[1, 2],
        sh_pre[2, 0], sh_pre[2, 1], sh_pre[2, 2],
    )
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
        pi00, pi01, pi02, pi10, pi11, pi12, pi20, pi21, pi22,
        u00, u01, u02, u10, u11, u12, u20, u21, u22,
    )
    uf_w, uf_x, uf_y, uf_z = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)

    if arm.has_utwist:
        uul4 = arm.uul4; uel_ut4 = arm.uel_ut4; v_el_rest = arm.v_el_rest
        sw_w, sw_x, sw_y, sw_z, th_u = _swing_twist_y_t(uf_w, uf_x, uf_y, uf_z)
        h1 = 0.5 * (1.0 - _UPPER_TW_SHARE) * th_u
        lu_w, lu_x, lu_y, lu_z = _q_mul_t(sw_w, sw_x, sw_y, sw_z, math.cos(h1), 0.0, math.sin(h1), 0.0)
        h2 = 0.5 * _UPPER_TW_SHARE * th_u
        ut_w = math.cos(h2); ut_x = 0.0; ut_y = math.sin(h2); ut_z = 0.0

        rt00, rt01, rt02, rt10, rt11, rt12, rt20, rt21, rt22 = _q_mat3_s(ut_w, ut_x, ut_y, ut_z)
        tx_e = uel_ut4[0, 3]; ty_e = uel_ut4[1, 3]; tz_e = uel_ut4[2, 3]
        p0 = rt00 * tx_e + rt01 * ty_e + rt02 * tz_e
        p1 = rt10 * tx_e + rt11 * ty_e + rt12 * tz_e
        p2 = rt20 * tx_e + rt21 * ty_e + rt22 * tz_e
        ve0 = uul4[0, 0] * p0 + uul4[0, 1] * p1 + uul4[0, 2] * p2 + uul4[0, 3]
        ve1 = uul4[1, 0] * p0 + uul4[1, 1] * p1 + uul4[1, 2] * p2 + uul4[1, 3]
        ve2 = uul4[2, 0] * p0 + uul4[2, 1] * p1 + uul4[2, 2] * p2 + uul4[2, 3]

        vt0 = rt00 * v_el_rest[0] + rt01 * v_el_rest[1] + rt02 * v_el_rest[2]
        vt1 = rt10 * v_el_rest[0] + rt11 * v_el_rest[1] + rt12 * v_el_rest[2]
        vt2 = rt20 * v_el_rest[0] + rt21 * v_el_rest[1] + rt22 * v_el_rest[2]

        ven = math.sqrt(ve0 * ve0 + ve1 * ve1 + ve2 * ve2)
        if ven < 1e-12:
            ven = 1e-12
        av0 = ve0 / ven; av1 = ve1 / ven; av2 = ve2 / ven
        vtn = math.sqrt(vt0 * vt0 + vt1 * vt1 + vt2 * vt2)
        if vtn < 1e-12:
            vtn = 1e-12
        bv0 = vt0 / vtn; bv1 = vt1 / vtn; bv2 = vt2 / vtn
        cr0 = av1 * bv2 - av2 * bv1
        cr1 = av2 * bv0 - av0 * bv2
        cr2 = av0 * bv1 - av1 * bv0
        cn = math.sqrt(cr0 * cr0 + cr1 * cr1 + cr2 * cr2)
        if cn > 1e-9:
            ang_c = math.atan2(cn, av0 * bv0 + av1 * bv1 + av2 * bv2)
            hc = 0.5 * ang_c
            sc_c = math.sin(hc) / cn
            lu_w, lu_x, lu_y, lu_z = _q_mul_t(lu_w, lu_x, lu_y, lu_z, math.cos(hc), cr0 * sc_c, cr1 * sc_c, cr2 * sc_c)

        out_utw_q[0] = ut_w; out_utw_q[1] = ut_x; out_utw_q[2] = ut_y; out_utw_q[3] = ut_z

        rl00, rl01, rl02, rl10, rl11, rl12, rl20, rl21, rl22 = _q_mat3_s(lu_w, lu_x, lu_y, lu_z)
        a00, a01, a02, a10, a11, a12, a20, a21, a22 = _mul33_s(
            sh_pre[0, 0], sh_pre[0, 1], sh_pre[0, 2],
            sh_pre[1, 0], sh_pre[1, 1], sh_pre[1, 2],
            sh_pre[2, 0], sh_pre[2, 1], sh_pre[2, 2],
            rl00, rl01, rl02, rl10, rl11, rl12, rl20, rl21, rl22,
        )
        b00, b01, b02, b10, b11, b12, b20, b21, b22 = _mul33_s(
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            uul4[0, 0], uul4[0, 1], uul4[0, 2],
            uul4[1, 0], uul4[1, 1], uul4[1, 2],
            uul4[2, 0], uul4[2, 1], uul4[2, 2],
        )
        a00, a01, a02, a10, a11, a12, a20, a21, a22 = _mul33_s(
            b00, b01, b02, b10, b11, b12, b20, b21, b22,
            rt00, rt01, rt02, rt10, rt11, rt12, rt20, rt21, rt22,
        )
        b00, b01, b02, b10, b11, b12, b20, b21, b22 = _mul33_s(
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            uel_ut4[0, 0], uel_ut4[0, 1], uel_ut4[0, 2],
            uel_ut4[1, 0], uel_ut4[1, 1], uel_ut4[1, 2],
            uel_ut4[2, 0], uel_ut4[2, 1], uel_ut4[2, 2],
        )
        iv00, iv01, iv02, iv10, iv11, iv12, iv20, iv21, iv22 = _inv33_s(
            b00, b01, b02, b10, b11, b12, b20, b21, b22,
        )
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
            iv00, iv01, iv02, iv10, iv11, iv12, iv20, iv21, iv22,
            f00, f01, f02, f10, f11, f12, f20, f21, f22,
        )
        le_w, le_x, le_y, le_z = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)
    else:
        uel3 = arm.uel3
        lu_w, lu_x, lu_y, lu_z = uf_w, uf_x, uf_y, uf_z
        b00, b01, b02, b10, b11, b12, b20, b21, b22 = _mul33_s(
            u00, u01, u02, u10, u11, u12, u20, u21, u22,
            uel3[0, 0], uel3[0, 1], uel3[0, 2],
            uel3[1, 0], uel3[1, 1], uel3[1, 2],
            uel3[2, 0], uel3[2, 1], uel3[2, 2],
        )
        iv00, iv01, iv02, iv10, iv11, iv12, iv20, iv21, iv22 = _inv33_s(
            b00, b01, b02, b10, b11, b12, b20, b21, b22,
        )
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
            iv00, iv01, iv02, iv10, iv11, iv12, iv20, iv21, iv22,
            f00, f01, f02, f10, f11, f12, f20, f21, f22,
        )
        le_w, le_x, le_y, le_z = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)

    p_ax = arm.p_ax; p_fwd = arm.p_fwd; p_bake = arm.p_bake
    wp, xp, yp, zp = _q_axis_t(p_ax[0], p_ax[1], p_ax[2], pitch)
    w1, x1, y1, z1 = _q_mul_t(wp, xp, yp, zp, p_bake[0], p_bake[1], p_bake[2], p_bake[3])
    wr, xr, yr, zr = _q_axis_t(p_fwd[0], p_fwd[1], p_fwd[2], roll)
    w2, x2, y2, z2 = _q_mul_t(wr, xr, yr, zr, w1, x1, y1, z1)
    wyq, xyq, yyq, zyq = _q_axis_t(0.0, 0.0, 1.0, yaw)
    pq_w, pq_x, pq_y, pq_z = _q_mul_t(wyq, xyq, yyq, zyq, w2, x2, y2, z2)

    pr00, pr01, pr02, pr10, pr11, pr12, pr20, pr21, pr22 = _q_mat3_s(pq_w, pq_x, pq_y, pq_z)
    dot_pf = pr01 * fdx + pr11 * fdy + pr21 * fdz
    if dot_pf < -1.0:
        dot_pf = -1.0
    elif dot_pf > 1.0:
        dot_pf = 1.0
    palm_deg = 180.0 - math.degrees(math.acos(dot_pf))

    p00 = pr00 * sc_w[0]; p10 = pr10 * sc_w[0]; p20 = pr20 * sc_w[0]
    p01 = pr01 * sc_w[1]; p11 = pr11 * sc_w[1]; p21 = pr21 * sc_w[1]
    p02 = pr02 * sc_w[2]; p12 = pr12 * sc_w[2]; p22 = pr22 * sc_w[2]
    out_palm_R[0, 0] = p00; out_palm_R[0, 1] = p01; out_palm_R[0, 2] = p02
    out_palm_R[1, 0] = p10; out_palm_R[1, 1] = p11; out_palm_R[1, 2] = p12
    out_palm_R[2, 0] = p20; out_palm_R[2, 1] = p21; out_palm_R[2, 2] = p22

    etl3 = arm.etl3; twl3 = arm.twl3; twi3 = arm.twi3
    fe00, fe01, fe02, fe10, fe11, fe12, fe20, fe21, fe22 = _mul33_s(
        f00, f01, f02, f10, f11, f12, f20, f21, f22,
        etl3[0, 0], etl3[0, 1], etl3[0, 2],
        etl3[1, 0], etl3[1, 1], etl3[1, 2],
        etl3[2, 0], etl3[2, 1], etl3[2, 2],
    )
    fei00, fei01, fei02, fei10, fei11, fei12, fei20, fei21, fei22 = _inv33_s(
        fe00, fe01, fe02, fe10, fe11, fe12, fe20, fe21, fe22,
    )
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = _mul33_s(
        fei00, fei01, fei02, fei10, fei11, fei12, fei20, fei21, fei22,
        p00, p01, p02, p10, p11, p12, p20, p21, p22,
    )
    b00, b01, b02, b10, b11, b12, b20, b21, b22 = _mul33_s(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        twi3[0, 0], twi3[0, 1], twi3[0, 2],
        twi3[1, 0], twi3[1, 1], twi3[1, 2],
        twi3[2, 0], twi3[2, 1], twi3[2, 2],
    )
    fq_w, fq_x, fq_y, fq_z = _mat3_to_q_t(b00, b01, b02, b10, b11, b12, b20, b21, b22)
    _, _, _, _, th_f = _swing_twist_y_t(fq_w, fq_x, fq_y, fq_z)
    lim_f = _FORE_TW_LIM_RAD
    phi_f = lim_f * math.tanh((_FORE_TW_SHARE * th_f) / lim_f)
    htf = 0.5 * phi_f
    tw_w = math.cos(htf); tw_x = 0.0; tw_y = math.sin(htf); tw_z = 0.0

    rtw00, rtw01, rtw02, rtw10, rtw11, rtw12, rtw20, rtw21, rtw22 = _q_mat3_s(tw_w, tw_x, tw_y, tw_z)
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = _mul33_s(
        fe00, fe01, fe02, fe10, fe11, fe12, fe20, fe21, fe22,
        rtw00, rtw01, rtw02, rtw10, rtw11, rtw12, rtw20, rtw21, rtw22,
    )
    wp00, wp01, wp02, wp10, wp11, wp12, wp20, wp21, wp22 = _mul33_s(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        twl3[0, 0], twl3[0, 1], twl3[0, 2],
        twl3[1, 0], twl3[1, 1], twl3[1, 2],
        twl3[2, 0], twl3[2, 1], twl3[2, 2],
    )
    wpi00, wpi01, wpi02, wpi10, wpi11, wpi12, wpi20, wpi21, wpi22 = _inv33_s(
        wp00, wp01, wp02, wp10, wp11, wp12, wp20, wp21, wp22,
    )
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
        wpi00, wpi01, wpi02, wpi10, wpi11, wpi12, wpi20, wpi21, wpi22,
        p00, p01, p02, p10, p11, p12, p20, p21, p22,
    )
    lw_w, lw_x, lw_y, lw_z = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)

    out_q4[0, 0] = lu_w; out_q4[0, 1] = lu_x; out_q4[0, 2] = lu_y; out_q4[0, 3] = lu_z
    out_q4[1, 0] = le_w; out_q4[1, 1] = le_x; out_q4[1, 2] = le_y; out_q4[1, 3] = le_z
    out_q4[2, 0] = lw_w; out_q4[2, 1] = lw_x; out_q4[2, 2] = lw_y; out_q4[2, 3] = lw_z
    out_q4[3, 0] = tw_w; out_q4[3, 1] = tw_x; out_q4[3, 2] = tw_y; out_q4[3, 3] = tw_z
    return True, palm_deg


@njit(cache=True, nogil=True, inline='never')
def _finger_mats_and_rot_into(
    m0, m1, m2, out_rq, out_e1, out_e2,
    di, lateral, lift, mcp, ip, tw_extra_deg, f_twist_ratio,
    hg, write_rot,
):
    """Zero-alloc finger local matrices ``(m0, m1, m2)`` with explicit ``tw_extra_deg`` + optional ``(root_q, e1, e2)``."""
    l00, l01, l02, l10, l11, l12, l20, l21, l22 = _axis_mat3_s(
        hg.lift_vec[di, 0], hg.lift_vec[di, 1], hg.lift_vec[di, 2], math.radians(lift)
    )
    b0, b1, b2 = hg.base_vec[di, 0], hg.base_vec[di, 1], hg.base_vec[di, 2]
    ax0 = l00 * b0 + l01 * b1 + l02 * b2
    ax1 = l10 * b0 + l11 * b1 + l12 * b2
    ax2 = l20 * b0 + l21 * b1 + l22 * b2

    n00, n01, n02, n10, n11, n12, n20, n21, n22 = _axis_mat3_s(
        hg.normal_vec[di, 0], hg.normal_vec[di, 1], hg.normal_vec[di, 2], math.radians(lateral)
    )
    bx = n00 * ax0 + n01 * ax1 + n02 * ax2
    by = n10 * ax0 + n11 * ax1 + n12 * ax2
    bz = n20 * ax0 + n21 * ax1 + n22 * ax2

    kx = b1 * bz - b2 * by
    ky = b2 * bx - b0 * bz
    kz = b0 * by - b1 * bx
    sine = math.sqrt(kx * kx + ky * ky + kz * kz)
    nm = hg.neutral_mat[di]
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

    tw_deg = f_twist_ratio * lateral + tw_extra_deg
    if abs(tw_deg) > 1e-12:
        bn = math.sqrt(bx * bx + by * by + bz * bz)
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _axis_mat3_s(bx / bn, by / bn, bz / bn, math.radians(tw_deg))
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mul33_s(
            t00, t01, t02, t10, t11, t12, t20, t21, t22,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
        )

    _affine_pre_into(m0, hg.pre[di], hg.root_loc[di], r00, r01, r02, r10, r11, r12, r20, r21, r22, hg.root_scale[di])

    e00, e01, e02 = hg.child_zero[di, 0, 0], hg.child_zero[di, 0, 1], hg.child_zero[di, 0, 2]
    d0 = hg.child_sign[di, 0] * math.radians(mcp)
    a0 = hg.child_axis[di, 0]
    if a0 == 0:
        e00 += d0
    elif a0 == 1:
        e01 += d0
    else:
        e02 += d0
    c00, c01, c02, c10, c11, c12, c20, c21, c22 = _euler_xyz_s(e00, e01, e02)
    _affine_chain_into(m1, m0, hg.links[di, 0], hg.child_loc[di, 0],
                       c00, c01, c02, c10, c11, c12, c20, c21, c22, hg.child_scale[di, 0])

    e10, e11, e12 = hg.child_zero[di, 1, 0], hg.child_zero[di, 1, 1], hg.child_zero[di, 1, 2]
    d1 = hg.child_sign[di, 1] * math.radians(ip)
    a1 = hg.child_axis[di, 1]
    if a1 == 0:
        e10 += d1
    elif a1 == 1:
        e11 += d1
    else:
        e12 += d1
    d00, d01, d02, d10, d11, d12, d20, d21, d22 = _euler_xyz_s(e10, e11, e12)
    _affine_chain_into(m2, m1, hg.links[di, 1], hg.child_loc[di, 1],
                       d00, d01, d02, d10, d11, d12, d20, d21, d22, hg.child_scale[di, 1])

    if write_rot:
        qw, qx, qy, qz = _mat3_to_q_t(r00, r01, r02, r10, r11, r12, r20, r21, r22)
        out_rq[0] = qw; out_rq[1] = qx; out_rq[2] = qy; out_rq[3] = qz
        out_e1[0] = e00; out_e1[1] = e01; out_e1[2] = e02
        out_e2[0] = e10; out_e2[1] = e11; out_e2[2] = e12


@njit(cache=True, nogil=True)
def _bake_hand_chunk(i0, i1, arm, hg, hf, inp, out):
    max_arm = arm.l1 + arm.l2
    d_knee = 0.955 * max_arm
    d_cap = 0.978 * max_arm
    d_span = d_cap - d_knee if (d_cap - d_knee) > 1e-6 else 1e-6
    min_arm_clamp = abs(arm.l1 - arm.l2) + 0.002
    max_arm_clamp = 0.978 * max_arm

    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    m0c = np.empty((4, 4), dtype=np.float64)
    m1c = np.empty((4, 4), dtype=np.float64)
    m2c = np.empty((4, 4), dtype=np.float64)
    palm_R = np.empty((3, 3), dtype=np.float64)
    palm_t = np.empty(3, dtype=np.float64)
    q4_tmp = np.empty((4, 4), dtype=np.float64)
    utw_tmp = np.empty(4, dtype=np.float64)
    el_tmp = np.empty(3, dtype=np.float64)
    rq_tmp = np.empty(4, dtype=np.float64)
    e1_tmp = np.empty(3, dtype=np.float64)
    e2_tmp = np.empty(3, dtype=np.float64)
    pts_pad = np.empty((hg.pad_w.shape[1], 3), dtype=np.float64)
    pts_clr = np.empty((hf.clr_w.shape[1], 3), dtype=np.float64)
    segs_s = np.empty((5, 3, 3), dtype=np.float64)
    segs_e = np.empty((5, 3, 3), dtype=np.float64)

    nx_hf = hf.hf_top.shape[0]
    ny_hf = hf.hf_top.shape[1]
    ox_hf = hf.hf_origin[0]; oy_hf = hf.hf_origin[1]
    do_checks = inp.do_checks
    has_hf = hf.has_hf

    for i in range(i0, i1):
        wx = inp.w6_in[i, 0]; wy = inp.w6_in[i, 1]; wz = inp.w6_in[i, 2]
        yaw_i = inp.w6_in[i, 3]; pit_i = inp.w6_in[i, 4]; rol_i = inp.w6_in[i, 5]
        sh_pre = inp.pre_upper[i]
        sx = sh_pre[0, 3]; sy = sh_pre[1, 3]; sz = sh_pre[2, 3]
        ax = wx - sx; ay = wy - sy; az = wz - sz
        dist_arm = math.sqrt(ax * ax + ay * ay + az * az)
        ext_ratio = dist_arm / (max_arm if max_arm > 1e-6 else 1e-6)
        arm_ok = True
        if dist_arm > d_knee and dist_arm > 1e-6:
            d_soft = d_knee + d_span * math.tanh((dist_arm - d_knee) / d_span)
            sc_d = d_soft / dist_arm
            wx = sx + ax * sc_d; wy = sy + ay * sc_d; wz = sz + az * sc_d
            if dist_arm >= max_arm + 0.003:
                arm_ok = False
        phi_u = inp.phi_arr[i] if inp.has_phi else 0.0
        ok_p, palm_deg = _arm_pose_one(
            arm, wx, wy, wz, yaw_i, rol_i, pit_i, sh_pre, phi_u, inp.has_phi,
            q4_tmp, utw_tmp, el_tmp, palm_R,
        )
        if not ok_p:
            arm_ok = False
            if dist_arm > 1e-6:
                dx_u = ax / dist_arm; dy_u = ay / dist_arm; dz_u = az / dist_arm
            else:
                dx_u = 0.0; dy_u = 1.0; dz_u = 0.0
            cd = dist_arm
            if cd < min_arm_clamp:
                cd = min_arm_clamp
            elif cd > max_arm_clamp:
                cd = max_arm_clamp
            wx = sx + dx_u * cd; wy = sy + dy_u * cd; wz = sz + dz_u * cd
            _, palm_deg = _arm_pose_one(
                arm, wx, wy, wz, yaw_i, rol_i, pit_i, sh_pre, 0.0, inp.has_phi,
                q4_tmp, utw_tmp, el_tmp, palm_R,
            )

        out.arm_ok[i] = arm_ok
        out.wrist[i, 0] = wx; out.wrist[i, 1] = wy; out.wrist[i, 2] = wz
        out.wrist[i, 3] = yaw_i; out.wrist[i, 4] = rol_i
        out.pitch[i] = pit_i
        for b in range(4):
            for c in range(4):
                out.arm_q[i, b, c] = q4_tmp[b, c]
        if arm.has_utwist:
            for c in range(4):
                out.utw_q[i, c] = utw_tmp[c]
        out.arm_world[i, 0, 0] = sx; out.arm_world[i, 0, 1] = sy; out.arm_world[i, 0, 2] = sz
        out.arm_world[i, 1, 0] = el_tmp[0]; out.arm_world[i, 1, 1] = el_tmp[1]; out.arm_world[i, 1, 2] = el_tmp[2]
        out.palm_deg[i] = palm_deg
        palm_t[0] = wx; palm_t[1] = wy; palm_t[2] = wz

        lat0 = inp.q_in[i, 0, 0]
        raw_tw = _THUMB_TW_RATIO * lat0
        tw_deg = _THUMB_TW_CAP * math.tanh(raw_tw / _THUMB_TW_CAP) * inp.thumb_tw_w[i]
        out.thumb_tw[i] = tw_deg

        n_act = 0
        p_min = 999
        p_max = -999
        for di in range(5):
            ap_d = inp.active_pitch[i, di]
            if ap_d >= 0:
                n_act += 1
                if ap_d < p_min:
                    p_min = ap_d
                if ap_d > p_max:
                    p_max = ap_d
        allow_brush = (n_act > 1) and ((p_max - p_min) >= _BRUSH_SPAN)
        on_lap = inp.lap_mask[i]
        has_lap_ref = inp.lap_ref_5[0] > -1e8
        worst_pen = 0.0
        lap_worst = 0.0

        for di in range(5):
            v0 = inp.q_in[i, di, 0]; v1 = inp.q_in[i, di, 1]; v2 = inp.q_in[i, di, 2]; v3 = inp.q_in[i, di, 3]
            out.values[i, di, 0] = v0; out.values[i, di, 1] = v1; out.values[i, di, 2] = v2; out.values[i, di, 3] = v3
            tw_d = tw_deg if di == 0 else 0.0
            _finger_mats_and_rot_into(
                m0, m1, m2, rq_tmp, e1_tmp, e2_tmp,
                di, v0, v1, v2, v3, tw_d, inp.f_twists[di], hg, True,
            )
            for c in range(4):
                out.root_q[i, di, c] = rq_tmp[c]
            for c in range(3):
                out.child_euler[i, di, 0, c] = e1_tmp[c]
                out.child_euler[i, di, 1, c] = e2_tmp[c]

            ap = inp.active_pitch[i, di]
            if ap >= 0:
                col_p = inp.pitch_to_col_128[ap]
                if col_p >= 0:
                    eval_skin_world_into(
                        pts_pad, di, m0, m1, m2, palm_R, palm_t,
                        hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static,
                    )
                    nv_p = hg.pad_n[di]
                    z_min = pts_pad[0, 2]
                    for v_i in range(1, nv_p):
                        if pts_pad[v_i, 2] < z_min:
                            z_min = pts_pad[v_i, 2]
                    reached = inp.key_tops_128[ap] - z_min
                    if reached < 0.0:
                        reached = 0.0
                    out.kd_clamp[i, di] = reached
                else:
                    out.kd_clamp[i, di] = 1e9
            else:
                out.kd_clamp[i, di] = 1e9

            if do_checks:
                if di == 0 and abs(tw_d) > 1e-12:
                    _finger_mats_and_rot_into(
                        m0c, m1c, m2c, rq_tmp, e1_tmp, e2_tmp,
                        di, v0, v1, v2, v3, 0.0, inp.f_twists[di], hg, False,
                    )
                    cm0 = m0c; cm1 = m1c; cm2 = m2c
                else:
                    cm0 = m0; cm1 = m1; cm2 = m2
                for r in range(3):
                    r0 = palm_R[r, 0]; r1 = palm_R[r, 1]; r2 = palm_R[r, 2]; tr = palm_t[r]
                    h0r = r0 * cm0[0, 3] + r1 * cm0[1, 3] + r2 * cm0[2, 3] + tr
                    h1r = r0 * cm1[0, 3] + r1 * cm1[1, 3] + r2 * cm1[2, 3] + tr
                    h2r = r0 * cm2[0, 3] + r1 * cm2[1, 3] + r2 * cm2[2, 3] + tr
                    segs_s[di, 0, r] = h0r; segs_s[di, 1, r] = h1r; segs_s[di, 2, r] = h2r
                    segs_e[di, 0, r] = h1r; segs_e[di, 1, r] = h2r
                ax0 = palm_R[0, 0] * cm2[0, 1] + palm_R[0, 1] * cm2[1, 1] + palm_R[0, 2] * cm2[2, 1]
                ax1 = palm_R[1, 0] * cm2[0, 1] + palm_R[1, 1] * cm2[1, 1] + palm_R[1, 2] * cm2[2, 1]
                ax2 = palm_R[2, 0] * cm2[0, 1] + palm_R[2, 1] * cm2[1, 1] + palm_R[2, 2] * cm2[2, 1]
                axn = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
                tl = inp.cap_tip_len[di] / axn
                segs_e[di, 2, 0] = segs_s[di, 2, 0] + ax0 * tl
                segs_e[di, 2, 1] = segs_s[di, 2, 1] + ax1 * tl
                segs_e[di, 2, 2] = segs_s[di, 2, 2] + ax2 * tl

                out.pointing[i, di] = math.degrees(math.atan2(
                    segs_e[di, 2, 0] - segs_s[di, 0, 0],
                    segs_e[di, 2, 1] - segs_s[di, 0, 1],
                ))

                if has_hf or has_lap_ref:
                    eval_skin_world_into(
                        pts_clr, di, m0, m1, m2, palm_R, palm_t,
                        hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static,
                    )
                    nv_c = hf.clr_n[di]
                    if has_lap_ref and inp.lap_ref_5[di] > -1e8:
                        z_cmin = pts_clr[0, 2]
                        for v_i in range(1, nv_c):
                            if pts_clr[v_i, 2] < z_cmin:
                                z_cmin = pts_clr[v_i, 2]
                        lp = inp.lap_ref_5[di] - z_cmin
                        if lp > lap_worst:
                            lap_worst = lp
                    if has_hf and (not on_lap):
                        for v_i in range(nv_c):
                            ix = int(math.floor((pts_clr[v_i, 0] - ox_hf) * 1000.0))
                            iy = int(math.floor((pts_clr[v_i, 1] - oy_hf) * 1000.0))
                            if 0 <= ix < nx_hf and 0 <= iy < ny_hf:
                                top_z = hf.hf_top[ix, iy]
                                if not math.isfinite(top_z):
                                    continue
                                p_cell = hf.hf_pitch[ix, iy]
                                dep_cell = inp.kd128[i, p_cell]
                                if dep_cell <= 1e-6:
                                    dep_cell = 0.0
                                vz = pts_clr[v_i, 2]
                                if ap < 0:
                                    if vz < hf.hf_bottom[ix, iy]:
                                        continue
                                    pen_v = (top_z - dep_cell) - vz
                                    if pen_v > worst_pen:
                                        worst_pen = pen_v
                                else:
                                    pen_v = (top_z - dep_cell) - vz
                                    if p_cell == ap:
                                        pen_v -= _OWN_KEY_TOL
                                    if pen_v > 0.0:
                                        soft = (p_cell != ap) and (dep_cell <= 0.0)
                                        if soft:
                                            if allow_brush:
                                                b_col = p_cell - 21
                                                if 0 <= b_col < 88 and pen_v > out.brush[i, b_col]:
                                                    out.brush[i, b_col] = pen_v
                                            else:
                                                if pen_v > worst_pen:
                                                    worst_pen = pen_v
                                        else:
                                            if pen_v > worst_pen:
                                                worst_pen = pen_v

        if do_checks:
            out.pen[i] = worst_pen
            out.lap_pen[i] = lap_worst if lap_worst > 0.0 else 0.0
            # Unit 2->5 lateral axis across the palm (index MCP -> pinky MCP):
            # sign-consistent across both L/R hands and invariant to palm_scale or wrist bone roll.
            vx_l = segs_s[4, 0, 0] - segs_s[1, 0, 0]
            vy_l = segs_s[4, 0, 1] - segs_s[1, 0, 1]
            vz_l = segs_s[4, 0, 2] - segs_s[1, 0, 2]
            vn_l = math.sqrt(vx_l * vx_l + vy_l * vy_l + vz_l * vz_l)
            if vn_l > 1e-9:
                inv_vl = 1.0 / vn_l
                lx = vx_l * inv_vl
                ly = vy_l * inv_vl
                lz = vz_l * inv_vl
            else:
                lx = arm.side
                ly = 0.0
                lz = 0.0
            for gi in range(3):
                da_g = gi + 1
                db_g = gi + 2
                p_a = 0.5 * ((segs_s[da_g, 0, 0] + segs_e[da_g, 0, 0]) * lx + (segs_s[da_g, 0, 1] + segs_e[da_g, 0, 1]) * ly + (segs_s[da_g, 0, 2] + segs_e[da_g, 0, 2]) * lz)
                p_b = 0.5 * ((segs_s[db_g, 0, 0] + segs_e[db_g, 0, 0]) * lx + (segs_s[db_g, 0, 1] + segs_e[db_g, 0, 1]) * ly + (segs_s[db_g, 0, 2] + segs_e[db_g, 0, 2]) * lz)
                d_a = 0.5 * ((segs_s[da_g, 2, 0] + segs_e[da_g, 2, 0]) * lx + (segs_s[da_g, 2, 1] + segs_e[da_g, 2, 1]) * ly + (segs_s[da_g, 2, 2] + segs_e[da_g, 2, 2]) * lz)
                d_b = 0.5 * ((segs_s[db_g, 2, 0] + segs_e[db_g, 2, 0]) * lx + (segs_s[db_g, 2, 1] + segs_e[db_g, 2, 1]) * ly + (segs_s[db_g, 2, 2] + segs_e[db_g, 2, 2]) * lz)
                gp_p = p_b - p_a
                gp_d = d_b - d_a
                out.f_gap[i, gi] = gp_p if gp_p < gp_d else gp_d
            for pi in range(4):
                da = pi; db = pi + 1
                best_ov = -1e30
                for ka in range(3):
                    for kb in range(3):
                        if da == 0 and ka == 0 and kb == 0:
                            continue
                        dist_s = seg_seg_dist(
                            segs_s[da, ka, 0], segs_s[da, ka, 1], segs_s[da, ka, 2],
                            segs_e[da, ka, 0], segs_e[da, ka, 1], segs_e[da, ka, 2],
                            segs_s[db, kb, 0], segs_s[db, kb, 1], segs_s[db, kb, 2],
                            segs_e[db, kb, 0], segs_e[db, kb, 1], segs_e[db, kb, 2],
                        )
                        ov = inp.cap_rad[da, ka] + inp.cap_rad[db, kb] - dist_s
                        if ov > best_ov:
                            best_ov = ov
                out.f_overlap[i, pi] = best_ov
            w_r = 0.0
            for di_r in (2, 3):
                if (inp.active_pitch[i, di_r] < 0) and (inp.active_pitch[i, di_r - 1] >= 0) and (inp.active_pitch[i, di_r + 1] >= 0):
                    rv = segs_e[di_r, 2, 2] - 0.5 * (segs_e[di_r - 1, 2, 2] + segs_e[di_r + 1, 2, 2])
                    if rv > w_r:
                        w_r = rv
            out.raised[i] = w_r
            for di in range(5):
                for k in range(3):
                    for c in range(3):
                        out.segs_s[i, di, k, c] = segs_s[di, k, c]
                        out.segs_e[i, di, k, c] = segs_e[di, k, c]


@njit(cache=True, nogil=True)
def _bake_bimanual_chunk(
    i0, i1, segs_Ls, segs_Le, rad_L, segs_Rs, segs_Re, rad_R,
    el_L, w_L, el_R, w_R, out_hg, out_fg,
):
    for i in range(i0, i1):
        best_g = 1e30
        for dl in range(5):
            for kl in range(3):
                p0x = segs_Ls[i, dl, kl, 0]; p0y = segs_Ls[i, dl, kl, 1]; p0z = segs_Ls[i, dl, kl, 2]
                p1x = segs_Le[i, dl, kl, 0]; p1y = segs_Le[i, dl, kl, 1]; p1z = segs_Le[i, dl, kl, 2]
                rl = rad_L[dl, kl]
                for dr in range(5):
                    for kr in range(3):
                        d = seg_seg_dist(
                            p0x, p0y, p0z, p1x, p1y, p1z,
                            segs_Rs[i, dr, kr, 0], segs_Rs[i, dr, kr, 1], segs_Rs[i, dr, kr, 2],
                            segs_Re[i, dr, kr, 0], segs_Re[i, dr, kr, 1], segs_Re[i, dr, kr, 2],
                        )
                        g = d - rl - rad_R[dr, kr]
                        if g < best_g:
                            best_g = g
        out_hg[i] = best_g
        fd = seg_seg_dist(
            el_L[i, 0], el_L[i, 1], el_L[i, 2], w_L[i, 0], w_L[i, 1], w_L[i, 2],
            el_R[i, 0], el_R[i, 1], el_R[i, 2], w_R[i, 0], w_R[i, 1], w_R[i, 2],
        )
        out_fg[i] = fd - 0.056


@njit(cache=True, nogil=True)
def _smooth_forearm_twist_nb(arm_q, phi_raw, phi_smooth, R_link, R_link_inv):
    """Exact compiled inner loop for `arm.smooth_forearm_twist_sequence`."""
    T = arm_q.shape[0]
    for i in range(T):
        dphi = phi_raw[i] - phi_smooth[i]
        if abs(dphi) < 1e-7:
            continue
        c = math.cos(dphi); s = math.sin(dphi)
        # R_dy = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        # A = R_dy @ R_link
        a00 = c * R_link[0, 0] + s * R_link[2, 0]
        a01 = c * R_link[0, 1] + s * R_link[2, 1]
        a02 = c * R_link[0, 2] + s * R_link[2, 2]
        a10 = R_link[1, 0]; a11 = R_link[1, 1]; a12 = R_link[1, 2]
        a20 = -s * R_link[0, 0] + c * R_link[2, 0]
        a21 = -s * R_link[0, 1] + c * R_link[2, 1]
        a22 = -s * R_link[0, 2] + c * R_link[2, 2]
        # B = R_link_inv @ A
        b00, b01, b02, b10, b11, b12, b20, b21, b22 = _mul33_s(
            R_link_inv[0, 0], R_link_inv[0, 1], R_link_inv[0, 2],
            R_link_inv[1, 0], R_link_inv[1, 1], R_link_inv[1, 2],
            R_link_inv[2, 0], R_link_inv[2, 1], R_link_inv[2, 2],
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
        )
        rw00, rw01, rw02, rw10, rw11, rw12, rw20, rw21, rw22 = _q_mat3_s(
            arm_q[i, 2, 0], arm_q[i, 2, 1], arm_q[i, 2, 2], arm_q[i, 2, 3],
        )
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = _mul33_s(
            b00, b01, b02, b10, b11, b12, b20, b21, b22,
            rw00, rw01, rw02, rw10, rw11, rw12, rw20, rw21, rw22,
        )
        qw, qx, qy, qz = _mat3_to_q_t(m00, m01, m02, m10, m11, m12, m20, m21, m22)
        arm_q[i, 2, 0] = qw; arm_q[i, 2, 1] = qx; arm_q[i, 2, 2] = qy; arm_q[i, 2, 3] = qz
        hf = 0.5 * phi_smooth[i]
        arm_q[i, 3, 0] = math.cos(hf)
        arm_q[i, 3, 1] = 0.0
        arm_q[i, 3, 2] = math.sin(hf)
        arm_q[i, 3, 3] = 0.0


@njit(cache=True, nogil=True)
def _clamp_untouched_key_returns(kd, kd_nom, key_act):
    """Enforce physical key-return monotonicity: an untouched piano key can never move deeper on its own.

    When active pad clamping limited a key to a partial depression depth before release, the subsequent
    untouched return tail scales proportionally along ``kd_nom`` from the actual reached depth so keys
    rise smoothly with zero ghost downward jump at finger lift-off.
    """
    T = kd.shape[0]
    K = kd.shape[1]
    for col in range(K):
        for i in range(1, T):
            if not key_act[i, col]:
                prev_d = kd[i - 1, col]
                nom_prev = kd_nom[i - 1, col]
                nom_cur = kd_nom[i, col]
                if nom_prev > 1e-6 and nom_cur < nom_prev:
                    cap = prev_d * (nom_cur / nom_prev)
                else:
                    cap = prev_d
                if kd[i, col] > cap:
                    kd[i, col] = cap


def bake_frames_fast(
    rig, geoms, solvers, frames, times_out,
    w6_out, q_out, lap_mask_out, thumb_tw_w, active_pitch_out, kd128_out,
    p_to_col, pre_upper_out, elbow_swing, skels_p2,
    has_intro, has_outro, no_checks, hf, capsules, lap_ref, lap_slide_fade, lap_slide_follow,
):
    """Multi-threaded compiled replacement for the Stage 5 per-frame bake loop in ``driver.py``."""
    from .. import elbows_render_fast as RF
    from ..kinematics import DIGITS, FLOAT

    n_out = len(times_out)
    slide_base = float(frames['slide'][0, 0]) if n_out > 0 else 0.0
    slide_dx = frames['slide'][:, 0].astype(np.float64) - slide_base

    p_to_col_128 = np.full(128, -1, dtype=np.int32)
    for p, col in p_to_col.items():
        p_to_col_128[int(p)] = int(col)

    do_checks = not no_checks
    segs_s_map = {}
    segs_e_map = {}
    cap_rad_map = {}
    kd_nom_copy = frames['key_depth'].astype(np.float64).copy()
    key_active_any = np.zeros(frames['key_depth'].shape, dtype=np.bool_)
    kd128_c = np.ascontiguousarray(kd128_out, dtype=np.float64)

    for h in 'LR':
        arm = rig.arms[h]
        w6_h = np.ascontiguousarray(w6_out[h], dtype=np.float64).copy()
        nz_sl = np.abs(slide_dx) > 1e-6
        if nz_sl.any():
            sk_h = skels_p2[h]
            leave_h = sk_h['trip_attrs'].get('trip_leave') if sk_h is not None else None
            touch_h_s = sk_h['touch_h'] if (sk_h is not None and sk_h.get('out_h') is not None) else None
            if has_intro and leave_h is None:
                before = np.ones(n_out, dtype=np.float64)
            elif has_intro and leave_h is not None:
                before = np.clip(1.0 - (times_out - float(leave_h)) / lap_slide_fade, 0.0, 1.0)
            else:
                before = np.zeros(n_out, dtype=np.float64)
            if has_outro and touch_h_s is not None:
                after = np.clip((times_out - float(touch_h_s)) / lap_slide_fade + 1.0, 0.0, 1.0)
            else:
                after = np.zeros(n_out, dtype=np.float64)
            follow = np.maximum(np.maximum(before, after), lap_mask_out[h].astype(np.float64))
            m_fol = nz_sl & (follow > 0.0)
            if m_fol.any():
                w6_h[m_fol, 0] += lap_slide_follow * slide_dx[m_fol] * follow[m_fol]

        has_phi = (elbow_swing is not None) and (h in elbow_swing)
        if has_phi:
            c_el = elbow_swing[h]
            phi_arr = RF.eval_many(c_el['times'], c_el['angles'][:, None], times_out)
        else:
            phi_arr = np.zeros(1, dtype=np.float64)

        f_twists = np.array([float(rig.fingers[h][d].twist) for d in DIGITS], dtype=np.float64)
        key_tops_128 = np.zeros(128, dtype=np.float64)
        for p_k, row_k in solvers[h].regions.rows.items():
            key_tops_128[int(p_k)] = float(row_k['top'])

        cap_h = capsules[h]
        cap_tip_len = np.array([float(cap_h.tip_length[d]) for d in DIGITS], dtype=np.float64)
        cap_rad = np.ascontiguousarray(np.array([cap_h.radius[d] for d in DIGITS], dtype=np.float64))
        cap_rad_map[h] = cap_rad
        lap_ref_5 = np.array([float(lap_ref[h][d]) for d in DIGITS], dtype=np.float64)

        arm_p = pack_arm_rig(arm)
        hg_p = pack_hand_geom(geoms[h])
        hf_p = pack_heightfield(geoms[h], hf=hf)
        out_utw = frames[f'{h}_upper_twist_q'] if arm_p.has_utwist else np.zeros((1, 4), dtype=FLOAT)
        segs_s = np.empty((n_out, 5, 3, 3), dtype=np.float64) if do_checks else np.zeros((1, 5, 3, 3), dtype=np.float64)
        segs_e = np.empty((n_out, 5, 3, 3), dtype=np.float64) if do_checks else np.zeros((1, 5, 3, 3), dtype=np.float64)
        kd_clamp = np.full((n_out, 5), 1e9, dtype=np.float64)

        inp_p = BakeHandIn(
            w6_in=w6_h, q_in=np.ascontiguousarray(q_out[h], dtype=np.float64),
            lap_mask=np.ascontiguousarray(lap_mask_out[h], dtype=np.bool_),
            thumb_tw_w=np.ascontiguousarray(thumb_tw_w[h], dtype=np.float64),
            active_pitch=np.ascontiguousarray(active_pitch_out[h], dtype=np.int32),
            kd128=kd128_c, pre_upper=np.ascontiguousarray(pre_upper_out[h], dtype=np.float64),
            phi_arr=np.ascontiguousarray(phi_arr, dtype=np.float64), has_phi=has_phi,
            f_twists=f_twists, key_tops_128=key_tops_128, pitch_to_col_128=p_to_col_128,
            do_checks=do_checks, cap_tip_len=cap_tip_len, cap_rad=cap_rad, lap_ref_5=lap_ref_5,
        )
        out_p = BakeHandOut(
            wrist=frames[f'{h}_wrist'], pitch=frames[f'{h}_pitch'], arm_q=frames[f'{h}_arm_q'],
            utw_q=out_utw, arm_world=frames[f'{h}_arm_world'], palm_deg=frames[f'{h}_palm_deg'],
            arm_ok=frames[f'{h}_arm_ok'], thumb_tw=frames[f'{h}_thumb_twist'],
            values=frames[f'{h}_values'], root_q=frames[f'{h}_root_q'], child_euler=frames[f'{h}_child_euler'],
            pen=frames[f'{h}_penetration'], lap_pen=frames[f'{h}_lap_penetration'],
            brush=frames[f'{h}_brush'], f_gap=frames[f'{h}_finger_gap'],
            f_overlap=frames[f'{h}_finger_overlap'],
            pointing=frames[f'{h}_pointing'], raised=frames[f'{h}_raised'],
            segs_s=segs_s, segs_e=segs_e, kd_clamp=kd_clamp,
        )
        dispatch_chunks(_bake_hand_chunk, n_out, arm_p, hg_p, hf_p, inp_p, out_p, min_per_chunk=128)

        ap_h = active_pitch_out[h]
        for di in range(5):
            idx_a = np.flatnonzero(ap_h[:, di] >= 0)
            if len(idx_a):
                cols = p_to_col_128[ap_h[idx_a, di]]
                valid = cols >= 0
                if valid.any():
                    ia = idx_a[valid]
                    ca = cols[valid]
                    key_active_any[ia, ca] = True
                    np.minimum.at(frames['key_depth'], (ia, ca), kd_clamp[ia, di].astype(FLOAT))

        segs_s_map[h] = segs_s
        segs_e_map[h] = segs_e

    # Enforce physical key-return monotonicity on untouched frames (eliminates ghost key jumps after release)
    kd_f64 = np.ascontiguousarray(frames['key_depth'], dtype=np.float64)
    _clamp_untouched_key_returns(kd_f64, kd_nom_copy, key_active_any)
    frames['key_depth'][:] = kd_f64.astype(FLOAT)

    if do_checks:
        dispatch_chunks(
            _bake_bimanual_chunk, n_out,
            segs_s_map['L'], segs_e_map['L'], cap_rad_map['L'],
            segs_s_map['R'], segs_e_map['R'], cap_rad_map['R'],
            np.ascontiguousarray(frames['L_arm_world'][:, 1], dtype=np.float64),
            np.ascontiguousarray(frames['L_wrist'][:, :3], dtype=np.float64),
            np.ascontiguousarray(frames['R_arm_world'][:, 1], dtype=np.float64),
            np.ascontiguousarray(frames['R_wrist'][:, :3], dtype=np.float64),
            frames['hands_gap'], frames['forearms_gap'],
            min_per_chunk=128,
        )
