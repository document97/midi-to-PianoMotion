"""Rig-calibrated 6-DOF two-finger feasibility, strain, and wrist-envelope tables.

Uses compiled multi-threaded GIL-free zero-allocation 6-DOF Gauss-Newton workers (dispatched via
``nb_pool``) with dynamic wrist pitch/roll, coupled thumb CMC pronation, and measured white-key neck
regions to build and cache tables next to ``rig.json``.
"""
import hashlib
from itertools import combinations
import math
import os
from pathlib import Path

import numpy as np
from numba import njit

from ..kinematics import DIGITS, Rig
from ..nb_pool import DEFAULT_WORKERS, dispatch_chunks
from .config import (
    KEY_TRAVEL,
    LONG_DIP_BOUNDS,
    LONG_PIP_BOUNDS,
    PAD_SMOOTH_TAU,
    PLAY_PITCH_CEIL_DEG,
    PLAY_PITCH_FLOOR_DEG,
    PLAY_ROLL_INWARD_DEG,
    PLAY_ROLL_OUTWARD_DEG,
    SHAPE_CURVED,
    SHAPE_ELONGATED,
)
from .geometry import V2HandGeometry
from .kernels import (
    boltzmann_pad_contact_n,
    eval_skin_local_into,
    eval_skin_world_into,
    finger_child_m1_m2_into,
    finger_child_m2_into,
    finger_local_mats_into,
    neighbor_key_penetration_n,
    neighbor_key_penetration_shift_n,
    palm_rot3_into,
    smooth_pad_gap_from_contact,
    smooth_pad_to_key_gap_n,
    transform_pts_into,
)
from .packs import pack_hand_geom

MAX_INTERVAL = 16
REFERENCE_OCTAVE = {'L': 48, 'R': 72}
PAIRS = tuple(combinations(DIGITS, 2))
# Physical vertex-to-key-roof contact feasibility threshold (matches checks.OWN_KEY_TOLERANCE + 0.2mm flex)
PAIR_OK_TOL_M = 0.00105
# Explicit cache version tag to invalidate stale pair tables whenever feasibility gates tighten
CACHE_VERSION = 'v3_batch3'


def _v2_code_digest():
    h = hashlib.sha256(CACHE_VERSION.encode('utf-8'))
    base = Path(__file__).parent
    for fname in (
        'config.py', 'geometry.py', 'kernels.py', 'packs.py', 'reach_v2.py',
        '../kinematics.py', '../arm.py', '../regions.py', '../checks.py',
    ):
        h.update((base / fname).resolve().read_bytes())
    return h.hexdigest()[:12]


def _rig_digest(rig_path):
    h = hashlib.sha256(Path(rig_path).read_bytes())
    # Include active character & hand scale env overrides so changing rig scale never hits a stale cache
    cs = os.environ.get('PIANOMOTION_CHARACTER_SCALE', '')
    hs = os.environ.get('PIANOMOTION_HAND_SCALE', '')
    if cs or hs:
        h.update(f'|cs={cs}|hs={hs}'.encode('utf-8'))
    return h.hexdigest()[:12]


@njit(cache=True, nogil=True)
def _chol_solve_14(A, g, L, y, x):
    """In-place zero-alloc 14x14 SPD lower Cholesky solve ``A @ x = g``; returns True on success."""
    n = 14
    for i in range(n):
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
    for i in range(n):
        s = g[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return True


@njit(cache=True, nogil=True)
def _sample_envelopes_nb(nw, lb, ub, hg):
    """Exact compiled 6-DOF X envelope & radius sampler for all 5 digits."""
    low_x = np.full(5, 1e30, dtype=np.float64)
    high_x = np.full(5, -1e30, dtype=np.float64)
    max_r = np.zeros(5, dtype=np.float64)
    R_p = np.empty((3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    pts = np.empty((hg.pad_w.shape[1], 3), dtype=np.float64)

    yaws = (-26.0, 0.0, 26.0)
    pitches = (6.0, 14.0, 22.0)
    rolls = (-16.0, 0.0, 16.0)
    curls = (0.0, 0.5)
    nw0 = nw[0]; nw1 = nw[1]; nw2 = nw[2]

    for di in range(5):
        nv = hg.pad_n[di]
        l0 = lb[di, 0]; h0 = ub[di, 0]
        l1 = lb[di, 1] * 0.7; h1 = ub[di, 1] * 0.7
        l2 = lb[di, 2]; d2 = ub[di, 2] - l2
        l3 = lb[di, 3]; d3 = ub[di, 3] - l3
        lx = 1e30; hx = -1e30; mr = 0.0
        for yi in range(3):
            for pi in range(3):
                for ri in range(3):
                    palm_rot3_into(R_p, yaws[yi], pitches[pi], rolls[ri],
                                   hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
                    for ai in range(3):
                        lat = l0 if ai == 0 else (0.0 if ai == 1 else h0)
                        for bi in range(3):
                            lft = l1 if bi == 0 else (0.0 if bi == 1 else h1)
                            for ci in range(2):
                                curl = curls[ci]
                                finger_local_mats_into(
                                    m0, m1, m2, di, lat, lft, l2 + curl * d2, l3 + curl * d3, True,
                                    hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                                    hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                                    hg.child_zero, hg.child_axis, hg.child_sign,
                                )
                                eval_skin_world_into(
                                    pts, di, m0, m1, m2, R_p, nw,
                                    hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static,
                                )
                                for v in range(nv):
                                    dx = pts[v, 0] - nw0
                                    dy = pts[v, 1] - nw1
                                    dz = pts[v, 2] - nw2
                                    if dx < lx:
                                        lx = dx
                                    if dx > hx:
                                        hx = dx
                                    rv = math.sqrt(dx * dx + dy * dy + dz * dz)
                                    if rv > mr:
                                        mr = rv
        low_x[di] = lx
        high_x[di] = hx
        max_r[di] = mr
    return low_x, high_x, max_r


@njit(cache=True, nogil=True, inline='never')
def _solve_2f_6dof(
    d0, d1, pi0, pi1, dep0, dep1,
    w_init, w_pref, v_init, v_pref, lb, ub, w_lb, w_ub,
    w_reg, f_reg, max_iters, hg, u, scratch,
):
    """Zero-alloc 2-finger 6-DOF Gauss-Newton pose solver; writes solution into ``u`` and returns ``(max_e, max_p)``."""
    (u_lb, u_ub, u_try, r, r_try, J, A, L, g, y_ch, du,
     R_p, R_try, m0_a, m1_a, m2_a, m0_b, m1_b, m2_b, pm0, pm1, pm2,
     loc_a, loc_b, w_a, w_b, pts_tmp) = scratch

    nvar = 14
    nres = 22
    w_c = 1500.0
    w_p = 1100.0

    for j in range(6):
        u_lb[j] = w_lb[j]; u_ub[j] = w_ub[j]
        vj = w_init[j]
        if vj < u_lb[j]:
            vj = u_lb[j]
        elif vj > u_ub[j]:
            vj = u_ub[j]
        u[j] = vj
    for j in range(4):
        idx0 = 6 + j
        u_lb[idx0] = lb[d0, j]; u_ub[idx0] = ub[d0, j]
        v0 = v_init[d0, j]
        if v0 < u_lb[idx0]:
            v0 = u_lb[idx0]
        elif v0 > u_ub[idx0]:
            v0 = u_ub[idx0]
        u[idx0] = v0

        idx1 = 10 + j
        u_lb[idx1] = lb[d1, j]; u_ub[idx1] = ub[d1, j]
        v1 = v_init[d1, j]
        if v1 < u_lb[idx1]:
            v1 = u_lb[idx1]
        elif v1 > u_ub[idx1]:
            v1 = u_ub[idx1]
        u[idx1] = v1

    nv0 = hg.pad_n[d0]; nv1 = hg.pad_n[d1]

    palm_rot3_into(R_p, u[3], u[4], u[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
    t_p = u[:3]
    finger_local_mats_into(
        m0_a, m1_a, m2_a, d0, u[6], u[7], u[8], u[9], True,
        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
    )
    eval_skin_local_into(loc_a, d0, m0_a, m1_a, m2_a, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
    transform_pts_into(w_a, loc_a, nv0, R_p, t_p)
    dx0, dy0, dz0, cx0, cy0, cz0, zmin0 = smooth_pad_to_key_gap_n(
        w_a, nv0, d0, pi0, dep0, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
    )
    pen0 = neighbor_key_penetration_n(w_a, nv0, pi0, hg.keys_raw, -0.0010, 0.0010)

    finger_local_mats_into(
        m0_b, m1_b, m2_b, d1, u[10], u[11], u[12], u[13], True,
        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
    )
    eval_skin_local_into(loc_b, d1, m0_b, m1_b, m2_b, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
    transform_pts_into(w_b, loc_b, nv1, R_p, t_p)
    dx1, dy1, dz1, cx1, cy1, cz1, zmin1 = smooth_pad_to_key_gap_n(
        w_b, nv1, d1, pi1, dep1, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
    )
    pen1 = neighbor_key_penetration_n(w_b, nv1, pi1, hg.keys_raw, -0.0010, 0.0010)

    r[0] = dx0 * w_c; r[1] = dy0 * w_c; r[2] = dz0 * w_c; r[3] = pen0 * w_p
    r[4] = dx1 * w_c; r[5] = dy1 * w_c; r[6] = dz1 * w_c; r[7] = pen1 * w_p
    for j in range(6):
        r[8 + j] = (u[j] - w_pref[j]) * w_reg[j]
    for j in range(4):
        r[14 + j] = (u[6 + j] - v_pref[d0, j]) * f_reg[j]
        r[18 + j] = (u[10 + j] - v_pref[d1, j]) * f_reg[j]

    e0 = math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
    e1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
    max_e = e0 if e0 > e1 else e1
    max_p = pen0 if pen0 > pen1 else pen1
    cost = 0.0
    for i in range(nres):
        cost += r[i] * r[i]

    for i in range(nres):
        for j in range(nvar):
            J[i, j] = 0.0
    for j in range(6):
        J[8 + j, j] = w_reg[j]
    for j in range(4):
        J[14 + j, 6 + j] = f_reg[j]
        J[18 + j, 10 + j] = f_reg[j]

    lam = 1e-2
    for _ in range(max_iters):
        # Cols 0..2: exact analytical wrist XYZ shift (zero FK, zero LBS, zero exp)
        for j in range(3):
            step = 0.0003 if (u[j] + 0.0003 <= u_ub[j]) else -0.0003
            inv_s = 1.0 / step
            sx = step if j == 0 else 0.0
            sy = step if j == 1 else 0.0
            sz = step if j == 2 else 0.0
            ex0, ey0, ez0, _, _, _ = smooth_pad_gap_from_contact(
                cx0 + sx, cy0 + sy, cz0 + sz, zmin0 + sz, d0, pi0, dep0, hg.zones, hg.black_front_y,
            )
            ep0 = neighbor_key_penetration_shift_n(w_a, nv0, sx, sy, sz, pi0, hg.keys_raw, -0.0010, 0.0010)
            J[0, j] = (ex0 * w_c - r[0]) * inv_s
            J[1, j] = (ey0 * w_c - r[1]) * inv_s
            J[2, j] = (ez0 * w_c - r[2]) * inv_s
            J[3, j] = (ep0 * w_p - r[3]) * inv_s

            ex1, ey1, ez1, _, _, _ = smooth_pad_gap_from_contact(
                cx1 + sx, cy1 + sy, cz1 + sz, zmin1 + sz, d1, pi1, dep1, hg.zones, hg.black_front_y,
            )
            ep1 = neighbor_key_penetration_shift_n(w_b, nv1, sx, sy, sz, pi1, hg.keys_raw, -0.0010, 0.0010)
            J[4, j] = (ex1 * w_c - r[4]) * inv_s
            J[5, j] = (ey1 * w_c - r[5]) * inv_s
            J[6, j] = (ez1 * w_c - r[6]) * inv_s
            J[7, j] = (ep1 * w_p - r[7]) * inv_s

        # Cols 3..5: wrist rotation perturbations reusing cached wrist-local LBS
        for j in range(3, 6):
            step = 0.15 if (u[j] + 0.15 <= u_ub[j]) else -0.15
            inv_s = 1.0 / step
            yaw_t = u[3] + (step if j == 3 else 0.0)
            pit_t = u[4] + (step if j == 4 else 0.0)
            rol_t = u[5] + (step if j == 5 else 0.0)
            palm_rot3_into(R_try, yaw_t, pit_t, rol_t, hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)

            transform_pts_into(pts_tmp, loc_a, nv0, R_try, t_p)
            ex0, ey0, ez0, _, _, _, _ = smooth_pad_to_key_gap_n(
                pts_tmp, nv0, d0, pi0, dep0, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
            )
            ep0 = neighbor_key_penetration_n(pts_tmp, nv0, pi0, hg.keys_raw, -0.0010, 0.0010)
            J[0, j] = (ex0 * w_c - r[0]) * inv_s
            J[1, j] = (ey0 * w_c - r[1]) * inv_s
            J[2, j] = (ez0 * w_c - r[2]) * inv_s
            J[3, j] = (ep0 * w_p - r[3]) * inv_s

            transform_pts_into(pts_tmp, loc_b, nv1, R_try, t_p)
            ex1, ey1, ez1, _, _, _, _ = smooth_pad_to_key_gap_n(
                pts_tmp, nv1, d1, pi1, dep1, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
            )
            ep1 = neighbor_key_penetration_n(pts_tmp, nv1, pi1, hg.keys_raw, -0.0010, 0.0010)
            J[4, j] = (ex1 * w_c - r[4]) * inv_s
            J[5, j] = (ey1 * w_c - r[5]) * inv_s
            J[6, j] = (ez1 * w_c - r[6]) * inv_s
            J[7, j] = (ep1 * w_p - r[7]) * inv_s

        # Cols 6..13: partial-chain finger FK
        for fk in range(2):
            di = d0 if fk == 0 else d1
            pi_k = pi0 if fk == 0 else pi1
            dep_k = dep0 if fk == 0 else dep1
            nv_k = nv0 if fk == 0 else nv1
            b_col = 6 if fk == 0 else 10
            b_row = 0 if fk == 0 else 4
            bm0 = m0_a if fk == 0 else m0_b
            bm1 = m1_a if fk == 0 else m1_b
            q0 = u[b_col]; q1 = u[b_col + 1]; q2 = u[b_col + 2]; q3 = u[b_col + 3]
            for jl in range(4):
                col = b_col + jl
                step = 0.15 if (u[col] + 0.15 <= u_ub[col]) else -0.15
                inv_s = 1.0 / step
                if jl == 0:
                    finger_local_mats_into(
                        pm0, pm1, pm2, di, q0 + step, q1, q2, q3, True,
                        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_tmp, di, pm0, pm1, pm2, R_p, t_p, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                elif jl == 1:
                    finger_local_mats_into(
                        pm0, pm1, pm2, di, q0, q1 + step, q2, q3, True,
                        hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                        hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_tmp, di, pm0, pm1, pm2, R_p, t_p, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                elif jl == 2:
                    finger_child_m1_m2_into(
                        pm1, pm2, bm0, di, q2 + step, q3,
                        hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_tmp, di, bm0, pm1, pm2, R_p, t_p, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                else:
                    finger_child_m2_into(
                        pm2, bm1, di, q3 + step,
                        hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign,
                    )
                    eval_skin_world_into(pts_tmp, di, bm0, bm1, pm2, R_p, t_p, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                exk, eyk, ezk, _, _, _, _ = smooth_pad_to_key_gap_n(
                    pts_tmp, nv_k, di, pi_k, dep_k, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
                )
                epk = neighbor_key_penetration_n(pts_tmp, nv_k, pi_k, hg.keys_raw, -0.0010, 0.0010)
                J[b_row + 0, col] = (exk * w_c - r[b_row + 0]) * inv_s
                J[b_row + 1, col] = (eyk * w_c - r[b_row + 1]) * inv_s
                J[b_row + 2, col] = (ezk * w_c - r[b_row + 2]) * inv_s
                J[b_row + 3, col] = (epk * w_p - r[b_row + 3]) * inv_s

        for j in range(nvar):
            for m in range(j, nvar):
                s = 0.0
                for i in range(8):
                    s += J[i, j] * J[i, m]
                if j == m:
                    dj = J[8 + j, j]
                    s += dj * dj + lam + 1e-5
                A[j, m] = s
                A[m, j] = s
            sg = 0.0
            for i in range(8):
                sg += J[i, j] * r[i]
            sg += J[8 + j, j] * r[8 + j]
            g[j] = -sg

        for j in range(nvar):
            if (u[j] <= u_lb[j] + 1e-9 and g[j] < 0.0) or (u[j] >= u_ub[j] - 1e-9 and g[j] > 0.0):
                for m in range(nvar):
                    A[j, m] = 0.0
                    A[m, j] = 0.0
                A[j, j] = 1.0
                g[j] = 0.0

        if not _chol_solve_14(A, g, L, y_ch, du):
            du[:] = np.linalg.solve(A, g)

        sc = 1.0
        for j in range(nvar):
            lim = 0.025 if j < 3 else 16.0
            ad = abs(du[j])
            if ad * sc > lim:
                sc = lim / ad
        for j in range(nvar):
            vj = u[j] + du[j] * sc
            if vj < u_lb[j]:
                vj = u_lb[j]
            elif vj > u_ub[j]:
                vj = u_ub[j]
            u_try[j] = vj

        palm_rot3_into(R_try, u_try[3], u_try[4], u_try[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        t_try = u_try[:3]
        finger_local_mats_into(
            pm0, pm1, pm2, d0, u_try[6], u_try[7], u_try[8], u_try[9], True,
            hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
            hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
        )
        eval_skin_world_into(pts_tmp, d0, pm0, pm1, pm2, R_try, t_try, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
        tdx0, tdy0, tdz0, tcx0, tcy0, tcz0, tzmin0 = smooth_pad_to_key_gap_n(
            pts_tmp, nv0, d0, pi0, dep0, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
        )
        tpen0 = neighbor_key_penetration_n(pts_tmp, nv0, pi0, hg.keys_raw, -0.0010, 0.0010)

        finger_local_mats_into(
            pm0, pm1, pm2, d1, u_try[10], u_try[11], u_try[12], u_try[13], True,
            hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
            hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
        )
        eval_skin_world_into(pts_tmp, d1, pm0, pm1, pm2, R_try, t_try, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
        tdx1, tdy1, tdz1, tcx1, tcy1, tcz1, tzmin1 = smooth_pad_to_key_gap_n(
            pts_tmp, nv1, d1, pi1, dep1, hg.zones, hg.black_front_y, PAD_SMOOTH_TAU,
        )
        tpen1 = neighbor_key_penetration_n(pts_tmp, nv1, pi1, hg.keys_raw, -0.0010, 0.0010)

        r_try[0] = tdx0 * w_c; r_try[1] = tdy0 * w_c; r_try[2] = tdz0 * w_c; r_try[3] = tpen0 * w_p
        r_try[4] = tdx1 * w_c; r_try[5] = tdy1 * w_c; r_try[6] = tdz1 * w_c; r_try[7] = tpen1 * w_p
        for j in range(6):
            r_try[8 + j] = (u_try[j] - w_pref[j]) * w_reg[j]
        for j in range(4):
            r_try[14 + j] = (u_try[6 + j] - v_pref[d0, j]) * f_reg[j]
            r_try[18 + j] = (u_try[10 + j] - v_pref[d1, j]) * f_reg[j]

        c_try = 0.0
        for i in range(nres):
            c_try += r_try[i] * r_try[i]
        if c_try < cost:
            for j in range(nvar):
                u[j] = u_try[j]
            for i in range(nres):
                r[i] = r_try[i]
            cost = c_try
            te0 = math.sqrt(tdx0 * tdx0 + tdy0 * tdy0 + tdz0 * tdz0)
            te1 = math.sqrt(tdx1 * tdx1 + tdy1 * tdy1 + tdz1 * tdz1)
            max_e = te0 if te0 > te1 else te1
            max_p = tpen0 if tpen0 > tpen1 else tpen1
            cx0 = tcx0; cy0 = tcy0; cz0 = tcz0; zmin0 = tzmin0
            cx1 = tcx1; cy1 = tcy1; cz1 = tcz1; zmin1 = tzmin1
            for rr in range(3):
                for cc in range(3):
                    R_p[rr, cc] = R_try[rr, cc]
            finger_local_mats_into(
                m0_a, m1_a, m2_a, d0, u[6], u[7], u[8], u[9], True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
            )
            eval_skin_local_into(loc_a, d0, m0_a, m1_a, m2_a, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            transform_pts_into(w_a, loc_a, nv0, R_p, t_p)
            finger_local_mats_into(
                m0_b, m1_b, m2_b, d1, u[10], u[11], u[12], u[13], True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
            )
            eval_skin_local_into(loc_b, d1, m0_b, m1_b, m2_b, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            transform_pts_into(w_b, loc_b, nv1, R_p, t_p)

            lam = max(1e-4, lam * 0.35)
            if max_e < 0.00018 and max_p < 0.0003 and sc == 1.0:
                step_norm = 0.0
                for j in range(nvar):
                    step_norm += abs(du[j])
                if step_norm < 0.05:
                    break
        else:
            lam = min(1e6, lam * 5.0)
            if lam >= 1e6:
                break
    return max_e, max_p


@njit(cache=True, nogil=True, inline='never')
def _check_vtx_2f(d0, d1, pi0, pi1, wide_iv, is_15, u, hg, R_p, m0, m1, m2, pts):
    """Evaluate exact pad-vertex-to-key-roof feasibility error for two digits."""
    palm_rot3_into(R_p, u[3], u[4], u[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
    t_p = u[:3]
    ve = 0.0
    for fk in range(2):
        di = d0 if fk == 0 else d1
        pi_k = pi0 if fk == 0 else pi1
        bc = 6 if fk == 0 else 10
        nv = hg.pad_n[di]
        finger_local_mats_into(
            m0, m1, m2, di, u[bc], u[bc + 1], u[bc + 2], u[bc + 3], True,
            hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
            hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec, hg.child_zero, hg.child_axis, hg.child_sign,
        )
        eval_skin_world_into(pts, di, m0, m1, m2, R_p, t_p, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
        cx, cy, _, z_min = boltzmann_pad_contact_n(pts, nv, PAD_SMOOTH_TAU)
        kx0 = hg.keys_raw[pi_k, 0]; kx1 = hg.keys_raw[pi_k, 1]
        ky0 = hg.keys_raw[pi_k, 2]; ky1 = hg.keys_raw[pi_k, 3]
        kz_tgt = hg.keys_raw[pi_k, 4] - KEY_TRAVEL
        is_blk = hg.keys_raw[pi_k, 5] > 0.5
        if wide_iv and is_15:
            inset = 0.0008 if is_blk else 0.0018
            c_w = 0.35
        else:
            inset = 0.0020 if is_blk else 0.0040
            c_w = 0.55
        xl = kx0 + inset; xh = kx1 - inset
        cx_dx = (xl - cx) if cx < xl else ((cx - xh) if cx > xh else 0.0)
        cx_dy = (ky0 - cy) if cy < ky0 else ((cy - ky1) if cy > ky1 else 0.0)
        e_vtx = 1e30
        for v in range(nv):
            px = pts[v, 0]; py = pts[v, 1]; pz = pts[v, 2]
            dx = (kx0 - px) if px < kx0 else ((px - kx1) if px > kx1 else 0.0)
            dy = (ky0 - py) if py < ky0 else ((py - ky1) if py > ky1 else 0.0)
            dz = pz - kz_tgt
            dv = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dv < e_vtx:
                e_vtx = dv
        dz_m = z_min - kz_tgt
        e_cent = math.sqrt(cx_dx * cx_dx + cx_dy * cx_dy + dz_m * dz_m)
        e_k = e_vtx if e_vtx > c_w * e_cent else (c_w * e_cent)
        if e_k > ve:
            ve = e_k
    return ve


@njit(cache=True, nogil=True)
def _solve_pair_batch_chunk(
    i0, i1, jobs, is_right, nw_y, white_top_z,
    lb, ub, v_pref, v_curved, w_reg, f_reg, mps, hg,
    out_ok, out_err, out_strain,
):
    """GIL-free chunk worker solving pair feasibility jobs ``[i0, i1)``."""
    max_pad = hg.pad_w.shape[1]
    u = np.empty(14, dtype=np.float64)
    u2 = np.empty(14, dtype=np.float64)
    R_p = np.empty((3, 3), dtype=np.float64)
    pm0 = np.empty((4, 4), dtype=np.float64)
    pm1 = np.empty((4, 4), dtype=np.float64)
    pm2 = np.empty((4, 4), dtype=np.float64)
    pts_tmp = np.empty((max_pad, 3), dtype=np.float64)
    scratch = (
        np.empty(14, dtype=np.float64), np.empty(14, dtype=np.float64), np.empty(14, dtype=np.float64),
        np.empty(22, dtype=np.float64), np.empty(22, dtype=np.float64), np.empty((22, 14), dtype=np.float64),
        np.empty((14, 14), dtype=np.float64), np.empty((14, 14), dtype=np.float64),
        np.empty(14, dtype=np.float64), np.empty(14, dtype=np.float64), np.empty(14, dtype=np.float64),
        R_p, np.empty((3, 3), dtype=np.float64),
        np.empty((4, 4), dtype=np.float64), np.empty((4, 4), dtype=np.float64), np.empty((4, 4), dtype=np.float64),
        np.empty((4, 4), dtype=np.float64), np.empty((4, 4), dtype=np.float64), np.empty((4, 4), dtype=np.float64),
        pm0, pm1, pm2,
        np.empty((max_pad, 3), dtype=np.float64), np.empty((max_pad, 3), dtype=np.float64),
        np.empty((max_pad, 3), dtype=np.float64), np.empty((max_pad, 3), dtype=np.float64), pts_tmp,
    )

    w0 = np.empty(6, dtype=np.float64)
    w0_r = np.empty(6, dtype=np.float64)
    wlb = np.empty(6, dtype=np.float64)
    wub = np.empty(6, dtype=np.float64)
    vi = np.empty((5, 4), dtype=np.float64)
    dir_s = 1.0 if is_right else -1.0
    r_lo_p = -PLAY_ROLL_INWARD_DEG if is_right else -PLAY_ROLL_OUTWARD_DEG
    r_hi_p = PLAY_ROLL_OUTWARD_DEG if is_right else PLAY_ROLL_INWARD_DEG
    keys_raw = hg.keys_raw

    for idx in range(i0, i1):
        f1 = jobs[idx, 0]; f2 = jobs[idx, 1]
        p1 = jobs[idx, 2]; p2 = jobs[idx, 3]
        interval = p2 - p1
        d0 = f1 - 1; d1 = f2 - 1
        pi0 = p1 - 21; pi1 = p2 - 21
        xm = 0.25 * (keys_raw[pi0, 0] + keys_raw[pi0, 1] + keys_raw[pi1, 0] + keys_raw[pi1, 1])
        b1 = keys_raw[pi0, 5] > 0.5
        b2 = keys_raw[pi1, 5] > 0.5
        a_iv = abs(interval)
        wide_iv = a_iv >= 9
        is_15 = (f1 == 1 and f2 == 5)
        is_12_13 = (f1 == 1 and f2 <= 3)
        outer_wide = wide_iv and is_15
        kx0_m = 0.5 * (keys_raw[pi0, 0] + keys_raw[pi0, 1])
        kx1_m = 0.5 * (keys_raw[pi1, 0] + keys_raw[pi1, 1])
        span_x = abs(kx1_m - kx0_m)
        # Rig-calibrated honest anatomical span gate for non-outer pairs:
        # keeps short interior thumb pairs (1-2, 1-3) strictly gated at +0.018 m, keeps (1,4) & (1,5)
        # plannable so 3/4-note octave chords auto-roll in note_prep Pass 0 instead of being omitted,
        # and blocks genuinely impossible non-thumb stretches (f1 >= 2) past +0.028 m.
        if is_12_13 and span_x > mps[d0, d1] + 0.018:
            out_ok[idx] = False
            out_err[idx] = span_x - mps[d0, d1]
            out_strain[idx] = np.inf
            continue
        if (f1 >= 2) and span_x > mps[d0, d1] + 0.028:
            out_ok[idx] = False
            out_err[idx] = span_x - mps[d0, d1]
            out_strain[idx] = np.inf
            continue
        y_off = 0.036 if (b1 and b2) else (0.018 if (b1 or b2) else -0.004)
        pitch_init = 10.0 if outer_wide else 17.0
        z_lo_iv = (white_top_z + 0.011) if outer_wide else (white_top_z + 0.022)
        p_lo_iv = (PLAY_PITCH_FLOOR_DEG - 4.5) if outer_wide else PLAY_PITCH_FLOOR_DEG
        y_lo_iv = nw_y - (0.044 if outer_wide else 0.022)
        y_hi_iv = (nw_y + 0.042) if (b1 and b2) else (nw_y + 0.034)
        z_w0 = z_lo_iv + 0.008
        if white_top_z + 0.034 > z_w0:
            z_w0 = white_top_z + 0.034

        if not is_12_13:
            yaw_lo = -28.0; yaw_hi = 28.0
        elif is_right:
            # Right hand interior short thumb pairs: prevent 28-deg radial sideways twisting
            yaw_lo = -22.0; yaw_hi = 16.0
        else:
            # Left hand interior short thumb pairs: prevent 28-deg radial sideways twisting
            yaw_lo = -16.0; yaw_hi = 22.0

        w0[0] = xm; w0[1] = nw_y + y_off; w0[2] = z_w0; w0[3] = 0.0; w0[4] = pitch_init; w0[5] = 0.0
        wlb[0] = xm - 0.13; wlb[1] = y_lo_iv; wlb[2] = z_lo_iv; wlb[3] = yaw_lo; wlb[4] = p_lo_iv; wlb[5] = r_lo_p
        wub[0] = xm + 0.13; wub[1] = y_hi_iv; wub[2] = white_top_z + 0.065; wub[3] = yaw_hi; wub[4] = PLAY_PITCH_CEIL_DEG; wub[5] = r_hi_p

        for di_k in range(5):
            for c in range(4):
                vi[di_k, c] = v_pref[di_k, c]
        if wide_iv:
            if f1 == 1:
                vi[0, 0] = (ub[0, 0] * 0.90) if is_right else (lb[0, 0] * 0.90)
            if f2 == 5:
                vi[4, 0] = (lb[4, 0] * 0.90) if is_right else (ub[4, 0] * 0.90)
                vi[4, 2] = LONG_PIP_BOUNDS[0] + 2.0
                vi[4, 3] = LONG_DIP_BOUNDS[0] + 1.5

        _, pen = _solve_2f_6dof(
            d0, d1, pi0, pi1, KEY_TRAVEL, KEY_TRAVEL,
            w0, w0, vi, v_pref, lb, ub, wlb, wub, w_reg, f_reg, 42, hg, u, scratch,
        )
        vtx_err = _check_vtx_2f(d0, d1, pi0, pi1, wide_iv, is_15, u, hg, R_p, pm0, pm1, pm2, pts_tmp)
        ok_tol = 0.0018 if (is_15 and a_iv >= 12) else PAIR_OK_TOL_M
        ok = (vtx_err <= ok_tol) and (pen <= 0.0020)

        if not ok:
            signed_iv = dir_s * interval
            yaw_retry = (20.0 * dir_s) if signed_iv < 0.0 else ((-14.0 * dir_s) if (b1 != b2) else 0.0)
            w0_r[0] = xm; w0_r[1] = nw_y + y_off - 0.016; w0_r[2] = white_top_z + 0.032
            w0_r[3] = yaw_retry; w0_r[4] = 17.5 if a_iv < 10 else 9.5; w0_r[5] = 0.0
            vi_r = v_curved if a_iv < 10 else vi
            _, pen2 = _solve_2f_6dof(
                d0, d1, pi0, pi1, KEY_TRAVEL, KEY_TRAVEL,
                w0_r, w0_r, vi_r, vi_r, lb, ub, wlb, wub, w_reg, f_reg, 46, hg, u2, scratch,
            )
            ve2 = _check_vtx_2f(d0, d1, pi0, pi1, wide_iv, is_15, u2, hg, R_p, pm0, pm1, pm2, pts_tmp)
            if (ve2 <= ok_tol and pen2 <= 0.0020) or (ve2 < vtx_err and pen2 <= pen + 0.0005):
                for j in range(14):
                    u[j] = u2[j]
                vtx_err = ve2; pen = pen2
                ok = (vtx_err <= ok_tol) and (pen <= 0.0020)

        if ok:
            st = 0.0
            for fk in range(2):
                di = d0 if fk == 0 else d1
                v_lat = u[6] if fk == 0 else u[10]
                v_mcp = u[7] if fk == 0 else u[11]
                lim = ub[di, 0] if v_lat >= 0.0 else abs(lb[di, 0])
                if lim < 1.0:
                    lim = 1.0
                frac = abs(v_lat) / lim
                if frac > 0.55:
                    df = frac - 0.55
                    st += df * df * 1.25
                if di > 0 and v_mcp > 0.0:
                    st += (v_mcp / 10.0) * (v_mcp / 10.0) * 0.25
            yw = (abs(u[3]) - 16.0) / 22.0
            if yw > 0.0:
                st += yw * yw * 0.40
            if u[2] < white_top_z + 0.024:
                dz_c = (white_top_z + 0.024 - u[2]) / 0.008
                st += dz_c * dz_c * 0.20
            if (b1 and b2) and a_iv >= 12:
                st += 0.10
            # Taubman in-and-out penalty: short thumb on a black key paired with a nearby white-key
            # long finger (d2/d3) pushes the palm deep into the black-key bank and risks neighbor clipping.
            if ((f1 == 1 and b1 and not b2 and f2 <= 3) or (f2 == 1 and b2 and not b1 and f1 <= 3)) and a_iv <= 6:
                st += 0.14
            if vtx_err > PAIR_OK_TOL_M:
                st += 0.12
            if st > 0.72:
                st = 0.72
        else:
            st = np.inf

        out_ok[idx] = ok
        out_err[idx] = vtx_err
        out_strain[idx] = st


def compute_v2_tables(rig_path):
    """Compute ``(table, errors, strain, envelopes, radii)`` using compiled multi-threaded 6-DOF solver."""
    rig = Rig(rig_path)
    table = np.zeros((2, 5, 5, 12, 2 * MAX_INTERVAL + 1), dtype=bool)
    errors = np.full(table.shape, np.inf, dtype=np.float64)
    strain = np.full(table.shape, np.inf, dtype=np.float64)
    envelopes = {'L': {}, 'R': {}}
    radii = {'L': {}, 'R': {}}

    w_reg = np.array([1.0, 12.0, 8.0, 0.03, 0.04, 0.04], dtype=np.float64)
    f_reg = np.array([0.012, 0.010, 0.010, 0.010], dtype=np.float64)
    v_pref = np.stack([SHAPE_ELONGATED[d].astype(np.float64) for d in DIGITS], axis=0)
    v_curved = np.stack([SHAPE_CURVED[d].astype(np.float64) for d in DIGITS], axis=0)

    for hi, hand in enumerate(('L', 'R')):
        g = V2HandGeometry(rig, hand)
        pk = g.packed
        hg = pack_hand_geom(pk)
        base = REFERENCE_OCTAVE[hand]
        is_right = (hand == 'R')
        dir_s = 1 if is_right else -1

        nw = np.ascontiguousarray(g.neutral_wrist, dtype=np.float64)
        low_x, high_x, max_r = _sample_envelopes_nb(nw, pk['lb'], pk['ub'], hg)
        for di, d in enumerate(DIGITS):
            envelopes[hand][str(d)] = {'low_x': float(low_x[di]), 'high_x': float(high_x[di])}
            radii[hand][str(d)] = float(max_r[di])

        job_list = []
        for f1, f2 in PAIRS:
            for pc in range(12):
                p1 = base + pc
                for interval in range(-MAX_INTERVAL, MAX_INTERVAL + 1):
                    if interval == 0:
                        continue
                    p2 = p1 + interval
                    if p2 < 21 or p2 > 108:
                        continue
                    signed_iv = dir_s * interval
                    if f1 > 1 and signed_iv < -3:
                        continue
                    if f1 == 1 and signed_iv < -7:
                        continue
                    if f1 > 1 and signed_iv > 10:
                        continue
                    job_list.append((f1, f2, p1, p2))

        jobs = np.asarray(job_list, dtype=np.int64)
        n_jobs = len(jobs)
        out_ok = np.zeros(n_jobs, dtype=np.bool_)
        out_err = np.full(n_jobs, np.inf, dtype=np.float64)
        out_strain = np.full(n_jobs, np.inf, dtype=np.float64)

        dispatch_chunks(
            _solve_pair_batch_chunk, n_jobs,
            jobs, is_right, float(nw[1]), float(g.white_top_z),
            pk['lb'], pk['ub'], v_pref, v_curved, w_reg, f_reg,
            np.ascontiguousarray(g.max_pair_span, dtype=np.float64), hg,
            out_ok, out_err, out_strain,
            min_per_chunk=32, max_chunks=DEFAULT_WORKERS * 2,
        )

        for idx in range(n_jobs):
            f1 = int(jobs[idx, 0]); f2 = int(jobs[idx, 1])
            p1 = int(jobs[idx, 2]); p2 = int(jobs[idx, 3])
            ok = bool(out_ok[idx])
            vtx_err = float(out_err[idx])
            st = float(out_strain[idx])
            for a, pa, b, pb in ((f1, p1, f2, p2), (f2, p2, f1, p1)):
                slot = (hi, a - 1, b - 1, pa % 12, pb - pa + MAX_INTERVAL)
                table[slot] = ok
                errors[slot] = vtx_err
                strain[slot] = st

    return table, errors, strain, envelopes, radii


def load_or_compute_v2(rig_path):
    """Load cached 6-DOF pair/strain/envelope tables next to ``rig_path``, or compute and cache them."""
    import json
    rig_path = Path(rig_path)
    tag = f'{_rig_digest(rig_path)}_{_v2_code_digest()}'
    npz_path = rig_path.parent / f'pairs_v2_{tag}.npz'
    env_path = rig_path.parent / f'hand_tables_v2_{tag}.json'
    if npz_path.exists() and env_path.exists():
        z = np.load(npz_path)
        meta = json.loads(env_path.read_text(encoding='utf-8'))
        return z['table'], z['errors'], z['strain'], meta['envelopes'], meta['radii']

    table, errors, strain, envelopes, radii = compute_v2_tables(rig_path)
    np.savez_compressed(npz_path, table=table, errors=errors, strain=strain)
    env_path.write_text(json.dumps({'envelopes': envelopes, 'radii': radii}, indent=2), encoding='utf-8')
    return table, errors, strain, envelopes, radii
