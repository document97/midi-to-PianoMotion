"""Compiled 60 Hz coupled 26-DOF per-frame Hessian assembly & matching scalar objective.

All hand-shape biomechanical rules and wrist priors are shared identically between analytical
Gauss-Newton Hessian assembly and scalar backtracking via ONE single-source compiled evaluator
``_eval_frame_biomech_and_priors`` backed by ``biomechanics.py`` and ``config.py``.

Active key contacts support Augmented Lagrangian multipliers ``win.lam_hit (T, 5, 3)`` so
feasible contacts converge to sub-mm accuracy independently of soft hand-shape aesthetic weights.

Runs strictly as serial ``@njit(cache=True, nogil=True)`` chunk workers dispatched via ``nb_pool``
(zero OpenMP / ``prange``), with typed ``NamedTuple`` packs from ``packs.py``.
"""
import math

import numpy as np
from numba import njit

from ..arm import ELBOW_FOLLOW
from ..nb_pool import DEFAULT_WORKERS, dispatch_chunks, ensure_compiled
from .biomechanics import (
    eval_collateral_ligament,
    eval_digit_arch_walls,
    eval_elbow_reach_angle,
    eval_elbow_vel_guard_res,
    eval_jt_cohesion_pair,
    eval_pip_dip_synergy,
    eval_web_fan_equalization,
    eval_web_spread_pair,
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
    ELBOW_VEL_GUARD_K,
    PAD_SMOOTH_TAU,
    Q_IDLE_D1_MULT,
    Q_IDLE_D2_MULT,
    Q_IDLE_D3_MULT,
)
from .kernels import (
    boltzmann_pad_contact_n,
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
    seg_seg_dist,
    smooth_pad_gap_from_contact,
    transform_pts_into,
    transform_pts_subset_into,
)


# ==============================================================================
# Shared 3D Phalanx Capsule Geometry & Digit Contact Helpers
# ==============================================================================
@njit(cache=True, nogil=True)
def digit_world_joints_into(out_pts, m0, m1, m2, R0, t0, tip_len):
    """Zero-alloc world-space ``(h0, h1, h2, h3)`` joint/tip positions into ``out_pts[4, 3]``."""
    for r in range(3):
        r0 = R0[r, 0]; r1 = R0[r, 1]; r2 = R0[r, 2]; tr = t0[r]
        out_pts[0, r] = r0 * m0[0, 3] + r1 * m0[1, 3] + r2 * m0[2, 3] + tr
        out_pts[1, r] = r0 * m1[0, 3] + r1 * m1[1, 3] + r2 * m1[2, 3] + tr
        out_pts[2, r] = r0 * m2[0, 3] + r1 * m2[1, 3] + r2 * m2[2, 3] + tr
    ax0 = R0[0, 0] * m2[0, 1] + R0[0, 1] * m2[1, 1] + R0[0, 2] * m2[2, 1]
    ax1 = R0[1, 0] * m2[0, 1] + R0[1, 1] * m2[1, 1] + R0[1, 2] * m2[2, 1]
    ax2 = R0[2, 0] * m2[0, 1] + R0[2, 1] * m2[1, 1] + R0[2, 2] * m2[2, 1]
    nrm = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    inv = tip_len / (nrm if nrm > 1e-12 else 1e-12)
    out_pts[3, 0] = out_pts[2, 0] + ax0 * inv
    out_pts[3, 1] = out_pts[2, 1] + ax1 * inv
    out_pts[3, 2] = out_pts[2, 2] + ax2 * inv


@njit(cache=True, nogil=True)
def pair_capsule_rms(pts_a, pts_b, rad_a, rad_b, skip_root, margin):
    """C1 smooth RMS interpenetration across all phalanx segment pairs of two adjacent digits."""
    s2 = 0.0
    for i in range(3):
        ax0, ay0, az0 = pts_a[i, 0], pts_a[i, 1], pts_a[i, 2]
        ax1, ay1, az1 = pts_a[i + 1, 0], pts_a[i + 1, 1], pts_a[i + 1, 2]
        ra = rad_a[i]
        for j in range(3):
            if skip_root and i == 0 and j == 0:
                continue
            d = seg_seg_dist(
                ax0, ay0, az0, ax1, ay1, az1,
                pts_b[j, 0], pts_b[j, 1], pts_b[j, 2],
                pts_b[j + 1, 0], pts_b[j + 1, 1], pts_b[j + 1, 2],
            )
            ov = (ra + rad_b[j] + margin) - d
            if ov > 0.0:
                s2 += ov * ov
    return math.sqrt(s2) if s2 > 0.0 else 0.0


@njit(cache=True, nogil=True)
def bimanual_capsule_rms(self_joints, self_rad, other_joints, other_rad, margin):
    """C1 smooth RMS 3D clearance violation between this hand's 5 fingers and the other hand's 5 fingers."""
    s2 = 0.0
    for a in range(5):
        ax0, ay0, az0 = self_joints[a, 0, 0], self_joints[a, 0, 1], self_joints[a, 0, 2]
        ax1, ay1, az1 = self_joints[a, 3, 0], self_joints[a, 3, 1], self_joints[a, 3, 2]
        ra = self_rad[a, 1] + 0.002
        for b in range(5):
            bx0, by0, bz0 = other_joints[b, 0, 0], other_joints[b, 0, 1], other_joints[b, 0, 2]
            bx1, by1, bz1 = other_joints[b, 3, 0], other_joints[b, 3, 1], other_joints[b, 3, 2]
            rb = other_rad[b, 1] + 0.002
            d = seg_seg_dist(ax0, ay0, az0, ax1, ay1, az1, bx0, by0, bz0, bx1, by1, bz1)
            ov = (ra + rb + margin) - d
            if ov > 0.0:
                s2 += ov * ov
    return math.sqrt(s2) if s2 > 0.0 else 0.0


@njit(cache=True, nogil=True)
def eval_digit_from_contact(
    di, cx, cy, cz, z_min, pen_in, p_act, dep, p_hov, hw, h_height, p_rel, u_rel, kd128_row, hg, s_neck_open=1.0,
):
    """Exact contact/hover ``(dx, dy, dz, pen, cx, cy)`` from precomputed pad contact & clearance."""
    keys_raw = hg.keys_raw
    zones = hg.zones
    if p_act >= 21:
        pi = p_act - 21
        dx, dy, dz, _, _, _ = smooth_pad_gap_from_contact(
            cx, cy, cz, z_min, di, pi, dep, zones, hg.black_front_y, s_neck_open,
        )
        return dx, dy, dz, pen_in, cx, cy
    dx, dy, dz, pen = eval_idle_hover_contact(
        di, cx, cy, cz, pen_in, p_hov, hw, h_height, p_rel, u_rel,
        kd128_row, keys_raw, zones, hg.black_front_y, s_neck_open, 0.45, 0.30,
    )
    return dx, dy, dz, pen, cx, cy


# ==============================================================================
# Single-Source Per-Frame Biomechanics, Posture & Wrist Prior Evaluator
# ==============================================================================
@njit(cache=True, nogil=True)
def _eval_frame_biomech_and_priors(
    t, xt, aw_t, wf_t, act_any_t, wall_scale, win, rig, wts, H_t, g_t, compute_hg,
):
    """Single-source per-frame analytical biomechanics & wrist priors shared 1-to-1 by Hessian & cost.

    When ``compute_hg`` is True, accumulates exact Gauss-Newton ``(H_t, g_t)``; when False, returns
    the exact matching scalar objective ``c_t`` with zero gradient/Hessian work.
    """
    c_t = 0.0
    w_scales = wts.w_scales
    w_lb6 = rig.w_lb6
    w_ub6 = rig.w_ub6
    q_lb = rig.q_lb
    q_ub = rig.q_ub
    side = rig.side
    white_top = rig.white_top
    n_act_t = 0
    for di_cnt in range(5):
        if win.act_p[t, di_cnt] >= 21:
            n_act_t += 1
    chord_t = 1.0 if n_act_t >= 2 else 0.0

    # 1. Per-digit arch springs, C2 posture walls, hard box bounds, PIP-DIP synergy & collateral ligament
    for di in range(5):
        bq = 6 + di * 4
        q0 = xt[bq]; q1 = xt[bq + 1]; q2 = xt[bq + 2]; q3 = xt[bq + 3]
        p_a = win.act_p[t, di]
        dep = win.act_dep[t, di]
        act_u = win.act_blend[t, di]
        p_r = win.rel_p[t, di]
        ur = win.rel_blend[t, di]
        dep_arch = dep if p_a >= 21 else (win.kd128[t, p_r] if (p_r >= 21 and ur > 0.0) else 0.0)

        ra0, d0, ra1, d1, ra2, d2, ra3, d3, rl, drl, rm, drm, rp, drp, rd, drd = eval_digit_arch_walls(
            di, q0, q1, q2, q3,
            win.q_pref[t, di, 0], win.q_pref[t, di, 1], win.q_pref[t, di, 2], win.q_pref[t, di, 3],
            dep_arch, act_u, wf_t, 1.0, wall_scale, chord_t,
        )
        if compute_hg:
            g_t[bq]     += d0 * ra0 + drl * rl
            g_t[bq + 1] += d1 * ra1 + drm * rm
            g_t[bq + 2] += d2 * ra2 + drp * rp
            g_t[bq + 3] += d3 * ra3 + drd * rd
            H_t[bq, bq]         += d0 * d0 + drl * drl
            H_t[bq + 1, bq + 1] += d1 * d1 + drm * drm
            H_t[bq + 2, bq + 2] += d2 * d2 + drp * drp
            H_t[bq + 3, bq + 3] += d3 * d3 + drd * drd
        else:
            c_t += 0.5 * (ra0 * ra0 + ra1 * ra1 + ra2 * ra2 + ra3 * ra3 + rl * rl + rm * rm + rp * rp + rd * rd)

        for k in range(4):
            qv = xt[bq + k]
            if qv < q_lb[di, k]:
                if compute_hg:
                    g_t[bq + k] += 324.0 * (qv - q_lb[di, k])
                    H_t[bq + k, bq + k] += 324.0
                else:
                    eb = 18.0 * (qv - q_lb[di, k])
                    c_t += 0.5 * eb * eb
            elif qv > q_ub[di, k]:
                if compute_hg:
                    g_t[bq + k] += 324.0 * (qv - q_ub[di, k])
                    H_t[bq + k, bq + k] += 324.0
                else:
                    eb = 18.0 * (qv - q_ub[di, k])
                    c_t += 0.5 * eb * eb

        if di > 0 and wall_scale > 0.0:
            r_syn, j2, j3 = eval_pip_dip_synergy(di, q2, q3, act_u, wall_scale)
            if compute_hg:
                i2 = bq + 2; i3 = bq + 3
                g_t[i2] += j2 * r_syn; g_t[i3] += j3 * r_syn
                H_t[i2, i2] += j2 * j2; H_t[i3, i3] += j3 * j3
                H_t[i2, i3] += j2 * j3; H_t[i3, i2] += j2 * j3
            else:
                c_t += 0.5 * r_syn * r_syn

            rc, jc0, jc1 = eval_collateral_ligament(di, q0, q1, q_lb[di, 0], q_ub[di, 0], wf_t, wall_scale)
            if rc != 0.0:
                if compute_hg:
                    ib0 = bq; ib1 = bq + 1
                    g_t[ib0] += jc0 * rc; g_t[ib1] += jc1 * rc
                    H_t[ib0, ib0] += jc0 * jc0; H_t[ib1, ib1] += jc1 * jc1
                    H_t[ib0, ib1] += jc0 * jc1; H_t[ib1, ib0] += jc0 * jc1
                else:
                    c_t += 0.5 * rc * rc

    # 2. Inter-finger web spread, Juncturae Tendinum cohesion & even long-finger fan equalization
    if wall_scale > 0.0:
        for pa in range(4):
            pb = pa + 1
            ia0 = 6 + pa * 4; ib0 = 6 + pb * 4
            rw, jaw, jbw, r_lim, jal, jbl = eval_web_spread_pair(
                pa, xt[ia0], xt[ib0],
                rig.web_rest[pa], rig.web_slope[pa], rig.web_wsign[pa], rig.web_wsign[pb],
                wf_t, wall_scale, chord_t,
            )
            if compute_hg:
                g_t[ia0] += jaw * rw; g_t[ib0] += jbw * rw
                H_t[ia0, ia0] += jaw * jaw; H_t[ib0, ib0] += jbw * jbw
                H_t[ia0, ib0] += jaw * jbw; H_t[ib0, ia0] += jaw * jbw
                if r_lim != 0.0:
                    g_t[ia0] += jal * r_lim; g_t[ib0] += jbl * r_lim
                    H_t[ia0, ia0] += jal * jal; H_t[ib0, ib0] += jbl * jbl
                    H_t[ia0, ib0] += jal * jbl; H_t[ib0, ia0] += jal * jbl
            else:
                c_t += 0.5 * (rw * rw + r_lim * r_lim)

            r_mcp, w_mcp, r_jlim, j_jlim, r_pip, w_pip = eval_jt_cohesion_pair(
                pa, xt[ia0 + 1], xt[ib0 + 1], xt[ia0 + 2], xt[ib0 + 2],
                win.act_blend[t, pa], win.act_blend[t, pb], wf_t, wall_scale,
            )
            if compute_hg:
                if w_mcp > 0.0:
                    ia1 = ia0 + 1; ib1 = ib0 + 1
                    w2 = w_mcp * w_mcp
                    g_t[ia1] -= w_mcp * r_mcp; g_t[ib1] += w_mcp * r_mcp
                    H_t[ia1, ia1] += w2; H_t[ib1, ib1] += w2
                    H_t[ia1, ib1] -= w2; H_t[ib1, ia1] -= w2
                    if r_jlim != 0.0:
                        jl2 = j_jlim * j_jlim
                        g_t[ia1] -= j_jlim * r_jlim; g_t[ib1] += j_jlim * r_jlim
                        H_t[ia1, ia1] += jl2; H_t[ib1, ib1] += jl2
                        H_t[ia1, ib1] -= jl2; H_t[ib1, ia1] -= jl2
                if w_pip > 0.0:
                    ia2 = ia0 + 2; ib2 = ib0 + 2
                    wp2 = w_pip * w_pip
                    g_t[ia2] -= w_pip * r_pip; g_t[ib2] += w_pip * r_pip
                    H_t[ia2, ia2] += wp2; H_t[ib2, ib2] += wp2
                    H_t[ia2, ib2] -= wp2; H_t[ib2, ia2] -= wp2
            else:
                c_t += 0.5 * (r_mcp * r_mcp + r_jlim * r_jlim + r_pip * r_pip)

        i2 = 10; i3 = 14; i4 = 18; i5 = 22
        (r12, j12_2, j12_3, j12_4,
         r23, j23_3, j23_4, j23_5,
         r13, j13_2, j13_3, j13_4, j13_5) = eval_web_fan_equalization(
            xt[i2], xt[i3], xt[i4], xt[i5],
            rig.web_rest[1], rig.web_rest[2], rig.web_rest[3],
            rig.web_slope[1], rig.web_slope[2], rig.web_slope[3],
            rig.web_wsign[1], rig.web_wsign[2], rig.web_wsign[3], rig.web_wsign[4],
            win.act_blend[t, 1], win.act_blend[t, 2], win.act_blend[t, 3],
            wf_t, wall_scale,
        )
        if compute_hg:
            g_t[i2] += j12_2 * r12 + j13_2 * r13
            g_t[i3] += j12_3 * r12 + j23_3 * r23 + j13_3 * r13
            g_t[i4] += j12_4 * r12 + j23_4 * r23 + j13_4 * r13
            g_t[i5] += j23_5 * r23 + j13_5 * r13
            H_t[i2, i2] += j12_2 * j12_2 + j13_2 * j13_2
            H_t[i3, i3] += j12_3 * j12_3 + j23_3 * j23_3 + j13_3 * j13_3
            H_t[i4, i4] += j12_4 * j12_4 + j23_4 * j23_4 + j13_4 * j13_4
            H_t[i5, i5] += j23_5 * j23_5 + j13_5 * j13_5
            h23 = j12_2 * j12_3 + j13_2 * j13_3
            h24 = j12_2 * j12_4 + j13_2 * j13_4
            h25 = j13_2 * j13_5
            h34 = j12_3 * j12_4 + j23_3 * j23_4 + j13_3 * j13_4
            h35 = j23_3 * j23_5 + j13_3 * j13_5
            h45 = j23_4 * j23_5 + j13_4 * j13_5
            H_t[i2, i3] += h23; H_t[i3, i2] += h23
            H_t[i2, i4] += h24; H_t[i4, i2] += h24
            H_t[i2, i5] += h25; H_t[i5, i2] += h25
            H_t[i3, i4] += h34; H_t[i4, i3] += h34
            H_t[i3, i5] += h35; H_t[i5, i3] += h35
            H_t[i4, i5] += h45; H_t[i5, i4] += h45
        else:
            c_t += 0.5 * (r12 * r12 + r23 * r23 + r13 * r13)

    # 3. Wrist ergonomic preferences + rig-calibrated smooth playing-envelope C2 barriers
    ae_t = win.act_env[t]
    y_floor_t, y_ceil_t, z_floor_t, z_ceil_t, p_floor_t, p_ceil_t, r_lo_t, r_hi_t = eval_wrist_playing_corridor(
        aw_t, ae_t, wf_t,
        rig.y_lo_play, rig.z_lo_play, rig.r_lo_play, rig.r_hi_play, rig.nw_y, white_top, w_lb6, w_ub6, chord_t,
    )
    for j in range(6):
        pref_w = eval_wrist_pref_weight(j, aw_t, ae_t, win.dist_act[t], wf_t, False) * win.w_pref_boost[t, j]
        if j == 3 and n_act_t >= 2:
            pref_w *= (0.38 if n_act_t == 2 else 0.22)
        sc = pref_w / w_scales[j]
        if compute_hg:
            g_t[j] += (sc * sc) * (xt[j] - win.w_pref[t, j])
            H_t[j, j] += sc * sc
        else:
            ew = sc * (xt[j] - win.w_pref[t, j])
            c_t += 0.5 * ew * ew

        lo_j = y_floor_t if j == 1 else (z_floor_t if j == 2 else (p_floor_t if j == 4 else (r_lo_t if j == 5 else w_lb6[j])))
        hi_j = y_ceil_t if j == 1 else (z_ceil_t if j == 2 else (p_ceil_t if j == 4 else (r_hi_t if j == 5 else w_ub6[j])))
        rb, jb = eval_wrist_corridor_wall(j, xt[j], lo_j, hi_j, w_scales[j])
        if rb != 0.0:
            if compute_hg:
                g_t[j] += jb * rb
                H_t[j, j] += jb * jb
            else:
                c_t += 0.5 * rb * rb

    # 4. Two-stage C2 shoulder arm-reach guard (soft cushion + steep elbow-singularity barrier)
    if rig.has_sh:
        dv0 = xt[0] - win.sh_arr[t, 0]
        dv1 = xt[1] - win.sh_arr[t, 1]
        dv2 = xt[2] - win.sh_arr[t, 2]
        dist_arm = math.sqrt(dv0 * dv0 + dv1 * dv1 + dv2 * dv2)
        if dist_arm > rig.r_soft_lim and dist_arm > 1e-6:
            u0 = dv0 / dist_arm; u1 = dv1 / dist_arm; u2 = dv2 / dist_arm
            # Attenuate soft reach cushion on idle frames so outer-register hands stay poised
            # instead of getting yanked inward during air gaps; hard singularity wall stays 100%.
            k_soft_arm = ARM_REACH_GUARD_K * (0.05 + 0.95 * ae_t)
            h_r, dh_r = smooth_hinge(dist_arm - rig.r_soft_lim, ARM_REACH_HINGE_DELTA_M)
            r_arm = k_soft_arm * h_r
            if compute_hg:
                j_rad = k_soft_arm * dh_r
                jr_r = j_rad * r_arm
                jr2 = j_rad * j_rad
                g_t[0] += jr_r * u0; g_t[1] += jr_r * u1; g_t[2] += jr_r * u2
                H_t[0, 0] += jr2 * u0 * u0; H_t[0, 1] += jr2 * u0 * u1; H_t[0, 2] += jr2 * u0 * u2
                H_t[1, 0] += jr2 * u1 * u0; H_t[1, 1] += jr2 * u1 * u1; H_t[1, 2] += jr2 * u1 * u2
                H_t[2, 0] += jr2 * u2 * u0; H_t[2, 1] += jr2 * u2 * u1; H_t[2, 2] += jr2 * u2 * u2
            else:
                c_t += 0.5 * r_arm * r_arm
            r_hard_lim = rig.r_soft_lim * (ARM_REACH_HARD_RATIO / ARM_REACH_SOFT_RATIO)
            if dist_arm > r_hard_lim:
                h_rh, dh_rh = smooth_hinge(dist_arm - r_hard_lim, ARM_REACH_HARD_DELTA_M)
                r_arm_h = ARM_REACH_HARD_K * h_rh
                if compute_hg:
                    j_rh = ARM_REACH_HARD_K * dh_rh
                    jr_rh = j_rh * r_arm_h
                    jr2_h = j_rh * j_rh
                    g_t[0] += jr_rh * u0; g_t[1] += jr_rh * u1; g_t[2] += jr_rh * u2
                    H_t[0, 0] += jr2_h * u0 * u0; H_t[0, 1] += jr2_h * u0 * u1; H_t[0, 2] += jr2_h * u0 * u2
                    H_t[1, 0] += jr2_h * u1 * u0; H_t[1, 1] += jr2_h * u1 * u1; H_t[1, 2] += jr2_h * u1 * u2
                    H_t[2, 0] += jr2_h * u2 * u0; H_t[2, 1] += jr2_h * u2 * u1; H_t[2, 2] += jr2_h * u2 * u2
                else:
                    c_t += 0.5 * r_arm_h * r_arm_h

    # 5. Forearm wrist radial/ulnar deviation guard
    if aw_t < 0.35:
        fx = 0.0; fy = 0.0; dfx_dwx = 0.0
        if rig.has_el:
            fx = xt[0] - win.el_arr[t, 0]
            fy = xt[1] - win.el_arr[t, 1]
            dfx_dwx = 1.0
        elif rig.has_sh:
            rest_ex = win.sh_arr[t, 0] + side * 0.045
            el_x = rest_ex + ELBOW_FOLLOW * (xt[0] - rest_ex)
            fx = xt[0] - el_x
            fy = xt[1] - (win.sh_arr[t, 1] + 0.055)
            dfx_dwx = 1.0 - ELBOW_FOLLOW
        if fy > 0.03:
            fyaw = math.degrees(math.atan2(fx, fy))
            # Keep full anti-flare alignment in air & single-note play; yield cleanly on 2+/3+/4+ chords
            # so wrist-yaw guards never pull cross-center chord thumbs/pinkies off their keys.
            dev_chord_sc = 1.0 if n_act_t <= 1 else (0.28 if n_act_t == 2 else 0.12)
            r_dev, j_dev = eval_wrist_dev_guard(xt[3], fyaw, side, dev_chord_sc * (1.0 - 0.35 * wf_t), chord_t)
            if r_dev != 0.0:
                if compute_hg:
                    inv_r2 = (180.0 / math.pi) / (fx * fx + fy * fy)
                    j0 = j_dev * (fy * inv_r2) * dfx_dwx
                    j1 = j_dev * (-fx * inv_r2)
                    j3 = j_dev
                    g_t[0] += j0 * r_dev
                    g_t[1] += j1 * r_dev
                    g_t[3] += j3 * r_dev
                    H_t[0, 0] += j0 * j0
                    H_t[0, 1] += j0 * j1; H_t[1, 0] += j0 * j1
                    H_t[0, 3] += j0 * j3; H_t[3, 0] += j0 * j3
                    H_t[1, 1] += j1 * j1
                    H_t[1, 3] += j1 * j3; H_t[3, 1] += j1 * j3
                    H_t[3, 3] += j3 * j3
                else:
                    c_t += 0.5 * r_dev * r_dev

    # 6. Anticipatory C2 bimanual left-over-right crossing vertical clearance
    if rig.has_other and aw_t < 0.35 and win.other_w[t, 2] > white_top - 0.025:
        if abs(xt[0] - win.other_w[t, 0]) < 0.25 and abs(xt[2] - win.other_w[t, 2]) < 0.11:
            signed_gap = (win.other_w[t, 0] - xt[0]) if side < 0.0 else (xt[0] - win.other_w[t, 0])
            if side < 0.0 and signed_gap < 0.085:
                u_cr = (0.085 - signed_gap) / 0.060
                if u_cr >= 1.0:
                    s_cr = 1.0; ds_dx0 = 0.0
                else:
                    s_cr = u_cr * u_cr * (3.0 - 2.0 * u_cr)
                    ds_dx0 = (6.0 * u_cr * (1.0 - u_cr)) / 0.060
                z_top_other = win.other_w[t, 2]
                for ob in range(5):
                    for oj in range(4):
                        if win.other_joints[t, ob, oj, 2] > z_top_other:
                            z_top_other = win.other_joints[t, ob, oj, 2]
                z_need = z_top_other + 0.052
                if xt[2] < z_need:
                    h_cr, dh_cr = smooth_hinge(z_need - xt[2], 0.008)
                    # Full anticipatory lift during free-air crossing flight; yield cleanly when
                    # Left hand is actively depressing keys so crossing chords never float off keys.
                    cr_gate = 1.0 - 0.85 * ae_t
                    k_cr = 420.0 * s_cr * cr_gate
                    r_cr = k_cr * h_cr
                    if compute_hg:
                        j0_cr = (420.0 * ds_dx0 * cr_gate) * h_cr
                        j2_cr = -k_cr * dh_cr
                        g_t[0] += j0_cr * r_cr; g_t[2] += j2_cr * r_cr
                        H_t[0, 0] += j0_cr * j0_cr; H_t[2, 2] += j2_cr * j2_cr
                        H_t[0, 2] += j0_cr * j2_cr; H_t[2, 0] += j0_cr * j2_cr
                    else:
                        c_t += 0.5 * r_cr * r_cr

        # 7. 3D Forearm-to-Forearm Capsule Clearance Barrier (uses exact solved opposite elbow when available)
        if rig.has_el and abs(xt[0] - win.other_w[t, 0]) < 0.30:
            el0x = win.el_arr[t, 0]; el0y = win.el_arr[t, 1]; el0z = win.el_arr[t, 2]
            owx = win.other_w[t, 0]; owy = win.other_w[t, 1]; owz = win.other_w[t, 2]
            if rig.has_other_el:
                oex = win.other_el[t, 0]; oey = win.other_el[t, 1]; oez = win.other_el[t, 2]
            else:
                o_sh_x = (-side) * 0.13
                oex = o_sh_x + 0.35 * (owx - o_sh_x)
                oey = owy - 0.185
                oez = owz - 0.015
            d_fa = seg_seg_dist(el0x, el0y, el0z, xt[0], xt[1], xt[2], oex, oey, oez, owx, owy, owz)
            fa_min = 0.072
            if d_fa < fa_min:
                h_fa, dh_fa = smooth_hinge(fa_min - d_fa, 0.008)
                k_fa = 18000.0
                r_fa = k_fa * h_fa
                if compute_hg:
                    h_fd = 1e-5
                    inv_2fd = 0.5 / h_fd
                    d_px = seg_seg_dist(el0x, el0y, el0z, xt[0] + h_fd, xt[1], xt[2], oex, oey, oez, owx, owy, owz)
                    d_mx = seg_seg_dist(el0x, el0y, el0z, xt[0] - h_fd, xt[1], xt[2], oex, oey, oez, owx, owy, owz)
                    d_py = seg_seg_dist(el0x, el0y, el0z, xt[0], xt[1] + h_fd, xt[2], oex, oey, oez, owx, owy, owz)
                    d_my = seg_seg_dist(el0x, el0y, el0z, xt[0], xt[1] - h_fd, xt[2], oex, oey, oez, owx, owy, owz)
                    d_pz = seg_seg_dist(el0x, el0y, el0z, xt[0], xt[1], xt[2] + h_fd, oex, oey, oez, owx, owy, owz)
                    d_mz = seg_seg_dist(el0x, el0y, el0z, xt[0], xt[1], xt[2] - h_fd, oex, oey, oez, owx, owy, owz)
                    jf0 = -k_fa * dh_fa * (d_px - d_mx) * inv_2fd
                    jf1 = -k_fa * dh_fa * (d_py - d_my) * inv_2fd
                    jf2 = -k_fa * dh_fa * (d_pz - d_mz) * inv_2fd
                    g_t[0] += jf0 * r_fa; g_t[1] += jf1 * r_fa; g_t[2] += jf2 * r_fa
                    H_t[0, 0] += jf0 * jf0; H_t[0, 1] += jf0 * jf1; H_t[0, 2] += jf0 * jf2
                    H_t[1, 0] += jf1 * jf0; H_t[1, 1] += jf1 * jf1; H_t[1, 2] += jf1 * jf2
                    H_t[2, 0] += jf2 * jf0; H_t[2, 1] += jf2 * jf1; H_t[2, 2] += jf2 * jf2
                else:
                    c_t += 0.5 * r_fa * r_fa
    return c_t


# ==============================================================================
# Per-Chunk 26-DOF Hessian Assembly (Zero-Alloc, Serial nogil=True)
# ==============================================================================
@njit(cache=True, nogil=True)
def _assemble_coupled26_chunk(i0, i1, X, win, rig, wts, hg, hf, H_all, g_all, ce_all):
    """Assemble exact per-frame coupled ``(26, 26)`` Gauss-Newton Hessian & ``(26,)`` gradient for ``[i0, i1)``."""
    h_xyz = 5e-5
    inv_h_xyz = 20000.0
    h_ang = 2e-2
    inv_h_ang = 50.0
    z_cut = hf.hf_top_max + 0.0005

    max_pad = hg.pad_w.shape[1]
    max_clr = hf.clr_w.shape[1]
    R0 = np.empty((3, 3), dtype=np.float64)
    R_rot_pert = np.empty((3, 3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    pm0 = np.empty((4, 4), dtype=np.float64)
    pm1 = np.empty((4, 4), dtype=np.float64)
    pm2 = np.empty((4, 4), dtype=np.float64)
    joints_w = np.empty((5, 4, 3), dtype=np.float64)
    joints_pert = np.empty((5, 4, 4, 3), dtype=np.float64)
    pts_pad_loc = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr_loc = np.empty((max_clr, 3), dtype=np.float64)
    pts_pad = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr = np.empty((max_clr, 3), dtype=np.float64)
    pts_pad_p = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr_p = np.empty((max_clr, 3), dtype=np.float64)
    low_idx = np.empty(max_clr, dtype=np.int64)
    J_d = np.empty((6, 10), dtype=np.float64)
    r0 = np.empty(6, dtype=np.float64)
    J_cap = np.empty(8, dtype=np.float64)
    J_bi = np.empty(26, dtype=np.float64)
    joints_bi_tmp = np.empty((5, 4, 3), dtype=np.float64)
    kd_zero = np.zeros(128, dtype=np.float64)

    w_scales = wts.w_scales
    cap_rad = rig.cap_rad
    cap_tip_len = rig.cap_tip_len
    side = rig.side
    white_top = rig.white_top

    for t in range(i0, i1):
        H_t = H_all[t]
        g_t = g_all[t]
        xt = X[t]
        aw_t = win.lap_arc_w[t]
        wf_t = win.w_flat[t]

        waw = win.w_anc_w[t]
        if waw > 0.0:
            for j in range(6):
                sa = (waw * 400.0) if j < 3 else waw
                sa2 = sa * sa
                g_t[j] += sa2 * (xt[j] - win.x_anc[t, j])
                H_t[j, j] += sa2
        waq = win.w_anc_q[t]
        if waq > 0.0:
            waq2 = waq * waq
            for j in range(6, 26):
                g_t[j] += waq2 * (xt[j] - win.x_anc[t, j])
                H_t[j, j] += waq2

        if win.active_mask[t] == 0:
            for j in range(6):
                sc = (0.25 + 14.0 * aw_t) / w_scales[j]
                g_t[j] += (sc * sc) * (xt[j] - win.w_pref[t, j])
                H_t[j, j] += sc * sc
            for di in range(5):
                base_q = 6 + di * 4
                for j in range(4):
                    w_l = 3.5
                    g_t[base_q + j] += (w_l * w_l) * (xt[base_q + j] - win.q_pref[t, di, j])
                    H_t[base_q + j, base_q + j] += w_l * w_l
            continue

        palm_rot3_into(R0, xt[3], xt[4], xt[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        t0 = xt[:3]
        palm_rot3_into(R_rot_pert[0], xt[3] + h_ang, xt[4], xt[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        palm_rot3_into(R_rot_pert[1], xt[3], xt[4] + h_ang, xt[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        palm_rot3_into(R_rot_pert[2], xt[3], xt[4], xt[5] + h_ang, hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)

        act_any_t = False
        worst_ce_t = 0.0
        near_other_t = (
            rig.has_other and aw_t < 0.35 and win.other_w[t, 2] > white_top - 0.025
            and abs(xt[0] - win.other_w[t, 0]) < 0.25 and abs(xt[2] - win.other_w[t, 2]) < 0.11
        )
        do_cap_pert = (wts.w_cap_intra > 0.0 and aw_t < 0.70) or near_other_t
        wall_scale = (1.0 - aw_t) if aw_t < 0.70 else 0.0
        t_no = (win.w_pref[t, 1] - (rig.nw_y + 0.008)) / 0.012
        if t_no < 0.0:
            t_no = 0.0
        elif t_no > 1.0:
            t_no = 1.0
        s_no = t_no * t_no * (3.0 - 2.0 * t_no)

        for di in range(5):
            base_q = 6 + di * 4
            q0 = xt[base_q]; q1 = xt[base_q + 1]; q2 = xt[base_q + 2]; q3 = xt[base_q + 3]
            nv_pad = hg.pad_n[di]
            nv_clr = hf.clr_n[di]

            finger_local_mats_into(
                m0, m1, m2, di, q0, q1, q2, q3, True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                hg.child_zero, hg.child_axis, hg.child_sign,
            )
            digit_world_joints_into(joints_w[di], m0, m1, m2, R0, t0, cap_tip_len[di])

            eval_skin_local_into(pts_pad_loc, di, m0, m1, m2, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            eval_skin_local_into(pts_clr_loc, di, m0, m1, m2, hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static)
            transform_pts_into(pts_pad, pts_pad_loc, nv_pad, R0, t0)
            transform_pts_into(pts_clr, pts_clr_loc, nv_clr, R0, t0)

            p_a = win.act_p[t, di]
            dep = win.act_dep[t, di]
            p_h = win.hov_p[t, di]
            hw = win.hov_w[t, di]
            hh = win.hov_h[t, di]
            p_r = win.rel_p[t, di]
            ur = win.rel_blend[t, di]

            tau_use = 0.0012 if p_a >= 21 else PAD_SMOOTH_TAU
            # Keep the just-released key excluded during the initial ~45 ms lift-off (ur > 0.25) so
            # W_PEN_IDL never fires a 1-frame impulse against the rising key while idle_floor guides lift-off.
            p_ex = p_a if p_a >= 21 else (p_r if (p_r >= 21 and ur > 0.25) else -1)
            # Idle digits check against UNDEPRESSED key heights (kd_zero) so a non-playing neighbor
            # cannot drop into a key depressed by an adjacent active finger (prevents double-finger presses).
            kd_hf = win.kd128[t] if p_a >= 21 else kd_zero
            cx0, cy0, cz0, zmin0 = boltzmann_pad_contact_n(pts_pad, nv_pad, tau_use)
            ph0, ps0 = hf_clearance_penetration_smooth_n(
                pts_clr, nv_clr, p_ex, kd_hf, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
            )
            pen_hf0 = ph0 if ph0 > ps0 else ps0
            dx, dy, dz, pen, cx, cy = eval_digit_from_contact(
                di, cx0, cy0, cz0, zmin0, pen_hf0, p_a, dep, p_h, hw, hh, p_r, ur, win.kd128[t], hg, s_no,
            )

            n_low = 0
            for v in range(nv_clr):
                if pts_clr[v, 2] <= z_cut:
                    low_idx[n_low] = v
                    n_low += 1

            w_stx = 0.0
            w_sty = 0.0
            sx_t = win.stick_xy[t, di, 0]
            sy_t = win.stick_xy[t, di, 1]
            if p_a >= 21:
                act_any_t = True
                ce_di = math.sqrt(dx * dx + dy * dy + dz * dz)
                if ce_di > worst_ce_t:
                    worst_ce_t = ce_di
                ud = dep / 0.0095 if dep < 0.0095 else 1.0
                if ud < 0.0:
                    ud = 0.0
                s_ud = ud * ud * (3.0 - 2.0 * ud)
                u_hit = 0.22 + 0.78 * s_ud
                rho_xy = wts.rho_hit * u_hit
                rho_z = wts.rho_hit * u_hit * 1.45
                r0[0] = (dx + win.lam_hit[t, di, 0]) * rho_xy
                r0[1] = (dy + win.lam_hit[t, di, 1]) * rho_xy
                r0[2] = (dz + win.lam_hit[t, di, 2]) * rho_z
                w_p = wts.w_pen_act
                w_stx = wts.w_stick * win.stick_wx[t, di]
                w_sty = wts.w_stick * win.stick_wy[t, di]
                r0[4] = (cx - sx_t) * w_stx
                r0[5] = (cy - sy_t) * w_sty
                n_rows_j = 6
            else:
                rho_xy = wts.w_hov_xy; rho_z = wts.w_hov_z
                r0[0] = dx * rho_xy; r0[1] = dy * rho_xy; r0[2] = dz * rho_z
                w_p = wts.w_pen_idl
                r0[4] = 0.0; r0[5] = 0.0
                n_rows_j = 4
            r0[3] = pen * w_p

            # Cols 0..2: exact analytical wrist XYZ translation shift
            for k in range(3):
                sx = h_xyz if k == 0 else 0.0
                sy = h_xyz if k == 1 else 0.0
                sz = h_xyz if k == 2 else 0.0
                if n_low > 0:
                    eph, eps = hf_clearance_penetration_smooth_shift_n(
                        pts_clr, low_idx, n_low, sx, sy, sz, p_ex, kd_hf,
                        hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen_hf = eph if eph > eps else eps
                else:
                    epen_hf = 0.0
                ex, ey, ez, epen, ecx, ecy = eval_digit_from_contact(
                    di, cx0 + sx, cy0 + sy, cz0 + sz, zmin0 + sz, epen_hf,
                    p_a, dep, p_h, hw, hh, p_r, ur, win.kd128[t], hg, s_no,
                )
                J_d[0, k] = (ex - dx) * rho_xy * inv_h_xyz
                J_d[1, k] = (ey - dy) * rho_xy * inv_h_xyz
                J_d[2, k] = (ez - dz) * rho_z * inv_h_xyz
                dpen_dw = (epen - pen) * inv_h_xyz
                if dpen_dw > 1.5:
                    dpen_dw = 1.5
                elif dpen_dw < -1.5:
                    dpen_dw = -1.5
                J_d[3, k] = dpen_dw * w_p
                if n_rows_j == 6:
                    J_d[4, k] = ((ecx - sx_t) * w_stx - r0[4]) * inv_h_xyz if w_stx > 0.0 else 0.0
                    J_d[5, k] = ((ecy - sy_t) * w_sty - r0[5]) * inv_h_xyz if w_sty > 0.0 else 0.0

            # Cols 3..5: wrist rotation perturbations reusing cached wrist-local LBS
            for k in range(3):
                Rk = R_rot_pert[k]
                transform_pts_into(pts_pad_p, pts_pad_loc, nv_pad, Rk, t0)
                cxk, cyk, czk, zmink = boltzmann_pad_contact_n(pts_pad_p, nv_pad, tau_use)
                if n_low > 0:
                    transform_pts_subset_into(pts_clr_p, pts_clr_loc, low_idx, n_low, Rk, t0)
                    eph, eps = hf_clearance_penetration_smooth_n(
                        pts_clr_p, n_low, p_ex, kd_hf, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen_hf = eph if eph > eps else eps
                else:
                    epen_hf = 0.0
                ex, ey, ez, epen, ecx, ecy = eval_digit_from_contact(
                    di, cxk, cyk, czk, zmink, epen_hf,
                    p_a, dep, p_h, hw, hh, p_r, ur, win.kd128[t], hg, s_no,
                )
                J_d[0, 3 + k] = (ex - dx) * rho_xy * inv_h_ang
                J_d[1, 3 + k] = (ey - dy) * rho_xy * inv_h_ang
                J_d[2, 3 + k] = (ez - dz) * rho_z * inv_h_ang
                dpen_da = (epen - pen) * inv_h_ang
                if dpen_da > 0.004:
                    dpen_da = 0.004
                elif dpen_da < -0.004:
                    dpen_da = -0.004
                J_d[3, 3 + k] = dpen_da * w_p
                if n_rows_j == 6:
                    J_d[4, 3 + k] = ((ecx - sx_t) * w_stx - r0[4]) * inv_h_ang if w_stx > 0.0 else 0.0
                    J_d[5, 3 + k] = ((ecy - sy_t) * w_sty - r0[5]) * inv_h_ang if w_sty > 0.0 else 0.0

            # Cols 6..9: digit joint perturbations (partial-chain FK + low-vertex clr subset + cached joints_pert)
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
                    if do_cap_pert:
                        digit_world_joints_into(joints_pert[di, 0], pm0, pm1, pm2, R0, t0, cap_tip_len[di])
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
                    if do_cap_pert:
                        digit_world_joints_into(joints_pert[di, 1], pm0, pm1, pm2, R0, t0, cap_tip_len[di])
                elif k == 2:
                    finger_child_m1_m2_into(pm1, pm2, m0, di, q2 + h_ang, q3, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                    eval_skin_world_into(pts_pad_p, di, m0, pm1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, pm1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)
                    if do_cap_pert:
                        digit_world_joints_into(joints_pert[di, 2], m0, pm1, pm2, R0, t0, cap_tip_len[di])
                else:
                    finger_child_m2_into(pm2, m1, di, q3 + h_ang, hg.links, hg.child_loc, hg.child_scale, hg.child_zero, hg.child_axis, hg.child_sign)
                    eval_skin_world_into(pts_pad_p, di, m0, m1, pm2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
                    if n_low > 0:
                        eval_skin_world_subset_into(pts_clr_p, low_idx, n_low, di, m0, m1, pm2, R0, t0, hf.clr_w, hf.clr_loc, hf.clr_static)
                    if do_cap_pert:
                        digit_world_joints_into(joints_pert[di, 3], m0, m1, pm2, R0, t0, cap_tip_len[di])

                cxk, cyk, czk, zmink = boltzmann_pad_contact_n(pts_pad_p, nv_pad, tau_use)
                if n_low > 0:
                    eph, eps = hf_clearance_penetration_smooth_n(
                        pts_clr_p, n_low, p_ex, kd_hf, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
                    )
                    epen_hf = eph if eph > eps else eps
                else:
                    epen_hf = 0.0
                ex, ey, ez, epen, ecx, ecy = eval_digit_from_contact(
                    di, cxk, cyk, czk, zmink, epen_hf,
                    p_a, dep, p_h, hw, hh, p_r, ur, win.kd128[t], hg, s_no,
                )
                J_d[0, 6 + k] = (ex - dx) * rho_xy * inv_h_ang
                J_d[1, 6 + k] = (ey - dy) * rho_xy * inv_h_ang
                J_d[2, 6 + k] = (ez - dz) * rho_z * inv_h_ang
                dpen_dq = (epen - pen) * inv_h_ang
                if dpen_dq > 0.004:
                    dpen_dq = 0.004
                elif dpen_dq < -0.004:
                    dpen_dq = -0.004
                J_d[3, 6 + k] = dpen_dq * w_p
                if n_rows_j == 6:
                    J_d[4, 6 + k] = ((ecx - sx_t) * w_stx - r0[4]) * inv_h_ang if w_stx > 0.0 else 0.0
                    J_d[5, 6 + k] = ((ecy - sy_t) * w_sty - r0[5]) * inv_h_ang if w_sty > 0.0 else 0.0

            for c in range(10):
                gc = c if c < 6 else (base_q + c - 6)
                sg = 0.0
                for m in range(n_rows_j):
                    sg += J_d[m, c] * r0[m]
                g_t[gc] += sg
                for r in range(c, 10):
                    gr = r if r < 6 else (base_q + r - 6)
                    sh = 0.0
                    for m in range(n_rows_j):
                        sh += J_d[m, r] * J_d[m, c]
                    H_t[gr, gc] += sh
                    if gr != gc:
                        H_t[gc, gr] += sh

        ce_all[t] = worst_ce_t

        # Single-source biomechanics, posture walls, fan equalization & wrist priors
        _eval_frame_biomech_and_priors(
            t, xt, aw_t, wf_t, act_any_t, wall_scale, win, rig, wts, H_t, g_t, True,
        )

        # 3D Intra-Hand Inter-Finger Capsule Clearance
        if do_cap_pert:
            cap_scale = wts.w_cap_intra * (1.0 - aw_t)
            for pa in range(4):
                pb = pa + 1
                skip_r = (pa == 0)
                ov0 = pair_capsule_rms(joints_w[pa], joints_w[pb], cap_rad[pa], cap_rad[pb], skip_r, wts.cap_margin)
                if ov0 > 1e-6:
                    ba = 6 + pa * 4
                    bb = 6 + pb * 4
                    for k in range(4):
                        ov1 = pair_capsule_rms(joints_pert[pa, k], joints_w[pb], cap_rad[pa], cap_rad[pb], skip_r, wts.cap_margin)
                        d_ov = (ov1 - ov0) * inv_h_ang
                        if d_ov > 0.004:
                            d_ov = 0.004
                        elif d_ov < -0.004:
                            d_ov = -0.004
                        J_cap[k] = d_ov * cap_scale
                    for k in range(4):
                        ov1 = pair_capsule_rms(joints_w[pa], joints_pert[pb, k], cap_rad[pa], cap_rad[pb], skip_r, wts.cap_margin)
                        d_ov = (ov1 - ov0) * inv_h_ang
                        if d_ov > 0.004:
                            d_ov = 0.004
                        elif d_ov < -0.004:
                            d_ov = -0.004
                        J_cap[4 + k] = d_ov * cap_scale
                    rc0 = ov0 * cap_scale
                    for c in range(8):
                        gc = (ba + c) if c < 4 else (bb + c - 4)
                        g_t[gc] += J_cap[c] * rc0
                        for r in range(c, 8):
                            gr = (ba + r) if r < 4 else (bb + r - 4)
                            val = J_cap[r] * J_cap[c]
                            H_t[gr, gc] += val
                            if gr != gc:
                                H_t[gc, gr] += val

        # 3D Bimanual Capsule Clearance (C2 cross-faded for left-over-right crossing -> zero snap!)
        if rig.has_other and aw_t < 0.35 and win.other_w[t, 2] > white_top - 0.025:
            if abs(xt[0] - win.other_w[t, 0]) < 0.25 and abs(xt[2] - win.other_w[t, 2]) < 0.11:
                signed_gap = (win.other_w[t, 0] - xt[0]) if side < 0.0 else (xt[0] - win.other_w[t, 0])
                if side < 0.0:
                    u_bg = (signed_gap - 0.025) / 0.060
                    if u_bg <= 0.0:
                        bi_gate = 0.0; d_bi_gate_dx0 = 0.0
                    elif u_bg >= 1.0:
                        bi_gate = 1.0; d_bi_gate_dx0 = 0.0
                    else:
                        bi_gate = u_bg * u_bg * (3.0 - 2.0 * u_bg)
                        d_bi_gate_dx0 = -(6.0 * u_bg * (1.0 - u_bg)) / 0.060
                else:
                    bi_gate = 1.0; d_bi_gate_dx0 = 0.0
                if bi_gate > 1e-6:
                    bi0 = bimanual_capsule_rms(joints_w, cap_rad, win.other_joints[t], rig.other_rad, wts.bi_margin)
                    if bi0 > 1e-6:
                        h_bi, dh_bi = smooth_hinge(bi0, 0.004)
                        for k in range(26):
                            J_bi[k] = 0.0
                        for k in range(3):
                            joints_w[:, :, k] += h_xyz
                            bi1 = bimanual_capsule_rms(joints_w, cap_rad, win.other_joints[t], rig.other_rad, wts.bi_margin)
                            joints_w[:, :, k] -= h_xyz
                            dh_dk = dh_bi * ((bi1 - bi0) * inv_h_xyz)
                            if k == 0:
                                J_bi[0] = (bi_gate * dh_dk + d_bi_gate_dx0 * h_bi) * wts.k_bi
                            else:
                                J_bi[k] = (bi_gate * dh_dk) * wts.k_bi
                        # Wrist rotation DOFs 3..5 via exact relative transform dR = R_rot_pert @ R0^{-1}
                        isx2 = 1.0 / (hg.palm_scale[0] * hg.palm_scale[0])
                        isy2 = 1.0 / (hg.palm_scale[1] * hg.palm_scale[1])
                        isz2 = 1.0 / (hg.palm_scale[2] * hg.palm_scale[2])
                        for k in range(3):
                            Rp = R_rot_pert[k]
                            d00 = Rp[0, 0] * R0[0, 0] * isx2 + Rp[0, 1] * R0[0, 1] * isy2 + Rp[0, 2] * R0[0, 2] * isz2
                            d01 = Rp[0, 0] * R0[1, 0] * isx2 + Rp[0, 1] * R0[1, 1] * isy2 + Rp[0, 2] * R0[1, 2] * isz2
                            d02 = Rp[0, 0] * R0[2, 0] * isx2 + Rp[0, 1] * R0[2, 1] * isy2 + Rp[0, 2] * R0[2, 2] * isz2
                            d10 = Rp[1, 0] * R0[0, 0] * isx2 + Rp[1, 1] * R0[0, 1] * isy2 + Rp[1, 2] * R0[0, 2] * isz2
                            d11 = Rp[1, 0] * R0[1, 0] * isx2 + Rp[1, 1] * R0[1, 1] * isy2 + Rp[1, 2] * R0[1, 2] * isz2
                            d12 = Rp[1, 0] * R0[2, 0] * isx2 + Rp[1, 1] * R0[2, 1] * isy2 + Rp[1, 2] * R0[2, 2] * isz2
                            d20 = Rp[2, 0] * R0[0, 0] * isx2 + Rp[2, 1] * R0[0, 1] * isy2 + Rp[2, 2] * R0[0, 2] * isz2
                            d21 = Rp[2, 0] * R0[1, 0] * isx2 + Rp[2, 1] * R0[1, 1] * isy2 + Rp[2, 2] * R0[1, 2] * isz2
                            d22 = Rp[2, 0] * R0[2, 0] * isx2 + Rp[2, 1] * R0[2, 1] * isy2 + Rp[2, 2] * R0[2, 2] * isz2
                            for di_b in range(5):
                                for jj in range(4):
                                    vx = joints_w[di_b, jj, 0] - t0[0]
                                    vy = joints_w[di_b, jj, 1] - t0[1]
                                    vz = joints_w[di_b, jj, 2] - t0[2]
                                    joints_bi_tmp[di_b, jj, 0] = t0[0] + d00 * vx + d01 * vy + d02 * vz
                                    joints_bi_tmp[di_b, jj, 1] = t0[1] + d10 * vx + d11 * vy + d12 * vz
                                    joints_bi_tmp[di_b, jj, 2] = t0[2] + d20 * vx + d21 * vy + d22 * vz
                            bi1 = bimanual_capsule_rms(joints_bi_tmp, cap_rad, win.other_joints[t], rig.other_rad, wts.bi_margin)
                            J_bi[3 + k] = (bi_gate * dh_bi * ((bi1 - bi0) * inv_h_ang)) * wts.k_bi
                        # Finger joint DOFs 6..25 reusing precomputed joints_pert
                        for di_b in range(5):
                            for jj in range(4):
                                joints_bi_tmp[di_b, jj, 0] = joints_w[di_b, jj, 0]
                                joints_bi_tmp[di_b, jj, 1] = joints_w[di_b, jj, 1]
                                joints_bi_tmp[di_b, jj, 2] = joints_w[di_b, jj, 2]
                        for di_b in range(5):
                            base_qb = 6 + di_b * 4
                            for k in range(4):
                                for jj in range(4):
                                    joints_bi_tmp[di_b, jj, 0] = joints_pert[di_b, k, jj, 0]
                                    joints_bi_tmp[di_b, jj, 1] = joints_pert[di_b, k, jj, 1]
                                    joints_bi_tmp[di_b, jj, 2] = joints_pert[di_b, k, jj, 2]
                                bi1 = bimanual_capsule_rms(joints_bi_tmp, cap_rad, win.other_joints[t], rig.other_rad, wts.bi_margin)
                                J_bi[base_qb + k] = (bi_gate * dh_bi * ((bi1 - bi0) * inv_h_ang)) * wts.k_bi
                            for jj in range(4):
                                joints_bi_tmp[di_b, jj, 0] = joints_w[di_b, jj, 0]
                                joints_bi_tmp[di_b, jj, 1] = joints_w[di_b, jj, 1]
                                joints_bi_tmp[di_b, jj, 2] = joints_w[di_b, jj, 2]
                        rbi0 = (bi_gate * h_bi) * wts.k_bi
                        for c in range(26):
                            jc = J_bi[c]
                            if jc == 0.0:
                                continue
                            g_t[c] += jc * rbi0
                            for r in range(c, 26):
                                jr = J_bi[r]
                                if jr == 0.0:
                                    continue
                                val = jr * jc
                                H_t[r, c] += val
                                if r != c:
                                    H_t[c, r] += val


# ==============================================================================
# Matching Scalar Objective (Frame Chunk + Exact Temporal Cost)
# ==============================================================================
@njit(cache=True, nogil=True)
def _eval_coupled26_frame_cost_chunk(i0, i1, X, win, rig, wts, hg, hf, cost_f, ce_all, gaps_all, pen_all):
    """Per-frame scalar objective matching ``_assemble_coupled26_chunk`` 1-to-1 for ``[i0, i1)``."""
    max_pad = hg.pad_w.shape[1]
    max_clr = hf.clr_w.shape[1]
    R0 = np.empty((3, 3), dtype=np.float64)
    m0 = np.empty((4, 4), dtype=np.float64)
    m1 = np.empty((4, 4), dtype=np.float64)
    m2 = np.empty((4, 4), dtype=np.float64)
    joints_w = np.empty((5, 4, 3), dtype=np.float64)
    pts_pad = np.empty((max_pad, 3), dtype=np.float64)
    pts_clr = np.empty((max_clr, 3), dtype=np.float64)
    dummy_H = np.empty((1, 1), dtype=np.float64)
    dummy_g = np.empty(1, dtype=np.float64)
    kd_zero = np.zeros(128, dtype=np.float64)

    w_scales = wts.w_scales
    cap_rad = rig.cap_rad; cap_tip_len = rig.cap_tip_len
    side = rig.side; white_top = rig.white_top

    for t in range(i0, i1):
        c_t = 0.0
        xt = X[t]
        aw_t = win.lap_arc_w[t]
        wf_t = win.w_flat[t]

        waw = win.w_anc_w[t]
        if waw > 0.0:
            for j in range(6):
                sa = (waw * 400.0) if j < 3 else waw
                ea = sa * (xt[j] - win.x_anc[t, j])
                c_t += 0.5 * ea * ea
        waq = win.w_anc_q[t]
        if waq > 0.0:
            for j in range(6, 26):
                ea = waq * (xt[j] - win.x_anc[t, j])
                c_t += 0.5 * ea * ea

        if win.active_mask[t] == 0:
            for j in range(6):
                ev = ((0.25 + 14.0 * aw_t) / w_scales[j]) * (xt[j] - win.w_pref[t, j])
                c_t += 0.5 * ev * ev
            for di in range(5):
                bq = 6 + di * 4
                for j in range(4):
                    ev = 3.5 * (xt[bq + j] - win.q_pref[t, di, j])
                    c_t += 0.5 * ev * ev
            cost_f[t] = c_t
            continue

        palm_rot3_into(R0, xt[3], xt[4], xt[5], hg.palm_bake, hg.palm_axis, hg.palm_forward, hg.palm_scale)
        t0 = xt[:3]
        act_any_t = False
        worst_ce_t = 0.0
        wall_scale = (1.0 - aw_t) if aw_t < 0.70 else 0.0
        t_no = (win.w_pref[t, 1] - (rig.nw_y + 0.008)) / 0.012
        if t_no < 0.0:
            t_no = 0.0
        elif t_no > 1.0:
            t_no = 1.0
        s_no = t_no * t_no * (3.0 - 2.0 * t_no)

        for di in range(5):
            bq = 6 + di * 4
            q0 = xt[bq]; q1 = xt[bq + 1]; q2 = xt[bq + 2]; q3 = xt[bq + 3]
            finger_local_mats_into(
                m0, m1, m2, di, q0, q1, q2, q3, True,
                hg.pre, hg.links, hg.root_loc, hg.root_scale, hg.child_loc, hg.child_scale,
                hg.neutral_mat, hg.base_vec, hg.normal_vec, hg.lift_vec,
                hg.child_zero, hg.child_axis, hg.child_sign,
            )
            digit_world_joints_into(joints_w[di], m0, m1, m2, R0, t0, cap_tip_len[di])
            nv_pad = eval_skin_world_into(pts_pad, di, m0, m1, m2, R0, t0, hg.pad_n, hg.pad_w, hg.pad_loc, hg.pad_static)
            nv_clr = eval_skin_world_into(pts_clr, di, m0, m1, m2, R0, t0, hf.clr_n, hf.clr_w, hf.clr_loc, hf.clr_static)

            p_a = win.act_p[t, di]; dep = win.act_dep[t, di]
            p_r = win.rel_p[t, di]; ur = win.rel_blend[t, di]
            tau_use = 0.0012 if p_a >= 21 else PAD_SMOOTH_TAU
            # Keep the just-released key excluded during the initial ~45 ms lift-off (ur > 0.25) so
            # W_PEN_IDL never fires a 1-frame impulse against the rising key while idle_floor guides lift-off.
            p_ex = p_a if p_a >= 21 else (p_r if (p_r >= 21 and ur > 0.25) else -1)
            # Idle digits check against UNDEPRESSED key heights (kd_zero) so a non-playing neighbor
            # cannot drop into a key depressed by an adjacent active finger (prevents double-finger presses).
            kd_hf = win.kd128[t] if p_a >= 21 else kd_zero
            cx0, cy0, cz0, zmin0 = boltzmann_pad_contact_n(pts_pad, nv_pad, tau_use)
            ph0, ps0 = hf_clearance_penetration_smooth_n(
                pts_clr, nv_clr, p_ex, kd_hf, hf.hf_top, hf.hf_bottom, hf.hf_pitch, hf.hf_origin, hf.hf_top_max,
            )
            pen_hf0 = ph0 if ph0 > ps0 else ps0
            dx, dy, dz, pen, cx, cy = eval_digit_from_contact(
                di, cx0, cy0, cz0, zmin0, pen_hf0, p_a, dep,
                win.hov_p[t, di], win.hov_w[t, di], win.hov_h[t, di], p_r, ur, win.kd128[t], hg, s_no,
            )
            pen_all[t, di] = pen
            if p_a >= 21:
                act_any_t = True
                gaps_all[t, di, 0] = dx
                gaps_all[t, di, 1] = dy
                gaps_all[t, di, 2] = dz
                ce_di = math.sqrt(dx * dx + dy * dy + dz * dz)
                if ce_di > worst_ce_t:
                    worst_ce_t = ce_di
                ud = dep / 0.0095 if dep < 0.0095 else 1.0
                if ud < 0.0:
                    ud = 0.0
                s_ud = ud * ud * (3.0 - 2.0 * ud)
                u_hit = 0.22 + 0.78 * s_ud
                rho_xy = wts.rho_hit * u_hit
                rho_z = wts.rho_hit * u_hit * 1.45
                e0 = (dx + win.lam_hit[t, di, 0]) * rho_xy
                e1 = (dy + win.lam_hit[t, di, 1]) * rho_xy
                e2 = (dz + win.lam_hit[t, di, 2]) * rho_z
                w_p = wts.w_pen_act
                w_stx = wts.w_stick * win.stick_wx[t, di]
                w_sty = wts.w_stick * win.stick_wy[t, di]
                if w_stx > 0.0:
                    esx = (cx - win.stick_xy[t, di, 0]) * w_stx
                    c_t += 0.5 * esx * esx
                if w_sty > 0.0:
                    esy = (cy - win.stick_xy[t, di, 1]) * w_sty
                    c_t += 0.5 * esy * esy
            else:
                e0 = dx * wts.w_hov_xy; e1 = dy * wts.w_hov_xy; e2 = dz * wts.w_hov_z
                w_p = wts.w_pen_idl
            e3 = pen * w_p
            c_t += 0.5 * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3)

        ce_all[t] = worst_ce_t

        # Single-source biomechanics, posture walls, fan equalization & wrist priors
        c_t += _eval_frame_biomech_and_priors(
            t, xt, aw_t, wf_t, act_any_t, wall_scale, win, rig, wts, dummy_H, dummy_g, False,
        )

        if wts.w_cap_intra > 0.0 and aw_t < 0.70:
            cap_scale = wts.w_cap_intra * (1.0 - aw_t)
            for pa in range(4):
                ov0 = pair_capsule_rms(joints_w[pa], joints_w[pa + 1], cap_rad[pa], cap_rad[pa + 1], pa == 0, wts.cap_margin)
                if ov0 > 1e-6:
                    ec = ov0 * cap_scale
                    c_t += 0.5 * ec * ec

        if rig.has_other and aw_t < 0.35 and win.other_w[t, 2] > white_top - 0.025:
            if abs(xt[0] - win.other_w[t, 0]) < 0.25 and abs(xt[2] - win.other_w[t, 2]) < 0.11:
                signed_gap = (win.other_w[t, 0] - xt[0]) if side < 0.0 else (xt[0] - win.other_w[t, 0])
                if side < 0.0:
                    u_bg = (signed_gap - 0.025) / 0.060
                    if u_bg <= 0.0:
                        bi_gate = 0.0
                    elif u_bg >= 1.0:
                        bi_gate = 1.0
                    else:
                        bi_gate = u_bg * u_bg * (3.0 - 2.0 * u_bg)
                else:
                    bi_gate = 1.0
                if bi_gate > 1e-6:
                    bi0 = bimanual_capsule_rms(joints_w, cap_rad, win.other_joints[t], rig.other_rad, wts.bi_margin)
                    if bi0 > 1e-6:
                        h_bi, _ = smooth_hinge(bi0, 0.004)
                        ebi = (bi_gate * h_bi) * wts.k_bi
                        c_t += 0.5 * ebi * ebi

        cost_f[t] = c_t


@njit(cache=True, nogil=True)
def _eval_coupled26_temporal_cost(X, act_blend, still_h, still_d, w_damp_scale, wts):
    """Exact temporal smoothness cost (Huber-Charbonnier D1 + D2 + Minimum-Jerk D3 on W6 & Q20)."""
    T = X.shape[0]
    inv_dt = 1.0 / wts.dt
    inv_dt2 = inv_dt * inv_dt
    inv_dt4 = inv_dt2 * inv_dt2
    inv_dt6 = inv_dt4 * inv_dt2
    scale_w = 60.0 * wts.dt
    idle_extra_d1 = Q_IDLE_D1_MULT - 1.0
    idle_extra_d2 = Q_IDLE_D2_MULT - 1.0
    idle_extra_d3 = Q_IDLE_D3_MULT - 1.0
    total = 0.0

    for j in range(6):
        wd1_sq = wts.w_wd1[j] * wts.w_wd1[j]
        vk = wts.w_vknee[j]
        mod_j = (j == 1 or j == 2 or j == 4 or j == 5)
        for t in range(T - 1):
            sm = 0.5 * (still_h[t] + still_h[t + 1])
            boost = 1.0 + (85.0 if j >= 3 else 45.0) * sm
            vk_eff = vk * (1.0 + 4.0 * sm)
            ds1_sq = 1.0
            if mod_j:
                ds1 = 0.5 * (w_damp_scale[t] + w_damp_scale[t + 1])
                ds1_sq = ds1 * ds1
            vel = (X[t + 1, j] - X[t, j]) * inv_dt
            r = vel / vk_eff
            total += scale_w * wd1_sq * ds1_sq * boost * (vk_eff * vk_eff) * (math.sqrt(1.0 + r * r) - 1.0)
        wd2_sq = wts.w_wd2[j] * wts.w_wd2[j]
        for t in range(T - 2):
            sm2 = still_h[t]
            if still_h[t + 1] < sm2:
                sm2 = still_h[t + 1]
            if still_h[t + 2] < sm2:
                sm2 = still_h[t + 2]
            b2 = (scale_w * wd2_sq * (1.0 + 10.0 * sm2)) * inv_dt4
            d2v = X[t, j] - 2.0 * X[t + 1, j] + X[t + 2, j]
            total += 0.5 * b2 * d2v * d2v
        wd3_sq = wts.w_wd3[j] * wts.w_wd3[j]
        if wd3_sq > 0.0:
            for t in range(T - 3):
                sm3 = still_h[t]
                if still_h[t + 1] < sm3:
                    sm3 = still_h[t + 1]
                if still_h[t + 2] < sm3:
                    sm3 = still_h[t + 2]
                if still_h[t + 3] < sm3:
                    sm3 = still_h[t + 3]
                b3 = (scale_w * wd3_sq * (1.0 + 6.0 * sm3)) * inv_dt6
                d3v = -X[t, j] + 3.0 * X[t + 1, j] - 3.0 * X[t + 2, j] + X[t + 3, j]
                total += 0.5 * b3 * d3v * d3v

    for di in range(5):
        bq = 6 + di * 4
        for t in range(T - 1):
            a_mid = 0.5 * (act_blend[t, di] + act_blend[t + 1, di])
            s_mid = 0.5 * (still_d[t, di] + still_d[t + 1, di])
            mult = 1.0 + idle_extra_d1 * (1.0 - a_mid) + (18.0 + 14.0 * a_mid) * s_mid
            for j in range(4):
                a1 = (wts.q_wd1[j] * wts.q_wd1[j] * mult) * inv_dt2
                diff = X[t + 1, bq + j] - X[t, bq + j]
                total += 0.5 * a1 * diff * diff
        for t in range(T - 2):
            a_mid2 = (act_blend[t, di] + act_blend[t + 1, di] + act_blend[t + 2, di]) / 3.0
            s_mid2 = still_d[t, di]
            if still_d[t + 1, di] < s_mid2:
                s_mid2 = still_d[t + 1, di]
            if still_d[t + 2, di] < s_mid2:
                s_mid2 = still_d[t + 2, di]
            mult = 1.0 + idle_extra_d2 * (1.0 - a_mid2) + (18.0 + 6.0 * a_mid2) * s_mid2
            for j in range(4):
                b2 = (wts.q_wd2[j] * wts.q_wd2[j] * mult) * inv_dt4
                d2v = X[t, bq + j] - 2.0 * X[t + 1, bq + j] + X[t + 2, bq + j]
                total += 0.5 * b2 * d2v * d2v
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
            for j in range(4):
                qd3 = wts.q_wd3[j]
                if qd3 > 0.0:
                    b3 = (qd3 * qd3 * mult3) * inv_dt6
                    d3v = -X[t, bq + j] + 3.0 * X[t + 1, bq + j] - 3.0 * X[t + 2, bq + j] + X[t + 3, bq + j]
                    total += 0.5 * b3 * d3v * d3v
    return total


@njit(cache=True, nogil=True)
def _eval_elbow_vel_guard_cost(X, sh_arr, r_soft_lim, dt):
    """Exact C2 elbow-angle-rate guard cost matching ``_add_elbow_vel_guard_banded`` 1-to-1."""
    T = X.shape[0]
    if T < 2 or r_soft_lim <= 1e-6 or ELBOW_VEL_GUARD_K <= 0.0:
        return 0.0
    inv_L = ARM_REACH_SOFT_RATIO / r_soft_lim
    inv_dt = 1.0 / dt
    k_el = ELBOW_VEL_GUARD_K * math.sqrt(60.0 * dt)
    total = 0.0

    th0, _ = eval_elbow_reach_angle(
        X[0, 0] - sh_arr[0, 0], X[0, 1] - sh_arr[0, 1], X[0, 2] - sh_arr[0, 2], inv_L,
    )
    for t in range(T - 1):
        th1, _ = eval_elbow_reach_angle(
            X[t + 1, 0] - sh_arr[t + 1, 0], X[t + 1, 1] - sh_arr[t + 1, 1], X[t + 1, 2] - sh_arr[t + 1, 2], inv_L,
        )
        res, _ = eval_elbow_vel_guard_res(th0, th1, inv_dt, k_el)
        if res != 0.0:
            total += 0.5 * res * res
        th0 = th1
    return total


def prewarm_coupled26_eval(X_probe, win, rig, wts, hg, hf):
    """Thread-safely compile coupled26 assembly/cost kernels once before parallel window fan-out."""
    T = X_probe.shape[0]
    H_p = np.zeros((T, 26, 26), dtype=np.float64)
    g_p = np.zeros((T, 26), dtype=np.float64)
    ce_p = np.zeros(T, dtype=np.float64)
    c_p = np.zeros(T, dtype=np.float64)
    gaps_p = np.zeros((T, 5, 3), dtype=np.float64)
    pen_p = np.zeros((T, 5), dtype=np.float64)
    ensure_compiled(_assemble_coupled26_chunk, 0, 0, X_probe, win, rig, wts, hg, hf, H_p, g_p, ce_p)
    ensure_compiled(_eval_coupled26_frame_cost_chunk, 0, 0, X_probe, win, rig, wts, hg, hf, c_p, ce_p, gaps_p, pen_p)
    ensure_compiled(_eval_coupled26_temporal_cost, X_probe[:4], win.act_blend[:4], win.still_h[:4], win.still_d[:4], win.w_damp_scale[:4], wts)
    if rig.has_sh:
        ensure_compiled(_eval_elbow_vel_guard_cost, X_probe[:4], win.sh_arr[:4], rig.r_soft_lim, wts.dt)


def assemble_coupled26_frames(X, win, rig, wts, hg, hf, single_thread=False):
    """Assemble per-frame coupled ``(26, 26)`` Hessian, ``(26,)`` gradient, and ``ce``."""
    T = X.shape[0]
    H_all = np.zeros((T, 26, 26), dtype=np.float64)
    g_all = np.zeros((T, 26), dtype=np.float64)
    ce_all = np.zeros(T, dtype=np.float64)
    if single_thread:
        _assemble_coupled26_chunk(0, T, X, win, rig, wts, hg, hf, H_all, g_all, ce_all)
    else:
        dispatch_chunks(
            _assemble_coupled26_chunk, T, X, win, rig, wts, hg, hf, H_all, g_all, ce_all,
            min_per_chunk=16, max_chunks=DEFAULT_WORKERS * 2,
        )
    return H_all, g_all, ce_all


def eval_coupled26_cost(X, win, rig, wts, hg, hf, return_gaps=False, single_thread=False):
    """Exact total scalar objective matching ``assemble_coupled26_frames`` 1-to-1."""
    T = X.shape[0]
    cost_f = np.zeros(T, dtype=np.float64)
    ce_all = np.zeros(T, dtype=np.float64)
    gaps_all = np.zeros((T, 5, 3), dtype=np.float64)
    pen_all = np.zeros((T, 5), dtype=np.float64)
    if single_thread:
        _eval_coupled26_frame_cost_chunk(0, T, X, win, rig, wts, hg, hf, cost_f, ce_all, gaps_all, pen_all)
    else:
        dispatch_chunks(
            _eval_coupled26_frame_cost_chunk, T, X, win, rig, wts, hg, hf, cost_f, ce_all, gaps_all, pen_all,
            min_per_chunk=24, max_chunks=DEFAULT_WORKERS * 2,
        )
    total = float(np.sum(cost_f)) + float(
        _eval_coupled26_temporal_cost(X, win.act_blend, win.still_h, win.still_d, win.w_damp_scale, wts)
    )
    if rig.has_sh:
        total += float(_eval_elbow_vel_guard_cost(X, win.sh_arr, rig.r_soft_lim, wts.dt))
    if return_gaps:
        return total, ce_all, gaps_all, pen_all
    return total, ce_all
