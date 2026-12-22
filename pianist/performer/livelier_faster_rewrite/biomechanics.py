"""Single-source compiled hand-shape biomechanics energy & analytical derivatives.

Every anatomical hand-shape rule lives here (formulas) paired with ``config.py`` (numeric presets
and weights), and is shared identically across:
  - 30 Hz ALM warm-start (``spacetime_core.py``)
  - 60 Hz coupled 26-DOF Jacobian assembly (``coupled26_eval.py``)
  - 60 Hz coupled 26-DOF scalar objective (``coupled26_eval.py``)

Editing a hand-shape curve, posture wall, flexor tendon synergy, collateral-ligament coupling,
inter-finger web spread limit, or Juncturae Tendinum rule here automatically keeps analytical
gradients, scalar line-search costs, and 30/60 Hz solvers 1-to-1 consistent.
"""
import math

from numba import njit

from .config import (
    C2_HINGE_DELTA_DEG,
    COL_LIG_K,
    COL_LIG_SHRINK,
    COL_LIG_SPAN_DEG,
    COL_LIG_START_DEG,
    CURVATURE_COMPLIANCE_GAIN,
    DIGIT_DIP_COMPLIANCE_RATIO,
    DIGIT_KEYBED_COMPLIANCE_DEG,
    DIGIT_PRESS_STRENGTH,
    DIP_WALL_K,
    ELBOW_VEL_GUARD_DEG_S,
    ELBOW_VEL_HINGE_DELTA_DEG_S,
    JT_MCP_ACT_HEADROOM_DEG,
    JT_MCP_ACT_SCALE,
    JT_MCP_CASCADE_DEG,
    JT_MCP_LIM_K,
    JT_MCP_MAX_DIFF_DEG,
    JT_MCP_WEIGHT,
    JT_PIP_CASCADE_DEG,
    JT_PIP_WEIGHT,
    KEY_TRAVEL,
    LAT_SOFT_WALL_K,
    LAT_SOFT_WALL_K_CHORD,
    LONG_DIP_BOUNDS,
    LONG_PIP_BOUNDS,
    LONG_STIFF_ACT,
    LONG_STIFF_ACT_LAT_CHORD,
    LONG_STIFF_IDL,
    LONG_STIFF_IDL_INTERIOR_LAT,
    MCP_LIFT_WALL_K,
    PASS1_WRIST_PREF_W,
    PASS1_WRIST_PREF_WIDE_REL,
    PIP_DIP_SYN_RATIO,
    PIP_DIP_SYN_W_ACT,
    PIP_DIP_SYN_W_IDL,
    PIP_EXT_WALL_K,
    PIP_STRIKE_EXTEND_DEG,
    PIP_WALL_K,
    PLAY_PITCH_CEIL_DEG,
    PLAY_PITCH_FLOOR_DEG,
    PLAY_Z_CEIL_OFFSET_M,
    PLAY_Z_FLAT_DROP_M,
    POSTURE_DIP_HI,
    POSTURE_DIP_LO,
    POSTURE_LAT_FREE,
    POSTURE_LAT_FREE_CHORD,
    POSTURE_MCP_LIFT_GUARD,
    POSTURE_PIP_HI,
    POSTURE_PIP_LO,
    THUMB_LAT_SOFT_WALL_K,
    THUMB_STIFF,
    WEB_FAN_EQ_W,
    WEB_FAN_EQ_WIDE_W,
    WEB_LIMIT_K,
    WEB_LIMIT_K_CHORD,
    WEB_MAX_SPREAD_CHORD_DEG,
    WEB_MAX_SPREAD_DEG,
    WEB_MIN_SPREAD_DEG,
    WEB_PINCH_K,
    WEB_PREF_SPREAD_DEG,
    WEB_SPRING_WEIGHT,
    WEB_SPRING_WEIGHT_CHORD,
    WRIST_DEV_GUARD_CHORD_K,
    WRIST_DEV_GUARD_K,
    WRIST_DEV_HARD_CHORD_K,
    WRIST_DEV_HARD_K,
    WRIST_PREF_IDLE_X,
    WRIST_PREF_IDLE_Z,
    WRIST_PREF_W,
    WRIST_PREF_WIDE_REL,
    WRIST_RADIAL_GUARD_CHORD_DEG,
    WRIST_RADIAL_GUARD_DEG,
    WRIST_RADIAL_HARD_CHORD_DEG,
    WRIST_RADIAL_HARD_DEG,
    WRIST_ULNAR_GUARD_CHORD_DEG,
    WRIST_ULNAR_GUARD_DEG,
    WRIST_ULNAR_HARD_CHORD_DEG,
    WRIST_ULNAR_HARD_DEG,
)


@njit(cache=True, nogil=True)
def smooth_hinge(x, delta):
    """C2 smooth one-sided penalty residual ``h(x)`` and exact derivative ``dh/dx``.

    Quadratic on ``(0, delta)``, linear with unit slope for ``x >= delta``, zero for ``x <= 0``.
    """
    if x <= 0.0:
        return 0.0, 0.0
    if x < delta:
        inv_d = 1.0 / delta
        return 0.5 * x * x * inv_d, x * inv_d
    return x - 0.5 * delta, 1.0


@njit(cache=True, nogil=True)
def eval_digit_arch_walls(
    di, q0, q1, q2, q3, qp0, qp1, qp2, qp3,
    dep, act_u, wf_t, arch_scale, wall_scale, chord_t=0.0,
):
    """Unified structural finger arch springs + C2 smooth anti-fold / anti-collapse / anti-lift walls.

    Parameters
    ----------
    di         : digit index 0..4 (0 = thumb, 1..4 = index..pinky)
    q0..q3     : current finger DOFs ``(lateral, MCP lift, PIP flex, DIP flex)`` in degrees
    qp0..qp3   : target hand-arch DOFs (from ``SHAPE_CURVED``/``SHAPE_ELONGATED``/``SHAPE_IDLE_CASCADE``)
    dep        : current active key depression (m); pass ``0.0`` on idle frames
    act_u      : continuous active indicator in ``[0, 1]`` (binary in 30 Hz, smooth 48 ms blend in 60 Hz)
    wf_t       : wide-span flatness blend in ``[0, 1]``
    arch_scale : overall stiffness multiplier (``s_30`` in 30 Hz, ``1.0`` in 60 Hz)
    wall_scale : posture-wall multiplier (``s_30`` in 30 Hz, ``1 - aw_t`` when ``aw_t < 0.70`` else ``0`` in 60 Hz)

    Returns
    -------
    ``(ra0, w0, ra1, w1, ra2, w2, ra3, w3, rl, drl, rm, drm, rp, drp, rd, drd)``
    where each ``(r, dr)`` is a residual and its exact derivative with respect to its DOF.
    """
    # 1. Anisotropic continuous structural arch springs: firm PIP arch >> agile MCP primary hinge
    if di == 0:
        w0 = (THUMB_STIFF[0] * act_u + THUMB_STIFF[1] * (1.0 - act_u)) * arch_scale
        w1 = (THUMB_STIFF[2] * act_u + THUMB_STIFF[3] * (1.0 - act_u)) * arch_scale
        t_rel = (1.0 - 0.45 * wf_t) * arch_scale
        w2 = THUMB_STIFF[4] * t_rel
        w3 = THUMB_STIFF[5] * t_rel
        t2 = qp2
    else:
        fa = (1.0 - 0.50 * wf_t) * arch_scale
        lat_idl = LONG_STIFF_IDL_INTERIOR_LAT if (di == 1 or di == 2 or di == 3) else LONG_STIFF_IDL[0]
        lat_act_w = LONG_STIFF_ACT[0] * (1.0 - chord_t) + LONG_STIFF_ACT_LAT_CHORD * chord_t
        w0 = (lat_act_w * act_u + lat_idl * (1.0 - act_u)) * arch_scale
        wf_lat = wf_t * chord_t
        if wf_lat > 0.0:
            # Wide simultaneous chords/octaves naturally abduct outer digits across the span;
            # gate lateral relaxation by chord_t so Gaussian wf_t bleed never weakens SOLO notes.
            w0 = w0 * (1.0 - 0.70 * wf_lat * act_u)
        if di == 1 or di == 2 or di == 3:
            w0 = w0 * (1.0 - 0.65 * wf_lat * (1.0 - act_u))
        w1 = (LONG_STIFF_ACT[1] * act_u + LONG_STIFF_IDL[1] * (1.0 - act_u)) * arch_scale
        w2 = (LONG_STIFF_ACT[2] * act_u + LONG_STIFF_IDL[2] * (1.0 - act_u)) * fa
        w3 = (LONG_STIFF_ACT[3] * act_u + LONG_STIFF_IDL[3] * (1.0 - act_u)) * fa
        dep_n = 0.0
        if dep > 0.0:
            dep_n = dep / KEY_TRAVEL
            if dep_n > 1.0:
                dep_n = 1.0
        # Curvature- & digit-dependent keybed reaction-force compliance:
        #   - Strong arched pillars (d2/d3, qp2 >= 24 deg) stay firm (~0.55-0.65 deg micro-cushion)
        #   - Weak outer digits (d4/d5) and flattened/stretched fingers yield elastically (~1.6-3.2 deg)
        #   - Depends strictly on (di, qp2, qp3, dep, wf_t), preserving 1-to-1 analytical derivatives wrt q.
        flat_c = (24.0 - qp2) * 0.125
        if flat_c < 0.0:
            flat_c = 0.0
        elif flat_c > 1.0:
            flat_c = 1.0
        flat_eff = wf_t if wf_t > flat_c else flat_c
        comp_pip = DIGIT_KEYBED_COMPLIANCE_DEG[di] * (1.0 + CURVATURE_COMPLIANCE_GAIN * flat_eff)
        comp_dip = comp_pip * DIGIT_DIP_COMPLIANCE_RATIO
        # Quadratic attenuation on light/slow partial downstrokes avoids reverse-straightening PIP
        # while preserving exact full-depth keybed compliance (dep_n == 1.0 -> dep_eff == 1.0).
        dep_eff = dep_n * (0.5 + 0.5 * dep_n)
        t2 = qp2 - comp_pip * dep_eff
        pip_flr = POSTURE_PIP_LO[di - 1] - 14.5 * wf_t
        pip_min = LONG_PIP_BOUNDS[0] + 0.5
        if pip_flr < pip_min:
            pip_flr = pip_min
        if t2 < pip_flr and qp2 >= pip_flr:
            t2 = pip_flr
        t3 = qp3 - comp_dip * dep_eff
        dip_flr = POSTURE_DIP_LO[di - 1] - 9.8 * wf_t
        dip_min = LONG_DIP_BOUNDS[0] + 0.5
        if dip_flr < dip_min:
            dip_flr = dip_min
        if t3 < dip_flr and qp3 >= dip_flr:
            t3 = dip_flr
        # Weaker / flattened fingers also exhibit softer active PIP spring impedance on the keybed
        w2 = w2 * (1.0 - 0.24 * (1.0 - DIGIT_PRESS_STRENGTH[di]) * (0.5 + 0.5 * flat_eff) * dep_n)
        ra0 = (q0 - qp0) * w0
        ra1 = (q1 - qp1) * w1
        ra2 = (q2 - t2) * w2
        ra3 = (q3 - t3) * w3

    if di == 0:
        ra0 = (q0 - qp0) * w0
        ra1 = (q1 - qp1) * w1
        ra2 = (q2 - t2) * w2
        ra3 = (q3 - qp3) * w3

    # 2. C2 smooth posture corridor walls (zero active-set Hessian jumps)
    rl = 0.0; drl = 0.0
    rm = 0.0; drm = 0.0
    rp = 0.0; drp = 0.0
    rd = 0.0; drd = 0.0
    if wall_scale > 0.0:
        sf = POSTURE_LAT_FREE[di] * (1.0 - chord_t) + POSTURE_LAT_FREE_CHORD[di] * chord_t
        lat_rel = 1.0 - 0.90 * (wf_t * chord_t)
        if di == 1 or di == 2 or di == 3:
            lat_rel = lat_rel * (0.35 + 0.65 * act_u)
        kl_long = LAT_SOFT_WALL_K * (1.0 - chord_t) + LAT_SOFT_WALL_K_CHORD * chord_t
        kl_base = THUMB_LAT_SOFT_WALL_K if di == 0 else kl_long
        kl = kl_base * wall_scale * lat_rel
        if q0 > sf:
            h, dh = smooth_hinge(q0 - sf, C2_HINGE_DELTA_DEG)
            rl = kl * h; drl = kl * dh
        elif q0 < -sf:
            h, dh = smooth_hinge(-sf - q0, C2_HINGE_DELTA_DEG)
            rl = -kl * h; drl = kl * dh

        if di > 0:
            km = MCP_LIFT_WALL_K * wall_scale * (1.0 - 0.55 * wf_t)
            # Tight dorsal MCP guard (-4.0 deg active -> -3.0 deg idle) eliminates cocked d4/d5
            # knuckles in normal/medium play while letting active fingers flatten across genuine wide octaves (wf_t > 0.55).
            wf_oct = (wf_t - 0.55) / 0.45 if wf_t > 0.55 else 0.0
            mcp_guard = POSTURE_MCP_LIFT_GUARD + 1.0 * (1.0 - act_u) + 5.5 * wf_oct * act_u
            if q1 > mcp_guard:
                h, dh = smooth_hinge(q1 - mcp_guard, 1.5)
                rm = km * h; drm = km * dh

            pip_lo = POSTURE_PIP_LO[di - 1] - 14.5 * wf_t
            pip_min = LONG_PIP_BOUNDS[0] + 0.5
            if pip_lo < pip_min:
                pip_lo = pip_min
            pip_hi = POSTURE_PIP_HI[di - 1] + 4.0 * wf_t
            if q2 > pip_hi:
                kp = PIP_WALL_K * wall_scale * (1.0 - 0.25 * wf_t)
                h, dh = smooth_hinge(q2 - pip_hi, C2_HINGE_DELTA_DEG)
                rp = kp * h; drp = kp * dh
            elif q2 < pip_lo:
                kp = PIP_EXT_WALL_K * wall_scale * (1.0 - 0.55 * wf_t)
                h, dh = smooth_hinge(pip_lo - q2, 2.5)
                rp = -kp * h; drp = kp * dh

            dip_lo = POSTURE_DIP_LO[di - 1] - 9.8 * wf_t
            dip_min = LONG_DIP_BOUNDS[0] + 0.5
            if dip_lo < dip_min:
                dip_lo = dip_min
            dip_hi = POSTURE_DIP_HI[di - 1] + 3.0 * wf_t
            if q3 > dip_hi:
                kd = DIP_WALL_K * wall_scale * (1.0 - 0.25 * wf_t)
                h, dh = smooth_hinge(q3 - dip_hi, 2.5)
                rd = kd * h; drd = kd * dh
            elif q3 < dip_lo:
                kd = DIP_WALL_K * wall_scale * (1.0 - 0.35 * wf_t)
                h, dh = smooth_hinge(dip_lo - q3, 2.0)
                rd = -kd * h; drd = kd * dh

    return ra0, w0, ra1, w1, ra2, w2, ra3, w3, rl, drl, rm, drm, rp, drp, rd, drd


@njit(cache=True, nogil=True)
def eval_pip_dip_synergy(di, q2, q3, act_u, scale):
    """Dual-state PIP-DIP flexor digitorum profundus tendon synergy (long fingers ``di > 0``).

    Returns ``(r_syn, j2, j3)`` where ``r_syn = wsyn * (q3 - PIP_DIP_SYN_RATIO * q2)``.
    """
    if di <= 0 or scale <= 0.0:
        return 0.0, 0.0, 0.0
    wsyn = (PIP_DIP_SYN_W_ACT * act_u + PIP_DIP_SYN_W_IDL * (1.0 - act_u)) * scale
    return wsyn * (q3 - PIP_DIP_SYN_RATIO * q2), -PIP_DIP_SYN_RATIO * wsyn, wsyn


@njit(cache=True, nogil=True)
def eval_collateral_ligament(di, q0, q1, q_lb0, q_ub0, wf_t, s_anat):
    """MCP collateral-ligament abduction-flexion cross-coupling (long fingers ``di > 0`` only).

    As MCP flexes downward beyond ``COL_LIG_START_DEG``, available lateral swing narrows smoothly
    by up to ``COL_LIG_SHRINK``. Returns ``(rc, jc0, jc1)`` with exact derivatives wrt ``(q0, q1)``.
    """
    if di <= 0 or s_anat <= 0.0:
        return 0.0, 0.0, 0.0
    k_col = COL_LIG_K * s_anat * (1.0 - 0.90 * wf_t)
    if k_col <= 1e-4:
        return 0.0, 0.0, 0.0
    u_flx = (-q1 - COL_LIG_START_DEG) / COL_LIG_SPAN_DEG
    if u_flx <= 0.0:
        s_flx = 0.0; ds_dq1 = 0.0
    elif u_flx >= 1.0:
        s_flx = 1.0; ds_dq1 = 0.0
    else:
        s_flx = u_flx * u_flx * (3.0 - 2.0 * u_flx)
        ds_dq1 = -(6.0 * u_flx * (1.0 - u_flx)) / COL_LIG_SPAN_DEG
    lim_sc = 1.0 - COL_LIG_SHRINK * s_flx
    dlim_dq1 = -COL_LIG_SHRINK * ds_dq1
    ub_c = q_ub0 * lim_sc
    lb_c = q_lb0 * lim_sc
    if q0 > ub_c:
        hc, dhc = smooth_hinge(q0 - ub_c, 2.5)
        return k_col * hc, k_col * dhc, k_col * dhc * (-q_ub0 * dlim_dq1)
    if q0 < lb_c:
        hc, dhc = smooth_hinge(lb_c - q0, 2.5)
        return k_col * hc, -k_col * dhc, k_col * dhc * (q_lb0 * dlim_dq1)
    return 0.0, 0.0, 0.0


@njit(cache=True, nogil=True)
def eval_web_spread_pair(pa, qa0, qb0, web_rest_p, web_slope_p, wsign_a, wsign_b, wf_t, s_anat, chord_t=0.0):
    """Sympathetic inter-finger web-fanning spring + C2 spread limit & rest-calibrated pinch barriers.

    Returns ``(rw, jaw, jbw, r_lim, jal, jbl)`` with exact derivatives wrt ``(qa0, qb0)``.
    """
    sp = web_rest_p + web_slope_p * (wsign_b * qb0 - wsign_a * qa0)
    dsp_a = -web_slope_p * wsign_a
    dsp_b = web_slope_p * wsign_b

    wf_lat = wf_t * chord_t
    wf_rel = (1.0 - 0.20 * wf_t) if pa == 0 else (1.0 - 0.72 * wf_lat)
    ws_base = WEB_SPRING_WEIGHT[pa] * (1.0 - chord_t) + WEB_SPRING_WEIGHT_CHORD[pa] * chord_t
    ww = ws_base * s_anat * wf_rel
    rw = ww * (sp - WEB_PREF_SPREAD_DEG[pa])
    jaw = ww * dsp_a
    jbw = ww * dsp_b

    r_lim = 0.0; jal = 0.0; jbl = 0.0
    wmin_eff = WEB_MIN_SPREAD_DEG[pa] if WEB_MIN_SPREAD_DEG[pa] < web_rest_p - 0.5 else (web_rest_p - 0.5)
    wmax_eff = WEB_MAX_SPREAD_DEG[pa] * (1.0 - chord_t) + WEB_MAX_SPREAD_CHORD_DEG[pa] * chord_t
    if sp > wmax_eff:
        hw_s, dhw_s = smooth_hinge(sp - wmax_eff, C2_HINGE_DELTA_DEG)
        wk_base = WEB_LIMIT_K[pa] * (1.0 - chord_t) + WEB_LIMIT_K_CHORD[pa] * chord_t
        kw = wk_base * s_anat
        r_lim = kw * hw_s
        jal = kw * dhw_s * dsp_a
        jbl = kw * dhw_s * dsp_b
    elif sp < wmin_eff:
        hw_s, dhw_s = smooth_hinge(wmin_eff - sp, 2.0)
        kw = WEB_PINCH_K * s_anat
        r_lim = kw * hw_s
        jal = -kw * dhw_s * dsp_a
        jbl = -kw * dhw_s * dsp_b
    return rw, jaw, jbw, r_lim, jal, jbl


@njit(cache=True, nogil=True)
def eval_web_fan_equalization(
    q2, q3, q4, q5,
    wr1, wr2, wr3, sl1, sl2, sl3, ws1, ws2, ws3, ws4,
    act2, act3, act4, wf_t, s_anat,
):
    """Equalize adjacent long-finger inter-digit webs ``sp(2-3) ~= sp(3-4) ~= sp(4-5)``.

    Yields smoothly when interior digits ``d2..d4`` are actively pressing chord keys so key
    contacts are never pulled off target, while keeping idle interior fingers evenly fanned.
    """
    if s_anat <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sp1 = wr1 + sl1 * (ws2 * q3 - ws1 * q2)
    sp2 = wr2 + sl2 * (ws3 * q4 - ws2 * q3)
    sp3 = wr3 + sl3 * (ws4 * q5 - ws3 * q4)

    d1_2 = -sl1 * ws1; d1_3 = sl1 * ws2
    d2_3 = -sl2 * ws2; d2_4 = sl2 * ws3
    d3_4 = -sl3 * ws3; d3_5 = sl3 * ws4

    w_base = (WEB_FAN_EQ_W + WEB_FAN_EQ_WIDE_W * wf_t) * s_anat
    w_12 = w_base * (1.0 - 0.80 * act3)
    w_23 = w_base * (1.0 - 0.80 * act4)
    act_int = act2 if act2 > act3 else act3
    if act4 > act_int:
        act_int = act4
    w_13 = 0.70 * w_base * (1.0 - 0.80 * act_int)

    r12 = w_12 * (sp1 - sp2)
    j12_2 = w_12 * d1_2
    j12_3 = w_12 * (d1_3 - d2_3)
    j12_4 = w_12 * (-d2_4)

    r23 = w_23 * (sp2 - sp3)
    j23_3 = w_23 * d2_3
    j23_4 = w_23 * (d2_4 - d3_4)
    j23_5 = w_23 * (-d3_5)

    r13 = w_13 * (sp1 - sp3)
    j13_2 = w_13 * d1_2
    j13_3 = w_13 * d1_3
    j13_4 = w_13 * (-d3_4)
    j13_5 = w_13 * (-d3_5)

    return r12, j12_2, j12_3, j12_4, r23, j23_3, j23_4, j23_5, r13, j13_2, j13_3, j13_4, j13_5


@njit(cache=True, nogil=True)
def eval_wrist_dev_guard(yaw_deg, fyaw_deg, side, scale, chord_t=0.0):
    """Two-stage C2 smooth asymmetric wrist radial/ulnar deviation guard wrt palm yaw ``yaw_deg``.

    ``ulnar_dev = side * ((-yaw_deg) - fyaw_deg)`` so ``d(ulnar_dev)/d(yaw_deg) = -side``.
    Combines a soft ergonomic comfort wall (``WRIST_DEV_GUARD_K``, yields cleanly to chord contacts)
    with a steep emergency anatomical break barrier (``WRIST_DEV_HARD_K``), smoothly widening via
    ``chord_t`` on simultaneous chords.
    Returns non-negative ``(r_dev, j_yaw)`` with exact derivative wrt ``yaw_deg``.
    """
    if scale <= 0.0:
        return 0.0, 0.0
    ulnar_dev = side * ((-yaw_deg) - fyaw_deg)
    rad_g = WRIST_RADIAL_GUARD_DEG * (1.0 - chord_t) + WRIST_RADIAL_GUARD_CHORD_DEG * chord_t
    uln_g = WRIST_ULNAR_GUARD_DEG * (1.0 - chord_t) + WRIST_ULNAR_GUARD_CHORD_DEG * chord_t
    rad_h = WRIST_RADIAL_HARD_DEG * (1.0 - chord_t) + WRIST_RADIAL_HARD_CHORD_DEG * chord_t
    uln_h = WRIST_ULNAR_HARD_DEG * (1.0 - chord_t) + WRIST_ULNAR_HARD_CHORD_DEG * chord_t
    k_soft = (WRIST_DEV_GUARD_K * (1.0 - chord_t) + WRIST_DEV_GUARD_CHORD_K * chord_t) * scale
    k_hard = (WRIST_DEV_HARD_K * (1.0 - chord_t) + WRIST_DEV_HARD_CHORD_K * chord_t) * scale
    r = 0.0
    j = 0.0
    if ulnar_dev < rad_g:
        h, dh = smooth_hinge(rad_g - ulnar_dev, C2_HINGE_DELTA_DEG)
        r += k_soft * h
        j += k_soft * dh * side
        if ulnar_dev < rad_h:
            hh, dhh = smooth_hinge(rad_h - ulnar_dev, C2_HINGE_DELTA_DEG)
            r += k_hard * hh
            j += k_hard * dhh * side
    elif ulnar_dev > uln_g:
        h, dh = smooth_hinge(ulnar_dev - uln_g, C2_HINGE_DELTA_DEG)
        r += k_soft * h
        j -= k_soft * dh * side
        if ulnar_dev > uln_h:
            hh, dhh = smooth_hinge(ulnar_dev - uln_h, C2_HINGE_DELTA_DEG)
            r += k_hard * hh
            j -= k_hard * dhh * side
    return r, j


@njit(cache=True, nogil=True)
def eval_jt_cohesion_pair(pa, qa1, qb1, qa2, qb2, act_a, act_b, wf_t, s_anat):
    """Juncturae Tendinum dual-layer MCP + PIP cohesion & C2 physiological MCP differential cap.

    Returns ``(r_mcp, w_mcp, r_lim, j_lim_b, r_pip, w_pip)`` where:
      - MCP residual is ``w_mcp * ((qb1 - qa1) - JT_MCP_CASCADE_DEG[pa])`` (deriv wrt ``qa1`` is ``-w_mcp``, ``qb1`` is ``+w_mcp``)
      - MCP diff limit residual ``r_lim`` has deriv ``+j_lim_b`` wrt ``qb1`` and ``-j_lim_b`` wrt ``qa1``
      - PIP residual is ``w_pip * ((qb2 - qa2) - JT_PIP_CASCADE_DEG[pa])`` (deriv wrt ``qa2`` is ``-w_pip``, ``qb2`` is ``+w_pip``)
    """
    jt_mod = s_anat * (1.0 - 0.60 * wf_t)
    pair_act = act_a if act_a > act_b else act_b
    act_mcp_sc = 1.0 - (1.0 - JT_MCP_ACT_SCALE) * pair_act
    w_mcp = JT_MCP_WEIGHT[pa] * jt_mod * act_mcp_sc
    r_mcp = 0.0
    r_lim = 0.0
    j_lim_b = 0.0
    if w_mcp > 0.0:
        dm = (qb1 - qa1) - JT_MCP_CASCADE_DEG[pa]
        r_mcp = w_mcp * dm
        jlim = JT_MCP_MAX_DIFF_DEG[pa] + JT_MCP_ACT_HEADROOM_DEG * pair_act
        kjl = JT_MCP_LIM_K * jt_mod * act_mcp_sc
        if dm > jlim:
            hj, dhj = smooth_hinge(dm - jlim, C2_HINGE_DELTA_DEG)
            r_lim = kjl * hj
            j_lim_b = kjl * dhj
        elif dm < -jlim:
            hj, dhj = smooth_hinge(-dm - jlim, C2_HINGE_DELTA_DEG)
            r_lim = kjl * hj
            j_lim_b = -kjl * dhj

    # Release PIP tendon coupling when either neighbor is actively playing so an extended black-key
    # reach or vertical white-key strike keeps genuine curvature contrast against its neighbor.
    w_pip = JT_PIP_WEIGHT[pa] * jt_mod * (1.0 - 0.72 * pair_act)
    r_pip = w_pip * ((qb2 - qa2) - JT_PIP_CASCADE_DEG[pa]) if w_pip > 0.0 else 0.0
    return r_mcp, w_mcp, r_lim, j_lim_b, r_pip, w_pip


@njit(cache=True, nogil=True)
def eval_wrist_playing_corridor(
    aw_t, act_env, wf_t,
    y_lo_play, z_lo_play, r_lo_play, r_hi_play, nw_y, white_top, w_lb6, w_ub6, chord_t=0.0,
):
    """Smooth continuous playing-envelope wrist bounds ``(y_lo, y_hi, z_lo, z_hi, p_lo, p_hi, r_lo, r_hi)``.

    Uses continuous contact engagement ``act_env in [0, 1]`` (accepts bool or float) so wrist Z ceiling
    and pitch corridor interpolate seamlessly across lift-off and landing with zero boolean wall snaps.
    """
    ae = float(act_env)
    if ae < 0.0:
        ae = 0.0
    elif ae > 1.0:
        ae = 1.0
    z_lo_cur = z_lo_play - PLAY_Z_FLAT_DROP_M * wf_t
    z_floor_t = z_lo_cur * (1.0 - aw_t) + w_lb6[2] * aw_t
    y_lo_cur = y_lo_play - 0.028 * wf_t
    y_floor_t = y_lo_cur * (1.0 - aw_t) + w_lb6[1] * aw_t
    y_ceil_play = nw_y + 0.058 + 0.010 * wf_t
    y_ceil_t = y_ceil_play * (1.0 - aw_t) + w_ub6[1] * aw_t
    # Separate over-keyboard corridor (PLAY <-> AIR_KB via act_env) from lap corridor (aw_t -> hard bounds)
    # so short active notes never bleed toward lap-rest pitch (-22 deg) or launch into the upper ceiling!
    z_ceil_play = white_top + PLAY_Z_CEIL_OFFSET_M
    z_ceil_air = z_ceil_play + 0.115
    if z_ceil_air > w_ub6[2]:
        z_ceil_air = w_ub6[2]
    z_ceil_kb = z_ceil_play * ae + z_ceil_air * (1.0 - ae)
    z_ceil_t = z_ceil_kb * (1.0 - aw_t) + w_ub6[2] * aw_t

    p_floor_play = PLAY_PITCH_FLOOR_DEG - 0.5 * wf_t
    p_floor_air = -18.5 if w_lb6[4] < -18.5 else w_lb6[4]
    p_floor_kb = p_floor_play * ae + p_floor_air * (1.0 - ae)
    p_floor_t = p_floor_kb * (1.0 - aw_t) + w_lb6[4] * aw_t

    p_ceil_play = PLAY_PITCH_CEIL_DEG - 5.0 * wf_t
    p_ceil_air = PLAY_PITCH_CEIL_DEG if PLAY_PITCH_CEIL_DEG < w_ub6[4] else w_ub6[4]
    p_ceil_kb = p_ceil_play * ae + p_ceil_air * (1.0 - ae)
    p_ceil_t = p_ceil_kb * (1.0 - aw_t) + w_ub6[4] * aw_t

    wf_roll = wf_t if wf_t > chord_t else chord_t
    r_lo_cur = r_lo_play - (4.7 * wf_roll if r_lo_play < -10.0 else 0.0)
    r_hi_cur = r_hi_play + (4.7 * wf_roll if r_hi_play > 10.0 else 0.0)
    r_lo_t = r_lo_cur * (1.0 - aw_t) + w_lb6[5] * aw_t
    r_hi_t = r_hi_cur * (1.0 - aw_t) + w_ub6[5] * aw_t
    return y_floor_t, y_ceil_t, z_floor_t, z_ceil_t, p_floor_t, p_ceil_t, r_lo_t, r_hi_t


@njit(cache=True, nogil=True)
def eval_wrist_pref_weight(j, aw_t, act_env, dist_act_t, wf_t, is_pass1):
    """Single-source smooth wrist preference weight for DOF ``j in 0..5`` shared by 30 Hz Pass-1 & 60 Hz solver."""
    if aw_t > 0.05:
        return 0.25 + 14.0 * aw_t
    if (j == 0 or j == 2) and dist_act_t > 1e-6:
        # Calm 85 ms C2 ramp on X so genuine leaps (>= 180 ms) track their Fitts bell cleanly while
        # rapid 50-100 ms ostinato gaps glide with minimal-work wrist economy (no back-and-forth whip).
        ramp_s = 0.085 if j == 0 else 0.055
        u_t = dist_act_t / ramp_s
        if u_t > 1.0:
            u_t = 1.0
        elif u_t < 0.0:
            u_t = 0.0
        s_t = u_t * u_t * (3.0 - 2.0 * u_t)
        u_r = (dist_act_t - 0.45) / 0.30
        if u_r <= 0.0:
            s_r = 0.0
        elif u_r >= 1.0:
            s_r = 1.0
        else:
            s_r = u_r * u_r * (3.0 - 2.0 * u_r)
        if j == 0:
            base_j = PASS1_WRIST_PREF_W[0] if is_pass1 else WRIST_PREF_W[0]
            p1_sc = 0.45 if is_pass1 else 1.0
            tgt_j = p1_sc * (WRIST_PREF_IDLE_X[0] * (1.0 - s_r) + WRIST_PREF_IDLE_X[1] * s_r)
        else:
            base_j = (PASS1_WRIST_PREF_W[2] if is_pass1 else WRIST_PREF_W[2]) * (
                1.0 - (PASS1_WRIST_PREF_WIDE_REL[2] if is_pass1 else WRIST_PREF_WIDE_REL[2]) * wf_t
            )
            p1_sc = 0.65 if is_pass1 else 1.0
            tgt_j = p1_sc * (WRIST_PREF_IDLE_Z[0] * (1.0 - s_r) + WRIST_PREF_IDLE_Z[1] * s_r)
        return base_j + s_t * (tgt_j - base_j)
    if is_pass1:
        return PASS1_WRIST_PREF_W[j] * (1.0 - PASS1_WRIST_PREF_WIDE_REL[j] * wf_t)
    return WRIST_PREF_W[j] * (1.0 - WRIST_PREF_WIDE_REL[j] * wf_t)


@njit(cache=True, nogil=True)
def eval_wrist_corridor_wall(j, val, lo_j, hi_j, w_scale_j):
    """Single-source C2 smooth playing-envelope barrier ``(r_b, j_b)`` wrt wrist DOF ``j in 0..5``."""
    if val < lo_j:
        sb = (7.5 if j == 4 else 4.5) / (w_scale_j * 0.04)
        del_b = 0.003 if j < 3 else 2.0
        hb, dhb = smooth_hinge(lo_j - val, del_b)
        return sb * hb, -sb * dhb
    if val > hi_j:
        sb = (7.5 if j == 4 else 4.5) / (w_scale_j * 0.04)
        del_b = 0.003 if j < 3 else 2.0
        hb, dhb = smooth_hinge(val - hi_j, del_b)
        return sb * hb, sb * dhb
    return 0.0, 0.0


@njit(cache=True, nogil=True)
def eval_elbow_reach_angle(dx, dy, dz, inv_L):
    """Single-source elbow extension angle ``th_deg`` and chain-rule factor ``(dth/dr) / r`` from shoulder->wrist vector."""
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    u = r * inv_L
    rad2deg_2 = 360.0 / math.pi
    u_cap = 0.995
    if u > u_cap:
        return rad2deg_2 * math.asin(u_cap), 0.0
    th = rad2deg_2 * math.asin(u)
    if r <= 1e-6:
        return th, 0.0
    return th, rad2deg_2 * inv_L / (r * math.sqrt(1.0 - u * u))


@njit(cache=True, nogil=True)
def eval_elbow_vel_guard_res(th0, th1, inv_dt, k_el):
    """Single-source C2 elbow-angle-rate guard ``(res, dres_dth1)`` (``dres_dth0 = -dres_dth1``); zero below threshold."""
    v_el = (th1 - th0) * inv_dt
    av = v_el if v_el >= 0.0 else -v_el
    if av <= ELBOW_VEL_GUARD_DEG_S:
        return 0.0, 0.0
    sgn = 1.0 if v_el > 0.0 else -1.0
    h, dh = smooth_hinge(av - ELBOW_VEL_GUARD_DEG_S, ELBOW_VEL_HINGE_DELTA_DEG_S)
    return k_el * h, k_el * dh * sgn * inv_dt
