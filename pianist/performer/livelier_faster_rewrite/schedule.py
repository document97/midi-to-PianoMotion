"""Layer-2 hand contact tracks, unified 3D air-trajectory planner, hover targets, and schedule façade.

Clean 3-module layered design (preserving full backwards-compatible re-exports on `schedule`):
  - Layer 1 (`note_prep.py`): key damping profiles, `clean_hand_notes`, 128-key depths, B-splines, stillness.
  - Layer 2 (`schedule.py`): `_build_contact_tracks`, `_plan_air_trajectories`, `_build_hover_tracks`.
  - Layer 3 (`expression.py`): onset clustering, `_apply_expression_overlay`, 5-archetype hand morphing.
"""
import math
import os

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from ..arm import ELBOW_FOLLOW, PALM_PITCH
from ..posture import damped_palm_yaw
from .config import (
    DIGIT_PRESS_STRENGTH,
    HOVER_APEX_M,
    HOVER_REBOUND_M,
    IDLE_APPROACH_KEY_CLEAR_M,
    IDLE_APPROACH_MIN_S,
    IDLE_LONG_PAUSE_LIFT_M,
    IDLE_SHORT_GAP_CLEAR_M,
    IDLE_SHORT_GAP_MAX_RETREAT_M,
    IDLE_SHORT_GAP_MIN_RETREAT_M,
    IDLE_SHORT_GAP_MIN_S,
    IDLE_SHORT_GAP_PREF_BOOST,
    IDLE_SHORT_GAP_RAMP_S,
    IDLE_WAIT_LATERAL_CLEAR_M,
    IDLE_WAIT_MAX_OFFSET_M,
    LONG_REST_LAP_SECONDS,
    OPENING_NO_LAP_SECONDS,
    PAD_SMOOTH_TAU,
    PLAY_PAD_CLEARANCE_M,
    PLAY_PITCH_CEIL_DEG,
    PLAY_PITCH_FLOOR_DEG,
    PLAY_PITCH_NOMINAL_DEG,
    PLAY_ROLL_INWARD_DEG,
    PLAY_ROLL_NOMINAL_DEG,
    PLAY_ROLL_OUTWARD_DEG,
    PLAY_Z_FLOOR_DROP_M,
    SINGLE_HAND_REST_LAP_S,
    STRIKE_LEGATO_MARGIN_S,
    STRIKE_LIFT_HEIGHTS_M,
    STRIKE_LIFT_MAX_M,
    STRIKE_LIFT_WINDOWS_S,
    STRIKE_REST_S,
    STRIKE_SHIFT_M,
)
from .expression import (
    Q_ARCH,
    Q_CARESS,
    Q_DRAPED,
    Q_FLAT,
    Q_IDL_OPEN,
    Q_IDL_VAULT,
    Q_POISE,
    Q_RELAXED,
    Q_VAULT,
    _apply_expression_overlay,
    _group_onset_clusters,
    _make_loudness_fn,
)
from .geometry import is_black_pitch
from .kernels import (
    boltzmann_pad_contact,
    eval_skin_world,
    finger_local_mats,
    palm_rot3,
    unpack_args,
)
from .note_prep import (
    _build_spline_diff_ops,
    _compute_stillness_weights,
    _fill_key_depths_128,
    _gauss_1d,
    _quintic,
    _smoothstep,
    build_adaptive_bspline,
    build_key_depths_128,
    clean_hand_notes,
    effective_pair_span,
    eval_bspline_curve,
    eval_bspline_support,
    key_downstroke_profile,
    key_return_profile,
    note_key_travel,
)

# Layer-2 transport leap thresholds (single source of truth)
LEAP_MIN_DX_M = 0.032               # m: minimum lateral shift to enter coupled 3D Fitts transport
LEAP_MIN_GAP_S = 0.060              # s: minimum free-air gap duration for transport arc
LEAP_KILL_REBOUND_DX_M = 0.032      # m: suppress post-release old-key rebound hover above this shift


def _build_contact_tracks(geom, cleaned, times, dt, hz, args, keys_raw, white_top, nw, side):
    """Build per-frame active contact arrays, rig-calibrated nominal bridge pose, and active wrist anchors."""
    T = len(times)
    act_pitches = np.full((T, 5), -1, dtype=np.int64)
    act_depths = np.zeros((T, 5), dtype=np.float64)
    rel_pitches = np.full((T, 5), -1, dtype=np.int64)
    rel_blend = np.zeros((T, 5), dtype=np.float64)

    by_digit = {d: [] for d in range(5)}
    for n in cleaned:
        by_digit[n['finger'] - 1].append(n)
    for d in range(5):
        by_digit[d].sort(key=lambda r: r['start'])

    for n in cleaned:
        di = n['finger'] - 1
        p = n['pitch']
        tt, ts, te = n['touch'], n['start'], n['release']
        v_u = float(np.clip((n['velocity'] - 40.0) / 80.0, 0.0, 1.0))
        lev = float(n.get('press_lev', DIGIT_PRESS_STRENGTH[di] * 0.90))
        travel = float(note_key_travel(v_u, lev))
        i0 = int(np.searchsorted(times, tt, side='left'))
        i1 = int(np.searchsorted(times, te, side='right'))
        for i in range(max(0, i0), min(T, i1)):
            tm = times[i]
            act_pitches[i, di] = p
            if tm < ts:
                u = max(0.0, min(1.0, (tm - tt) / max(ts - tt, 0.015)))
                act_depths[i, di] = travel * float(key_downstroke_profile(u, v_u, lev))
            else:
                act_depths[i, di] = travel
        if dt > 0.025 and T >= 2:
            i_s = int(np.searchsorted(times, ts, side='left'))
            i_e = int(np.searchsorted(times, te, side='right'))
            if i_e - i_s < 2:
                t_mid = 0.5 * (ts + te)
                ic = int(np.clip(int(np.argmin(np.abs(times - t_mid))), 0, T - 1))
                ic2 = (ic + 1) if (ic + 1 < T and (ic == 0 or abs(times[ic + 1] - t_mid) <= abs(times[ic - 1] - t_mid))) else max(0, ic - 1)
                for ii in (ic, ic2):
                    if act_pitches[ii, di] < 21 or act_pitches[ii, di] == p:
                        act_pitches[ii, di] = p
                        if travel > act_depths[ii, di]:
                            act_depths[ii, di] = travel

    rel_fade_s = 0.088
    for n in cleaned:
        di = n['finger'] - 1
        p = n['pitch']
        te = n['release']
        r0 = int(np.searchsorted(times, te, side='right'))
        r1 = int(np.searchsorted(times, te + rel_fade_s, side='right'))
        for i in range(max(0, r0), min(T, r1)):
            if act_pitches[i, di] >= 21:
                continue
            u_r = max(0.0, min(1.0, (float(times[i]) - te) / rel_fade_s))
            fade = 1.0 - u_r * u_r * (3.0 - 2.0 * u_r)
            if fade > rel_blend[i, di]:
                rel_blend[i, di] = fade
                rel_pitches[i, di] = p

    # Rig-proportional per-pair span flatness: normalize every active digit pair (da, db) against
    # its own anatomical span (not only d1-d5) so stretched d2-d5 5ths, d1-d4 7ths, and dense chords
    # smoothly relax solo lateral/web/roll walls while solo single notes keep wf_t == 0.
    mps_g = geom.max_pair_span
    w_flat_raw = np.zeros(T, dtype=np.float64)
    for i in range(T):
        act_d = [di for di in range(5) if act_pitches[i, di] >= 21]
        if len(act_d) >= 2:
            max_rat = 0.0
            for ia in range(len(act_d)):
                da = act_d[ia]
                pa = int(act_pitches[i, da])
                xa = 0.5 * (keys_raw[pa - 21, 0] + keys_raw[pa - 21, 1])
                for ib in range(ia + 1, len(act_d)):
                    db = act_d[ib]
                    pb = int(act_pitches[i, db])
                    xb = 0.5 * (keys_raw[pb - 21, 0] + keys_raw[pb - 21, 1])
                    ps_ab = max(0.025, float(effective_pair_span(mps_g, da, db, pa, pb, tol=0.0)))
                    rat = abs(xb - xa) / ps_ab
                    if rat > max_rat:
                        max_rat = rat
            w_flat_raw[i] = float(_smoothstep((max_rat - 0.72) / 0.32))
    w_flat_arr = _gauss_1d(w_flat_raw, dt, 0.08)

    act_bin_p = (act_pitches >= 21).astype(np.float64)
    u_a_all = np.zeros((T, 5), dtype=np.float64)
    for di in range(5):
        u_a_all[:, di] = np.clip(1.42 * _gauss_1d(act_bin_p[:, di], dt, 0.034), 0.0, 1.0)

    active_any = np.any(act_pitches >= 21, axis=1)
    rad_ae = max(1, int(round(0.055 * hz)))
    act_dil = maximum_filter1d(active_any.astype(np.float64), size=2 * rad_ae + 1, mode='nearest')
    act_env = np.clip(_gauss_1d(act_dil, dt, 0.045), 0.0, 1.0)

    # Calibrate nominal playing bridge height & fingertip offsets from actual rig geometry
    pit_play_nom = min(float(PALM_PITCH) - 2.0, PLAY_PITCH_NOMINAL_DEG)
    rol_play_nom = PLAY_ROLL_NOMINAL_DEG * side
    R0 = palm_rot3(0.0, pit_play_nom, rol_play_nom, *args[:4])
    digit_dx = np.zeros(5, dtype=np.float64)
    digit_dy = np.zeros(5, dtype=np.float64)
    digit_cz = np.zeros(5, dtype=np.float64)
    for di in range(5):
        m0, m1, m2 = finger_local_mats(
            di, Q_ARCH[di, 0], Q_ARCH[di, 1], Q_ARCH[di, 2], Q_ARCH[di, 3], True, *args[4:17],
        )
        pts = eval_skin_world(di, m0, m1, m2, R0, nw, *args[17:21])
        cx, cy, cz, _ = boltzmann_pad_contact(pts, PAD_SMOOTH_TAU)
        digit_dx[di] = cx - nw[0]
        digit_dy[di] = cy - nw[1]
        digit_cz[di] = cz
    med_cz_long = float(np.median(digit_cz[1:4]))
    wz_play_nom = float(np.clip(
        float(nw[2]) + (white_top + PLAY_PAD_CLEARANCE_M - med_cz_long),
        white_top + 0.025,
        white_top + 0.052,
    ))
    z_lo_play = max(white_top + 0.023, wz_play_nom - PLAY_Z_FLOOR_DROP_M)

    sh0 = geom.arm.pre_upper_world[:3, 3]
    rest_ex0 = float(sh0[0]) + side * 0.045
    fy_nom = max(0.05, float(nw[1]) - (float(sh0[1]) + 0.055))

    def _est_wrist_x(kx_val, di_val):
        wx_cur = kx_val - float(digit_dx[di_val])
        for _ in range(2):
            el_x = rest_ex0 + ELBOW_FOLLOW * (wx_cur - rest_ex0)
            yaw_est = -0.85 * float(damped_palm_yaw(math.degrees(math.atan2(wx_cur - el_x, fy_nom)), side))
            yr = math.radians(yaw_est)
            dx_eff = float(digit_dx[di_val]) * math.cos(yr) - float(digit_dy[di_val]) * math.sin(yr)
            wx_cur = kx_val - dx_eff
        return wx_cur

    roll_wx_sum = np.zeros(T, dtype=np.float64)
    roll_wx_w = np.zeros(T, dtype=np.float64)
    for n in cleaned:
        rgk = n.get('roll_group_keys')
        if not rgk:
            continue
        t_roll_beg = float(n.get('roll_base_touch') or n['touch'])
        t_roll_end = n.get('roll_end_start')
        t_win_end = (float(t_roll_end) + 0.06) if t_roll_end is not None else float(n['release'])
        wxs_grp = [
            _est_wrist_x(0.5 * (keys_raw[rp - 21, 0] + keys_raw[rp - 21, 1]), rf - 1)
            for rp, rf in rgk
        ]
        # Continuous bottom-to-top wrist sweep across the sequential arpeggio roll (no static bias or delay)
        rwx_lo = float(wxs_grp[0])
        rwx_hi = float(np.mean(wxs_grp[max(0, len(wxs_grp) - 2):]))
        di_n = n['finger'] - 1
        i0 = int(np.searchsorted(times, n['touch'], side='left'))
        i1 = int(np.searchsorted(times, min(float(n['release']), t_win_end), side='right'))
        roll_dur = max(0.03, (float(t_roll_end) - t_roll_beg) if t_roll_end is not None else 0.08)
        for i in range(max(0, i0), min(T, i1)):
            if act_pitches[i, di_n] == n['pitch']:
                u_sw = float(_quintic((float(times[i]) - t_roll_beg) / roll_dur))
                rwx = (1.0 - u_sw) * rwx_lo + u_sw * rwx_hi
                if t_roll_end is not None:
                    w_r = 1.0 - float(_smoothstep((float(times[i]) - (float(t_roll_end) - 0.015)) / 0.075))
                else:
                    w_r = 1.0
                if w_r > 1e-4:
                    roll_wx_sum[i] += rwx * w_r
                    roll_wx_w[i] += w_r

    wx_hint = np.full(T, np.nan, dtype=np.float64)
    roll_hint = np.full(T, rol_play_nom, dtype=np.float64)
    bf_y = float(geom.black_front_y)
    # Rig-agnostic unified macro Y-corridor baseline:
    #   - Real pianists park the wrist at ONE calm white-key depth where d1 clears white_front_y (~10 mm
    #     inside) and d2..d5 land naturally along the white apron without per-note Y toggling between
    #     thumb-notes and long-finger notes!
    #   - Short digits on black keys (d1/d5) trigger a smooth phrase-level inward glide; long fingers
    #     (d2..d4) absorb minor black-key depth differences primarily via natural PIP/MCP extension.
    wy_clear_d3 = (bf_y - 0.003) - (float(digit_dy[2]) - 0.007)
    wy_white_d1 = (float(geom.white_front_y) + 0.0100) - float(digit_dy[0])
    wy_base_white = float(np.clip(max(wy_clear_d3, wy_white_d1 - 0.002), float(nw[1]) - 0.010, float(nw[1]) + 0.008))
    wy_need = np.full(T, wy_base_white, dtype=np.float64)
    kx_min_f = np.full(T, np.nan, dtype=np.float64)
    kx_max_f = np.full(T, np.nan, dtype=np.float64)
    r_lo_b, r_hi_b = (-PLAY_ROLL_OUTWARD_DEG, PLAY_ROLL_INWARD_DEG) if side < 0 else (-PLAY_ROLL_INWARD_DEG, PLAY_ROLL_OUTWARD_DEG)

    for i in range(T):
        wxs, kxs, r_terms = [], [], []
        req_y = wy_base_white
        has_d1_blk = False
        for di in range(5):
            p = int(act_pitches[i, di])
            if p >= 21:
                pi = p - 21
                kx = 0.5 * (keys_raw[pi, 0] + keys_raw[pi, 1])
                kxs.append(kx)
                wxs.append(_est_wrist_x(kx, di))
                r_terms.append(0.0)
                if is_black_pitch(p):
                    if di == 0:
                        # Short thumb on black key: genuine macro Taubman IN glide
                        y_blk_req = (bf_y + 0.005) - float(digit_dy[0])
                        has_d1_blk = True
                    elif di == 4:
                        # Pinky on black key: mild PIP extension adds ~10 mm reach so wrist glides IN moderately without over-extending the elbow
                        y_blk_req = (bf_y + 0.002) - (float(digit_dy[4]) + 0.010)
                    else:
                        # Long fingers (d2..d4) on black key: minimal wrist nudge; let PIP/MCP extension absorb depth!
                        y_blk_req = (bf_y - 0.004) - float(digit_dy[di])
                    if y_blk_req > req_y:
                        req_y = y_blk_req
        if wxs:
            span_i = max(kxs) - min(kxs)
            if has_d1_blk and span_i > 0.085:
                # Wide radial thumb abduction shortens thumb Y-reach; compensate smoothly so wrist glides IN enough
                req_y += min(0.014, 0.32 * (span_i - 0.085))
            wx_i = float(np.mean(wxs))
            if roll_wx_w[i] > 1e-4:
                rwx_i = roll_wx_sum[i] / roll_wx_w[i]
                w_fade = min(1.0, roll_wx_w[i])
                blend_r = (0.50 if len(wxs) == 1 else 0.30) * w_fade
                wx_i = (1.0 - blend_r) * wx_i + blend_r * rwx_i
            wx_hint[i] = wx_i
            kx_min_f[i] = min(kxs)
            kx_max_f[i] = max(kxs)
            wy_need[i] = float(np.clip(req_y, wy_base_white, float(nw[1]) + 0.054))
            roll_hint[i] = float(np.clip(rol_play_nom + np.mean(r_terms), r_lo_b, r_hi_b))

    return dict(
        by_digit=by_digit,
        act_pitches=act_pitches, act_depths=act_depths,
        rel_pitches=rel_pitches, rel_blend=rel_blend,
        act_bin_p=act_bin_p, u_a_all=u_a_all,
        active_any=active_any, act_env=act_env, w_flat_arr=w_flat_arr,
        wx_hint=wx_hint, wy_need=wy_need, wy_base_white=wy_base_white,
        kx_min_f=kx_min_f, kx_max_f=kx_max_f, roll_hint=roll_hint,
        roll_wx_w=roll_wx_w,
        wz_play_nom=wz_play_nom, z_lo_play=z_lo_play,
        pit_play_nom=pit_play_nom, rol_play_nom=rol_play_nom,
    )


def _other_hand_key_occupancy(other_cleaned, times, keys_raw):
    """Per-frame key-center X band ``(active, lo, hi)`` occupied by the other hand's sounding notes.

    Returned arrays share the schedule time grid; ``lo``/``hi`` hold the leftmost/rightmost key centers
    among the other hand's active notes at each frame (NaN while that hand is silent).  Used by the
    idle-hand choreography so a resting hand waits outside the other hand's active workspace instead of
    drifting over it during a long pause.
    """
    if not other_cleaned:
        return None
    T = len(times)
    lo = np.full(T, np.inf, dtype=np.float64)
    hi = np.full(T, -np.inf, dtype=np.float64)
    for n in other_cleaned:
        p = int(n['pitch'])
        if p < 21 or p > 108:
            continue
        kx = 0.5 * (float(keys_raw[p - 21, 0]) + float(keys_raw[p - 21, 1]))
        i0 = int(np.searchsorted(times, n['touch'], side='left'))
        i1 = int(np.searchsorted(times, n['release'], side='right'))
        if i0 < 0:
            i0 = 0
        if i1 > T:
            i1 = T
        if i1 > i0:
            sl = slice(i0, i1)
            np.minimum(lo[sl], kx, out=lo[sl])
            np.maximum(hi[sl], kx, out=hi[sl])
    act = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(act):
        return None
    lo[~act] = np.nan
    hi[~act] = np.nan
    return dict(active=act, lo=lo, hi=hi)


def _plan_air_trajectories(
    geom, times, dt, hz, ct, clusters, lap_pose6, long_rest_s,
    all_hand_intervals, bed_front_y, draw_back_min, mi_prof,
    other_occ=None, macro_e=None,
):
    """Unified Layer-2 free-air planner: classifies every gap into exactly ONE mutually-exclusive
    regime (LAP_REST, LONG_PAUSE, TRANSPORT_LEAP, or IN_PLACE_STRIKE) with a single coupled C2
    3D Fitts-minimum-jerk arc (zero double-counted Z-lifts and zero endpoint blur)."""
    T = len(times)
    nw = geom.neutral_wrist
    side = geom.side
    white_top = float(geom.white_top_z)
    active_any = ct['active_any']
    w_flat_arr = ct['w_flat_arr']
    wx_hint = ct['wx_hint']
    wy_need = ct['wy_need']
    wz_play_nom = ct['wz_play_nom']
    pit_play_nom = ct['pit_play_nom']
    rol_play_nom = ct['rol_play_nom']
    roll_hint = ct['roll_hint']
    lift_sc = float(mi_prof.get('lift_scale', 1.0))

    # Index onset clusters by touch time for fast lookup at every gap landing
    cl_touches = np.array([c['touch'] for c in clusters], dtype=np.float64) if clusters else np.zeros(0, dtype=np.float64)

    def _cluster_at_landing(t_land):
        if not clusters:
            return None, None
        idx_c = int(np.searchsorted(cl_touches, t_land - 0.025, side='left'))
        best = None
        best_d = 0.08
        for k_c in range(max(0, idx_c - 1), min(len(clusters), idx_c + 3)):
            if clusters[k_c]['is_roll_tail']:
                continue
            d = abs(clusters[k_c]['touch'] - t_land)
            if d < best_d:
                best_d = d
                best = k_c
        if best is None:
            return None, None
        prev_c = clusters[best - 1] if best > 0 else None
        return clusters[best], prev_c

    # 1. Base active-span X/Y profiles (calm figure centering strictly inside active spans)
    #    Phrase-level macro Y corridor: bridge mixed white-black figures across +/-0.55 s (1.10 s window)
    #    with slow phrase-cadence Gaussian smoothing (tau=0.26 s) so the forearm NEVER saws in-and-out
    #    between adjacent notes, gliding calmly OUT only when a sustained pure-white phrase returns.
    win_y = max(1, int(round(0.55 * hz)))
    wy_phrase = maximum_filter1d(wy_need, size=2 * win_y + 1, mode='nearest')
    idx = np.arange(T)
    fin = np.isfinite(wx_hint)
    span_k = np.zeros(T, dtype=np.float64)
    if np.any(fin):
        wx_raw = np.interp(idx, idx[fin], wx_hint[fin])
        kx_lo_fill = np.interp(idx, idx[fin], ct['kx_min_f'][fin])
        kx_hi_fill = np.interp(idx, idx[fin], ct['kx_max_f'][fin])
        win_x = max(1, int(round(0.20 * hz)))
        sz_x = 2 * win_x + 1
        span_k = maximum_filter1d(kx_hi_fill, size=sz_x, mode='nearest') - minimum_filter1d(kx_lo_fill, size=sz_x, mode='nearest')
        w_center = 0.5 * (minimum_filter1d(wx_raw, size=sz_x, mode='nearest') + maximum_filter1d(wx_raw, size=sz_x, mode='nearest'))
        # Keep rapid narrow ostinatos calm around w_center, but glide the wrist behind solo peaks whenever
        # the local span exceeds a neutral hand width or the active key departs >28 mm from the midpoint.
        s_leap_loc = np.maximum(
            _smoothstep((span_k - 0.095) / 0.055),
            _smoothstep((np.abs(wx_raw - w_center) - 0.028) / 0.028),
        )
        wx_fill = (1.0 - s_leap_loc) * w_center + s_leap_loc * wx_raw
        # Outer-register dwell hysteresis (compact spans only; never pulls solo outer peaks inward)
        wx_dwell = _gauss_1d(wx_raw, dt, 0.24)
        out_reg = _smoothstep((side * (wx_dwell - float(nw[0])) - 0.15) / 0.10)
        stay_out = out_reg * (1.0 - _smoothstep((span_k - 0.095) / 0.055))
        wx_fill = (1.0 - 0.25 * stay_out) * wx_fill + (0.25 * stay_out) * wx_dwell
        wy_fill = _gauss_1d(wy_phrase, dt, 0.26)
    else:
        wx_fill = np.full(T, float(nw[0]), dtype=np.float64)
        wy_fill = np.full(T, ct['wy_base_white'], dtype=np.float64)

    wz_base = wz_play_nom - 0.004 * w_flat_arr
    pit_base = pit_play_nom - 2.5 * w_flat_arr
    air_dz = np.zeros(T, dtype=np.float64)
    air_dp = np.zeros(T, dtype=np.float64)
    leap_mask = np.zeros(T, dtype=np.float64)
    leap_u = np.zeros(T, dtype=np.float64)
    leap_dx = np.zeros(T, dtype=np.float64)
    leap_boost_x = np.ones(T, dtype=np.float64)
    leap_boost_z = np.ones(T, dtype=np.float64)
    leap_boost_p = np.ones(T, dtype=np.float64)
    air_damp_scale = np.ones(T, dtype=np.float64)
    preshape_w = np.zeros((T, 5), dtype=np.float64)
    use_climax = os.environ.get('PIANOMOTION_CLIMAX_DYNAMICS', '1').strip() != '0'
    lap_blend = np.zeros(T, dtype=np.float64)
    lap_arc_w = np.zeros(T, dtype=np.float64)
    lap_arc_pose = np.zeros((T, 6), dtype=np.float64)
    rest_moving = np.zeros(T, dtype=bool)
    idle_rest_short_w = np.zeros(T, dtype=np.float64)
    idle_rest_long_w = np.zeros(T, dtype=np.float64)

    y_clear_bed = (float(bed_front_y) - 0.030 - float(draw_back_min)) if bed_front_y is not None else (float(nw[1]) - 0.11)
    if lap_pose6 is not None:
        y_clear_bed = min(y_clear_bed, float(lap_pose6[1]) - max(0.04, float(draw_back_min)))

    eff_lap_rest_s = min(float(long_rest_s), float(SINGLE_HAND_REST_LAP_S))
    sh0 = geom.arm.pre_upper_world[:3, 3]

    # 2. Classify every contiguous free-air gap [i, j) into ONE authoritative regime
    i = 0
    while i < T:
        if not active_any[i]:
            j = i
            while j < T and not active_any[j]:
                j += 1
            t_gap_a = float(times[i])
            t_gap_b = float(times[j - 1]) + dt
            true_gap_a, true_gap_b = t_gap_a, t_gap_b
            has_prev = (i > 0)
            has_next = (j < T)
            if all_hand_intervals is not None:
                prev_end = max((e for _, e in all_hand_intervals if e <= t_gap_a + 0.02), default=-99.0)
                next_beg = min((b for b, _ in all_hand_intervals if b >= t_gap_b - 0.02), default=9999.0)
                has_prev = prev_end >= -50.0
                has_next = next_beg <= 5000.0
                if i == 0 and has_prev:
                    true_gap_a = prev_end
                if j == T and has_next:
                    true_gap_b = next_beg
            true_gap = true_gap_b - true_gap_a

            # Regime 1: LAP_REST (long single-hand rest -> graceful lap withdrawal & return)
            if has_prev and has_next and true_gap >= eff_lap_rest_s and true_gap_a >= OPENING_NO_LAP_SECONDS and lap_pose6 is not None:
                t_down_dur = min(1.55, 0.25 * true_gap)
                t_up_dur = min(1.55, 0.25 * true_gap)
                t_down_start = true_gap_a + 0.20
                t_down_end = t_down_start + t_down_dur
                t_up_end = true_gap_b - 0.15
                t_up_start = max(t_down_end + 0.10, t_up_end - t_up_dur)
                x_prev_k = float(wx_hint[i - 1]) if (i > 0 and np.isfinite(wx_hint[i - 1])) else float(wx_fill[max(0, i - 1)])
                y_prev_k = float(wy_fill[max(0, i - 1)])
                x_next_k = float(wx_hint[j]) if (j < T and np.isfinite(wx_hint[j])) else (float(wx_fill[j]) if j < T else x_prev_k)
                y_next_k = float(wy_fill[j]) if j < T else y_prev_k
                z_above = white_top + 0.052
                cross_body = (side * (x_prev_k - float(lap_pose6[0])) < -0.06)
                fx0 = x_prev_k - (float(sh0[0]) + side * 0.045 + ELBOW_FOLLOW * (x_prev_k - (float(sh0[0]) + side * 0.045)))
                fy0 = max(0.05, y_prev_k - (float(sh0[1]) + 0.055))
                yaw_prev_k = -float(damped_palm_yaw(math.degrees(math.atan2(fx0, fy0)), side))
                for k in range(i, j):
                    tm = float(times[k])
                    if tm <= t_down_start:
                        wx_fill[k] = x_prev_k
                        wy_fill[k] = y_prev_k
                    elif tm < t_down_end:
                        u = (tm - t_down_start) / max(t_down_end - t_down_start, 0.2)
                        s_lat = float(_quintic(u / 0.50)) if cross_body else float(_quintic(u))
                        s_back = float(_quintic((u - 0.20) / 0.38)) if cross_body else float(_quintic(u / 0.38))
                        s_drop = float(_quintic((u - 0.40) / 0.48)) if cross_body else float(_quintic((u - 0.26) / 0.54))
                        s_fwd = float(_quintic((u - 0.74) / 0.26))
                        ax = x_prev_k + s_lat * (float(lap_pose6[0]) - x_prev_k)
                        ay = (y_prev_k + s_back * (y_clear_bed - y_prev_k)) * (1.0 - s_fwd) + float(lap_pose6[1]) * s_fwd
                        az = (wz_play_nom + 0.018 * (math.sin(math.pi * min(1.0, u / 0.45)) ** 2.0)) * (1.0 - s_drop) + float(lap_pose6[2]) * s_drop
                        ayaw = yaw_prev_k + float(_quintic(u)) * (float(lap_pose6[3]) - yaw_prev_k)
                        apit = pit_play_nom * (1.0 - s_drop) + float(lap_pose6[4]) * s_drop
                        arol = rol_play_nom + float(_quintic(u)) * (float(lap_pose6[5]) - rol_play_nom)
                        lap_arc_pose[k] = [ax, ay, az, ayaw, apit, arol]
                        lap_arc_w[k] = float(_quintic(u / 0.20))
                        lap_blend[k] = s_drop
                        wx_fill[k] = ax
                        wy_fill[k] = ay
                    elif tm <= t_up_start:
                        lap_arc_pose[k] = lap_pose6
                        lap_arc_w[k] = 1.0
                        lap_blend[k] = 1.0
                        wx_fill[k] = float(lap_pose6[0])
                        wy_fill[k] = float(lap_pose6[1])
                    elif tm < t_up_end:
                        u = (tm - t_up_start) / max(t_up_end - t_up_start, 0.2)
                        s_back = float(_quintic(u / 0.28))
                        s_rise = float(_quintic((u - 0.16) / 0.54))
                        s_fwd = float(_quintic((u - 0.54) / 0.46))
                        ax = float(lap_pose6[0]) + float(_quintic((u - 0.14) / 0.86)) * (x_next_k - float(lap_pose6[0]))
                        ay = (float(lap_pose6[1]) + s_back * (y_clear_bed - float(lap_pose6[1]))) * (1.0 - s_fwd) + y_next_k * s_fwd
                        az = float(lap_pose6[2]) * (1.0 - s_rise) + (z_above * (1.0 - s_fwd) + wz_play_nom * s_fwd) * s_rise
                        ayaw = (1.0 - float(_quintic(u))) * float(lap_pose6[3])
                        apit = float(lap_pose6[4]) * (1.0 - s_rise) + (-2.0 * (1.0 - s_fwd) + pit_play_nom * s_fwd) * s_rise
                        arol = (1.0 - float(_quintic(u))) * float(lap_pose6[5]) + float(_quintic(u)) * rol_play_nom
                        lap_arc_pose[k] = [ax, ay, az, ayaw, apit, arol]
                        lap_arc_w[k] = 1.0 - float(_quintic((u - 0.80) / 0.20))
                        lap_blend[k] = 1.0 - s_rise
                        wx_fill[k] = ax
                        wy_fill[k] = ay
                    else:
                        wx_fill[k] = x_next_k
                        wy_fill[k] = y_next_k

            # Regime 1b: OPENING_ENTRY (before the hand's very first note -> continuous wrist-led breathing descent)
            elif (not has_prev) and has_next and j < T:
                x_tgt = float(wx_hint[j]) if np.isfinite(wx_hint[j]) else float(wx_fill[j])
                y_tgt = float(wy_fill[j])
                cur_cl, _ = _cluster_at_landing(t_gap_b)
                t_desc_a = max(t_gap_a, t_gap_b - 0.55)
                span_d = max(t_gap_b - t_desc_a, 0.18)
                for k in range(i, j):
                    tm = float(times[k])
                    wx_fill[k] = x_tgt
                    wy_fill[k] = y_tgt
                    wz_base[k] = wz_play_nom
                    pit_base[k] = pit_play_nom
                    u_d = max(0.0, min(1.0, (tm - t_desc_a) / span_d))
                    s_d = 1.0 - float(_quintic(u_d))
                    air_dz[k] = 0.016 * s_d
                    air_dp[k] = -4.8 * s_d
                    if tm >= t_desc_a - 0.05:
                        rest_moving[k] = True
                if cur_cl is not None:
                    t_touch_c = float(times[j])
                    for k in range(i, j):
                        u_ps = float(_quintic((float(times[k]) - (t_touch_c - 0.30)) / 0.26))
                        if u_ps > 1e-4:
                            for d_num in cur_cl['digits']:
                                di_p = d_num - 1
                                if u_ps > preshape_w[k, di_p]:
                                    preshape_w[k, di_p] = u_ps

            # Regime 2: LONG_PAUSE (>= 1.2 s over keyboard, calm poised wait + pre-arrival glide)
            elif true_gap >= 1.2:
                x_prev_k = float(wx_hint[i - 1]) if (i > 0 and np.isfinite(wx_hint[i - 1])) else float(wx_fill[max(0, i - 1)])
                y_prev_k = float(wy_fill[max(0, i - 1)])
                x_tgt = float(wx_hint[j]) if (j < T and np.isfinite(wx_hint[j])) else (float(wx_fill[j]) if j < T else x_prev_k)
                y_tgt = float(wy_fill[j]) if j < T else y_prev_k
                # Stay poised in the current register during over-keyboard pauses (never yank an outer
                # bass/treble hand back toward center); only withdraw if the hand had crossed over center
                # into the opposite side and the next phrase returns to its own side.
                home_lo, home_hi = (float(nw[0]) - 0.18, 0.01) if side < 0 else (-0.01, float(nw[0]) + 0.18)
                crossed_center = (side * x_prev_k < -0.04) and (side * x_tgt >= 0.0)
                do_withdraw = crossed_center
                x_wait = float(np.clip(x_tgt, home_lo, home_hi)) if do_withdraw else x_prev_k
                # Cross-hand idle choreography: keep the parked wrist on its own side of the
                # other hand's active key workspace (never drift over the playing hand during a pause).
                if other_occ is not None:
                    oa = other_occ['active'][i:j]
                    if np.any(oa):
                        if side > 0:
                            edge = float(np.nanmax(other_occ['hi'][i:j]))
                            x_safe = min(edge + IDLE_WAIT_LATERAL_CLEAR_M, float(nw[0]) + IDLE_WAIT_MAX_OFFSET_M)
                            if x_safe > x_wait:
                                x_wait = x_safe
                        else:
                            edge = float(np.nanmin(other_occ['lo'][i:j]))
                            x_safe = max(edge - IDLE_WAIT_LATERAL_CLEAR_M, float(nw[0]) - IDLE_WAIT_MAX_OFFSET_M)
                            if x_safe < x_wait:
                                x_wait = x_safe
                if abs(x_wait - x_prev_k) > 0.012:
                    do_withdraw = True
                t_settle = min(0.85, 0.35 * true_gap) if do_withdraw else 0.0
                need_glide = (abs(x_tgt - x_wait) > 0.012) or (abs(y_tgt - y_prev_k) > 0.008)
                t_pre_glide = min(0.85, 0.42 * max(0.3, true_gap - t_settle)) if need_glide else 0.0
                dx_tot = max(abs(x_tgt - x_prev_k), abs(x_tgt - x_wait))
                # Delay the pre-arrival glide until the other hand has cleared the landing key zone
                # (bounded by IDLE_APPROACH_MIN_S so the final approach still arrives smoothly on time).
                if need_glide and t_pre_glide > 0.0 and other_occ is not None and j < T:
                    kx_lo_j = float(ct['kx_min_f'][j]) if np.isfinite(ct['kx_min_f'][j]) else np.nan
                    kx_hi_j = float(ct['kx_max_f'][j]) if np.isfinite(ct['kx_max_f'][j]) else np.nan
                    if np.isfinite(kx_lo_j) and np.isfinite(kx_hi_j):
                        kx_tgt = 0.5 * (kx_lo_j + kx_hi_j)
                        oa = other_occ['active'][i:j]
                        if side > 0:
                            encroach = oa & (other_occ['hi'][i:j] > kx_tgt - IDLE_APPROACH_KEY_CLEAR_M)
                        else:
                            encroach = oa & (other_occ['lo'][i:j] < kx_tgt + IDLE_APPROACH_KEY_CLEAR_M)
                        if np.any(encroach):
                            ks = np.flatnonzero(encroach)
                            t_clear = float(times[i + int(ks[-1])]) + dt
                            t_gb = float(times[j - 1]) + dt
                            t_gs_nom = t_gb - t_pre_glide
                            t_gs = max(t_gs_nom, min(t_clear, t_gb - IDLE_APPROACH_MIN_S))
                            t_pre_glide = max(0.0, t_gb - t_gs)
                t_relax_in = max(0.15, min(0.45, 0.30 * true_gap))
                t_relax_out = max(0.18, min(0.45, 0.30 * true_gap))
                for k in range(i, j):
                    tm = float(times[k])
                    if t_settle > 0.0 and tm < t_gap_a + t_settle:
                        s_home = float(_quintic((tm - t_gap_a) / max(t_settle, 0.15)))
                        x_cur = (1.0 - s_home) * x_prev_k + s_home * x_wait
                    else:
                        x_cur = x_wait
                    y_cur = y_prev_k
                    s_arr = 0.0
                    if t_pre_glide > 0.0 and tm > t_gap_b - t_pre_glide:
                        u_arr = (tm - (t_gap_b - t_pre_glide)) / max(t_pre_glide, 0.15)
                        s_arr = float(_quintic(u_arr))
                        x_cur = (1.0 - s_arr) * x_cur + s_arr * x_tgt
                        y_cur = (1.0 - s_arr) * y_prev_k + s_arr * y_tgt
                        if dx_tot >= LEAP_MIN_DX_M:
                            leap_mask[k] = 1.0
                            leap_u[k] = max(0.0, min(1.0, u_arr))
                            leap_dx[k] = dx_tot
                    s_rel_out = 0.0
                    if tm > t_gap_b - t_relax_out:
                        s_rel_out = float(_quintic(max(0.0, min(1.0, (tm - (t_gap_b - t_relax_out)) / t_relax_out))))
                    if (t_settle > 0.0 and tm < t_gap_a + t_settle + 0.25) or (t_pre_glide > 0.0 and tm > t_gap_b - t_pre_glide - 0.15):
                        rest_moving[k] = True
                    wx_fill[k] = x_cur
                    wy_fill[k] = y_cur
                    wz_base[k] = wz_play_nom
                    pit_base[k] = pit_play_nom
                    # Rest-length stratified visual idle: lift the parked wrist a few cm and relax the hand
                    # shape during the long pause, fading out smoothly even for in-place pauses.
                    w_rel = float(_quintic(max(0.0, min(1.0, (tm - t_gap_a) / t_relax_in)))) * (1.0 - max(s_arr, s_rel_out))
                    idle_rest_long_w[k] = w_rel
                    if w_rel > 0.0:
                        air_dz[k] = max(air_dz[k], IDLE_LONG_PAUSE_LIFT_M * w_rel)

                # Gentle pre-touch strike lift & preshaping at the end of a long pause
                cur_cl, _ = _cluster_at_landing(t_gap_b)
                if cur_cl is not None and j < T:
                    t_lift_a = max(t_gap_a, t_gap_b - 0.55)
                    lift_base = float(np.interp(0.55, STRIKE_LIFT_WINDOWS_S, STRIKE_LIFT_HEIGHTS_M))
                    force_f = (0.24 + 0.92 * (cur_cl['acc'] ** 1.05)) * (1.0 - 0.42 * cur_cl['w_car'])
                    lift_m = min(0.044, lift_base * force_f * (1.0 + 0.30 * cur_cl['w_bal']) * lift_sc)
                    if lift_m > 0.002:
                        hang_deg = min(5.0, 100.0 * lift_m)
                        span_t = max(t_gap_b - t_lift_a, 0.12)
                        for k in range(i, j):
                            tm = float(times[k])
                            if tm >= t_lift_a:
                                u_l = max(0.0, min(1.0, (tm - t_lift_a) / span_t))
                                bump = math.sin(math.pi * (u_l ** 0.85)) ** 2.0
                                air_dz[k] = max(air_dz[k], lift_m * bump)
                                air_dp[k] = -hang_deg * (math.sin(math.pi * (u_l ** 0.78)) ** 2.0) * (1.0 - 0.25 * u_l)
                                if bump > 0.05:
                                    rest_moving[k] = True

            # Regime 3 & 4: Mid-piece free-air gaps (< 1.2 s) between two active contacts
            elif i > 0 and j < T:
                gap_dur = float(times[j] - times[i - 1])
                # Use EXACT unblurred departure & arrival anchors so X never hooks backward at release!
                x_a = float(wx_hint[i - 1]) if np.isfinite(wx_hint[i - 1]) else float(wx_fill[i - 1])
                x_b = float(wx_hint[j]) if np.isfinite(wx_hint[j]) else float(wx_fill[j])
                y_a = float(wy_fill[i - 1])
                y_b = float(wy_fill[j])
                leap_m = abs(x_b - x_a)
                t_a = float(times[i - 1])
                inv_gd = 1.0 / max(gap_dur, 1e-4)

                cur_cl, prev_cl = _cluster_at_landing(float(times[j]))
                acc_c = cur_cl['acc'] if cur_cl is not None else 0.35
                w_car = cur_cl['w_car'] if cur_cl is not None else 0.0
                w_sng = cur_cl['w_sng'] if cur_cl is not None else 0.3
                w_bal = cur_cl['w_bal'] if cur_cl is not None else 0.0
                w_oct = cur_cl['w_oct'] if cur_cl is not None else 0.0
                eff_fast = cur_cl['eff_fast'] if cur_cl is not None else 0.0
                fast_gate = cur_cl['fast_gate'] if cur_cl is not None else 0.0
                is_chord = cur_cl['is_chord'] if cur_cl is not None else False
                same_digit = bool(cur_cl and prev_cl and (cur_cl['digits'] & prev_cl['digits']))
                if use_climax and macro_e is not None:
                    me_j = float(macro_e[min(T - 1, j)])
                    climax_g = float(_smoothstep((me_j - 0.50) / 0.34))
                    quiet_g = float(_smoothstep((0.36 - me_j) / 0.28))
                else:
                    climax_g = 0.0
                    quiet_g = 0.0
                is_heavy = is_chord or (w_oct >= 0.25) or (acc_c >= 0.58)
                # Fast single-note runs stay close-to-key; fast climax chords/octaves keep percussive drive
                fast_suppress = eff_fast * (1.0 - 0.78 * climax_g * (1.0 if is_heavy else 0.45))
                sec_lift_mult = (1.0 - 0.42 * quiet_g) + 0.95 * climax_g * (0.55 + 0.45 * acc_c)

                # Regime 3: TRANSPORT_LEAP (single coupled 3D Fitts-minimum-jerk arc!)
                if gap_dur >= LEAP_MIN_GAP_S and leap_m >= LEAP_MIN_DX_M:
                    # Decouple fast repetitive accompaniment leaps (< 0.45 s -> sleek 15..21 mm glide)
                    # from genuine phrase-breath lifts (>= 0.45..0.70 s -> buoyant 38..48 mm arc).
                    breath_u = float(_smoothstep((gap_dur - 0.45) / 0.25))
                    tempo_comp = min(1.0, gap_dur / 0.28)
                    lift_tr = min(0.016, 0.0045 + 0.042 * leap_m) * min(1.0, (gap_dur - 0.045) / 0.080) * tempo_comp
                    lift_mus = 0.0
                    min_gap_mus = 0.085 - 0.035 * climax_g
                    if gap_dur >= min_gap_mus and (is_chord or leap_m >= STRIKE_SHIFT_M or gap_dur >= STRIKE_REST_S or acc_c >= 0.42):
                        eff_win = min(gap_dur, 0.80)
                        lift_base = float(np.interp(eff_win, STRIKE_LIFT_WINDOWS_S, STRIKE_LIFT_HEIGHTS_M))
                        force_f = (0.12 + 0.96 * (acc_c ** 1.15)) * (1.0 - 0.52 * w_car) * (1.0 - 0.55 * fast_suppress)
                        reg_mult = 1.0 + 0.34 * w_bal + 0.16 * w_sng + 0.18 * w_oct * (1.0 - fast_gate * (1.0 - 0.75 * climax_g))
                        fast_cap = 0.015 + 0.006 * climax_g
                        breath_cap = 0.038 + 0.010 * climax_g
                        lift_cap_r3 = fast_cap * (1.0 - breath_u) + breath_cap * breath_u
                        lift_mus = min(lift_cap_r3, lift_base * force_f * reg_mult * lift_sc * sec_lift_mult)
                    lift_m = max(lift_tr, lift_mus)
                    hang_deg = min(4.2 + 1.8 * climax_g, 95.0 * lift_m) * (1.0 - 0.45 * fast_suppress)
                    exp_u = 0.84 + 0.22 * max(w_bal, 0.40 * acc_c) + 0.30 * climax_g * (0.50 + 0.50 * acc_c)
                    boost_lift = min(1.0, max(0.0, (lift_m - 0.010) / (0.028 + 0.030 * climax_g)))
                    damp_rel_amp = 0.36 * climax_g * min(1.0, max(0.0, (lift_m - 0.018) / 0.035))

                    for k in range(i, j):
                        u = max(0.0, min(1.0, (float(times[k]) - t_a) * inv_gd))
                        # Asymmetric Fitts quintic: exact v(0)=0, v(1)=0, a(0)=0, a(1)=0, peak at u~0.39
                        u_f = 1.0 - (1.0 - u) ** 1.32
                        s_x = float(_quintic(u_f))
                        s_y = float(_quintic(u))
                        wx_fill[k] = x_a + s_x * (x_b - x_a)
                        wy_fill[k] = y_a + s_y * (y_b - y_a)
                        leap_mask[k] = 1.0
                        leap_u[k] = u
                        leap_dx[k] = leap_m
                        # Smooth mid-leap X tracking boost (zero at u=0 and u=1 -> zero landing cliff!)
                        # Keep rapid small alternations calm so broken-chord ostinatos don't whip the wrist
                        x_boost_amp = 0.14 if (gap_dur < 0.14 and leap_m < 0.11) else 0.36
                        leap_boost_x[k] = 1.0 + x_boost_amp * (math.sin(math.pi * u) ** 1.20)
                        # C2 zero-slope tangent Z-bell & wrist-led pitch drape (ballistic peak shifts later in climax)
                        bump = math.sin(math.pi * (u ** exp_u)) ** 2.0
                        hang_b = (math.sin(math.pi * (u ** 0.76)) ** 2.0) * (1.0 - 0.28 * u)
                        air_dz[k] = lift_m * bump
                        air_dp[k] = -hang_deg * hang_b
                        if boost_lift > 0.05 and bump > 0.10:
                            leap_boost_z[k] = 1.0 + (0.50 + 0.65 * climax_g) * boost_lift * bump
                            leap_boost_p[k] = 1.0 + (0.50 + 0.55 * climax_g) * boost_lift * max(bump, hang_b)
                        if damp_rel_amp > 0.02 and bump > 0.08:
                            air_damp_scale[k] = min(air_damp_scale[k], 1.0 - damp_rel_amp * bump)
                        rest_moving[k] = True

                    # Mid-air chord preshaping (final 68 ms before touchdown)
                    if cur_cl is not None and (is_chord or w_bal >= 0.35) and gap_dur >= 0.065:
                        t_touch_c = float(times[j])
                        for k in range(i, j):
                            u_ps = float(_smoothstep((float(times[k]) - (t_touch_c - 0.068)) / 0.052))
                            if u_ps > 1e-4:
                                for d_num in cur_cl['digits']:
                                    di_p = d_num - 1
                                    if u_ps > preshape_w[k, di_p]:
                                        preshape_w[k, di_p] = u_ps

                # Non-leap mid-piece gaps (< 1.2 s, small shift): explicitly quintic-interpolate between
                # exact departure and arrival anchors so same-register gaps never drift inward toward center.
                else:
                    for k in range(i, j):
                        u = max(0.0, min(1.0, (float(times[k]) - t_a) * inv_gd))
                        s_u = float(_quintic(u))
                        wx_fill[k] = x_a + s_u * (x_b - x_a)
                        wy_fill[k] = y_a + s_u * (y_b - y_a)

                # Regime 4: IN_PLACE_STRIKE / BREATH (small shift < 32 mm, free air >= 75 ms, or >= 42 ms in climax)
                if not (gap_dur >= LEAP_MIN_GAP_S and leap_m >= LEAP_MIN_DX_M) and gap_dur >= (0.042 if (climax_g >= 0.25 and (is_chord or same_digit or acc_c >= 0.50)) else 0.075):
                    legato = gap_dur < STRIKE_LEGATO_MARGIN_S
                    want_strike = (not legato) and (same_digit or is_chord or gap_dur >= STRIKE_REST_S or acc_c >= 0.42)
                    lift_m = 0.0
                    if want_strike:
                        eff_win = min(gap_dur, 0.80)
                        lift_base = float(np.interp(eff_win, STRIKE_LIFT_WINDOWS_S, STRIKE_LIFT_HEIGHTS_M))
                        force_f = (0.12 + 0.96 * (acc_c ** 1.15)) * (1.0 - 0.52 * w_car) * (1.0 - 0.58 * fast_suppress)
                        reg_mult = 1.0 + 0.38 * w_bal + 0.18 * w_sng + 0.18 * w_oct * (1.0 - fast_gate * (1.0 - 0.75 * climax_g))
                        lift_cap_r4 = STRIKE_LIFT_MAX_M * (0.48 + 0.52 * climax_g)
                        lift_m = min(lift_cap_r4, lift_base * force_f * reg_mult * lift_sc * sec_lift_mult)
                    # Graceful lyrical phrase breath for real in-place pauses >= 0.22 s (calmer in quiet passages)
                    breath_u = float(_smoothstep((gap_dur - 0.22) / 0.24))
                    lift_m = max(lift_m, 0.007 * (1.0 - 0.45 * quiet_g) * breath_u)
                    if lift_m > 0.0015:
                        hang_deg = min(4.5 + 2.0 * climax_g, 100.0 * lift_m) * (1.0 - 0.45 * fast_suppress)
                        exp_u = 0.82 + 0.28 * max(w_bal, 0.40 * acc_c) + 0.32 * climax_g * (0.50 + 0.50 * acc_c)
                        boost_lift = min(1.0, max(0.0, (lift_m - 0.011) / (0.032 + 0.030 * climax_g)))
                        damp_rel_amp = 0.36 * climax_g * min(1.0, max(0.0, (lift_m - 0.016) / 0.032))
                        for k in range(i, j):
                            u = max(0.0, min(1.0, (float(times[k]) - t_a) * inv_gd))
                            bump = math.sin(math.pi * (u ** exp_u)) ** 2.0
                            hang_b = (math.sin(math.pi * (u ** 0.74)) ** 2.0) * (1.0 - 0.28 * u)
                            air_dz[k] = lift_m * bump
                            air_dp[k] = -hang_deg * hang_b
                            if boost_lift > 0.05 and bump > 0.12:
                                leap_boost_z[k] = 1.0 + (0.55 + 0.70 * climax_g) * boost_lift * bump
                                leap_boost_p[k] = 1.0 + (0.55 + 0.55 * climax_g) * boost_lift * max(bump, hang_b)
                            if damp_rel_amp > 0.02 and bump > 0.08:
                                air_damp_scale[k] = min(air_damp_scale[k], 1.0 - damp_rel_amp * bump)
                            if bump > 0.05:
                                rest_moving[k] = True
                        if cur_cl is not None and (is_chord or w_bal >= 0.35):
                            t_touch_c = float(times[j])
                            for k in range(i, j):
                                u_ps = float(_smoothstep((float(times[k]) - (t_touch_c - 0.068)) / 0.052))
                                if u_ps > 1e-4:
                                    for d_num in cur_cl['digits']:
                                        di_p = d_num - 1
                                        if u_ps > preshape_w[k, di_p]:
                                            preshape_w[k, di_p] = u_ps
            i = j
        else:
            i += 1

    # 2a. Short-gap visual idle relaxation weight (0.22..1.2 s over-keyboard free gaps):
    #     gentle sin^2 envelope, zero at both active endpoints; duration gate suppresses micro articulation gaps.
    si = 0
    while si < T:
        if not active_any[si]:
            sj = si
            while sj < T and not active_any[sj]:
                sj += 1
            dur_s = float(times[sj - 1]) + dt - float(times[si])
            if si > 0 and sj < T and 0.22 <= dur_s < 1.2:
                gate_s = float(_smoothstep((dur_s - 0.20) / 0.22))
                if gate_s > 1e-4:
                    n_sg = sj - si
                    u_sg = (np.arange(n_sg, dtype=np.float64) + 0.5) / n_sg
                    idle_rest_short_w[si:sj] = gate_s * (np.sin(math.pi * u_sg) ** 2.0)
            si = sj
        else:
            si += 1

    # 2b. Conflict-gated short-gap idle-hand lateral setback (0.40 s <= gap < 1.2 s).
    #     Only when the other hand's active keys intrude into this idle hand's lateral clearance zone:
    #     slide the idle wrist smoothly away on its own side, with a C2 ramp that is zero at both active
    #     endpoints, so contacts and note arrivals stay untouched. Gaps without a real conflict (and all
    #     micro articulation gaps < IDLE_SHORT_GAP_MIN_S) are left byte-identical.
    idle_yield_x = np.zeros(T, dtype=np.float64)
    idle_yield_win = np.zeros(T, dtype=np.float64)
    if other_occ is not None:
        yi = 0
        while yi < T:
            if not active_any[yi]:
                yj = yi
                while yj < T and not active_any[yj]:
                    yj += 1
                dur_y = float(times[yj - 1]) + dt - float(times[yi])
                if yi > 0 and yj < T and IDLE_SHORT_GAP_MIN_S <= dur_y < 1.2:
                    # Only in-place short rests (previous and next key lie in the same hand position):
                    # transport leaps already have their own Fitts arc and must not be perturbed.
                    x_a_y = float(wx_hint[yi - 1]) if np.isfinite(wx_hint[yi - 1]) else float(wx_fill[yi - 1])
                    x_b_y = float(wx_hint[yj]) if np.isfinite(wx_hint[yj]) else float(wx_fill[yj])
                    oa_y = other_occ['active'][yi:yj]
                    if abs(x_b_y - x_a_y) < LEAP_MIN_DX_M and np.any(oa_y):
                        x_seg = wx_fill[yi:yj]
                        if side < 0:
                            safe_x = float(np.nanmin(other_occ['lo'][yi:yj])) - IDLE_SHORT_GAP_CLEAR_M
                            delta = np.clip(safe_x - x_seg, -IDLE_SHORT_GAP_MAX_RETREAT_M, 0.0)
                        else:
                            safe_x = float(np.nanmax(other_occ['hi'][yi:yj])) + IDLE_WAIT_LATERAL_CLEAR_M
                            delta = np.clip(safe_x - x_seg, 0.0, IDLE_SHORT_GAP_MAX_RETREAT_M)
                        if float(np.max(np.abs(delta))) >= IDLE_SHORT_GAP_MIN_RETREAT_M:
                            n_yg = yj - yi
                            win = np.ones(n_yg, dtype=np.float64)
                            r_yg = min(max(2, int(round(IDLE_SHORT_GAP_RAMP_S * hz))), max(1, n_yg // 3))
                            for q in range(r_yg):
                                s_q = float(_quintic((q + 1) / (r_yg + 1)))
                                win[q] = s_q
                                win[n_yg - 1 - q] = s_q
                            idle_yield_x[yi:yj] = delta * win
                            idle_yield_win[yi:yj] = win
                yi = yj
            else:
                yi += 1

    # 3. Assemble base w_pref with ZERO cross-leap Gaussian leakage on genuine leaps, while smoothing
    #    continuously across rapid oscillating broken-chord / ostinato gaps (< 0.14 s & < 115 mm) so
    #    ostinato phrases glide around their calm centroid instead of whipping left-right every 130 ms!
    major_leap = (leap_mask >= 0.5) & ((leap_dx >= 0.115) | (leap_boost_x >= 1.16))
    roll_env_x = np.clip(_gauss_1d((ct['roll_wx_w'] > 0.05).astype(np.float64), dt, 0.045) * 1.4, 0.0, 1.0)
    wx_active_sm = wx_fill.copy()
    wy_active_sm = wy_fill.copy()
    seg_i = 0
    while seg_i < T:
        if not major_leap[seg_i]:
            seg_j = seg_i
            while seg_j < T and not major_leap[seg_j]:
                seg_j += 1
            if seg_j - seg_i >= 3:
                seg_x = wx_fill[seg_i:seg_j]
                # Separate genuine directional runs/arpeggios & sequential rolled-chord sweeps from
                # rapid back-and-forth ostinatos (low v_net around a stationary center): calm phrase
                # anchoring cuts frantic left-right wrist thrash while rolled chords sweep unblurred.
                seg_phrase = _gauss_1d(seg_x, dt, 0.24)
                seg_track = _gauss_1d(seg_x, dt, 0.032)
                v_net = np.abs(np.gradient(_gauss_1d(seg_x, dt, 0.24), dt))
                dev_seg = np.abs(seg_track - seg_phrase)
                s_seg = np.maximum(
                    _smoothstep(np.maximum(
                        np.maximum((span_k[seg_i:seg_j] - 0.095) / 0.055, (v_net - 0.24) / 0.26),
                        (dev_seg - 0.028) / 0.028,
                    )),
                    roll_env_x[seg_i:seg_j],
                )
                wx_active_sm[seg_i:seg_j] = (1.0 - s_seg) * seg_phrase + s_seg * seg_track
                wy_active_sm[seg_i:seg_j] = _gauss_1d(wy_fill[seg_i:seg_j], dt, 0.22)
            seg_i = seg_j
        else:
            seg_i += 1

    # Re-anchor every contiguous major TRANSPORT_LEAP span cleanly onto the smoothed active endpoints
    lp_i = 0
    while lp_i < T:
        if major_leap[lp_i]:
            lp_j = lp_i
            while lp_j < T and major_leap[lp_j]:
                lp_j += 1
            if lp_i > 0 and lp_j < T:
                xa_s = float(wx_active_sm[lp_i - 1])
                xb_s = float(wx_active_sm[lp_j])
                ya_s = float(wy_active_sm[lp_i - 1])
                yb_s = float(wy_active_sm[lp_j])
                t_la = float(times[lp_i - 1])
                inv_ld = 1.0 / max(float(times[lp_j] - t_la), 1e-4)
                for k in range(lp_i, lp_j):
                    u = max(0.0, min(1.0, (float(times[k]) - t_la) * inv_ld))
                    s_x = float(_quintic(1.0 - (1.0 - u) ** 1.32))
                    s_y = float(_quintic(u))
                    wx_fill[k] = xa_s + s_x * (xb_s - xa_s)
                    wy_fill[k] = ya_s + s_y * (yb_s - ya_s)
            lp_i = lp_j
        else:
            lp_i += 1

    leap_w = np.clip(_gauss_1d(leap_mask, dt, 0.010), 0.0, 1.0)
    w_pref = np.zeros((T, 6), dtype=np.float64)
    w_pref[:, 0] = np.where(major_leap, wx_fill, wx_active_sm) + idle_yield_x
    w_pref[:, 1] = np.where(major_leap, wy_fill, wy_active_sm)
    w_pref[:, 2] = _gauss_1d(wz_base, dt, 0.060) + _gauss_1d(air_dz, dt, 0.016)
    w_pref[:, 3] = 0.0
    w_pref[:, 4] = _gauss_1d(pit_base, dt, 0.080) + _gauss_1d(air_dp, dt, 0.018)
    w_pref[:, 5] = _gauss_1d(roll_hint, dt, 0.14)

    # Lock steady wrist preference during long static single-chord holds (>= 0.50 s)
    act_pitches = ct['act_pitches']
    hi_i = 0
    while hi_i < T:
        if active_any[hi_i]:
            hi_j = hi_i + 1
            ref_row = act_pitches[hi_i]
            while hi_j < T and np.array_equal(act_pitches[hi_j], ref_row):
                hi_j += 1
            if (hi_j - hi_i) * dt >= 0.50:
                mid_i = (hi_i + hi_j) // 2
                wx_c = float(wx_hint[mid_i]) if np.isfinite(wx_hint[mid_i]) else float(w_pref[mid_i, 0])
                wy_c = float(wy_fill[mid_i])
                wf_c = float(w_flat_arr[mid_i])
                wz_c = wz_play_nom - 0.008 * wf_c
                pit_c = pit_play_nom - 4.0 * wf_c
                rol_c = float(roll_hint[mid_i])
                t_ha = float(times[hi_i])
                t_hb = float(times[hi_j - 1])
                for k in range(hi_i, hi_j):
                    tm = float(times[k])
                    wh_k = float(_smoothstep((tm - t_ha - 0.06) / 0.12) * _smoothstep((t_hb - tm - 0.12) / 0.14))
                    if wh_k > 1e-4:
                        w_pref[k, 0] = (1.0 - wh_k) * w_pref[k, 0] + wh_k * wx_c
                        w_pref[k, 1] = (1.0 - wh_k) * w_pref[k, 1] + wh_k * wy_c
                        w_pref[k, 2] = (1.0 - wh_k) * w_pref[k, 2] + wh_k * wz_c
                        w_pref[k, 4] = (1.0 - wh_k) * w_pref[k, 4] + wh_k * pit_c
                        w_pref[k, 5] = (1.0 - wh_k) * w_pref[k, 5] + wh_k * rol_c
            hi_i = hi_j
        else:
            hi_i += 1

    if lap_pose6 is not None and np.any(lap_arc_w > 1e-4):
        aw_col = lap_arc_w[:, None]
        w_pref = (1.0 - aw_col) * w_pref + aw_col * lap_arc_pose

    return dict(
        w_pref=w_pref, wx_fill=wx_fill,
        air_dz=air_dz, air_dp=air_dp,
        leap_mask=leap_mask, leap_w=leap_w, leap_u=leap_u, leap_dx=leap_dx,
        leap_boost_x=leap_boost_x, leap_boost_z=leap_boost_z, leap_boost_p=leap_boost_p,
        air_damp_scale=air_damp_scale,
        preshape_w=preshape_w,
        lap_blend=lap_blend, lap_arc_w=lap_arc_w, lap_arc_pose=lap_arc_pose,
        rest_moving=rest_moving,
        idle_yield_x=idle_yield_x, idle_yield_win=idle_yield_win,
        idle_rest_short_w=idle_rest_short_w, idle_rest_long_w=idle_rest_long_w,
    )


def _build_hover_tracks(
    by_digit, times, act_pitches, keys_raw, air, hand_key, musical_intent, _loud_of,
    max_pair_span=None,
):
    """Build leap-aware, span-safe per-digit hover targets.

    Key invariants preventing sideways hand-ripping ("偏出手"), high-wrist downward pokes ("下戳"),
    backward departure hooks & mid-leap drag:
      1. Post-release old-key rebound hover is DISABLED whenever the hand is on a lateral transport
         leap (``leap_mask > 0.1``) or the digit's next key is >= 32 mm away.
      2. Pre-strike hover during a lateral leap (>= 55 mm) ramps smoothly ONLY in the final
         landing convergence phase (``leap_u in [0.38, 0.78]``), staying in phase with Fitts braking.
      3. When another finger is currently active on a key that is over-span from ``p_hov`` (per
         ``max_pair_span``), hover is suppressed until the final landing transition so idle fingers
         never pull the active hand sideways.
      4. Black-key hover heights are capped (black keys already sit +11.8 mm above white keys) and
         co-active hover heights stay compact so hover never jacks the wrist up or collapses pitch.
    """
    T = len(times)
    hover_pitches = np.full((T, 5), -1, dtype=np.int64)
    hover_weights = np.zeros((T, 5), dtype=np.float64)
    hover_heights = np.full((T, 5), 0.012, dtype=np.float64)
    leap_mask = air['leap_mask']
    leap_u = air['leap_u']
    leap_dx = air['leap_dx']
    lap_arc_w = air['lap_arc_w']
    mps = np.asarray(max_pair_span, dtype=np.float64) if max_pair_span is not None else None
    key_cx = 0.5 * (keys_raw[:, 0] + keys_raw[:, 1])

    def _over_span_vs_active(i_fr, di_h, p_h):
        if mps is None:
            return False
        xh = float(key_cx[p_h - 21])
        bh = is_black_pitch(p_h)
        for dj in range(5):
            if dj == di_h:
                continue
            pa = int(act_pitches[i_fr, dj])
            if pa < 21:
                continue
            lim = effective_pair_span(mps, di_h, dj, p_h, pa, tol=0.010)
            if abs(xh - float(key_cx[pa - 21])) > lim:
                return True
        return False

    for di in range(5):
        dnotes = by_digit[di]
        if not dnotes:
            continue
        starts = np.array([n['touch'] for n in dnotes], dtype=np.float64)
        for i, tm in enumerate(times):
            if act_pitches[i, di] >= 21 or lap_arc_w[i] > 0.95:
                continue
            j_next = int(np.searchsorted(starts, tm, side='right'))
            next_n = dnotes[j_next] if j_next < len(dnotes) else None
            prev_n = dnotes[j_next - 1] if j_next > 0 else None
            dt_prev = (tm - prev_n['release']) if prev_n is not None else 9.9
            dt_next = (next_n['touch'] - tm) if next_n is not None else 9.9

            in_leap = (leap_mask[i] > 0.1)
            dx_digit = 0.0
            if prev_n is not None and next_n is not None:
                px_a = 0.5 * (keys_raw[prev_n['pitch'] - 21, 0] + keys_raw[prev_n['pitch'] - 21, 1])
                px_b = 0.5 * (keys_raw[next_n['pitch'] - 21, 0] + keys_raw[next_n['pitch'] - 21, 1])
                dx_digit = abs(px_b - px_a)
            shifting_away = in_leap or (dx_digit >= LEAP_KILL_REBOUND_DX_M)

            if dt_next <= 0.30 and (shifting_away or dt_next <= dt_prev or dt_prev > 0.11):
                p_hov = next_n['pitch']
                u = 1.0 - dt_next / 0.30
                s_pre = u * u * (3.0 - 2.0 * u)
                x_fade = (
                    1.0 if shifting_away
                    else (min(1.0, abs(dt_prev - dt_next) / 0.055) if (prev_n is not None and dt_prev <= 0.18) else 1.0)
                )
                # On medium/large leaps, converge hover smoothly during the deceleration phase (u_leap >= 0.38)
                if in_leap and leap_dx[i] >= 0.050:
                    arr_gate = float(_smoothstep((leap_u[i] - 0.38) / 0.36))
                    if arr_gate <= 1e-4:
                        continue
                else:
                    arr_gate = 1.0
                # Suppress pre-strike hover of upper rolled-chord notes (roll_part > 0) until the
                # bottom sub-grip is touching down, preventing premature sideways wrist yank!
                if next_n.get('roll_part', 0) > 0 and next_n.get('roll_base_touch') is not None:
                    roll_gate = float(_smoothstep((tm - (float(next_n['roll_base_touch']) - 0.015)) / 0.045))
                    if roll_gate <= 1e-4:
                        continue
                    arr_gate *= roll_gate

                v_loud = _loud_of(next_n['velocity'])
                mi_n = musical_intent.match_cluster(hand_key, next_n['start']) if musical_intent is not None else None
                w_car_n = float(mi_n['w_caress']) if mi_n is not None else max(0.0, min(1.0, (0.36 - v_loud) / 0.24))
                w_bal_n = float(mi_n['w_ballistic']) if mi_n is not None else 0.0
                gap_tot = min(dt_prev + dt_next, 0.48)
                gap_norm = max(0.0, min(1.0, (gap_tot - 0.06) / 0.20))
                ioi_n = float(mi_n['ioi_loc']) if (mi_n is not None and 'ioi_loc' in mi_n) else min(dt_prev + dt_next, 1.0)
                s_slow_n = float(_smoothstep((ioi_n - 0.24) / 0.22)) * (1.0 - 0.7 * w_bal_n)
                # Living concert-pianist finger articulation: fast/ballistic passages use clear MCP pre-lift,
                # while slow lyrical passages stay close to the keytop (2-4 mm) for caressing arm-weight entry.
                art_drive = max(0.0, min(1.0, 0.62 * (v_loud ** 0.85) + 0.38 * w_bal_n))
                apex_h = (
                    (HOVER_APEX_M[0] + (HOVER_APEX_M[1] - HOVER_APEX_M[0]) * art_drive * (0.42 + 0.58 * gap_norm))
                    * (1.0 - 0.38 * w_car_n) * (1.0 + 0.12 * w_bal_n)
                )
                if not shifting_away:
                    apex_h *= (1.0 - 0.72 * s_slow_n)
                if gap_tot < 0.14:
                    apex_h *= (gap_tot / 0.14) ** 2
                # Black keys already sit +11.8 mm above white keys; cap black-key hover height so
                # hovering over a black key never jacks the wrist to +50 mm or collapses palm pitch!
                hov_is_blk = is_black_pitch(p_hov)
                if hov_is_blk:
                    apex_h = min(apex_h, 0.0075)
                # Smooth C2 pre-touch placement: decelerate gracefully onto the keytop before depressing
                t_drop = max(0.064, 0.078 + 0.028 * (1.0 - v_loud) - 0.010 * w_bal_n)
                if dt_next > t_drop:
                    u_rise = max(0.0, min(1.0, (0.30 - dt_next) / max(0.30 - t_drop, 0.05)))
                    h_prof = apex_h * (0.48 + 0.52 * math.sin(0.5 * math.pi * u_rise))
                else:
                    x_dn = max(0.0, min(1.0, (t_drop - dt_next) / max(t_drop, 0.025)))
                    curve_q = x_dn * x_dn * x_dn * (10.0 + x_dn * (-15.0 + 6.0 * x_dn))
                    curve_s = x_dn * x_dn * (3.0 - 2.0 * x_dn)
                    h_prof = apex_h * (1.0 - ((1.0 - 0.35 * w_bal_n) * curve_q + 0.35 * w_bal_n * curve_s))
                any_act_i = bool(np.any(act_pitches[i] >= 21))
                jump_extra = (0.0025 if any_act_i else 0.0040) * (1.0 - s_pre) if (prev_n is not None and abs(p_hov - prev_n['pitch']) >= 5) else 0.0
                h_final = h_prof + jump_extra
                if any_act_i:
                    h_final = min(h_final, 0.0065 if hov_is_blk else 0.0110)
                w_crest = math.sin(0.5 * math.pi * min(1.0, u / 0.42)) if u < 0.42 else 1.0
                # Smooth release ramp-in prevents a 1-frame upward yank right after releasing a prior key
                rel_in = float(_smoothstep(dt_prev / 0.045)) if (prev_n is not None and dt_prev < 0.045) else 1.0
                span_gate = 1.0
                if any_act_i and _over_span_vs_active(i, di, p_hov):
                    # Do not stretch/skew the hand toward an over-span future key while another finger is pressed
                    span_gate = float(_smoothstep((0.045 - dt_next) / 0.030))
                    if span_gate <= 1e-4:
                        continue
                hover_pitches[i, di] = p_hov
                hover_weights[i, di] = (0.76 + 0.22 * v_loud) * w_crest * x_fade * arr_gate * rel_in * span_gate
                hover_heights[i, di] = h_final

            elif (not shifting_away) and dt_prev <= 0.20 and prev_n is not None:
                # Smooth C2 post-release peel-off strictly for in-place releases (zero 1-frame catapult!)
                p_hov = prev_n['pitch']
                any_act_i = bool(np.any(act_pitches[i] >= 21))
                if any_act_i and _over_span_vs_active(i, di, p_hov):
                    continue
                u_in = min(1.0, dt_prev / 0.052)
                s_in = u_in * u_in * (3.0 - 2.0 * u_in)
                u_up = min(1.0, dt_prev / 0.095)
                s_up = u_up * u_up * (3.0 - 2.0 * u_up)
                u_dn = 1.0 - dt_prev / 0.20
                s_rel = u_dn * u_dn * (3.0 - 2.0 * u_dn)
                x_fade = min(1.0, abs(dt_prev - dt_next) / 0.055) if (next_n is not None and dt_next <= 0.28) else 1.0
                v_prev = _loud_of(prev_n['velocity'])
                mi_p = musical_intent.match_cluster(hand_key, prev_n['start']) if musical_intent is not None else None
                w_car_p = float(mi_p['w_caress']) if mi_p is not None else max(0.0, min(1.0, (0.36 - v_prev) / 0.24))
                rel_gap = max(0.0, min(1.0, (min(dt_prev + dt_next, 0.45) - 0.07) / 0.18))
                reb_h = (
                    (HOVER_REBOUND_M[0] + (HOVER_REBOUND_M[1] - HOVER_REBOUND_M[0]) * (0.30 + 0.70 * v_prev) * (0.48 + 0.52 * rel_gap))
                    * (1.0 - 0.35 * w_car_p)
                )
                hov_is_blk = is_black_pitch(p_hov)
                h_reb = 0.0015 + reb_h * s_up
                if hov_is_blk:
                    h_reb = min(h_reb, 0.0065)
                elif any_act_i:
                    h_reb = min(h_reb, 0.0100)
                hover_pitches[i, di] = p_hov
                hover_weights[i, di] = (0.58 + 0.22 * v_prev) * s_in * s_rel * x_fade
                hover_heights[i, di] = h_reb

    if np.any(lap_arc_w > 1e-4):
        hover_weights *= (1.0 - lap_arc_w)[:, None]
    return hover_pitches, hover_weights, hover_heights



def _build_hand_schedule(geom, cleaned, times, lap_pose6, lap_f, long_rest_s=LONG_REST_LAP_SECONDS,
                         all_hand_intervals=None, bed_front_y=None, draw_back_min=0.0,
                         quick_reaches=None, musical_intent=None, other_cleaned=None):
    """Orchestrate Layer 2 (contact tracks, unified 3D air trajectories, leap-aware hover) and
    Layer 3 (active expression overlay & living 5-archetype hand morphing)."""
    T = len(times)
    dt = float(times[1] - times[0]) if T > 1 else 1.0 / 30.0
    hz = 1.0 / max(dt, 1e-6)
    packed = geom.packed
    args = unpack_args(packed)
    keys_raw = packed['keys_raw']
    white_top = float(geom.white_top_z)
    nw = geom.neutral_wrist
    side = geom.side
    hand_key = 'L' if side < 0 else 'R'
    mi_prof = musical_intent.profile if musical_intent is not None else dict(
        lift_scale=1.0, drop_scale=1.0, float_scale=1.0,
    )
    _loud_of = _make_loudness_fn(cleaned, musical_intent)
    clusters = _group_onset_clusters(cleaned, keys_raw, hand_key, musical_intent, _loud_of, quick_reaches) if cleaned else []

    ct = _build_contact_tracks(geom, cleaned, times, dt, hz, args, keys_raw, white_top, nw, side)
    other_occ = _other_hand_key_occupancy(other_cleaned, times, keys_raw)
    macro_e = (
        musical_intent.interp(musical_intent.macro_energy, times)
        if musical_intent is not None else np.full(T, 0.50, dtype=np.float64)
    )
    air = _plan_air_trajectories(
        geom, times, dt, hz, ct, clusters, lap_pose6, long_rest_s,
        all_hand_intervals, bed_front_y, draw_back_min, mi_prof,
        other_occ=other_occ, macro_e=macro_e,
    )
    hover_pitches, hover_weights, hover_heights = _build_hover_tracks(
        ct['by_digit'], times, ct['act_pitches'], keys_raw, air, hand_key, musical_intent, _loud_of,
        max_pair_span=geom.max_pair_span,
    )
    expr = _apply_expression_overlay(
        cleaned, clusters, times, dt, hz, side, hand_key, ct, air,
        hover_weights, hover_heights, lap_pose6, lap_f, quick_reaches, musical_intent, mi_prof,
        wsign=geom.rig.web_sign(geom.hand),
    )
    # Short-gap idle setback: stiffen wrist-X preference tracking only inside the setback window
    # (window is zero at both active endpoints), so the solver follows the lateral yield in time.
    iw = air.get('idle_yield_win')
    if iw is not None and np.any(iw > 0.0):
        expr['w_pref_boost'][:, 0] *= 1.0 + IDLE_SHORT_GAP_PREF_BOOST * iw

    return dict(
        act_pitches=ct['act_pitches'], act_depths=ct['act_depths'],
        rel_pitches=ct['rel_pitches'], rel_blend=ct['rel_blend'],
        hover_pitches=hover_pitches, hover_weights=hover_weights, hover_heights=hover_heights,
        q_pref=expr['q_pref'], w_pref=expr['w_pref'], wx_fill=air['wx_fill'], w_flat=ct['w_flat_arr'],
        w_pref_boost=expr['w_pref_boost'], w_damp_scale=expr['w_damp_scale'],
        yaw_bias=expr['yaw_bias'],
        active_any=ct['active_any'], act_env=ct['act_env'],
        lap_blend=air['lap_blend'], lap_arc_w=air['lap_arc_w'], lap_arc_pose=air['lap_arc_pose'],
        still_hand=expr['still_hand'], still_digits=expr['still_digits'],
        wz_play_nom=ct['wz_play_nom'], z_lo_play=ct['z_lo_play'],
        leap_w=air['leap_w'],
    )
