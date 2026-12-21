"""Layer-3 musical phrasing clusters, expression overlays, and 5-archetype hand morphing."""
import math
import os

import numpy as np

from ..kinematics import DIGITS
from ..pose import RELAXED
from ..reach_flick import FLICK5_FREE, MICRO_DIP_KEEP, ORCHID4_FREE, WIDE_DIP_KEEP
from .config import (
    ACCENT_CHORD_DROP_M,
    ACCENT_PITCH_CUSHION_DEG,
    ACCENT_REL_GAIN,
    ACCENT_SINGLE_DROP_M,
    DIGIT_PRESS_STRENGTH,
    DIGIT_ROLL_ASSIST_DEG,
    IDLE_REST_LONG_RELAX_W,
    IDLE_REST_SHORT_RELAX_W,
    IMPACT_DAMP_FLOOR,
    PLAY_PITCH_CEIL_DEG,
    PLAY_ROLL_INWARD_DEG,
    PLAY_ROLL_OUTWARD_DEG,
    POSTURE_DIP_HI,
    POSTURE_DIP_LO,
    POSTURE_PIP_HI,
    POSTURE_PIP_LO,
    SHAPE_CARESS,
    SHAPE_CURVED,
    SHAPE_DRAPED_AIR,
    SHAPE_ELONGATED,
    SHAPE_IDLE_CASCADE,
    SHAPE_IDLE_OPEN,
    SHAPE_IDLE_REST_LONG,
    SHAPE_IDLE_REST_SHORT,
    SHAPE_IDLE_VAULTED,
    SHAPE_VAULTED,
    THUMB_DIP_BOUNDS,
    THUMB_PIP_BOUNDS,
    THUMB_UNDER_LIFT_M,
    THUMB_UNDER_PITCH_DEG,
    THUMB_UNDER_ROLL_DEG,
    WRIST_PITCH_OMEGA_N,
    WRIST_PITCH_ZETA,
    WRIST_ROLL_OMEGA_N,
    WRIST_ROLL_ZETA,
    WRIST_YAW_OMEGA_N,
    WRIST_YAW_ZETA,
)
from .note_prep import _compute_stillness_weights, _gauss_1d, _smoothstep

# Progressively differentiated natural hand arch targets (deg): (lat, mcp, pip, dip)
Q_ARCH = np.array([SHAPE_CURVED[d] for d in DIGITS], dtype=np.float64)
Q_FLAT = np.array([SHAPE_ELONGATED[d] for d in DIGITS], dtype=np.float64)
Q_RELAXED = np.array([RELAXED[d] for d in DIGITS], dtype=np.float64)
Q_POISE = np.array([SHAPE_IDLE_CASCADE[d] for d in DIGITS], dtype=np.float64)
Q_CARESS = np.array([SHAPE_CARESS[d] for d in DIGITS], dtype=np.float64)
Q_IDL_OPEN = np.array([SHAPE_IDLE_OPEN[d] for d in DIGITS], dtype=np.float64)
Q_VAULT = np.array([SHAPE_VAULTED[d] for d in DIGITS], dtype=np.float64)
Q_IDL_VAULT = np.array([SHAPE_IDLE_VAULTED[d] for d in DIGITS], dtype=np.float64)
Q_DRAPED = np.array([SHAPE_DRAPED_AIR[d] for d in DIGITS], dtype=np.float64)
Q_REST_SHORT = np.array([SHAPE_IDLE_REST_SHORT[d] for d in DIGITS], dtype=np.float64)
Q_REST_LONG = np.array([SHAPE_IDLE_REST_LONG[d] for d in DIGITS], dtype=np.float64)


def _spring_damper_1d(drive, dt, omega_n, zeta, x_clip=None):
    """Causal 2nd-order damped spring oscillator (x'' + 2*zeta*wn*x' + wn^2*x = wn^2*u).

    Uses 2-substep symplectic Euler for unconditional stability at 30 Hz and 60 Hz with DC gain = 1.
    """
    n = len(drive)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    wn = float(omega_n)
    wn2 = wn * wn
    c_damp = 2.0 * float(zeta) * wn
    sub_dt = 0.5 * float(dt)
    x = float(drive[0])
    v = 0.0
    out[0] = x
    for k in range(1, n):
        u0 = float(drive[k - 1])
        u1 = float(drive[k])
        um = 0.5 * (u0 + u1)
        a0 = wn2 * (um - x) - c_damp * v
        v += a0 * sub_dt
        x += v * sub_dt
        a1 = wn2 * (u1 - x) - c_damp * v
        v += a1 * sub_dt
        x += v * sub_dt
        if x_clip is not None:
            if x > x_clip:
                x = x_clip
                if v > 0.0:
                    v = 0.0
            elif x < -x_clip:
                x = -x_clip
                if v < 0.0:
                    v = 0.0
        out[k] = x
    return out


def _make_loudness_fn(cleaned, musical_intent):
    if musical_intent is not None:
        return musical_intent.loud_of
    if cleaned:
        all_v = np.array([float(n['velocity']) for n in cleaned], dtype=np.float64)
        v_p15 = float(np.percentile(all_v, 15))
        v_p92 = float(np.percentile(all_v, 92))
        has_dyn = (v_p92 - v_p15) >= 14.0
    else:
        v_p15, v_p92, has_dyn = 48.0, 96.0, False

    def _loud_of(vel):
        v_abs = max(0.0, min(1.0, (float(vel) - 42.0) / 62.0))
        if not has_dyn:
            return v_abs
        v_rel = max(0.0, min(1.0, (float(vel) - v_p15) / max(v_p92 - v_p15, 16.0)))
        return max(0.0, min(1.0, (1.0 - ACCENT_REL_GAIN) * v_abs + ACCENT_REL_GAIN * v_rel))

    return _loud_of


def _group_onset_clusters(cleaned, keys_raw, hand_key, musical_intent, _loud_of, quick_reaches):
    """Group simultaneous notes into onset clusters annotated with 5-regime MusicalIntent weights."""
    flick_keep = {}
    if quick_reaches:
        for ev in quick_reaches:
            flick_keep[ev.note_id] = WIDE_DIP_KEEP if ev.tier == 1 else MICRO_DIP_KEEP

    sorted_c = sorted(cleaned, key=lambda r: (r['start'], r['pitch']))
    clusters = []
    ci = 0
    while ci < len(sorted_c):
        t_ev = float(sorted_c[ci]['start'])
        cj = ci + 1
        while cj < len(sorted_c) and float(sorted_c[cj]['start']) - t_ev <= 0.025:
            cj += 1
        grp = sorted_c[ci:cj]
        c_xs = [0.5 * (keys_raw[r['pitch'] - 21, 0] + keys_raw[r['pitch'] - 21, 1]) for r in grp]
        clusters.append(dict(
            notes=grp,
            start=t_ev,
            touch=min(float(r['touch']) for r in grp),
            release=max(float(r['release']) for r in grp),
            cx=float(np.mean(c_xs)),
            digits={int(r['finger']) for r in grp},
            pitches=[int(r['pitch']) for r in grp],
            max_v=max(float(r['velocity']) for r in grp),
            sz=len(grp),
            mus_sz=max(len(grp), max(int(r.get('roll_sz', 1)) for r in grp)),
            is_roll_tail=all(int(r.get('roll_part', 0)) > 0 for r in grp),
            dip_keep=min(flick_keep.get(r.get('id'), 1.0) for r in grp),
        ))
        ci = cj

    for idx_c, cur in enumerate(clusters):
        loud_c = _loud_of(cur['max_v'])
        is_chord = (cur['mus_sz'] >= 2)
        dt_prev = (cur['start'] - clusters[idx_c - 1]['start']) if idx_c > 0 else 1.5
        dt_next = (clusters[idx_c + 1]['start'] - cur['start']) if (idx_c + 1 < len(clusters)) else 1.5
        ioi_loc = min(dt_prev, dt_next)
        mi_cl = musical_intent.match_cluster(hand_key, cur['start']) if musical_intent is not None else None
        if mi_cl is not None:
            acc_c = float(mi_cl['accent_salience'])
            w_car = float(mi_cl['w_caress'])
            w_sng = float(mi_cl['w_singing'])
            w_bal = float(mi_cl['w_ballistic'])
            w_flw = float(mi_cl['w_flow'])
            w_oct = float(mi_cl['w_octave_spring'])
            allow_fast_acc = bool(mi_cl['allow_fast_accent'])
        else:
            w_flw = float(_smoothstep((0.18 - ioi_loc) / 0.06))
            w_car = float(_smoothstep((0.36 - loud_c) / 0.24)) * (1.0 - 0.5 * w_flw)
            acc_c = max(0.0, min(1.0, (loud_c ** 1.15) * (1.0 + (0.18 if is_chord else 0.0)))) * float(_smoothstep((loud_c - 0.14) / 0.24))
            w_bal = float(_smoothstep((acc_c - 0.55) / 0.30)) * (0.5 + 0.5 * (1.0 if is_chord else 0.0)) * (1.0 - 0.65 * w_flw)
            w_sng = float(_smoothstep((loud_c - 0.22) / 0.28)) * (1.0 - 0.5 * w_bal) * (1.0 - 0.8 * w_flw)
            w_oct = 0.0
            allow_fast_acc = (acc_c >= 0.65)
        fast_gate = float(_smoothstep((0.32 - ioi_loc) / 0.12))
        cur.update(
            loud=loud_c, is_chord=is_chord, ioi_loc=ioi_loc,
            acc=acc_c, w_car=w_car, w_sng=w_sng, w_bal=w_bal, w_flw=w_flw, w_oct=w_oct,
            allow_fast_acc=allow_fast_acc, fast_gate=fast_gate, eff_fast=max(w_flw, fast_gate),
        )
    return clusters



def _apply_expression_overlay(
    cleaned, clusters, times, dt, hz, side, hand_key, ct, air,
    hover_weights, hover_heights, lap_pose6, lap_f, quick_reaches, musical_intent, mi_prof,
    wsign=None,
):
    """Apply active-span expression (post-onset cushion drops, thumb-under tunnels, quick outer
    reaches, active-only elliptical arpeggio waves, physical-edge phrase floats merged cleanly
    via max over air Z) and living 5-archetype hand-shape morphing + tenodesis."""
    T = len(times)
    act_pitches = ct['act_pitches']
    act_bin_p = ct['act_bin_p']
    u_a_all = ct['u_a_all']
    active_any = ct['active_any']
    w_flat_arr = ct['w_flat_arr']
    pit_play_nom = ct['pit_play_nom']

    w_pref = air['w_pref'].copy()
    wx_fill = air['wx_fill']
    air_dz = air['air_dz']
    air_dp = air['air_dp']
    leap_w = air['leap_w']
    preshape_w = air['preshape_w']
    lap_blend = air['lap_blend']
    lap_arc_w = air['lap_arc_w']
    rest_moving = air['rest_moving'].copy()

    yaw_bias = np.zeros(T, dtype=np.float64)
    dx_dyn = np.zeros(T, dtype=np.float64)
    dy_dyn = np.zeros(T, dtype=np.float64)
    dz_dyn = np.zeros(T, dtype=np.float64)
    dp_dyn = np.zeros(T, dtype=np.float64)
    dr_dyn = np.zeros(T, dtype=np.float64)
    w_pref_boost = np.ones((T, 6), dtype=np.float64)
    w_pref_boost[:, 0] = air['leap_boost_x']
    w_pref_boost[:, 2] = air['leap_boost_z']
    w_pref_boost[:, 4] = air['leap_boost_p']
    air_ds = air.get('air_damp_scale')
    w_damp_scale = air_ds.copy() if air_ds is not None else np.ones(T, dtype=np.float64)

    caress_active = np.zeros(T, dtype=np.float64)
    vault_active = np.zeros(T, dtype=np.float64)
    singing_active = np.zeros(T, dtype=np.float64)
    fast_active = np.zeros(T, dtype=np.float64)
    slow_active = np.zeros(T, dtype=np.float64)
    flick_q_w = np.zeros((T, 5), dtype=np.float64)
    flick_q_tgt = np.zeros((T, 5, 4), dtype=np.float64)

    drop_sc = float(mi_prof.get('drop_scale', 1.0))
    use_climax = os.environ.get('PIANOMOTION_CLIMAX_DYNAMICS', '1').strip() != '0'
    macro_e = (
        musical_intent.interp(musical_intent.macro_energy, times)
        if musical_intent is not None else np.full(T, 0.50, dtype=np.float64)
    )

    if cleaned and clusters:
        t_first_n = float(clusters[0]['start'])
        t_last_n = float(max(r['release'] for r in cleaned))
        seam_gate = (
            _smoothstep((times - (t_first_n + 0.05)) / 0.12)
            * _smoothstep(((t_last_n - 0.10) - times) / 0.16)
        )

        # A. Post-onset arm-weight cushion drops + lyrical caress/long-hold breaths
        last_drop_t = -999.0
        for cur in clusters:
            if cur['is_roll_tail']:
                continue
            acc_c = cur['acc']
            w_car = cur['w_car']
            w_sng = cur['w_sng']
            w_bal = cur['w_bal']
            w_oct = cur['w_oct']
            eff_fast = cur['eff_fast']
            is_chord = cur['is_chord']
            loud_c = cur['loud']
            s_slow_c = float(_smoothstep((cur['ioi_loc'] - 0.24) / 0.22)) * (1.0 - 0.7 * w_bal)

            kc0 = int(np.searchsorted(times, cur['touch'], side='left'))
            kc1 = int(np.searchsorted(times, max(cur['release'], cur['start'] + 0.08), side='right'))
            if kc1 > kc0:
                if w_car > 0.12:
                    caress_active[kc0:kc1] = np.maximum(caress_active[kc0:kc1], w_car)
                vlt_c = max(w_bal, 0.85 * max(0.0, (acc_c - 0.52) / 0.42), 0.55 * w_oct)
                if vlt_c > 0.12:
                    vault_active[kc0:kc1] = np.maximum(vault_active[kc0:kc1], min(1.0, vlt_c))
                if w_sng > 0.12:
                    singing_active[kc0:kc1] = np.maximum(singing_active[kc0:kc1], w_sng)
                if eff_fast > 0.12:
                    fast_active[kc0:kc1] = np.maximum(fast_active[kc0:kc1], eff_fast)
                if s_slow_c > 0.05:
                    slow_active[kc0:kc1] = np.maximum(slow_active[kc0:kc1], s_slow_c)

            if use_climax and musical_intent is not None:
                me_c = float(macro_e[min(T - 1, max(0, kc0))])
                climax_c = float(_smoothstep((me_c - 0.50) / 0.34))
                quiet_c = float(_smoothstep((0.36 - me_c) / 0.28))
            else:
                climax_c = 0.0
                quiet_c = 0.0
            is_heavy_c = is_chord or (w_oct >= 0.20) or (acc_c >= 0.55)
            dt_prev_drop = cur['start'] - last_drop_t
            if eff_fast >= 0.45:
                if climax_c >= 0.35 and is_heavy_c:
                    dt_min_fast = 0.22 - 0.09 * climax_c
                    allow_drop = (dt_prev_drop >= dt_min_fast)
                    flow_att = 0.55 + 0.45 * climax_c
                    damp_floor_c = 0.74 - 0.16 * climax_c
                else:
                    allow_drop = cur['allow_fast_acc'] and (dt_prev_drop >= 0.36)
                    flow_att = 0.55
                    damp_floor_c = 0.74
            else:
                dt_min_slow = 0.24 - 0.08 * climax_c
                allow_drop = (dt_prev_drop >= dt_min_slow) and (acc_c >= 0.18 or (is_chord and loud_c >= 0.20))
                flow_att = 1.0
                damp_floor_c = IMPACT_DAMP_FLOOR

            did_heavy_drop = False
            use_slow_sink = (s_slow_c >= 0.35) and (not is_heavy_c) and ((cur['start'] - last_drop_t) >= 0.18)
            if allow_drop and (not use_slow_sink):
                sec_drop_mult = (1.0 - 0.45 * quiet_c) * (1.0 + 0.42 * climax_c)
                eff_force = max(0.0, min(1.20, (acc_c ** 0.88) * (1.0 - 0.35 * w_car) * drop_sc * flow_att * sec_drop_mult))
                if is_chord:
                    drop_m = ACCENT_CHORD_DROP_M[0] + (ACCENT_CHORD_DROP_M[1] - ACCENT_CHORD_DROP_M[0]) * eff_force
                    pit_d = ACCENT_PITCH_CUSHION_DEG[0] + (ACCENT_PITCH_CUSHION_DEG[1] - ACCENT_PITCH_CUSHION_DEG[0]) * eff_force
                else:
                    drop_m = ACCENT_SINGLE_DROP_M[0] + (ACCENT_SINGLE_DROP_M[1] - ACCENT_SINGLE_DROP_M[0]) * eff_force
                    pit_d = (ACCENT_PITCH_CUSHION_DEG[0] + (ACCENT_PITCH_CUSHION_DEG[1] - ACCENT_PITCH_CUSHION_DEG[0]) * eff_force) * 0.88
                drop_m *= cur['dip_keep']
                pit_d *= cur['dip_keep']
                hold_dur = max(0.0, cur['release'] - cur['start'])
                roll_sc = min(1.0, hold_dur / 0.24) * (1.0 - 0.78 * eff_fast)
                if drop_m > 0.0008:
                    did_heavy_drop = True
                    last_drop_t = cur['start']
                    t_ev = cur['start']
                    tau_c = (0.060 + 0.014 * w_sng) * (1.0 - 0.24 * climax_c)
                    fast_imp_att = eff_fast * (1.0 - 0.75 * climax_c)
                    imp_strength = min(1.0, max(0.0, (drop_m - 0.0014) / 0.0070)) * (1.0 - 0.65 * fast_imp_att)
                    k0 = int(np.searchsorted(times, t_ev - 0.050, side='left'))
                    k1 = int(np.searchsorted(times, min(cur['release'] + 0.06, t_ev + 0.38), side='right'))
                    for k in range(max(0, k0), min(T, k1)):
                        if leap_w[k] > 0.25:
                            continue
                        tm = float(times[k])
                        s = tm - t_ev
                        if imp_strength > 0.05:
                            imp_env = math.exp(-0.5 * ((tm - (t_ev + tau_c)) / 0.062) ** 2)
                            if imp_env > 0.04 and (active_any[k] or abs(s) <= 0.040):
                                ds_k = 1.0 - (1.0 - damp_floor_c) * imp_strength * imp_env
                                if ds_k < w_damp_scale[k]:
                                    w_damp_scale[k] = ds_k
                                wf_k = float(w_flat_arr[k])
                                w_pref_boost[k, 2] = max(w_pref_boost[k, 2], 1.0 + (1.25 + 0.70 * wf_k) * imp_strength * imp_env)
                                w_pref_boost[k, 4] = max(w_pref_boost[k, 4], 1.0 + (1.35 + 0.65 * wf_k) * imp_strength * imp_env)
                                w_pref_boost[k, 1] = max(w_pref_boost[k, 1], 1.0 + 0.75 * imp_strength * imp_env)
                        if s > 0.0 and active_any[k]:
                            u_c = s / tau_c
                            env_c = (u_c ** 1.55) * math.exp(1.55 * (1.0 - u_c))
                            wf_att = 1.0 - 0.14 * float(w_flat_arr[k])
                            dz_drop = -drop_m * wf_att * env_c
                            dp_drop = +pit_d * wf_att * env_c
                            s_r = tm - (t_ev + 0.145)
                            env_r = 0.0
                            if s_r > 0.0 and roll_sc > 0.15:
                                u_r = s_r / 0.115
                                env_r = (u_r ** 1.55) * math.exp(1.55 * (1.0 - u_r)) * roll_sc
                                dz_drop += (0.42 + 0.18 * w_sng) * drop_m * wf_att * env_r
                                dp_drop -= (0.70 + 0.28 * w_sng) * pit_d * wf_att * env_r
                            dz_dyn[k] += dz_drop
                            dp_dyn[k] += dp_drop
                            dy_dyn[k] -= 0.00020 * dp_drop * (1.0 - 0.45 * float(w_flat_arr[k]))
                            if env_c > 0.05 or env_r > 0.08:
                                rest_moving[k] = True
            if (not did_heavy_drop) and s_slow_c >= 0.15 and (cur['start'] - last_drop_t) >= 0.18:
                # Dedicated slow lyrical sink-cushion-breathe wrist envelope:
                # Arm weight sinks smoothly into the keybed (-4.5..-9.0 mm Z, +2.6..+5.2 deg pitch, +2.5 mm Y forward)
                # followed by a gentle breath recovery on longer holds (>= 0.35 s).
                hold_c = max(0.0, cur['release'] - cur['start'])
                drop_s = (0.0048 + 0.0045 * loud_c) * s_slow_c * cur['dip_keep']
                pit_s = (4.8 + 3.2 * loud_c) * s_slow_c * cur['dip_keep']
                dy_s = 0.0028 * s_slow_c * cur['dip_keep']
                did_heavy_drop = True
                last_drop_t = cur['start']
                t_ev = cur['start']
                tau_s = 0.075
                ks0 = int(np.searchsorted(times, cur['touch'], side='left'))
                ks1 = int(np.searchsorted(times, min(cur['release'] + 0.05, t_ev + 0.56), side='right'))
                breathe_sc = float(_smoothstep((hold_c - 0.28) / 0.22))
                for k in range(max(0, ks0), min(T, ks1)):
                    if leap_w[k] > 0.25 or not active_any[k]:
                        continue
                    tm = float(times[k])
                    s_t = tm - (t_ev - 0.025)
                    if s_t <= 0.0:
                        continue
                    u_s = s_t / tau_s
                    env_s = (u_s ** 1.50) * math.exp(1.50 * (1.0 - u_s))
                    wf_att = 1.0 - 0.18 * float(w_flat_arr[k])
                    dz_s = -drop_s * wf_att * env_s
                    dp_s = +pit_s * wf_att * env_s
                    dy_k = +dy_s * wf_att * env_s
                    s_b = tm - (t_ev + 0.18)
                    if s_b > 0.0 and breathe_sc > 0.10:
                        u_b = s_b / 0.15
                        env_b = (u_b ** 1.50) * math.exp(1.50 * (1.0 - u_b)) * breathe_sc
                        dz_s += (0.0030 + 0.0020 * loud_c) * s_slow_c * wf_att * env_b
                        dp_s -= (1.5 + 1.0 * loud_c) * s_slow_c * wf_att * env_b
                    dz_dyn[k] += dz_s
                    dp_dyn[k] += dp_s
                    dy_dyn[k] += dy_k
                    if env_s > 0.06:
                        w_pref_boost[k, 2] = max(w_pref_boost[k, 2], 1.0 + 1.50 * s_slow_c * env_s)
                        w_pref_boost[k, 4] = max(w_pref_boost[k, 4], 1.0 + 2.40 * s_slow_c * env_s)
                        rest_moving[k] = True

            # Per-note tactile keystroke micro-impulse for flowing/running passages:
            # Gives each pressed note a small, crisp wrist-weight micro-vibration & pitch yield
            # so flowing passages visibly convey fingertip force rather than gliding flat.
            if not did_heavy_drop:
                flow_band = float(_smoothstep((cur['ioi_loc'] - 0.075) / 0.065))
                micro_amp = (0.38 + 0.62 * loud_c) * flow_band * cur['dip_keep']
                if micro_amp > 0.08:
                    t_ev = cur['start']
                    tau_m = 0.036
                    km0 = int(np.searchsorted(times, t_ev, side='left'))
                    km1 = int(np.searchsorted(times, min(cur['release'] + 0.05, t_ev + 0.155), side='right'))
                    for k in range(max(0, km0), min(T, km1)):
                        if leap_w[k] > 0.25 or not active_any[k]:
                            continue
                        s_m = float(times[k]) - t_ev
                        if s_m <= 0.0:
                            continue
                        u_m = s_m / tau_m
                        env_m = (u_m ** 1.85) * math.exp(1.85 * (1.0 - u_m))
                        wf_att = 1.0 - 0.16 * float(w_flat_arr[k])
                        dz_dyn[k] -= 0.0011 * micro_amp * wf_att * env_m
                        dp_dyn[k] += 1.6 * micro_amp * wf_att * env_m
                        if env_m > 0.10:
                            ds_m = 1.0 - 0.20 * micro_amp * env_m
                            if ds_m < w_damp_scale[k]:
                                w_damp_scale[k] = ds_m
                            w_pref_boost[k, 2] = max(w_pref_boost[k, 2], 1.0 + 0.35 * micro_amp * env_m)
                            w_pref_boost[k, 4] = max(w_pref_boost[k, 4], 1.0 + 0.42 * micro_amp * env_m)
                            rest_moving[k] = True

            # Subtle anti-freeze breath on very long holds (>= 1.35 s) without disturbing still_hold
            if (cur['release'] - cur['start']) >= 1.35:
                kb0 = int(np.searchsorted(times, cur['start'] + 0.30, side='left'))
                kb1 = int(np.searchsorted(times, cur['release'] - 0.12, side='right'))
                b_span = max(cur['release'] - cur['start'] - 0.42, 0.40)
                for k in range(max(0, kb0), min(T, kb1)):
                    wf_b = 1.0 - 0.85 * float(w_flat_arr[k])
                    if wf_b > 0.35 and active_any[k]:
                        u_b = max(0.0, min(1.0, (float(times[k]) - (cur['start'] + 0.30)) / b_span))
                        wave_breath = math.sin(math.pi * u_b)
                        dz_dyn[k] += 0.0018 * wave_breath * wf_b
                        dp_dyn[k] -= 1.2 * wave_breath * wf_b

        # B. Thumb-under & finger-over-thumb dorsal wrist arch tunnels
        for idx_c in range(1, len(clusters)):
            prev = clusters[idx_c - 1]
            cur = clusters[idx_c]
            if prev['sz'] > 2 or cur['sz'] > 2:
                continue
            dt_step = cur['start'] - prev['start']
            if dt_step < 0.030 or dt_step > 0.38:
                continue
            p_prev = prev['pitches'][0] if prev['sz'] == 1 else (max(prev['pitches']) if side > 0 else min(prev['pitches']))
            p_cur = cur['pitches'][0] if cur['sz'] == 1 else (max(cur['pitches']) if side > 0 else min(cur['pitches']))
            d_prev = prev['notes'][0]['finger']
            d_cur = cur['notes'][0]['finger']
            is_tu = (d_prev in (2, 3, 4)) and (d_cur == 1) and (side * (p_cur - p_prev) > 0)
            is_fo = (d_prev == 1) and (d_cur in (2, 3, 4)) and (side * (p_cur - p_prev) < 0)
            if is_tu or is_fo:
                t_pass = 0.5 * (prev['start'] + cur['touch'])
                sig = max(0.045, min(0.11, 0.45 * dt_step))
                k0 = int(np.searchsorted(times, t_pass - 2.6 * sig, side='left'))
                k1 = int(np.searchsorted(times, t_pass + 2.6 * sig, side='right'))
                roll_sgn = -side if is_tu else side
                for k in range(max(0, k0), min(T, k1)):
                    z_u = (float(times[k]) - t_pass) / sig
                    bell = math.exp(-0.5 * z_u * z_u)
                    dz_dyn[k] += THUMB_UNDER_LIFT_M * bell
                    dp_dyn[k] += THUMB_UNDER_PITCH_DEG * bell
                    dr_dyn[k] += roll_sgn * THUMB_UNDER_ROLL_DEG * bell
                    if bell > 0.20:
                        rest_moving[k] = True

        # C. Two-tier quick outer reach ("轻挑"): zero pre-touch outward wrist flare; tiny post-release trail only
        if quick_reaches:
            for ev in quick_reaches:
                s = float(ev.strength)
                is_t1 = (ev.tier == 1)
                tau_r = 0.14 if is_t1 else 0.095
                tau_f = 0.18 if is_t1 else 0.130
                dyaw_trail = -side * (2.0 if is_t1 else 1.2) * s
                dx_amp = -side * (0.0050 if is_t1 else 0.0025) * s
                k0 = int(np.searchsorted(times, float(ev.touch) - 2.8 * tau_r, side='left'))
                k1 = int(np.searchsorted(times, float(ev.release) + 2.8 * tau_f, side='right'))
                for k in range(max(0, k0), min(T, k1)):
                    tm = float(times[k])
                    if tm < float(ev.touch):
                        b = math.exp(-0.5 * ((tm - float(ev.touch)) / tau_r) ** 2)
                    elif tm <= float(ev.release):
                        b = 1.0
                    else:
                        b = math.exp(-0.5 * ((tm - float(ev.release)) / tau_f) ** 2)
                    # Zero pre-touch yaw flare; optional tiny post-release follow-through trail only
                    if tm > float(ev.release):
                        b_trail = math.exp(-0.5 * ((tm - float(ev.release)) / tau_f) ** 2) * float(_smoothstep((tm - float(ev.release)) / 0.030))
                        yb = dyaw_trail * b_trail
                        if abs(yb) > abs(yaw_bias[k]):
                            yaw_bias[k] = yb
                    dx_b = dx_amp * b * (1.0 - leap_w[k])
                    if abs(dx_b) > abs(dx_dyn[k]):
                        dx_dyn[k] = dx_b
                    if b > 0.20:
                        rest_moving[k] = True
                    blend_q = min(0.28, b * s * (0.28 if is_t1 else 0.18))
                    if blend_q > 0.02:
                        tgt_map = ORCHID4_FREE if ev.digit == 4 else FLICK5_FREE
                        for fd, q_tgt in tgt_map.items():
                            di_f = fd - 1
                            if act_pitches[k, di_f] >= 21:
                                continue
                            qt = q_tgt.copy()
                            if di_f > 0 and qt[1] > -4.5:
                                qt[1] = -4.5
                            if blend_q > flick_q_w[k, di_f]:
                                flick_q_w[k, di_f] = blend_q
                                flick_q_tgt[k, di_f] = qt

                # Post-release buoyant lift-off float merged via max over Layer-2 air Z (never double-added!)
                t_reb = float(ev.release) + (0.11 if is_t1 else 0.085)
                tau_rr = 0.080 if is_t1 else 0.060
                tau_rf = 0.165 if is_t1 else 0.120
                z_reb = (0.006 if is_t1 else 0.0025) * s
                p_reb = -(2.2 if is_t1 else 1.1) * s
                r_reb = side * (1.2 if is_t1 else 0.6) * s
                kr0 = int(np.searchsorted(times, float(ev.release), side='right'))
                kr1 = int(np.searchsorted(times, t_reb + 2.8 * tau_rf, side='right'))
                for k in range(max(0, kr0), min(T, kr1)):
                    if active_any[k]:
                        break
                    tm = float(times[k])
                    sig_k = tau_rr if tm < t_reb else tau_rf
                    br = math.exp(-0.5 * ((tm - t_reb) / sig_k) ** 2) * float(_smoothstep((tm - float(ev.release)) / 0.035))
                    extra_z = max(0.0, z_reb * br - air_dz[k])
                    if extra_z > dz_dyn[k]:
                        dz_dyn[k] = extra_z
                    extra_p = min(0.0, p_reb * br - air_dp[k])
                    if extra_p < dp_dyn[k]:
                        dp_dyn[k] = extra_p
                    dr_dyn[k] += r_reb * br
                    if br > 0.10:
                        rest_moving[k] = True

        # D. Active-only low-frequency elliptical arpeggio wave ("揉腕 / 划圆"):
        #    Strictly attenuated by (1 - leap_w) so it NEVER perturbs transport leaps!
        fast_sm = np.clip(_gauss_1d(fast_active, dt, 0.22), 0.0, 1.0)
        multi_dig_sm = np.clip(_gauss_1d((np.sum(act_pitches >= 21, axis=1) >= 2).astype(np.float64), dt, 0.12), 0.0, 1.0)
        if T >= 5:
            wx_wave = _gauss_1d(wx_fill, dt, 0.15)
            vx_wave_sm = _gauss_1d(np.gradient(wx_wave, dt), dt, 0.09)
            ax_wave = np.gradient(vx_wave_sm, dt)
            act_sm = _gauss_1d(active_any.astype(np.float64), dt, 0.24)
            arp_mag = _smoothstep((_gauss_1d(np.abs(vx_wave_sm), dt, 0.22) - 0.032) / 0.090)
            wave_gate = (
                act_sm * arp_mag * (1.0 - leap_w) * (1.0 - 0.85 * w_flat_arr)
                * (1.0 - 0.78 * multi_dig_sm) * (1.0 - 0.80 * fast_sm) * (1.0 - lap_arc_w)
            )
            if np.any(wave_gate > 0.04):
                u_crest = np.tanh(-ax_wave / 1.10)
                u_over = np.tanh(-vx_wave_sm / 0.22)
                dz_dyn += (0.0042 * u_crest + 0.0028 * u_over) * wave_gate
                dp_dyn += (-2.8 * u_crest - 2.0 * u_over) * wave_gate
                dr_dyn += (2.4 * np.tanh(vx_wave_sm / 0.22)) * wave_gate
                w_pref_boost[:, 2] = np.maximum(w_pref_boost[:, 2], 1.0 + 0.45 * wave_gate)
                w_pref_boost[:, 4] = np.maximum(w_pref_boost[:, 4], 1.0 + 0.50 * wave_gate)
                rest_moving |= (wave_gate > 0.18)

        # E. Phrase-end wrist-led swan-neck float-off ("天鹅颈抬腕垂指"):
        #    Anchored strictly to the physical falling edge of active_any and merged via max
        #    over Layer-2 air_dz/air_dp so it NEVER stacks on top of a leap Z-arc!
        if musical_intent is not None:
            seen_phrase_rel_k = set()
            for ev in musical_intent.phrase_end_events.get(hand_key, ()):
                t_raw_rel = float(ev['release'])
                k_probe = min(T - 1, int(np.searchsorted(times, t_raw_rel, side='left')))
                if active_any[k_probe]:
                    k_rel = k_probe
                    k_fwd_lim = min(T, k_probe + int(round(0.25 * hz)))
                    while k_rel < k_fwd_lim and active_any[k_rel]:
                        k_rel += 1
                    k_last_act = k_rel - 1
                    lag_s = 0.0
                else:
                    k_back_lim = max(0, k_probe - int(round(2.5 * hz)))
                    k_last_act = -1
                    for kb in range(k_probe, k_back_lim - 1, -1):
                        if active_any[kb]:
                            k_last_act = kb
                            break
                    if k_last_act < 0:
                        continue
                    k_rel = k_last_act + 1
                    lag_s = max(0.0, t_raw_rel - float(times[k_last_act]))
                if k_rel >= T - 4 or k_last_act in seen_phrase_rel_k:
                    continue
                seen_phrase_rel_k.add(k_last_act)
                t_rel = float(times[k_rel])
                k_nxt = k_rel
                while k_nxt < T and not active_any[k_nxt]:
                    k_nxt += 1
                t_nxt = float(times[k_nxt]) if k_nxt < T else (float(times[-1]) + 1.0)
                actual_air = t_nxt - t_rel
                if actual_air < 0.28:
                    continue
                t_end_fl = min(t_nxt - 0.09, t_rel + 0.85)
                if t_end_fl <= t_rel + 0.16:
                    continue
                fl_amp = float(ev['float_amp']) * (0.70 if lag_s > 0.20 else 1.0)
                if use_climax:
                    me_fl = float(macro_e[min(T - 1, max(0, k_rel))])
                    clx_fl = float(_smoothstep((me_fl - 0.50) / 0.34))
                    qt_fl = float(_smoothstep((0.36 - me_fl) / 0.28))
                    fl_sec_mult = (1.0 - 0.35 * qt_fl) + 0.65 * clx_fl
                else:
                    fl_sec_mult = 1.0
                z_fl = (0.008 + 0.012 * fl_amp) * fl_sec_mult * min(1.0, actual_air / 0.55)
                p_fl = -(3.2 + 2.8 * fl_amp)
                kf1 = int(np.searchsorted(times, t_end_fl, side='right'))
                span_fl = max(t_end_fl - t_rel, 0.16)
                for k in range(max(0, k_rel), min(T, kf1)):
                    if active_any[k] or lap_arc_w[k] > 0.05:
                        break
                    tm = float(times[k])
                    u_fl = max(0.0, min(1.0, (tm - t_rel) / span_fl))
                    ramp_in = float(_smoothstep((tm - t_rel) / 0.055))
                    bump_fl = (math.sin(math.pi * (u_fl ** 0.78)) ** 1.60) * ramp_in
                    extra_z = max(0.0, z_fl * bump_fl - air_dz[k])
                    if extra_z > dz_dyn[k]:
                        dz_dyn[k] = extra_z
                    extra_p = min(0.0, p_fl * bump_fl - air_dp[k])
                    if extra_p < dp_dyn[k]:
                        dp_dyn[k] = extra_p
                    if bump_fl > 0.08:
                        w_pref_boost[k, 2] = max(w_pref_boost[k, 2], 1.0 + 0.55 * fl_amp * bump_fl)
                        w_pref_boost[k, 4] = max(w_pref_boost[k, 4], 1.0 + 0.65 * fl_amp * bump_fl)
                        rest_moving[k] = True

        # E2. Continuous proximal-to-distal arm-weight wrist compliance & curvature-coupled Taubman
        #     forearm rotation (Furuya/Goebl):
        #     Weaker outer fingers (d4/d5) and flattened grips draw stronger smooth arm-weight
        #     cushioning (dz_dyn, dp_dyn) and forearm pronation/supination roll support (dr_dyn)
        #     lagging active keybed load by ~30 ms, while strong arched pillars (d2/d3) stay poised.
        act_d_norm = np.clip(ct['act_depths'] / 0.0095, 0.0, 1.15)
        arch_env = 1.0 - w_flat_arr[:, None]
        d_str = np.asarray(DIGIT_PRESS_STRENGTH, dtype=np.float64)[None, :]
        lev_t = np.clip(d_str * (0.72 + 0.28 * arch_env), 0.45, 1.05)
        support_need = 1.0 + 0.85 * np.maximum(0.0, 1.02 - lev_t)
        dep_load = np.clip(np.sum(act_d_norm * support_need, axis=1) / 1.55, 0.0, 1.65)
        load_sm = _gauss_1d(dep_load, dt, 0.085)
        lag_k = max(1, int(round(0.032 * hz)))
        if T > lag_k:
            load_lag = np.concatenate([np.full(lag_k, load_sm[0], dtype=np.float64), load_sm[:-lag_k]])
        else:
            load_lag = load_sm
        comp_gate = (1.0 - leap_w) * (1.0 - 0.45 * w_flat_arr) * (1.0 - lap_arc_w)
        dz_dyn -= 0.0015 * load_lag * comp_gate
        dp_dyn += 1.45 * load_lag * comp_gate

        # Active strike-synchronized Taubman forearm roll assist behind weak/outer digits (d4/d5 vs d1)
        # Single clean smooth envelope (avoiding double-Gaussian washout) so forearm rotation
        # genuinely transfers weight onto weaker/flattened outer fingers while staying poised.
        roll_w = np.asarray(DIGIT_ROLL_ASSIST_DEG, dtype=np.float64)[None, :] * (1.0 + 0.35 * (1.0 - arch_env))
        denom_r = np.maximum(0.55, np.sum(act_d_norm, axis=1))
        roll_drv = side * (np.sum(act_d_norm * roll_w, axis=1) / denom_r)
        lag_r = max(1, int(round(0.018 * hz)))
        if T > lag_r:
            roll_lag = np.concatenate([np.full(lag_r, roll_drv[0], dtype=np.float64), roll_drv[:-lag_r]])
        else:
            roll_lag = roll_drv
        dr_dyn += roll_lag * (1.0 - 0.65 * leap_w) * (1.0 - lap_arc_w)

    # F. Single-Source Living Hand-Shape Archetypes (coupled across Wrist Z/Pitch + All 5 Fingers)
    car_env = np.clip(_gauss_1d(caress_active, dt, 0.34), 0.0, 1.0)
    vlt_env = np.clip(_gauss_1d(vault_active, dt, 0.28), 0.0, 1.0)
    sng_env = np.clip(_gauss_1d(singing_active, dt, 0.34), 0.0, 1.0)
    fast_env = np.clip(_gauss_1d(fast_active, dt, 0.22), 0.0, 1.0)
    # macro_e already interpolated above for section-coupled touch & hand-shape dynamics
    if musical_intent is not None:
        # Quiet lyrical sections enter slender flat caress; energetic sections & compact rapid runs
        # gather into a tall curved dome (mirroring real pianist shape shifts across piece sections).
        car_env = np.maximum(car_env, 0.85 * _smoothstep((0.40 - macro_e) / 0.30) * (1.0 - 0.65 * fast_env))
        vlt_env = np.maximum(vlt_env, 0.82 * _smoothstep((macro_e - 0.56) / 0.28))
    compact_fast = fast_env * (1.0 - w_flat_arr) * (0.30 + 0.70 * macro_e) * (1.0 - 0.55 * car_env)
    vlt_env = np.maximum(vlt_env, 0.72 * compact_fast)
    ov_cv = np.maximum(1.0, car_env + vlt_env)
    w_car_m = car_env / ov_cv
    w_vlt_m = vlt_env / ov_cv
    w_mid_m = np.clip(1.0 - w_car_m - w_vlt_m, 0.0, 1.0)
    air_drape = np.clip(1.0 - 1.15 * _gauss_1d(active_any.astype(np.float64), dt, 0.22), 0.0, 1.0) * (1.0 - lap_arc_w)

    # Per-digit black-key vs white-key engagement (drives natural finger elongation on black keys,
    # vertical stand on compact white keys, and upward poise on adjacent idle fingers).
    act_is_blk = np.zeros((T, 5), dtype=np.float64)
    act_is_wht = np.zeros((T, 5), dtype=np.float64)
    for di_b in range(5):
        ps_b = act_pitches[:, di_b]
        blk_m = (ps_b >= 21) & np.isin(ps_b % 12, (1, 3, 6, 8, 10))
        wht_m = (ps_b >= 21) & (~blk_m)
        act_is_blk[:, di_b] = blk_m.astype(np.float64)
        act_is_wht[:, di_b] = wht_m.astype(np.float64)
    act_cnt = np.sum(act_bin_p, axis=1)
    blk_frac_raw = np.where(act_cnt > 0.5, np.sum(act_is_blk, axis=1) / np.maximum(act_cnt, 1.0), 0.0)
    blk_hand_env = np.clip(_gauss_1d(blk_frac_raw, dt, 0.10), 0.0, 1.0)

    if cleaned and clusters:
        # Couple wrist height & palm pitch directly to the active hand-shape regime:
        #   - Lyrical caress & black-key reach -> gentle arch relaxation (never flat plank)
        #   - Compact vaulted dome -> elevated knuckle arch, taller bridge
        #   - Free-air drape -> wrist leads gently upward while palm drapes downward (swan-neck)
        dz_shape = (-0.0018 * w_car_m + 0.0032 * w_vlt_m) * (1.0 - leap_w) * (1.0 - 0.85 * w_flat_arr)
        dp_shape = (-2.0 * w_car_m + 2.4 * w_vlt_m - 1.5 * blk_hand_env) * (1.0 - leap_w) - 2.0 * air_drape
        dz_dyn += dz_shape
        dp_dyn += dp_shape

        gate = (1.0 - lap_arc_w) * seam_gate
        w_pref[:, 0] += _gauss_1d(dx_dyn, dt, 0.036) * gate
        w_pref[:, 1] += _gauss_1d(dy_dyn, dt, 0.034) * gate
        w_pref[:, 2] += _gauss_1d(dz_dyn, dt, 0.030) * gate

        # Supple 3-axis damped wrist dynamics (pitch flexion/extension, roll pronation/supination, yaw deviation):
        # Vertical/lateral wrist motion induces causal inertial follow-through through 2nd-order spring-dampers.
        act_env_s = np.clip(_gauss_1d(active_any.astype(np.float64), dt, 0.045), 0.0, 1.0)
        wz_sm = _gauss_1d(w_pref[:, 2], dt, 0.028)
        vz_w = np.gradient(wz_sm, dt)
        az_w = np.gradient(_gauss_1d(vz_w, dt, 0.026), dt)
        wx_sm = _gauss_1d(w_pref[:, 0], dt, 0.030)
        vx_w = np.gradient(wx_sm, dt)
        ax_w = np.gradient(_gauss_1d(vx_w, dt, 0.030), dt)

        dp_vz = np.where(vz_w >= 0.0, -6.5 * np.tanh(vz_w / 0.26), -17.0 * np.tanh(vz_w / 0.20))
        dp_inertial = (dp_vz - 3.5 * np.tanh(az_w / 2.4)) * (0.60 + 0.40 * (1.0 - act_env_s))
        dp_damped = _spring_damper_1d((dp_dyn + dp_inertial) * gate, dt, WRIST_PITCH_OMEGA_N, WRIST_PITCH_ZETA, x_clip=22.0) * gate
        w_pref[:, 4] += dp_damped
        w_pref[:, 4] = np.where(
            lap_arc_w < 0.05,
            np.clip(w_pref[:, 4], 2.5, PLAY_PITCH_CEIL_DEG - 0.5),
            w_pref[:, 4],
        )
        r_lo_b, r_hi_b = (-(PLAY_ROLL_OUTWARD_DEG - 2.5), PLAY_ROLL_INWARD_DEG) if side < 0 else (-PLAY_ROLL_INWARD_DEG, PLAY_ROLL_OUTWARD_DEG - 2.5)
        dr_inertial = -1.2 * side * np.tanh(vx_w / 0.45)
        dr_damped = _spring_damper_1d((dr_dyn + dr_inertial) * gate, dt, WRIST_ROLL_OMEGA_N, WRIST_ROLL_ZETA, x_clip=12.0) * gate
        w_pref[:, 5] = np.clip(w_pref[:, 5] + dr_damped, r_lo_b, r_hi_b)
        dyaw_inertial = (1.05 * np.tanh(ax_w / 3.5) + 0.63 * np.tanh(vx_w / 0.55)) * gate
        yaw_bias = _spring_damper_1d(yaw_bias * (1.0 - lap_arc_w) + dyaw_inertial, dt, WRIST_YAW_OMEGA_N, WRIST_YAW_ZETA, x_clip=4.5) * (1.0 - lap_arc_w)
        for j_dof in range(6):
            w_pref_boost[:, j_dof] = 1.0 + np.clip(_gauss_1d(w_pref_boost[:, j_dof] - 1.0, dt, 0.030) * gate, 0.0, 1.8)
        w_damp_scale = 1.0 - np.clip(_gauss_1d(1.0 - w_damp_scale, dt, 0.030) * gate, 0.0, 1.0 - IMPACT_DAMP_FLOOR)

    still_hand, still_digits = _compute_stillness_weights(
        times, act_pitches, hover_weights, lap_arc_w, rest_moving=rest_moving,
    )

    q_pref = np.broadcast_to(Q_ARCH, (T, 5, 4)).copy()
    dp_teno = _gauss_1d(w_pref[:, 4] - pit_play_nom, dt, 0.14)
    ph_hand = 0.0 if side > 0 else 1.73
    drift_wave = (
        0.62 * np.sin(2.0 * math.pi * 0.135 * times + ph_hand)
        + 0.38 * np.sin(2.0 * math.pi * 0.215 * times + 2.4 * ph_hand + 0.9)
    )
    drift_gate = (1.0 - still_hand) * (1.0 - lap_arc_w)
    thumb_free = (1.0 - np.clip(_gauss_1d(act_bin_p[:, 0], dt, 0.22) * 1.4, 0.0, 1.0)) * (1.0 - lap_arc_w)
    drift_pip_amp = (2.0, 3.2, 3.8, 4.4, 4.8)
    lyrical_env = np.maximum(sng_env, car_env) * (1.0 - 0.65 * fast_env)
    slow_env = np.clip(_gauss_1d(slow_active, dt, 0.10), 0.0, 1.0) * (1.0 - lap_arc_w)

    # P1 slow-passage finger caress kinematics: gentle pre-touch pad open + active inward PIP/DIP curl
    slow_open_w = np.zeros((T, 5), dtype=np.float64)
    slow_caress_pip = np.zeros((T, 5), dtype=np.float64)
    if cleaned:
        _loud_of = _make_loudness_fn(cleaned, musical_intent)
        for rn in cleaned:
            di_n = int(rn.get('finger', rn.get('digit', 0))) - 1
            if di_n <= 0:
                continue
            t_tch = float(rn['touch'])
            t_st = float(rn['start'])
            t_rel = float(rn['release'])
            k_ref = int(np.clip(np.searchsorted(times, t_st, side='left'), 0, T - 1))
            s_sl = float(slow_env[k_ref])
            if s_sl < 0.10:
                continue
            loud_n = _loud_of(rn['velocity'])
            # Pre-touch pad open in dt_next in [0.06, 0.18] s
            ko0 = int(np.searchsorted(times, t_tch - 0.18, side='left'))
            ko1 = int(np.searchsorted(times, t_tch - 0.06, side='right'))
            for k in range(max(0, ko0), min(T, ko1)):
                if act_pitches[k, di_n] >= 21:
                    continue
                dt_nxt = t_tch - float(times[k])
                u_op = max(0.0, min(1.0, (dt_nxt - 0.06) / 0.12))
                w_op = s_sl * math.sin(math.pi * u_op)
                if w_op > slow_open_w[k, di_n]:
                    slow_open_w[k, di_n] = w_op
            # Active slow caress flexion during downstroke & hold
            ka0 = int(np.searchsorted(times, t_tch, side='left'))
            ka1 = int(np.searchsorted(times, t_rel, side='right'))
            stroke_dur = max(0.055, (t_st - t_tch) + 0.055)
            amp_pip = (4.2 + 2.8 * loud_n) * s_sl
            for k in range(max(0, ka0), min(T, ka1)):
                u_sk = float(_smoothstep((float(times[k]) - t_tch) / stroke_dur))
                val_p = amp_pip * u_sk
                if val_p > slow_caress_pip[k, di_n]:
                    slow_caress_pip[k, di_n] = val_p

    adj_black_env = np.zeros((T, 5), dtype=np.float64)
    for di_b in range(1, 5):
        nbr_blk = act_is_blk[:, di_b - 1].copy()
        if di_b + 1 < 5:
            nbr_blk = np.maximum(nbr_blk, act_is_blk[:, di_b + 1])
        adj_black_env[:, di_b] = np.clip(_gauss_1d(nbr_blk, dt, 0.060), 0.0, 1.0)

    for di in range(5):
        q_act_char = (
            w_car_m[:, None] * Q_CARESS[di][None, :]
            + w_mid_m[:, None] * Q_ARCH[di][None, :]
            + w_vlt_m[:, None] * Q_VAULT[di][None, :]
        )
        q_act_di = q_act_char + (Q_FLAT[di][None, :] - q_act_char) * w_flat_arr[:, None]

        q_idl_char = (
            w_car_m[:, None] * Q_IDL_OPEN[di][None, :]
            + w_mid_m[:, None] * Q_POISE[di][None, :]
            + w_vlt_m[:, None] * Q_IDL_VAULT[di][None, :]
        )
        q_idl_di = q_idl_char + (Q_DRAPED[di][None, :] - q_idl_char) * (0.78 * air_drape[:, None])

        u_eff = np.clip(np.maximum(u_a_all[:, di], 0.72 * preshape_w[:, di]), 0.0, 1.0)
        q_pref[:, di, :] = (1.0 - u_eff[:, None]) * q_idl_di + u_eff[:, None] * q_act_di

        # Smooth C1 hover MCP pre-lift (suppressed on slow lyrical passages so fingers caress rather than hammer)
        free_hov = (1.0 - u_a_all[:, di]) * hover_weights[:, di]
        mcp_cock = np.minimum(4.5, 220.0 * hover_heights[:, di]) * free_hov * (1.0 - 0.85 * slow_env)
        mcp_cap = 9.0 if di == 0 else -1.5
        q_pref[:, di, 1] = np.minimum(mcp_cap, q_pref[:, di, 1] + mcp_cock)
        if di > 0:
            hw_d = np.clip(free_hov, 0.0, 1.0)
            q_pref[:, di, 2] -= 1.8 * hw_d + 3.5 * slow_open_w[:, di]
            q_pref[:, di, 3] -= 1.2 * hw_d + 2.4 * slow_open_w[:, di]
            q_pref[:, di, 2] += slow_caress_pip[:, di]
            q_pref[:, di, 3] += 0.68 * slow_caress_pip[:, di]

        fw_d = flick_q_w[:, di]
        if np.any(fw_d > 0.02):
            q_pref[:, di, :] = (1.0 - fw_d[:, None]) * q_pref[:, di, :] + fw_d[:, None] * flick_q_tgt[:, di, :]

        if di == 0:
            q_pref[:, 0, 1] += np.clip(-0.14 * dp_teno, -1.5, 2.5) * thumb_free
            q_pref[:, 0, 2] += (np.clip(0.32 * dp_teno, -5.0, 3.5) + drift_pip_amp[0] * drift_wave * drift_gate) * thumb_free
            q_pref[:, 0, 3] += (np.clip(0.24 * dp_teno, -3.8, 2.6) + 0.72 * drift_pip_amp[0] * drift_wave * drift_gate) * thumb_free
            q_pref[:, 0, 1] = np.clip(q_pref[:, 0, 1], -6.5, 9.0)
            q_pref[:, 0, 2] = np.clip(q_pref[:, 0, 2], THUMB_PIP_BOUNDS[0] + 1.5, THUMB_PIP_BOUNDS[1] - 3.5)
            q_pref[:, 0, 3] = np.clip(q_pref[:, 0, 3], THUMB_DIP_BOUNDS[0] + 1.0, THUMB_DIP_BOUNDS[1] - 2.5)
        else:
            # Per-digit geometric curvature adaptation (smooth 75 ms envelope prevents white/black chatter):
            #   - Reaching onto a black key naturally elongates/flattens that finger
            #   - Pressing a compact white key stands the finger taller/curvier
            dig_blk = np.clip(1.30 * _gauss_1d(act_is_blk[:, di], dt, 0.075), 0.0, 1.0) * (1.0 - lap_arc_w)
            dig_wht = np.clip(1.30 * _gauss_1d(act_is_wht[:, di], dt, 0.075), 0.0, 1.0) * (1.0 - lap_arc_w)
            d_pip_geom = (
                -7.5 * dig_blk
                + (4.5 + 3.0 * fast_env) * dig_wht * (1.0 - 0.72 * w_car_m) * (1.0 - w_flat_arr)
            )
            q_pref[:, di, 1] += 1.5 * dig_blk
            q_pref[:, di, 2] += d_pip_geom
            q_pref[:, di, 3] += 0.68 * d_pip_geom

            # Physiological tenodesis & slow organic phrase-arch breathing:
            #   - When wrist rises in swan-neck (dp_teno < 0), idle MCP drapes softly DOWN rather than sticking up
            idl_m = (1.0 - 0.80 * u_eff) * (1.0 - lap_arc_w)
            d_pip_teno = np.clip(0.55 * dp_teno, -10.0, 6.0) * idl_m
            d_pip_drift = drift_pip_amp[di] * drift_wave * drift_gate * (0.45 + 0.55 * (1.0 - u_eff))
            q_pref[:, di, 2] += d_pip_teno + d_pip_drift
            q_pref[:, di, 3] += 0.68 * (d_pip_teno + d_pip_drift)
            q_pref[:, di, 1] += (np.clip(0.22 * dp_teno, -4.5, 2.5) * idl_m) - (1.2 * drift_wave * drift_gate * (1.0 - u_eff))

            # Active-vs-idle finger contrast: calm sympathetic poise without dorsal knuckle hyperextension
            other_act_env = np.clip(_gauss_1d((np.sum(act_bin_p, axis=1) - act_bin_p[:, di] > 0.5).astype(np.float64), dt, 0.075), 0.0, 1.0)
            symp_lift = (0.4, 0.5, 0.6, 0.7)[di - 1]
            q_pref[:, di, 1] += symp_lift * other_act_env * (1.0 - u_eff) * (1.0 - lap_arc_w)
            idl_clr = (1.0 - u_eff) * (1.0 - lap_arc_w)
            q_pref[:, di, 1] += (1.5 * w_flat_arr + 1.8 * adj_black_env[:, di]) * idl_clr
            hov_u = np.clip(free_hov * 4.0, 0.0, 1.0)
            mcp_hi = -3.5 + 1.0 * hov_u
            q_pref[:, di, 1] = np.minimum(mcp_hi, q_pref[:, di, 1])
            q_pref[:, di, 2] = np.clip(q_pref[:, di, 2], POSTURE_PIP_LO[di - 1] + 0.5, POSTURE_PIP_HI[di - 1] - 0.5)
            q_pref[:, di, 3] = np.clip(q_pref[:, di, 3], POSTURE_DIP_LO[di - 1] + 0.5, POSTURE_DIP_HI[di - 1] - 0.5)

    # Rest-length stratified idle appearance: relax/gather idle fingers during free gaps
    # (short gaps: soft natural arch near keys; long pauses: more curled/gathered relaxed hover).
    w_rs = np.clip(np.asarray(air.get('idle_rest_short_w', np.zeros(T)), dtype=np.float64), 0.0, 1.0) * IDLE_REST_SHORT_RELAX_W
    w_rl = np.clip(np.asarray(air.get('idle_rest_long_w', np.zeros(T)), dtype=np.float64), 0.0, 1.0) * IDLE_REST_LONG_RELAX_W
    if np.any(w_rs > 1e-4) or np.any(w_rl > 1e-4):
        wsign_arr = np.ones(6, dtype=np.float64) if wsign is None else np.asarray(wsign, dtype=np.float64)
        for di in range(5):
            lat_mul = side * float(wsign_arr[di + 1])
            if np.any(w_rs > 1e-4):
                tgt_s = Q_REST_SHORT[di].copy()
                tgt_s[0] *= lat_mul
                q_pref[:, di, :] += w_rs[:, None] * (tgt_s[None, :] - q_pref[:, di, :])
            if np.any(w_rl > 1e-4):
                tgt_l = Q_REST_LONG[di].copy()
                tgt_l[0] *= lat_mul
                q_pref[:, di, :] += w_rl[:, None] * (tgt_l[None, :] - q_pref[:, di, :])

    if lap_pose6 is not None and lap_f is not None and np.any(lap_blend > 1e-4):
        lb_col = lap_blend[:, None, None]
        q_pref = (1.0 - lb_col) * q_pref + lb_col * lap_f[None, :, :]

    return dict(
        q_pref=q_pref, w_pref=w_pref,
        w_pref_boost=w_pref_boost, w_damp_scale=w_damp_scale, yaw_bias=yaw_bias,
        still_hand=still_hand, still_digits=still_digits,
    )

