"""Pure-MIDI upstream MusicalIntent analyzer (Numba-free, Blender-safe).

Extracts high-level musical structure, piece temperament, continuous 5-regime touch
intent, structural accent salience, macro section energy, phrase breathing/release arcs,
proximal torso impulses, and head/eyelid expression cues directly from the full score
(notes + optional damper-pedal intervals) BEFORE solving hands, torso, or gaze.

Design invariants:
  - **Zero Numba / SciPy runtime dependency** (pure Python + NumPy only), so V1 &
    Blender-side imports work cleanly without Numba.
  - **Slice-invariant**: computed once on the full score so any sub-slice inherits the
    exact piece-wide dynamic normalization, temperament, and macro section arc.
  - **Physics-grounded**: produces continuous physical cues (touch regimes, accent
    salience, phrase arcs, safe blink windows) rather than post-hoc bone offsets.
"""
from dataclasses import dataclass, field
import math
import os

import numpy as np


# ==============================================================================
# Temperament Profiles (Restrained / Lyrical Romantic / Virtuoso Energetic)
# ==============================================================================
TEMPERAMENT_PROFILES = {
    'restrained': dict(
        lift_scale=0.75,
        drop_scale=0.80,
        float_scale=0.75,
        torso_fwd_max=5.5,
        torso_dip_deg=1.6,
        torso_sway_deg=1.5,
        torso_yaw_deg=1.7,
        torso_breath_deg=0.55,
        head_nod_gain=0.45,
        head_tilt_max=3.0,
        soft_lid_max=0.18,
        slow_blink_prob=0.55,
    ),
    'lyrical_romantic': dict(
        lift_scale=1.00,
        drop_scale=1.00,
        float_scale=1.00,
        torso_fwd_max=8.2,
        torso_dip_deg=2.4,
        torso_sway_deg=2.3,
        torso_yaw_deg=2.6,
        torso_breath_deg=0.75,
        head_nod_gain=0.55,
        head_tilt_max=4.6,
        soft_lid_max=0.24,
        slow_blink_prob=0.75,
    ),
    'virtuoso_energetic': dict(
        lift_scale=1.22,
        drop_scale=1.18,
        float_scale=1.10,
        torso_fwd_max=10.5,
        torso_dip_deg=3.0,
        torso_sway_deg=2.7,
        torso_yaw_deg=3.2,
        torso_breath_deg=0.85,
        head_nod_gain=0.62,
        head_tilt_max=4.0,
        soft_lid_max=0.14,
        slow_blink_prob=0.45,
    ),
}


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smoothstep_f(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _gauss_1d(arr, dt, sigma):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < 3 or sigma <= dt * 0.25:
        return arr.copy()
    r = max(1, min(len(arr) - 1, int(round(3.0 * sigma / dt))))
    k = np.arange(-r, r + 1, dtype=np.float64) * dt
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= w.sum()
    pad = np.pad(arr, (r, r), mode='edge')
    return np.convolve(pad, w, mode='valid')


def _pitch_to_x_approx(pitch):
    """Approximate keyboard X position in meters (C4=60 -> ~0.0, octave ~= 0.165 m)."""
    return (float(pitch) - 60.0) * (0.165 / 12.0)


def _extract_note_records(notes):
    """Normalize dict[id -> NoteMotion] or sequence[dict|obj] into lightweight dicts."""
    if notes is None:
        return []
    seq = notes.values() if isinstance(notes, dict) else notes
    recs = []
    for n in seq:
        if isinstance(n, dict):
            hand = str(n.get('hand', 'R'))
            onset = float(n.get('onset', n.get('start', 0.0)))
            touch = float(n.get('touch', onset - 0.035))
            rel_val = n.get('release', n.get('key_release', n.get('physical_release', n.get('end', onset + 0.15))))
            release = float(rel_val)
            score_end = float(n.get('score_end', n.get('end', release)))
            pitch = int(n.get('pitch', 60))
            vel = float(n.get('velocity', 70.0))
            finger = int(n.get('finger', 3))
            nid = n.get('id', None)
        else:
            hand = str(getattr(n, 'hand', 'R'))
            onset = float(getattr(n, 'onset', getattr(n, 'start', 0.0)))
            touch = float(getattr(n, 'touch', onset - 0.035))
            release = float(getattr(n, 'release', getattr(n, 'end', onset + 0.15)))
            score_end = float(getattr(n, 'score_end', release))
            pitch = int(getattr(n, 'pitch', 60))
            vel = float(getattr(n, 'velocity', 70.0))
            finger = int(getattr(n, 'finger', 3))
            nid = getattr(n, 'id', None)
        if hand not in ('L', 'R'):
            continue
        recs.append(dict(
            id=nid, hand=hand, onset=onset, touch=touch,
            release=max(release, onset + 0.02),
            score_end=max(score_end, release),
            pitch=pitch, velocity=vel, finger=finger,
        ))
    recs.sort(key=lambda r: (r['onset'], r['pitch']))
    return recs


def _cluster_notes(recs, tol_s=0.028):
    """Group simultaneous note onsets within ``tol_s`` into onset clusters."""
    clusters = []
    i = 0
    n = len(recs)
    while i < n:
        t0 = recs[i]['onset']
        j = i + 1
        while j < n and recs[j]['onset'] - t0 <= tol_s:
            j += 1
        grp = recs[i:j]
        pitches = [r['pitch'] for r in grp]
        vels = [r['velocity'] for r in grp]
        xs = [_pitch_to_x_approx(p) for p in pitches]
        clusters.append(dict(
            notes=grp,
            onset=t0,
            touch=min(r['touch'] for r in grp),
            release=max(r['release'] for r in grp),
            score_end=max(r['score_end'] for r in grp),
            pitches=pitches,
            min_pitch=min(pitches),
            max_pitch=max(pitches),
            span_semi=max(pitches) - min(pitches),
            cx=float(np.mean(xs)),
            max_v=float(max(vels)),
            mean_v=float(np.mean(vels)),
            sz=len(grp),
            hold_dur=max(0.02, max(r['release'] for r in grp) - t0),
        ))
        i = j
    return clusters


def _pedal_down_at(pedal_intervals, t):
    if pedal_intervals is None or len(pedal_intervals) == 0:
        return False
    for pair in pedal_intervals:
        if float(pair[0]) <= t <= float(pair[1]):
            return True
    return False


@dataclass
class MusicalIntent:
    """Piece-wide musical intent curves & per-hand touch/phrasing events."""
    temperament: str
    profile: dict
    showmanship: bool
    v_lo: float
    v_hi: float
    times: np.ndarray
    dt: float
    # Global curves on `times` (50 Hz)
    macro_energy: np.ndarray
    phrase_immersion: np.ndarray
    phrase_inhale: np.ndarray
    fast_flow_global: np.ndarray
    leap_guard: np.ndarray
    # Channel B (torso & shoulder) curves on `times`
    torso_fwd_deg: np.ndarray
    torso_dip_deg: np.ndarray
    torso_sway_deg: np.ndarray
    torso_yaw_deg: np.ndarray
    torso_breath: np.ndarray
    shoulder_drop: dict = field(default_factory=dict)  # {'L': arr, 'R': arr}
    # Channel C (head & eyelids) curves & events
    head_nod_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    head_tilt_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    soft_lid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    slow_blink_events: list = field(default_factory=list)
    # Channel A (per-hand clusters & phrase-end events)
    hand_clusters: dict = field(default_factory=dict)   # {'L': [...], 'R': [...]}
    phrase_end_events: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    def loud_of(self, vel):
        """Piece-calibrated loudness in [0, 1] combining absolute & piece-relative velocity."""
        v = float(vel)
        l_abs = max(0.0, min(1.0, (v - 34.0) / 72.0))
        l_rel = max(0.0, min(1.0, (v - self.v_lo) / max(self.v_hi - self.v_lo, 12.0)))
        return 0.42 * l_abs + 0.58 * l_rel

    def interp(self, arr, query_times):
        """Fast linear interpolation of a curve on ``self.times`` onto arbitrary timestamps."""
        q = np.asarray(query_times, dtype=np.float64)
        if len(self.times) == 0 or len(arr) == 0:
            return np.zeros_like(q)
        return np.interp(q, self.times, arr, left=float(arr[0]), right=float(arr[-1]))

    def match_cluster(self, hand, onset_t, tol_s=0.055):
        """Find nearest pre-analyzed MusicalIntent cluster for a hand at ``onset_t``."""
        cls = self.hand_clusters.get(hand)
        if not cls:
            return None
        # Binary search on sorted onset times
        lo, hi = 0, len(cls) - 1
        best = None
        best_dt = tol_s + 1e-6
        while lo <= hi:
            mid = (lo + hi) // 2
            tm = cls[mid]['onset']
            d = abs(tm - onset_t)
            if d < best_dt:
                best_dt = d
                best = cls[mid]
            if tm < onset_t:
                lo = mid + 1
            else:
                hi = mid - 1
        # Check immediate neighbors around final lo
        for idx in (lo - 1, lo, lo + 1):
            if 0 <= idx < len(cls):
                d = abs(cls[idx]['onset'] - onset_t)
                if d < best_dt:
                    best_dt = d
                    best = cls[idx]
        return best


def analyze_musical_intent(notes, pedal_intervals=None, temperament=None, showmanship=None, dt=0.02):
    """Analyze full-score MIDI/note motions into a unified ``MusicalIntent`` object.

    Parameters
    ----------
    notes           : dict[id -> NoteMotion] or sequence of note dicts/objects.
    pedal_intervals : optional sequence of ``(t_down, t_up)`` sustain-pedal spans.
    temperament     : optional override ('restrained'|'lyrical_romantic'|'virtuoso_energetic'|'auto').
    showmanship     : optional bool override (defaults to env ``PIANOMOTION_SHOWMANSHIP == '1'`` -> False).
    dt              : internal curve sample step in seconds (default 0.02 s = 50 Hz).
    """
    recs = _extract_note_records(notes)
    if showmanship is None:
        showmanship = os.environ.get('PIANOMOTION_SHOWMANSHIP', '0').strip() == '1'

    env_temp = os.environ.get('PIANOMOTION_TEMPERAMENT', 'auto').strip().lower()
    req_temp = (temperament or env_temp or 'auto').strip().lower()

    if not recs:
        ts = np.arange(-1.0, 2.0, dt, dtype=np.float64)
        z = np.zeros_like(ts)
        prof = dict(TEMPERAMENT_PROFILES['lyrical_romantic'])
        return MusicalIntent(
            temperament='lyrical_romantic', profile=prof, showmanship=bool(showmanship),
            v_lo=40.0, v_hi=100.0, times=ts, dt=dt,
            macro_energy=z, phrase_immersion=z, phrase_inhale=z, fast_flow_global=z, leap_guard=z,
            torso_fwd_deg=z, torso_dip_deg=z, torso_sway_deg=z, torso_yaw_deg=z, torso_breath=z,
            shoulder_drop={'L': z.copy(), 'R': z.copy()},
            head_nod_deg=z, head_tilt_deg=z, soft_lid=z, slow_blink_events=[],
            hand_clusters={'L': [], 'R': []}, phrase_end_events={'L': [], 'R': []},
            summary=dict(notes=0, temperament='lyrical_romantic'),
        )

    # 1. Piece-wide velocity quantiles & global onset clustering
    all_vels = np.array([r['velocity'] for r in recs], dtype=np.float64)
    v_p15 = float(np.percentile(all_vels, 15))
    v_p50 = float(np.percentile(all_vels, 50))
    v_p90 = float(np.percentile(all_vels, 90))
    v_p94 = float(np.percentile(all_vels, 94))
    v_lo = max(22.0, min(52.0, v_p15))
    v_hi = max(v_lo + 16.0, min(118.0, v_p94))

    def _loud(v):
        l_abs = max(0.0, min(1.0, (float(v) - 34.0) / 72.0))
        l_rel = max(0.0, min(1.0, (float(v) - v_lo) / max(v_hi - v_lo, 12.0)))
        return 0.42 * l_abs + 0.58 * l_rel

    g_clusters = _cluster_notes(recs, tol_s=0.030)
    h_recs = {'L': [r for r in recs if r['hand'] == 'L'], 'R': [r for r in recs if r['hand'] == 'R']}
    h_clusters = {h: _cluster_notes(h_recs[h], tol_s=0.028) for h in ('L', 'R')}

    # 2. Temperament auto-classification
    g_iois = np.diff([c['onset'] for c in g_clusters]) if len(g_clusters) >= 2 else np.array([0.5])
    g_iois_pos = g_iois[g_iois > 0.025]
    ioi_med = float(np.median(g_iois_pos)) if len(g_iois_pos) else 0.45
    fast_ratio = float(np.mean(g_iois_pos < 0.165)) if len(g_iois_pos) else 0.0
    all_h_cl = h_clusters['L'] + h_clusters['R']
    chord_ratio = float(np.mean([c['sz'] >= 2 for c in all_h_cl])) if all_h_cl else 0.0
    staccato_ratio = float(np.mean([(r['release'] - r['onset']) <= 0.14 for r in recs]))

    if req_temp in TEMPERAMENT_PROFILES:
        chosen_temp = req_temp
    else:
        if (fast_ratio >= 0.36 and v_p90 >= 84.0) or (ioi_med <= 0.165 and (v_p90 >= 80.0 or staccato_ratio >= 0.38)):
            chosen_temp = 'virtuoso_energetic'
        elif (fast_ratio < 0.18 and v_p90 < 76.0 and chord_ratio < 0.22) or (v_p50 < 54.0 and v_p90 < 72.0):
            chosen_temp = 'restrained'
        else:
            chosen_temp = 'lyrical_romantic'
    prof = dict(TEMPERAMENT_PROFILES[chosen_temp])

    # 3. Uniform timeline spanning the full piece with safe margins
    t_first = float(recs[0]['onset'])
    t_last = float(max(r['release'] for r in recs))
    t0_grid = min(-2.0, t_first - 2.5)
    t1_grid = t_last + 2.5
    times = np.arange(t0_grid, t1_grid + dt * 0.5, dt, dtype=np.float64)
    N = len(times)
    inv_dt = 1.0 / dt

    # 4. Per-hand cluster classification: 5 continuous touch regimes + accent salience + phrase-end floats
    phrase_end_events = {'L': [], 'R': []}
    leap_guard = np.zeros(N, dtype=np.float64)
    fast_flow_hands = {'L': np.zeros(N, dtype=np.float64), 'R': np.zeros(N, dtype=np.float64)}
    singing_hands = {'L': np.zeros(N, dtype=np.float64), 'R': np.zeros(N, dtype=np.float64)}

    for h in ('L', 'R'):
        cls = h_clusters[h]
        m = len(cls)
        if m == 0:
            continue
        onsets = np.array([c['onset'] for c in cls], dtype=np.float64)
        max_vs = np.array([c['max_v'] for c in cls], dtype=np.float64)
        top_ps = np.array([c['max_pitch'] for c in cls], dtype=np.float64)
        iois_h = np.diff(onsets) if m >= 2 else np.array([0.5])

        last_downbeat_acc_t = -999.0
        for idx, c in enumerate(cls):
            t_c = c['onset']
            loud = _loud(c['max_v'])
            dt_prev = (t_c - cls[idx - 1]['onset']) if idx > 0 else 2.5
            dt_next = (cls[idx + 1]['onset'] - t_c) if idx + 1 < m else 2.5
            ioi_loc = min(dt_prev, dt_next)
            air_prev = (c['touch'] - cls[idx - 1]['release']) if idx > 0 else 2.0
            air_after = (cls[idx + 1]['touch'] - c['release']) if idx + 1 < m else 2.0
            travel_prev = abs(c['cx'] - cls[idx - 1]['cx']) if idx > 0 else 0.0
            travel_next = abs(cls[idx + 1]['cx'] - c['cx']) if idx + 1 < m else 0.0

            # Local sliding dynamic & register context [-1.8 s, +1.2 s]
            lo_w = int(np.searchsorted(onsets, t_c - 1.8, side='left'))
            hi_w = int(np.searchsorted(onsets, t_c + 1.2, side='right'))
            v_loc_med = float(np.median(max_vs[lo_w:hi_w])) if hi_w > lo_w else v_p50
            p_loc_85 = float(np.percentile(top_ps[lo_w:hi_w], 85)) if hi_w > lo_w else c['max_pitch']
            loc_iois = iois_h[max(0, lo_w):min(len(iois_h), max(lo_w + 1, hi_w - 1))]
            ioi_loc_med = float(np.median(loc_iois)) if len(loc_iois) else 0.35

            # Relative velocity jump & structural salience
            vel_jump = max(0.0, min(1.0, (c['max_v'] - v_loc_med + 2.0) / 22.0))
            chord_b = (0.24 if c['sz'] >= 3 else (0.14 if c['sz'] == 2 else 0.0)) * (0.35 + 0.65 * loud)
            agogic_b = 0.16 if (dt_prev >= max(0.32, 1.55 * ioi_loc_med) and loud >= 0.30) else 0.0
            octave_b = 0.16 if (c['span_semi'] >= 10 and loud >= 0.38) else 0.0
            melody_crest_b = 0.14 if (h == 'R' and c['max_pitch'] >= p_loc_85 and loud >= 0.48) else 0.0
            hold_b = 0.12 if (c['hold_dur'] >= 0.35 and loud >= 0.42) else 0.0
            struct_b = min(0.42, chord_b + agogic_b + octave_b + melody_crest_b + hold_b)

            raw_acc = 0.56 * (loud ** 1.20) + 0.24 * vel_jump * (0.35 + 0.65 * loud) + struct_b
            # Suppress false accents on genuinely soft pp accompaniment notes
            soft_gate = _smoothstep_f((loud - 0.14) / 0.24)
            accent_sal = max(0.0, min(1.0, raw_acc * soft_gate))

            # 5 Continuous touch-regime weights
            is_fast = _smoothstep_f((0.205 - ioi_loc) / 0.075)
            is_oct_spring = (
                _smoothstep_f((c['span_semi'] - 9.0) / 3.0)
                * _smoothstep_f((0.30 - ioi_loc) / 0.10)
                * _smoothstep_f((0.24 - c['hold_dur']) / 0.10)
            )
            w_octave_spring = is_oct_spring * (0.45 + 0.55 * loud)
            w_flow = is_fast * (1.0 - 0.75 * w_octave_spring) * (1.0 if c['sz'] <= 2 else 0.45)

            # Caress: genuinely soft notes (especially soft LH accompaniment or pp solo)
            w_caress = _smoothstep_f((0.40 - loud) / 0.26) * (1.0 - 0.50 * w_flow)

            # Ballistic: accented chords / strong strikes (schedule.py scales actual pre-lift by realized air window)
            pace_ready = _smoothstep_f((max(air_prev, dt_prev - 0.14) - 0.025) / 0.16)
            ball_core = _smoothstep_f((accent_sal - 0.48) / 0.30) * (0.45 + 0.55 * (1.0 if (c['sz'] >= 2 or loud >= 0.78) else 0.0))
            w_ballistic = ball_core * (0.45 + 0.55 * pace_ready) * (1.0 - 0.65 * w_flow)

            # Singing: warm weighted legato/cantabile (middle-to-forte melodic & harmonic tones)
            sing_loud = _smoothstep_f((loud - 0.22) / 0.28)
            sing_time = _smoothstep_f((max(ioi_loc, c['hold_dur']) - 0.14) / 0.14)
            w_singing = sing_loud * sing_time * (1.0 - 0.50 * w_ballistic) * (1.0 - 0.80 * w_flow)

            # Downbeat-gated fast accent: during fast runs, allow at most one structural accent pulse per >=0.38s
            allow_fast_accent = False
            if w_flow >= 0.45 and accent_sal >= 0.55 and (t_c - last_downbeat_acc_t) >= 0.38:
                allow_fast_accent = True
                last_downbeat_acc_t = t_c
            elif w_flow < 0.45 and accent_sal >= 0.36:
                last_downbeat_acc_t = t_c

            # Phrase-end detection for this hand (genuine musical cadence / rest, NOT every pedal-shortened beat!):
            # Check written musical gap (`next_onset - score_end`) AND rhythmic pause (`dt_next >= 0.95 s`).
            is_phrase_end = False
            pedal_ring = False
            float_amp = 0.0
            score_gap_after = (cls[idx + 1]['onset'] - c['score_end']) if idx + 1 < m else 2.5
            true_rest = (score_gap_after >= 0.30 and air_after >= 0.35)
            rhythmic_cadence = (dt_next >= 1.05 and air_after >= 0.42 and (c['score_end'] - t_c) >= 0.45)
            if (true_rest or rhythmic_cadence or idx == m - 1) and (loud >= 0.20 or c['hold_dur'] >= 0.25 or idx == m - 1):
                pedal_ring = _pedal_down_at(pedal_intervals, c['release']) or (c['score_end'] > c['release'] + 0.14)
                air_sc = _smoothstep_f((air_after - 0.30) / 0.45)
                ring_mult = 1.0 if pedal_ring else 0.72
                dur_sc = 0.55 + 0.45 * _smoothstep_f((max(c['hold_dur'], c['score_end'] - t_c) - 0.28) / 0.45)
                float_amp = min(1.0, (0.35 + 0.65 * loud) * air_sc * ring_mult * dur_sc * prof['float_scale'])
                if float_amp >= 0.22:
                    is_phrase_end = True
                    phrase_end_events[h].append(dict(
                        release=c['release'],
                        next_touch=c['release'] + air_after,
                        air_after=air_after,
                        loud=loud,
                        pedal_ring=pedal_ring,
                        float_amp=float_amp,
                        cx=c['cx'],
                    ))

            c.update(dict(
                loud=loud,
                ioi_loc=ioi_loc,
                dt_prev=dt_prev,
                dt_next=dt_next,
                air_prev=air_prev,
                air_after=air_after,
                travel_prev=travel_prev,
                travel_next=travel_next,
                accent_salience=accent_sal,
                w_caress=w_caress,
                w_singing=w_singing,
                w_ballistic=w_ballistic,
                w_flow=w_flow,
                w_octave_spring=w_octave_spring,
                allow_fast_accent=allow_fast_accent,
                is_phrase_end=is_phrase_end,
                pedal_ring=pedal_ring,
                float_amp=float_amp,
            ))

            # Paint per-hand flow / singing envelopes onto 50 Hz timeline
            k0 = max(0, int(math.floor((t_c - 0.08 - t0_grid) * inv_dt)))
            k1 = min(N, int(math.ceil((min(c['release'] + 0.18, t_c + 1.2) - t0_grid) * inv_dt)) + 1)
            if k1 > k0:
                fast_flow_hands[h][k0:k1] = np.maximum(fast_flow_hands[h][k0:k1], w_flow)
                singing_hands[h][k0:k1] = np.maximum(singing_hands[h][k0:k1], w_singing * (0.45 + 0.55 * loud))

            # Paint leap guard (strictly blocks slow-blinks & soft-lid around genuine hand leaps >= 10.5 cm)
            if travel_prev >= 0.105 and idx > 0:
                gl0 = max(0, int(math.floor((t_c - 0.45 - t0_grid) * inv_dt)))
                gl1 = min(N, int(math.ceil((t_c + 0.18 - t0_grid) * inv_dt)) + 1)
                if gl1 > gl0:
                    leap_guard[gl0:gl1] = 1.0

    fast_flow_global = _gauss_1d(np.maximum(fast_flow_hands['L'], fast_flow_hands['R']), dt, 0.18)
    leap_guard = _gauss_1d(leap_guard, dt, 0.10)
    singing_global = _gauss_1d(np.maximum(singing_hands['L'], singing_hands['R']), dt, 0.25)

    # 5. Macro Section Energy Curve (purely musical: velocity + chord weight + density, ZERO reach coupling!)
    e_imp = np.zeros(N, dtype=np.float64)
    w_imp = np.zeros(N, dtype=np.float64)
    dens_imp = np.zeros(N, dtype=np.float64)
    cx_num = np.zeros(N, dtype=np.float64)
    cx_den = np.zeros(N, dtype=np.float64)
    active_play = np.zeros(N, dtype=np.float64)

    for c in g_clusters:
        t_c = c['onset']
        k = int(round((t_c - t0_grid) * inv_dt))
        if 0 <= k < N:
            ld = _loud(c['max_v'])
            thick = 1.0 + 0.28 * min(4, c['sz'] - 1)
            e_imp[k] += ld * thick
            w_imp[k] += 1.0
            dens_imp[k] += min(2.5, 0.65 + 0.35 * c['sz'])
            cx_w = 0.25 + ld * thick
            cx_num[k] += c['cx'] * cx_w
            cx_den[k] += cx_w
        ka = max(0, int(math.floor((c['onset'] - 0.15 - t0_grid) * inv_dt)))
        kb = min(N, int(math.ceil((c['release'] + 0.35 - t0_grid) * inv_dt)) + 1)
        if kb > ka:
            active_play[ka:kb] = 1.0

    # Broad macro envelope (sigma = 2.0 s) + responsive local envelope (sigma = 0.55 s) for rapid ff->pp de-escalation
    e_broad = _gauss_1d(e_imp, dt, 2.0) / (_gauss_1d(w_imp, dt, 2.0) + 0.04)
    d_broad = np.clip(_gauss_1d(dens_imp, dt, 1.4) / 0.16, 0.0, 1.2)
    e_fast = _gauss_1d(e_imp, dt, 0.55) / (_gauss_1d(w_imp, dt, 0.55) + 0.03)
    d_fast = np.clip(_gauss_1d(dens_imp, dt, 0.45) / 0.16, 0.0, 1.2)

    raw_broad = 0.72 * e_broad + 0.28 * d_broad
    raw_fast = 0.72 * e_fast + 0.28 * d_fast
    # Rapid de-escalation: when fast energy drops sharply below broad (subito piano / coda), follow fast down!
    raw_macro = np.where(raw_fast < raw_broad * 0.72, 0.35 * raw_broad + 0.65 * raw_fast, 0.70 * raw_broad + 0.30 * raw_fast)
    play_mask = active_play > 0.5
    if np.any(play_mask):
        m_p08 = float(np.percentile(raw_macro[play_mask], 8))
        m_p95 = float(np.percentile(raw_macro[play_mask], 95))
    else:
        m_p08, m_p95 = 0.0, 1.0
    macro_energy = np.clip((raw_macro - m_p08) / max(m_p95 - m_p08, 0.20), 0.0, 1.0) * _gauss_1d(active_play, dt, 0.35)
    macro_energy = _gauss_1d(macro_energy, dt, 0.42)

    # 6. Musical Phrase Segmentation (works on BOTH gapped AND continuous-accompaniment piano pieces!)
    # Uses written musical gaps (`onset - score_end`), RH melodic cadence pauses (`dt_next >= 1.05 s`),
    # and macro-energy cadence valleys so 2-to-4-bar phrases (~3.5..9 s) are cleanly segmented without
    # splitting on every pedal-shortened quarter note.
    rh_break_times = []
    for r_idx, rc in enumerate(h_clusters['R']):
        sc_gap_r = (h_clusters['R'][r_idx + 1]['onset'] - rc['score_end']) if (r_idx + 1 < len(h_clusters['R'])) else 2.5
        if sc_gap_r >= 0.30 or rc['dt_next'] >= 1.10:
            rh_break_times.append(rc['onset'] + rc['dt_next'])
    rh_break_arr = np.array(sorted(rh_break_times), dtype=np.float64) if rh_break_times else np.zeros(0)

    def _near_rh_break(t_q):
        if len(rh_break_arr) == 0:
            return False
        ix = int(np.searchsorted(rh_break_arr, t_q))
        if ix < len(rh_break_arr) and abs(rh_break_arr[ix] - t_q) <= 0.18:
            return True
        if ix > 0 and abs(t_q - rh_break_arr[ix - 1]) <= 0.18:
            return True
        return False

    # Smoothed melody/global loudness envelope for detecting cadence valleys inside continuous passages
    e_phrase_env = _gauss_1d(raw_fast, dt, 0.75)

    phrases = []
    if g_clusters:
        p_start_idx = 0
        for gi in range(1, len(g_clusters)):
            prev_g = g_clusters[gi - 1]
            cur_g = g_clusters[gi]
            t_cur = cur_g['onset']
            score_gap_g = t_cur - prev_g['score_end']
            ioi_g = t_cur - prev_g['onset']
            dur_so_far = t_cur - g_clusters[p_start_idx]['onset']

            kc = int(np.clip(round((t_cur - t0_grid) * inv_dt), 1, N - 2))
            k_back = max(0, kc - int(round(0.9 * inv_dt)))
            k_fwd = min(N - 1, kc + int(round(0.9 * inv_dt)))
            is_energy_valley = (
                dur_so_far >= 4.5
                and e_phrase_env[kc] <= e_phrase_env[k_back] * 0.88
                and e_phrase_env[kc] <= e_phrase_env[k_fwd] * 0.92
            )
            is_rh_phrase = (dur_so_far >= 2.8) and _near_rh_break(t_cur)
            is_break = (
                (score_gap_g >= 0.35 and dur_so_far >= 1.4)
                or (ioi_g >= 1.15 and dur_so_far >= 1.8)
                or is_rh_phrase
                or is_energy_valley
                or (dur_so_far >= 9.0 and _loud(cur_g['max_v']) >= 0.45 and ioi_g >= 0.24)
            )
            if is_break:
                phrases.append((p_start_idx, gi - 1))
                p_start_idx = gi
        phrases.append((p_start_idx, len(g_clusters) - 1))

    phrase_immersion = np.zeros(N, dtype=np.float64)
    phrase_inhale = np.zeros(N, dtype=np.float64)
    blink_candidates = []  # (t_center, weight, dur_scale)

    for pi, (ia, ib) in enumerate(phrases):
        t_pa = g_clusters[ia]['onset']
        t_pb = g_clusters[ib]['release']
        dur_p = max(0.2, t_pb - t_pa)
        gap_before = (t_pa - g_clusters[ia - 1]['release']) if ia > 0 else 2.5
        gap_after = (g_clusters[ib + 1]['onset'] - t_pb) if ib + 1 < len(g_clusters) else 2.5

        # Pre-phrase anacrusis inhale (~0.42 s before phrase start; stronger after true rest, gentle on continuous breath)
        if pi == 0 or gap_before >= 0.30 or dur_p >= 2.4:
            in_amp = _smoothstep_f((gap_before - 0.22) / 0.35) if gap_before >= 0.22 else (0.55 if _near_rh_break(t_pa) else 0.35)
            t_in = t_pa - min(0.46, max(0.28, 0.42 * max(gap_before, 0.7)))
            k0 = max(0, int(math.floor((t_in - 1.0 - t0_grid) * inv_dt)))
            k1 = min(N, int(math.ceil((t_in + 1.0 - t0_grid) * inv_dt)) + 1)
            if k1 > k0:
                phrase_inhale[k0:k1] = np.maximum(
                    phrase_inhale[k0:k1],
                    in_amp * np.exp(-0.5 * ((times[k0:k1] - t_in) / 0.26) ** 2),
                )

        # Find musical crest inside the phrase (weighted loudness + pitch elevation)
        scores_p = []
        for gi in range(ia, ib + 1):
            cg = g_clusters[gi]
            ld = _loud(cg['max_v'])
            rel_pos = (cg['onset'] - t_pa) / dur_p
            arch_prior = 0.70 + 0.30 * math.sin(math.pi * min(1.0, max(0.0, rel_pos)))
            scores_p.append((ld * (1.0 + 0.15 * min(3, cg['sz'] - 1)) * arch_prior, gi))
        crest_score, crest_idx = max(scores_p, key=lambda x: x[0])
        t_crest = g_clusters[crest_idx]['onset']

        if dur_p >= 0.9:
            k0 = max(0, int(math.floor((t_pa - 0.10 - t0_grid) * inv_dt)))
            k1 = min(N, int(math.ceil((t_pb + 0.25 - t0_grid) * inv_dt)) + 1)
            if k1 > k0:
                ts_p = times[k0:k1]
                sig_l = max(0.45, 0.55 * max(t_crest - t_pa, 0.4))
                sig_r = max(0.50, 0.55 * max(t_pb - t_crest, 0.4))
                env_p = np.where(
                    ts_p <= t_crest,
                    np.exp(-0.5 * ((ts_p - t_crest) / sig_l) ** 2),
                    np.exp(-0.5 * ((ts_p - t_crest) / sig_r) ** 2),
                )
                amp_p = min(1.0, 0.30 + 0.70 * crest_score)
                phrase_immersion[k0:k1] = np.maximum(phrase_immersion[k0:k1], amp_p * env_p)

        # Semantic slow-blink candidates:
        #   (a) phrase-end resolution (true gap OR RH melodic cadence breath),
        #   (b) lyrical sustained harmonic crest
        t_next_p = g_clusters[ib + 1]['onset'] if (ib + 1 < len(g_clusters)) else (t_pb + 1.5)
        if (gap_after >= 0.25 or _near_rh_break(t_next_p) or dur_p >= 3.8) and crest_score >= 0.28:
            blink_candidates.append((t_next_p - 0.35 if gap_after < 0.25 else t_pb - 0.05, 0.72 + 0.28 * min(1.0, crest_score), 1.0))
        cg_cr = g_clusters[crest_idx]
        cr_dur = max(cg_cr['hold_dur'], cg_cr['score_end'] - cg_cr['onset'])
        if cr_dur >= 0.45 and crest_score >= 0.46:
            blink_candidates.append((t_crest + 0.10, 0.72 + 0.28 * min(1.0, crest_score), 0.90))

    phrase_immersion = _gauss_1d(phrase_immersion, dt, 0.38)
    phrase_inhale = np.clip(_gauss_1d(phrase_inhale, dt, 0.14), 0.0, 1.0)

    # 7. Channel B: Torso forward immersion, proximal-lead accent dip, non-periodic melodic sway/yaw, breath
    torso_dip_raw = np.zeros(N, dtype=np.float64)
    shoulder_drop = {'L': np.zeros(N, dtype=np.float64), 'R': np.zeros(N, dtype=np.float64)}
    for h in ('L', 'R'):
        for c in h_clusters[h]:
            acc = c['accent_salience']
            # Allow downbeat-gated accents in fast runs; suppress unaccented weak notes cleanly
            if c['w_flow'] >= 0.45 and not c['allow_fast_accent']:
                continue
            if acc < 0.36:
                continue
            amp = _smoothstep_f((acc - 0.34) / 0.52)
            # Proximal-to-distal lead: torso impulse initiates ~90 ms before onset and peaks at t_onset + 0.01 s
            # (ahead of wrist bottom at +0.075 s!), then rebounds smoothly over ~0.28 s.
            t_pk = c['onset'] + 0.010
            k0 = max(0, int(math.floor((t_pk - 0.14 - t0_grid) * inv_dt)))
            k1 = min(N, int(math.ceil((t_pk + 0.85 - t0_grid) * inv_dt)) + 1)
            if k1 > k0:
                dtc = times[k0:k1] - t_pk
                pulse = np.where(
                    dtc < 0.0,
                    np.exp(-0.5 * (dtc / 0.055) ** 2),
                    np.exp(-0.5 * (dtc / 0.24) ** 2),
                )
                val = amp * pulse
                torso_dip_raw[k0:k1] = np.maximum(torso_dip_raw[k0:k1], val)
                shoulder_drop[h][k0:k1] = np.maximum(shoulder_drop[h][k0:k1], val)

    torso_dip_deg = prof['torso_dip_deg'] * _gauss_1d(torso_dip_raw, dt, 0.08)
    for h in ('L', 'R'):
        shoulder_drop[h] = _gauss_1d(shoulder_drop[h], dt, 0.10)

    # Rest lift when neither hand has struck for >1.0 s
    rest_lift = _gauss_1d(1.0 - active_play, dt, 0.65)
    torso_fwd_deg = (
        prof['torso_fwd_max'] * (0.12 + 0.56 * macro_energy + 0.32 * phrase_immersion)
        - 1.35 * phrase_inhale
        - 1.10 * rest_lift
        + torso_dip_deg
    ) * _gauss_1d(active_play, dt, 0.30)
    torso_fwd_deg = _gauss_1d(torso_fwd_deg, dt, 0.24)

    # Non-periodic melodic-register lateral sway & chest yaw (strictly attenuated during fast runs!)
    # Track both overall centroid AND melody-hand (RH) lyrical contour so symmetric bass+treble climaxes still phrase organically!
    cx_sm = _gauss_1d(cx_num, dt, 1.55) / (_gauss_1d(cx_den, dt, 1.55) + 0.08)
    cx_ref = float(np.median(cx_sm[play_mask])) if np.any(play_mask) else 0.0
    rh_pitch_imp = np.zeros(N, dtype=np.float64)
    rh_w_imp = np.zeros(N, dtype=np.float64)
    for rc in h_clusters['R']:
        kr = int(round((rc['onset'] - t0_grid) * inv_dt))
        if 0 <= kr < N:
            w_r = 0.35 + _loud(rc['max_v'])
            rh_pitch_imp[kr] += (float(rc['max_pitch']) - 68.0) * w_r
            rh_w_imp[kr] += w_r
    rh_contour = _gauss_1d(rh_pitch_imp, dt, 1.35) / (_gauss_1d(rh_w_imp, dt, 1.35) + 0.08)
    rh_c_ref = float(np.median(rh_contour[play_mask])) if np.any(play_mask) else 0.0
    mel_dir = np.tanh((rh_contour - rh_c_ref) / 6.5) * (0.45 + 0.55 * singing_global)
    cx_dev = np.tanh((cx_sm - cx_ref) / 0.18 + 0.80 * mel_dir)
    sway_gate = (1.0 - 0.72 * fast_flow_global) * _gauss_1d(active_play, dt, 0.45) * (0.40 + 0.60 * macro_energy)
    torso_sway_deg = prof['torso_sway_deg'] * cx_dev * sway_gate
    torso_sway_deg = _gauss_1d(torso_sway_deg, dt, 0.65)
    # Subtle chest yaw turns gently toward the active singing register
    torso_yaw_deg = -prof['torso_yaw_deg'] * cx_dev * sway_gate
    torso_yaw_deg = _gauss_1d(torso_yaw_deg, dt, 0.65)

    # Phrase-locked organic breathing: inhale lifts chest before phrases, falls back to calm ~0.21 Hz cycle
    base_breath = 0.72 * np.sin(2.0 * math.pi * 0.21 * (times - t_first)) + 0.28 * np.sin(2.0 * math.pi * 0.11 * (times - t_first) + 0.9)
    torso_breath = np.clip(0.58 * base_breath + 0.85 * phrase_inhale - 0.35 * torso_dip_raw, -1.0, 1.0)
    torso_breath = _gauss_1d(torso_breath, dt, 0.22)

    # 8. Channel C: Head phrasing, soft half-lidded eyes, and semantic slow-blinks
    # Spine-terminal head wave lags torso by ~80 ms
    lag_steps = max(1, int(round(0.08 / dt)))
    fwd_lag = np.roll(torso_fwd_deg, lag_steps)
    fwd_lag[:lag_steps] = torso_fwd_deg[0]
    inhale_lag = np.roll(phrase_inhale, lag_steps)
    inhale_lag[:lag_steps] = phrase_inhale[0]
    breath_lag = np.roll(torso_breath, lag_steps)
    breath_lag[:lag_steps] = torso_breath[0]
    sway_lag = np.roll(torso_sway_deg, lag_steps)
    sway_lag[:lag_steps] = torso_sway_deg[0]

    # Head nods gently downward (-) into immersive forte/accents (centered around calm baseline ~2.5 deg),
    # and lifts (+) gracefully on phrase inhales, breath releases, and tender high sustains.
    head_nod_deg = (
        -prof['head_nod_gain'] * (fwd_lag - 2.5)
        + 3.0 * inhale_lag
        + 0.75 * breath_lag
    )
    head_nod_deg = _gauss_1d(head_nod_deg, dt, 0.24)

    # Lyrical head roll tilt: leans gently into singing phrases (non-periodic, calm during fast runs)
    tilt_gate = (1.0 - 0.82 * fast_flow_global) * (1.0 - 0.45 * leap_guard) * _gauss_1d(active_play, dt, 0.45)
    # Combine gentle melody contour + phrase immersion so treble singing phrases get an unmistakable lyrical head tilt
    sing_bias = np.tanh((rh_contour - rh_c_ref) / 5.5 + 0.55 * (phrase_immersion - 0.35))
    head_tilt_deg = np.clip(
        (0.95 * sway_lag + 0.85 * prof['head_tilt_max'] * sing_bias) * tilt_gate,
        -prof['head_tilt_max'], prof['head_tilt_max'],
    )
    head_tilt_deg = _gauss_1d(head_tilt_deg, dt, 0.42)

    # Soft half-lidded eyelids during tender lyrical singing (strictly open during fast runs & before leaps!)
    eye_safe = (1.0 - np.clip(leap_guard * 1.4, 0.0, 1.0)) * (1.0 - np.clip((fast_flow_global - 0.22) / 0.35, 0.0, 1.0))
    soft_lid = prof['soft_lid_max'] * singing_global * (0.40 + 0.60 * phrase_immersion) * eye_safe * _gauss_1d(active_play, dt, 0.35)
    soft_lid = np.clip(_gauss_1d(soft_lid, dt, 0.28), 0.0, prof['soft_lid_max'])

    # Select well-spaced, leap-safe semantic slow-blinks (0.45..1.05 s)
    slow_blink_events = []
    blink_candidates.sort(key=lambda x: x[0])
    last_sb_t = -999.0
    min_sb_gap = 6.8 if chosen_temp == 'lyrical_romantic' else (7.5 if chosen_temp == 'restrained' else 8.8)
    for t_cand, w_cand, dur_sc in blink_candidates:
        if t_cand - last_sb_t < min_sb_gap:
            continue
        k_c = int(np.clip(round((t_cand - t0_grid) * inv_dt), 0, N - 1))
        # Check leap safety & fast-flow safety across [-0.30 s, +0.65 s]
        k_a = max(0, int(math.floor((t_cand - 0.30 - t0_grid) * inv_dt)))
        k_b = min(N, int(math.ceil((t_cand + 0.65 - t0_grid) * inv_dt)) + 1)
        if np.max(leap_guard[k_a:k_b]) > 0.20 or np.max(fast_flow_global[k_a:k_b]) > 0.38:
            continue
        if w_cand * prof['slow_blink_prob'] < 0.42:
            continue
        close_s = 0.14 * dur_sc
        hold_s = (0.16 + 0.24 * min(1.0, max(0.0, w_cand - 0.55) / 0.45)) * dur_sc
        open_s = 0.24 * dur_sc
        slow_blink_events.append(dict(
            start=float(t_cand - 0.5 * close_s),
            close_s=float(close_s),
            hold_s=float(hold_s),
            open_s=float(open_s),
            peak=float(min(0.98, 0.88 + 0.10 * w_cand)),
        ))
        last_sb_t = t_cand

    summary = dict(
        temperament=chosen_temp,
        showmanship=bool(showmanship),
        notes=len(recs),
        v_lo=round(v_lo, 1),
        v_hi=round(v_hi, 1),
        ioi_med_ms=round(ioi_med * 1000.0, 1),
        fast_ratio=round(fast_ratio, 3),
        chord_ratio=round(chord_ratio, 3),
        phrases=len(phrases),
        phrase_ends={h: len(phrase_end_events[h]) for h in ('L', 'R')},
        slow_blinks=len(slow_blink_events),
        torso_fwd_range_deg=[round(float(torso_fwd_deg.min()), 2), round(float(torso_fwd_deg.max()), 2)],
        soft_lid_max=round(float(soft_lid.max()), 3),
    )

    return MusicalIntent(
        temperament=chosen_temp,
        profile=prof,
        showmanship=bool(showmanship),
        v_lo=v_lo,
        v_hi=v_hi,
        times=times,
        dt=dt,
        macro_energy=macro_energy,
        phrase_immersion=phrase_immersion,
        phrase_inhale=phrase_inhale,
        fast_flow_global=fast_flow_global,
        leap_guard=leap_guard,
        torso_fwd_deg=torso_fwd_deg,
        torso_dip_deg=torso_dip_deg,
        torso_sway_deg=torso_sway_deg,
        torso_yaw_deg=torso_yaw_deg,
        torso_breath=torso_breath,
        shoulder_drop=shoulder_drop,
        head_nod_deg=head_nod_deg,
        head_tilt_deg=head_tilt_deg,
        soft_lid=soft_lid,
        slow_blink_events=slow_blink_events,
        hand_clusters=h_clusters,
        phrase_end_events=phrase_end_events,
        summary=summary,
    )
