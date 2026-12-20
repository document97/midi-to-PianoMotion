"""Universal physiological gaze, head-eye coordination, and blinking for any rigged pianist.

Works purely from rig geometry exported by rig_export.py (head bone, left/right eye bones,
and optional blink shape key) without character-specific hardcoding:
  - Builds a pianistic visual-attention trajectory (anticipatory look-ahead before leaps,
    salience-based hand commitment with dwell/hysteresis, calm intro/outro transitions,
    and gentle upward drift during long rests).
  - Splits gaze shifts between a slower partial head turn (head bone) and fast binocular
    eye saccades with exact vestibulo-ocular reflex (VOR) compensation.
  - Uses exact bone-frame conjugation (pre_inverse @ R_local @ world), so any rig's bone
    roll, outward eye axis offset, or coordinate convention maps accurately to world yaw/pitch.
  - Generates natural asymmetric blinking biased toward large saccades and phrase rests
    (written to the blink shape key in Blender when the mesh provides one).
"""
import math
import numpy as np

from .kinematics import FLOAT, axis_matrix, mat3_q
from .torso import HEAD_STEADY, _about, _gauss_time, _half, spine_transforms

# ---------- Attention & fixation parameters ----------
LOOKAHEAD_S = 0.48          # s eyes begin anticipating an upcoming true leap or hand entry (~180-280 ms lock before strike)
LEAP_DIST_M = 0.18          # m horizontal shift (~>1 octave) that triggers an anticipatory gaze/head shift
OSTINATO_REBOUND_S = 0.95   # s window to detect A->B->A ostinato / broken-chord bounce so head never ping-pongs
ARPEGGIO_REBOUND_S = 1.35   # s window to detect 2-step A->B->C->A broken-chord/arpeggio return
REENTRY_GAP_S = 1.40        # s silence gap before a hand re-entry counts as an anticipatory gaze cue
CLOSE_SPAN_M = 0.26         # m: keep balanced two-hand peripheral gaze when hands are within ~1.5 octaves
MIN_DWELL_S = 1.85          # s minimum phrase-level hold before switching fixation between hands
SWITCH_MARGIN = 0.26        # salience margin needed to switch fixation to the other hand
SACCADE_TAU_S = 0.11        # s Gaussian smoothing for crisp, organic eye saccades (low phase blur)
SACCADE_MAX_DEG_S = 80.0    # deg/s angular speed cap on gaze transitions
REST_DRIFT_S = 1.25         # s since last note strike (onset) before eyes softly lift to listen to resonance

# ---------- Head-eye coordination parameters ----------
HEAD_YAW_SHARE = 0.28       # fraction of horizontal gaze yaw carried by the head bone (eyes carry fast residual glances)
HEAD_YAW_LAG_S = 0.06       # s physiological delay of head behind eyes (eyes lead head by ~60ms; BOTH lead hands by ~120-240ms!)
HEAD_PITCH_SHARE = 0.22     # fraction of vertical gaze pitch deviation carried by the head bone
HEAD_PITCH_LAG_S = 0.04     # s subtle pitch follow behind eyes
HEAD_PITCH_REF_DEG = -44.0  # neutral seated downward gaze angle from head to keyboard (prevents -8 deg saturation!)
HEAD_PITCH_BASE_DEG = -0.8  # poised resting downward head inclination toward hands (leaves generous nod & lift headroom)
HEAD_ROLL_PER_YAW = 0.08    # subtle natural head tilt accompanying lateral gaze
HEAD_YAW_LIMIT = 9.0        # deg max head yaw (+ left / - right)
HEAD_PITCH_MIN = -11.5      # deg max downward head nod into forte/accents
HEAD_PITCH_MAX = 6.5        # deg max upward head lift on phrase breath/inhale/rest
HEAD_ROLL_LIMIT = 5.2       # deg max expressive lyrical head roll
HEAD_YAW_TAU_S = 0.90       # s calm phrase-level horizontal head smoothing (filters out 1-1.5s L/R ping-pong)
HEAD_YAW_MAX_DEG_S = 11.0   # deg/s dignified horizontal head turn speed cap (eyes handle rapid saccades)
HEAD_TAU_S = 0.30           # s zero-phase head pitch/roll smoothing time constant (expressive nod & breath)
HEAD_MAX_DEG_S = 24.0       # deg/s symmetric zero-phase head pitch/roll angular velocity cap

# ---------- Physiological / stylized-safe eyeball parameters ----------
# Pitch is measured relative to the natural seated keyboard gaze baseline (EYE_PITCH_REF_DEG ~ -46 deg)
# with a clear downward resting bias (EYE_PITCH_BASE_DEG = -6.8 deg) so from side & 3/4 views the
# pianist's pupils unmistakably gaze down toward her hands on the keyboard without clipping eyelids.
EYE_YAW_SHARE = 0.52        # horizontal residual yaw scale (agile pupil glances compensate for calmer head)
EYE_YAW_LIMIT = 7.5         # deg soft-tanh horizontal eye limit inside head socket
EYE_PITCH_REF_DEG = -46.0   # deg neutral downward gaze angle from seated eyes to keyboard
EYE_PITCH_BASE_DEG = -6.8   # deg clear downward eyeball offset looking toward the hands
EYE_PITCH_SHARE = 0.24      # vertical pitch deviation scale around EYE_PITCH_REF_DEG
EYE_PITCH_MIN = -10.2       # deg max downward eye pitch inside head socket
EYE_PITCH_MAX = -1.5        # deg max upward eye pitch (even on chord lifts, gaze stays softly downward)
EYE_TAU_S = 0.13            # s eye smoothing time constant

# ---------- Natural blinking parameters ----------
BLINK_MEAN_S = 3.8          # average interval between physiological blinks (~15-16/min, calmer & less metronomic)
BLINK_MIN_S = 1.7           # refractory period between blinks (except rare double-blinks)
BLINK_MAX_S = 5.6           # maximum interval before forcing a blink
BLINK_CLOSE_S = 0.065       # fast upper-eyelid closure
BLINK_HOLD_S = 0.025        # brief closed dwell
BLINK_OPEN_S = 0.135        # smoother eyelid opening
BLINK_SACCADE_DEG = 8.5     # gaze shift (deg) that biases a blink to occur


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _rate_limit(series, dt, max_rate):
    """Symmetric zero-phase rate limiter (exact 0 ms phase lag!).

    By triangle inequality, the midpoint of a forward and backward rate-limited pass satisfies
    ``|out[i] - out[i-1]| <= max_rate * dt`` everywhere while preserving exact zero phase delay
    so anticipatory eye/head turns never lag behind leaps.
    """
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    if n < 2:
        return arr.copy()
    step = max_rate * dt
    fwd = arr.copy()
    for i in range(1, n):
        d = fwd[i] - fwd[i - 1]
        if abs(d) > step:
            fwd[i] = fwd[i - 1] + math.copysign(step, d)
    bwd = arr.copy()
    for i in range(n - 2, -1, -1):
        d = bwd[i] - bwd[i + 1]
        if abs(d) > step:
            bwd[i] = bwd[i + 1] + math.copysign(step, d)
    return 0.5 * (fwd + bwd)


def _smooth_series(values, dt, tau, max_rate=None):
    if len(values) < 3:
        return np.array(values, dtype=float, copy=True)
    out = _gauss_time(np.asarray(values, dtype=float), dt, max(tau, dt))
    if max_rate is not None:
        out = _rate_limit(out, dt, max_rate)
        # light post-pass keeps C1 continuity after rate clamping
        out = _gauss_time(out, dt, max(dt * 1.5, tau * 0.25))
    return out


def _face_basis(eyes_cfg):
    """Orthonormal (right, forward, up) basis of the character's neutral face in world space."""
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    left_e = eyes_cfg.get('L')
    right_e = eyes_cfg.get('R')
    if left_e is not None and right_e is not None:
        lr = np.asarray(right_e['head'], dtype=float) - np.asarray(left_e['head'], dtype=float)
        lr[2] = 0.0
        n = float(np.linalg.norm(lr))
        if n > 1e-4:
            right = lr / n
            forward = np.cross(up, right)
            forward /= max(float(np.linalg.norm(forward)), 1e-9)
            return right, forward, up
    return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), up


def _neck_world_transforms(times, torso):
    """Per-frame (N, 4, 4) rigid world delta of the neck bone (matching Torso.pose exactly)."""
    n = len(times)
    if torso is None:
        return np.broadcast_to(np.eye(4, dtype=float), (n, 4, 4)).copy()
    if hasattr(torso, 'pose_batch'):
        return torso.pose_batch(times)[4]
    out = np.broadcast_to(np.eye(4, dtype=float), (n, 4, 4)).copy()
    if hasattr(torso, 'neck_world'):
        for i, t in enumerate(times):
            out[i] = torso.neck_world(float(t))
        return out
    heads = [b['head'] for b in torso.spine]
    neck_head = torso.neck['head']
    for i, t in enumerate(times):
        t = float(t)
        cap = torso._cap(t)
        lean_res = torso._lean(t, cap, smooth=True)
        if len(lean_res) == 4:
            shift, tilt_rad, turn, offset = lean_res[0], lean_res[1], lean_res[2], lean_res[3]
        else:
            shift, tilt_rad, turn, offset = lean_res[0], None, lean_res[1], lean_res[2]
        sway = torso._sway(t)
        chain = spine_transforms(shift, turn, heads, neck_head, torso.height, offset, sway, tilt_rad=tilt_rad)
        transform = chain[-1]
        lean_only = (spine_transforms(shift, turn, heads, neck_head, torso.height, sway=sway, tilt_rad=tilt_rad)[-1][:3, :3]
                     @ np.linalg.inv(spine_transforms(0.0, 0.0, heads, neck_head, torso.height, sway=sway, tilt_rad=0.0 if tilt_rad is not None else None)[-1][:3, :3]))
        steady_r = _half(lean_only, HEAD_STEADY).T
        neck_moved = (transform @ np.r_[neck_head, 1.0])[:3]
        out[i] = _about(neck_moved, steady_r) @ transform
    return out


def _axis_mat3_batch(axis, rad):
    """Vectorized Rodrigues rotation matrices (N, 3, 3) about unit `axis`."""
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = np.cos(rad)
    s = np.sin(rad)
    t = 1.0 - c
    R = np.empty((len(rad), 3, 3), dtype=np.float64)
    R[:, 0, 0] = t * x * x + c
    R[:, 0, 1] = t * x * y - s * z
    R[:, 0, 2] = t * x * z + s * y
    R[:, 1, 0] = t * x * y + s * z
    R[:, 1, 1] = t * y * y + c
    R[:, 1, 2] = t * y * z - s * x
    R[:, 2, 0] = t * x * z - s * y
    R[:, 2, 1] = t * y * z + s * x
    R[:, 2, 2] = t * z * z + c
    return R


def _mat3_q_batch(M):
    """Vectorized equivalent of `kinematics.mat3_q` for `(N, 3, 3)` matrices -> `(N, 4)` FLOAT."""
    m = M / np.linalg.norm(M, axis=1, keepdims=True)
    n = len(m)
    q = np.empty((n, 4), dtype=np.float64)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    tr = m00 + m11 + m22

    c0 = tr > 0.0
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    c2 = (~c0) & (~c1) & (m11 > m22)
    c3 = (~c0) & (~c1) & (~c2)

    if c0.any():
        s = np.sqrt(tr[c0] + 1.0) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (m21[c0] - m12[c0]) / s
        q[c0, 2] = (m02[c0] - m20[c0]) / s
        q[c0, 3] = (m10[c0] - m01[c0]) / s
    if c1.any():
        s = np.sqrt(1.0 + m00[c1] - m11[c1] - m22[c1]) * 2.0
        q[c1, 0] = (m21[c1] - m12[c1]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (m01[c1] + m10[c1]) / s
        q[c1, 3] = (m02[c1] + m20[c1]) / s
    if c2.any():
        s = np.sqrt(1.0 + m11[c2] - m00[c2] - m22[c2]) * 2.0
        q[c2, 0] = (m02[c2] - m20[c2]) / s
        q[c2, 1] = (m01[c2] + m10[c2]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (m12[c2] + m21[c2]) / s
    if c3.any():
        s = np.sqrt(1.0 + m22[c3] - m00[c3] - m11[c3]) * 2.0
        q[c3, 0] = (m10[c3] - m01[c3]) / s
        q[c3, 1] = (m02[c3] + m20[c3]) / s
        q[c3, 2] = (m12[c3] + m21[c3]) / s
        q[c3, 3] = 0.25 * s

    q /= np.linalg.norm(q, axis=1, keepdims=True)
    neg = q[:, 0] < 0.0
    if neg.any():
        q[neg] = -q[neg]
    return q.astype(FLOAT)


def _aim_yaw_pitch_batch(orig, target, right, forward, up):
    """Vectorized equivalent of `_aim_yaw_pitch` over `(N, 3)` arrays."""
    d = target - orig
    dist = np.linalg.norm(d, axis=1)
    ok = dist >= 1e-6
    dn = np.where(ok[:, None], d / np.maximum(dist[:, None], 1e-12), 0.0)
    dx = np.sum(dn * right, axis=1)
    dy = np.sum(dn * forward, axis=1)
    dz = np.sum(dn * up, axis=1)
    yaw = np.where(ok, np.degrees(np.arctan2(-dx, np.maximum(dy, 1e-4))), 0.0)
    pitch = np.where(ok, np.degrees(np.arctan2(dz, np.maximum(np.hypot(dx, dy), 1e-4))), 0.0)
    return yaw, pitch


def _key_y_bounds(row):
    if 'front_y' in row and 'back_y' in row:
        return float(row['front_y']), float(row['back_y'])
    if 'bounds_min' in row and 'bounds_max' in row:
        return float(row['bounds_min'][1]), float(row['bounds_max'][1])
    return -0.05, 0.15


def _keyboard_reference(rig):
    """Center (x, y, z) of the keyboard playing surface from rig.json."""
    kb = rig.data.get('keyboard') or {}
    if kb:
        xs, ys, zs = [], [], []
        for row in kb.values():
            if 'center_x' in row and 'top_z' in row:
                fy, by = _key_y_bounds(row)
                xs.append(float(row['center_x']))
                ys.append(0.5 * (fy + by))
                zs.append(float(row['top_z']))
        if xs:
            return np.array([float(np.median(xs)), float(np.median(ys)), float(np.median(zs))], dtype=float)
    return np.array([0.0, 0.0, 0.74], dtype=float)


def _hand_events(notes, rig):
    """Per hand, sorted list of (onset, release, x, y, z, velocity, is_leap, jump) tuples."""
    kb = rig.data.get('keyboard') or {}
    kb_ref = _keyboard_reference(rig)
    per = {'L': [], 'R': []}
    for n in notes.values():
        row = kb.get(str(int(n.pitch))) or kb.get(int(n.pitch))
        if row is not None and 'center_x' in row and 'top_z' in row:
            fy, by = _key_y_bounds(row)
            x = float(row['center_x'])
            y = float(fy + 0.35 * (by - fy))
            z = float(row['top_z'])
        else:
            x, y, z = float(kb_ref[0]), float(kb_ref[1]), float(kb_ref[2])
        vel = float(getattr(n, 'velocity', 80)) / 127.0
        onset = float(getattr(n, 'onset', getattr(n, 'start', 0.0)))
        per[n.hand].append((onset, float(n.release), x, y, z, vel))
    out = {}
    for h in 'LR':
        raw_evs = sorted(per[h], key=lambda r: r[0])
        # Cluster simultaneous chord notes (within 30 ms) so multi-note chords don't break
        # A->B->A ostinato detection or linearly stack salience past urgent threshold.
        evs = []
        for ev in raw_evs:
            if evs and (ev[0] - evs[-1][0]) <= 0.030:
                c_on, c_rel, cx, cy, cz, c_vel, cnt = evs[-1]
                nc = cnt + 1
                evs[-1] = (
                    c_on,
                    max(c_rel, ev[1]),
                    (cx * cnt + ev[2]) / nc,
                    (cy * cnt + ev[3]) / nc,
                    (cz * cnt + ev[4]) / nc,
                    max(c_vel, ev[5]),
                    nc,
                )
            else:
                evs.append((ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], 1))
        evs = [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in evs]
        tagged = []
        prev_x, prev_prev_x = None, None
        prev_onset, prev_end = -1e9, -1e9
        for idx_e, (onset, rel, x, y, z, vel) in enumerate(evs):
            gap = onset - prev_end
            jump = abs(x - prev_x) if prev_x is not None else 0.0
            # Detect A->B->A ostinato and A->B->C->A broken-chord/arpeggio rebounds so head/gaze stay poised
            is_ostinato = False
            if prev_prev_x is not None and (onset - prev_onset) <= OSTINATO_REBOUND_S and abs(x - prev_prev_x) <= 0.10:
                is_ostinato = True
            elif idx_e + 1 < len(evs) and prev_x is not None:
                nxt_on, _, nxt_x, _, _, _ = evs[idx_e + 1]
                if (nxt_on - onset) <= OSTINATO_REBOUND_S and abs(nxt_x - prev_x) <= 0.10:
                    is_ostinato = True
            if not is_ostinato and idx_e + 2 < len(evs) and prev_x is not None:
                nxt2_on, _, nxt2_x, _, _, _ = evs[idx_e + 2]
                if (nxt2_on - onset) <= ARPEGGIO_REBOUND_S and abs(nxt2_x - prev_x) <= 0.10:
                    is_ostinato = True
            is_leap = (prev_x is None) or (gap >= REENTRY_GAP_S) or (jump >= LEAP_DIST_M and not is_ostinato)
            tagged.append((onset, rel, x, y, z, vel, is_leap, jump))
            prev_prev_x = prev_x
            prev_x = x
            prev_onset = onset
            prev_end = max(prev_end, rel)
        out[h] = tagged
    return out


def compute_attention_targets(times, frames, notes, paths, rig):
    """Compute a natural 3D world-space gaze target (N, 3) for every frame.

    Combines anticipatory leap look-ahead, hand-salience commitment with dwell/hysteresis,
    and calm intro/outro/rest behavior.
    """
    n = len(times)
    dt = float(times[1] - times[0]) if n > 1 else (1.0 / 60.0)
    kb_ref = _keyboard_reference(rig)
    events = _hand_events(notes, rig)

    # Hand wrist positions on the frame grid (already solved in world space)
    w_pos = {h: np.asarray(frames[f'{h}_wrist'][:, :3], dtype=float) for h in 'LR'}
    # Approximate fingertip/key contact point slightly forward (+Y) of the wrist
    tip_pos = {h: w_pos[h] + np.array([0.0, 0.10, -0.03]) for h in 'LR'}

    # Piece timing milestones
    all_onsets = [e[0] for h in 'LR' for e in events[h]]
    all_releases = [e[1] for h in 'LR' for e in events[h]]
    first_note = min(all_onsets) if all_onsets else float(times[0])
    last_note = max(all_releases) if all_releases else float(times[-1])
    leaves = [getattr(paths[h], 'trip_leave', None) for h in 'LR']
    leaves = [float(t) for t in leaves if t is not None]
    first_leave = min(leaves) if leaves else first_note - 1.5
    outros = [getattr(paths[h], 'trip_outro', None) for h in 'LR']
    outros = [float(t) for t in outros if t is not None]
    outro_start = max(outros) if outros else last_note + 0.4
    outro_lands = [getattr(paths[h], 'trip_outro_land', None) for h in 'LR']
    outro_lands = [float(t) for t in outro_lands if t is not None]
    outro_land = max(outro_lands) if outro_lands else float(times[-1])

    # Precompute per-frame salience and look-ahead target for each hand
    salience = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}
    onset_pulse = np.zeros(n, dtype=bool)  # tracks actual new note strikes (so held pedal chords allow reflective gaze lift!)
    hand_target = {h: tip_pos[h].copy() for h in 'LR'}
    active_any = np.zeros(n, dtype=bool)

    for h in 'LR':
        evs = events[h]
        # Slight melodic bias for right hand when both hands are equally busy
        melody_bias = 0.14 if h == 'R' else 0.0
        for onset, rel, x, y, z, vel, is_leap, jump in evs:
            # Strike impulse window (only around the attack, NOT across 8-second sustained ring-outs!)
            p0 = max(0, int(np.searchsorted(times, onset - 0.15)))
            p1 = min(n, int(np.searchsorted(times, onset + 0.35)))
            if p1 > p0:
                onset_pulse[p0:p1] = True
            # Salience decays after 0.9s on long held notes so the other moving hand or reflective drift can win
            eff_end = min(rel, onset + 0.90)
            i0 = max(0, int(np.searchsorted(times, onset - 0.12)))
            i1 = min(n, int(np.searchsorted(times, eff_end + 0.15)))
            if i1 > i0:
                active_any[i0:i1] = True
                salience[h][i0:i1] += (0.55 + 0.45 * vel + melody_bias)
            # Anticipatory look-ahead window before genuine leaps or hand re-entries:
            # eyes initiate saccade at onset - LOOKAHEAD_S (~480ms) and lock target by onset - 180ms!
            if is_leap:
                boost = 1.05 + min(1.0, jump / 0.35)
                j0 = max(0, int(np.searchsorted(times, onset - LOOKAHEAD_S)))
                j1 = min(n, int(np.searchsorted(times, onset + 0.08)))
                if j1 > j0:
                    salience[h][j0:j1] = np.maximum(salience[h][j0:j1], boost + melody_bias)
                    # Blend hand target onto upcoming landing key well BEFORE strike (finish lock by onset - 0.18s)
                    w = _smoothstep((times[j0:j1] - (onset - LOOKAHEAD_S)) / max(LOOKAHEAD_S - 0.18, 0.14))
                    tgt = np.array([x, y, z], dtype=float)
                    hand_target[h][j0:j1] = (1.0 - w[:, None]) * hand_target[h][j0:j1] + w[:, None] * tgt[None, :]
        # Smooth salience slightly so single 16th notes don't spike instantaneously
        salience[h] = _smooth_series(salience[h], dt, 0.08)

    # First landing target (for anticipatory intro gaze)
    first_evs = sorted((e for h in 'LR' for e in events[h]), key=lambda r: r[0])
    if first_evs:
        early = [e for e in first_evs if e[0] <= first_evs[0][0] + 0.35]
        first_key = np.mean([[e[2], e[3], e[4]] for e in early], axis=0)
    else:
        first_key = kb_ref.copy()

    # Soft "resting/reflective" target: poised focus toward fallboard / music desk before playing & on rests
    intro_rest_tgt = np.array([kb_ref[0], kb_ref[1] + 0.18, kb_ref[2] + 0.24], dtype=float)
    music_desk_tgt = np.array([kb_ref[0], kb_ref[1] + 0.24, kb_ref[2] + 0.30], dtype=float)
    lap_mid = 0.5 * (w_pos['L'][0] + w_pos['R'][0])
    outro_rest_tgt = 0.55 * np.array([kb_ref[0], kb_ref[1] + 0.06, kb_ref[2] + 0.08]) + 0.45 * (lap_mid + np.array([0.0, 0.08, 0.04]))

    # Step through frames with discrete fixation commitment (min dwell + hysteresis)
    # mode in {'BOTH', 'L', 'R', 'REST'}
    raw_target = np.zeros((n, 3), dtype=float)
    mode = 'REST'
    last_switch_t = float(times[0]) - 10.0
    silent_since = float(times[0])
    outro_anchor = None

    for i, t in enumerate(times):
        t = float(t)
        # Eyes & head calmly glance to opening target keys ~0.55 s BEFORE the hands lift off the lap!
        t_intro_look0 = first_leave - 0.65
        t_intro_look1 = min(first_note - LOOKAHEAD_S, first_leave + 0.15)
        if t < t_intro_look0:
            raw_target[i] = intro_rest_tgt
            mode = 'REST'
            continue
        if t < first_note - LOOKAHEAD_S:
            # Smooth gaze acquisition onto opening keys ahead of hand lift-off, holding steady while hands rise
            w = float(_smoothstep((t - t_intro_look0) / max(t_intro_look1 - t_intro_look0, 0.35)))
            raw_target[i] = (1.0 - w) * intro_rest_tgt + w * first_key
            mode = 'BOTH'
            last_switch_t = t
            continue
        if t > outro_start:
            w = float(_smoothstep((t - outro_start) / max(outro_land - outro_start, 0.65)))
            if outro_anchor is None:
                outro_anchor = raw_target[i - 1].copy() if i > 0 else kb_ref.copy()
            # Serene, ultra-subtle closing focus (no mechanical sinusoidal eye bobbing during post-outro hold)
            drift = np.array([
                0.008 * math.sin(0.45 * t),
                0.006 * math.sin(0.35 * t + 0.4),
                0.012 * (0.5 + 0.5 * math.sin(0.35 * t)),
            ], dtype=float)
            raw_target[i] = (1.0 - w) * outro_anchor + w * (outro_rest_tgt + drift)
            continue

        # Active playing region (use onset_pulse so long held chords > REST_DRIFT_S trigger natural listening lift!)
        sL, sR = float(salience['L'][i]), float(salience['R'][i])
        if onset_pulse[i]:
            silent_since = t
        if t - silent_since > REST_DRIFT_S:
            # Sustained chord ring-out or musical breath: eyes softly lift toward fallboard/room to listen
            w = float(_smoothstep((t - silent_since - REST_DRIFT_S) / 0.9))
            base = 0.5 * (hand_target['L'][i] + hand_target['R'][i])
            breath = np.array([0.04 * math.sin(0.9 * t), 0.0, 0.03 * math.sin(0.6 * t)], dtype=float)
            raw_target[i] = (1.0 - w) * base + w * (music_desk_tgt + breath)
            mode = 'REST'
            continue

        span = abs(float(hand_target['R'][i, 0] - hand_target['L'][i, 0]))
        can_switch = (t - last_switch_t) >= MIN_DWELL_S
        # Only a genuinely large leap (>= ~0.26 m) can shorten dwell (down to 0.85 s)
        urgent = max(sL, sR) >= 1.75 and (t - last_switch_t) >= 0.85

        desired = mode
        if span <= CLOSE_SPAN_M and max(sL, sR) < 1.65:
            desired = 'BOTH'
        else:
            if mode == 'L':
                if sR > sL + SWITCH_MARGIN:
                    desired = 'R'
            elif mode == 'R':
                if sL > sR + SWITCH_MARGIN:
                    desired = 'L'
            else:
                if sR > sL + 0.12:
                    desired = 'R'
                elif sL > sR + 0.12:
                    desired = 'L'
                else:
                    desired = 'BOTH'

        if desired != mode and (can_switch or urgent or mode == 'REST'):
            mode = desired
            last_switch_t = t

        if mode == 'L':
            # Bias 76% toward fixated hand, 24% toward peripheral other hand for poised balance
            tgt = 0.76 * hand_target['L'][i] + 0.24 * hand_target['R'][i]
        elif mode == 'R':
            tgt = 0.76 * hand_target['R'][i] + 0.24 * hand_target['L'][i]
        else:
            wL = max(0.15, sL)
            wR = max(0.15, sR)
            tgt = (wL * hand_target['L'][i] + wR * hand_target['R'][i]) / (wL + wR)

        # Keep vertical target anchored near keyboard surface (never chasing high air lifts wildly)
        tgt[2] = float(np.clip(tgt[2], kb_ref[2] - 0.06, kb_ref[2] + 0.08))
        raw_target[i] = tgt

    # Smooth raw attention target into crisp, organic saccades (no 60 Hz jitter)
    smooth_target = np.column_stack([
        _smooth_series(raw_target[:, k], dt, SACCADE_TAU_S) for k in range(3)
    ])
    return smooth_target


def _aim_yaw_pitch(origin, target, right, forward, up):
    """(yaw_deg, pitch_deg) from origin to target in orthonormal (right, forward, up) basis.

    +yaw rotates forward toward -right (character's left / bass side, R_up(+yaw)).
    +pitch rotates forward toward +up (looking up, R_right(+pitch)).
    """
    d = target - origin
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return 0.0, 0.0
    d /= dist
    dx = float(d @ right)
    dy = float(d @ forward)
    dz = float(d @ up)
    yaw = math.degrees(math.atan2(-dx, max(dy, 1e-4)))
    pitch = math.degrees(math.atan2(dz, max(math.hypot(dx, dy), 1e-4)))
    return yaw, pitch


def _generate_blinks(times, gaze_speed_deg_s, notes, seed=0, musical_intent=None):
    """Natural asymmetric blink curve in [0, 1] layering physiological blinks, soft half-lidded
    lyrical veils (0.0..0.24), and leap-safe semantic slow-blinks (0.45..1.05 s) at phrase cadences."""
    n = len(times)
    blink = np.zeros(n, dtype=np.float32)
    if n < 10:
        return blink, [], 0
    rng = np.random.default_rng(seed)
    t0, t1 = float(times[0]), float(times[-1])

    # Identify phrase-boundary/rest bonus (moments with no note onset within +/-0.14 s)
    onsets = np.sort([float(getattr(nt, 'onset', getattr(nt, 'start', 0.0))) for nt in notes.values()]) if notes else np.zeros(0)

    def _near_onset(t):
        if len(onsets) == 0:
            return False
        idx = int(np.searchsorted(onsets, t))
        if idx < len(onsets) and abs(onsets[idx] - t) < 0.14:
            return True
        if idx > 0 and abs(t - onsets[idx - 1]) < 0.14:
            return True
        return False

    sb_events = []
    if musical_intent is not None:
        sb_events = [
            ev for ev in musical_intent.slow_blink_events
            if (ev['start'] + ev['close_s'] + ev['hold_s'] + ev['open_s']) >= t0 and ev['start'] <= t1
        ]

    def _near_slow_blink(t):
        for ev in sb_events:
            ev_end = ev['start'] + ev['close_s'] + ev['hold_s'] + ev['open_s']
            if (ev['start'] - 0.65) <= t <= (ev_end + 0.65):
                return True
        return False

    blink_times = []
    next_due = t0 + float(rng.uniform(1.1, 2.5))
    last_blink = t0 - BLINK_MIN_S

    dt = float(times[1] - times[0])
    # Detect saccade peaks (gaze angular speed > threshold)
    saccade_thresh = BLINK_SACCADE_DEG / 0.12

    i = 0
    while i < n:
        t = float(times[i])
        since = t - last_blink
        trigger = False
        if since >= BLINK_MIN_S and not _near_slow_blink(t):
            if t >= next_due + 1.4 or since >= BLINK_MAX_S:
                trigger = True
            elif t >= next_due - 0.6 and gaze_speed_deg_s[i] >= saccade_thresh:
                trigger = True
            elif t >= next_due and not _near_onset(t):
                trigger = True
        if trigger:
            blink_times.append(t)
            last_blink = t
            if rng.random() < 0.06 and t + 0.35 < t1 and not _near_onset(t + 0.30) and not _near_slow_blink(t + 0.30):
                blink_times.append(t + float(rng.uniform(0.28, 0.38)))
                last_blink = blink_times[-1]
            interval = float(np.clip(rng.normal(BLINK_MEAN_S, 1.05), BLINK_MIN_S + 0.3, BLINK_MAX_S))
            next_due = last_blink + interval
            i = int(np.searchsorted(times, last_blink + 0.25))
        else:
            i += 1

    # 1. Paint realistic asymmetric physiological blink envelopes
    for bt in blink_times:
        c_end = bt + BLINK_CLOSE_S
        h_end = c_end + BLINK_HOLD_S
        o_end = h_end + BLINK_OPEN_S
        j0 = max(0, int(np.searchsorted(times, bt)))
        j1 = min(n, int(np.searchsorted(times, o_end)) + 1)
        for j in range(j0, j1):
            tj = float(times[j])
            if tj < c_end:
                v = float(_smoothstep((tj - bt) / BLINK_CLOSE_S))
            elif tj < h_end:
                v = 1.0
            elif tj < o_end:
                v = 1.0 - float(_smoothstep((tj - h_end) / BLINK_OPEN_S))
            else:
                v = 0.0
            if v > blink[j]:
                blink[j] = v

    # 2. Layer tender half-lidded veil during lyrical singing phrases (strictly open on leaps & fast runs)
    if musical_intent is not None:
        soft_lid = np.clip(musical_intent.interp(musical_intent.soft_lid, times), 0.0, 0.30).astype(np.float32)
        blink = np.maximum(blink, soft_lid)

    # 3. Paint semantic slow-blinks (0.45..1.05 s) at phrase resolutions & lyrical harmonic crests
    for ev in sb_events:
        bt = float(ev['start'])
        cs = max(0.06, float(ev['close_s']))
        hs = max(0.05, float(ev['hold_s']))
        os_ = max(0.10, float(ev['open_s']))
        pk = float(ev.get('peak', 0.94))
        c_end = bt + cs
        h_end = c_end + hs
        o_end = h_end + os_
        j0 = max(0, int(np.searchsorted(times, bt)))
        j1 = min(n, int(np.searchsorted(times, o_end)) + 1)
        for j in range(j0, j1):
            tj = float(times[j])
            if tj < c_end:
                v = pk * float(_smoothstep((tj - bt) / cs))
            elif tj < h_end:
                v = pk
            elif tj < o_end:
                v = pk * (1.0 - float(_smoothstep((tj - h_end) / os_)))
            else:
                v = 0.0
            if v > blink[j]:
                blink[j] = v

    return blink, blink_times, len(sb_events)


def solve(times, frames, notes, paths, rig, torso, t_neck=None, musical_intent=None):
    """Solve universal head micro-follow, binocular eye gaze, and natural blinking.

    Returns a dict of per-frame arrays (plus a summary ``report`` dict), or None if the rig
    has no exported ``eyes`` block. Optional precomputed ``t_neck`` `(N, 4, 4)` avoids recomputing
    the torso spine chain.
    """
    eyes_cfg = rig.data.get('eyes')
    if not eyes_cfg:
        return None
    has_head = eyes_cfg.get('head') is not None
    eye_sides = [h for h in ('L', 'R') if eyes_cfg.get(h) is not None]
    if not has_head and not eye_sides:
        return None

    times = np.asarray(times, dtype=float)
    n = len(times)
    dt = float(times[1] - times[0]) if n > 1 else (1.0 / 60.0)
    right0, fwd0, up0 = _face_basis(eyes_cfg)

    # 1. Visual attention target in world space
    target = compute_attention_targets(times, frames, notes, paths, rig)

    # 2. Exact world transform of the neck bone at every frame
    if t_neck is None:
        t_neck = _neck_world_transforms(times, torso)
    else:
        t_neck = np.asarray(t_neck, dtype=np.float64)

    # Midpoint of neutral eyes (or head bone) for computing head aim
    if len(eye_sides) == 2:
        eye_mid_rest = 0.5 * (np.asarray(eyes_cfg['L']['head'], float) + np.asarray(eyes_cfg['R']['head'], float))
    elif len(eye_sides) == 1:
        eye_mid_rest = np.asarray(eyes_cfg[eye_sides[0]]['head'], float)
    else:
        eye_mid_rest = np.asarray(eyes_cfg['head']['head'], float)

    # 3. Compute total gaze angles relative to neck-stabilized head, then allocate head follow
    rn_all = t_neck[:, :3, :3]
    orig_all = np.einsum('nij,j->ni', rn_all, eye_mid_rest) + t_neck[:, :3, 3]
    raw_yaw, raw_pitch = _aim_yaw_pitch_batch(
        orig_all, target,
        np.einsum('nij,j->ni', rn_all, right0),
        np.einsum('nij,j->ni', rn_all, fwd0),
        np.einsum('nij,j->ni', rn_all, up0),
    )

    # Gaze speed (for saccade-coupled blinking and diagnostics)
    gaze_speed = np.hypot(np.gradient(raw_yaw, dt), np.gradient(raw_pitch, dt)) if n > 1 else np.zeros(n)

    head_yaw = np.zeros(n, dtype=float)
    head_pitch = np.zeros(n, dtype=float)
    head_roll = np.zeros(n, dtype=float)
    head_q = None
    t_head = t_neck.copy()

    if has_head:
        h_cfg = eyes_cfg['head']
        h_pivot = np.asarray(h_cfg['head'], dtype=float)
        h_pre_inv = np.linalg.inv(np.asarray(h_cfg['pre'], dtype=float))[:3, :3]
        h_world = np.asarray(h_cfg['world'], dtype=float)[:3, :3]

        # Layer gentle concert-soloist musical phrasing (delayed +0.08 s after upper chest to complete spinal wave)
        phrase_nod = np.zeros(n, dtype=float)
        phrase_tilt = np.zeros(n, dtype=float)
        if musical_intent is not None:
            phrase_nod = musical_intent.interp(musical_intent.head_nod_deg, times)
            phrase_tilt = musical_intent.interp(musical_intent.head_tilt_deg, times)
        elif torso is not None and hasattr(torso, '_curves'):
            tc = torso._curves()
            t_lag = times - 0.08
            ep_deg = np.degrees(np.interp(t_lag, tc['times'], tc['expr_pitch']))
            es_deg = np.degrees(np.interp(t_lag, tc['times'], tc['expr_side']))
            br = np.interp(t_lag, tc['times'], tc['breath'])
            phrase_nod = -0.38 * ep_deg + 0.45 * br
            phrase_tilt = 0.55 * es_deg

        # True human eye->head->hand coordination: eyes jump first via anticipatory LOOKAHEAD_S,
        # and the head follows the eyes by a gentle physiological delay (HEAD_YAW_LAG_S = 60 ms)
        # with zero-phase smoothing so the head ALWAYS trails the eyes yet STILL leads the hands!
        raw_yaw_head = np.interp(times - HEAD_YAW_LAG_S, times, raw_yaw) if n > 1 else raw_yaw
        raw_pitch_head = np.interp(times - HEAD_PITCH_LAG_S, times, raw_pitch) if n > 1 else raw_pitch
        des_h_yaw = np.clip(raw_yaw_head * HEAD_YAW_SHARE, -HEAD_YAW_LIMIT, HEAD_YAW_LIMIT)
        # Measure gaze pitch deviation relative to seated keyboard reference (-44 deg) so head_pitch
        # never saturates against HEAD_PITCH_MIN and breathes/nods freely across its full corridor!
        des_h_pitch = np.clip(
            HEAD_PITCH_BASE_DEG + (raw_pitch_head - HEAD_PITCH_REF_DEG) * HEAD_PITCH_SHARE + phrase_nod,
            HEAD_PITCH_MIN, HEAD_PITCH_MAX,
        )
        head_yaw = np.clip(_smooth_series(des_h_yaw, dt, HEAD_YAW_TAU_S, HEAD_YAW_MAX_DEG_S),
                           -HEAD_YAW_LIMIT, HEAD_YAW_LIMIT)
        head_pitch = np.clip(_smooth_series(des_h_pitch, dt, HEAD_TAU_S, HEAD_MAX_DEG_S),
                             HEAD_PITCH_MIN, HEAD_PITCH_MAX)
        des_h_roll = np.clip(-head_yaw * HEAD_ROLL_PER_YAW + phrase_tilt, -HEAD_ROLL_LIMIT, HEAD_ROLL_LIMIT)
        head_roll = np.clip(_smooth_series(des_h_roll, dt, HEAD_TAU_S, HEAD_MAX_DEG_S * 0.7),
                            -HEAD_ROLL_LIMIT, HEAD_ROLL_LIMIT)

        r_in_neck = (
            _axis_mat3_batch(up0, np.radians(head_yaw))
            @ _axis_mat3_batch(right0, np.radians(head_pitch))
            @ _axis_mat3_batch(fwd0, np.radians(head_roll))
        )
        head_q = _mat3_q_batch(h_pre_inv[None] @ r_in_neck @ h_world[None])
        # Exact world transform of head bone for eyeball VOR:
        # r_world_delta = rn @ r_in_neck @ rn^T => r_world_delta @ rn == rn @ r_in_neck
        rn_r = rn_all @ r_in_neck
        r_wd = rn_r @ np.swapaxes(rn_all, 1, 2)
        p_moved = np.einsum('nij,j->ni', rn_all, h_pivot) + t_neck[:, :3, 3]
        t_head[:, :3, :3] = rn_r
        t_head[:, :3, 3] = p_moved + np.einsum('nij,nj->ni', r_wd, t_neck[:, :3, 3] - p_moved)

    # 4. Binocular eyeball aim inside the moving head (automatic VOR + vergence)
    out = dict(gaze_target=target.astype(FLOAT))
    if head_q is not None:
        out['head_q'] = head_q

    eye_stats = {}
    rh_all = t_head[:, :3, :3]
    r_head = np.einsum('nij,j->ni', rh_all, right0)
    f_head = np.einsum('nij,j->ni', rh_all, fwd0)
    u_head = np.einsum('nij,j->ni', rh_all, up0)
    ep_mid = 0.5 * (EYE_PITCH_MIN + EYE_PITCH_MAX)
    ep_half = 0.5 * (EYE_PITCH_MAX - EYE_PITCH_MIN)

    for h in eye_sides:
        e_cfg = eyes_cfg[h]
        e_pivot = np.asarray(e_cfg['head'], dtype=float)
        e_pre_inv = np.linalg.inv(np.asarray(e_cfg['pre'], dtype=float))[:3, :3]
        e_world = np.asarray(e_cfg['world'], dtype=float)[:3, :3]

        p_eye = np.einsum('nij,j->ni', rh_all, e_pivot) + t_head[:, :3, 3]
        yaw_a, pitch_a = _aim_yaw_pitch_batch(p_eye, target, r_head, f_head, u_head)
        ey = EYE_YAW_LIMIT * np.tanh((yaw_a * EYE_YAW_SHARE) / EYE_YAW_LIMIT)
        raw_ep = EYE_PITCH_BASE_DEG + (pitch_a - EYE_PITCH_REF_DEG) * EYE_PITCH_SHARE
        ep = ep_mid + ep_half * np.tanh((raw_ep - ep_mid) / ep_half)

        ey = np.clip(_smooth_series(ey, dt, EYE_TAU_S, SACCADE_MAX_DEG_S), -EYE_YAW_LIMIT, EYE_YAW_LIMIT)
        ep = np.clip(_smooth_series(ep, dt, EYE_TAU_S, SACCADE_MAX_DEG_S), EYE_PITCH_MIN, EYE_PITCH_MAX)

        r_in_head = _axis_mat3_batch(up0, np.radians(ey)) @ _axis_mat3_batch(right0, np.radians(ep))
        eq = _mat3_q_batch(e_pre_inv[None] @ r_in_head @ e_world[None])
        out[f'{h}_eye_q'] = eq
        eye_stats[h] = dict(
            yaw_deg=[round(float(ey.min()), 1), round(float(ey.max()), 1)],
            pitch_deg=[round(float(ep.min()), 1), round(float(ep.max()), 1)],
        )

    # 5. Natural + semantic slow blinking & lyrical soft-lid (written to blink shape key in Blender)
    seed = int(round((times[-1] - times[0]) * 100)) + len(notes) * 31
    blink, blink_times, n_slow_blinks = _generate_blinks(
        times, gaze_speed, notes, seed=seed, musical_intent=musical_intent,
    )
    out['blink'] = blink

    dur_min = max(float(times[-1] - times[0]) / 60.0, 1e-3)
    out['report'] = dict(
        head_bone=eyes_cfg['head']['bone'] if has_head else None,
        eye_bones={h: eyes_cfg[h]['bone'] for h in eye_sides},
        blink_shape_key=eyes_cfg.get('blink_shape_key'),
        head_yaw_deg=[round(float(head_yaw.min()), 1), round(float(head_yaw.max()), 1)] if has_head else None,
        head_pitch_deg=[round(float(head_pitch.min()), 1), round(float(head_pitch.max()), 1)] if has_head else None,
        head_roll_deg=[round(float(head_roll.min()), 1), round(float(head_roll.max()), 1)] if has_head else None,
        eyes=eye_stats,
        blinks=int(len(blink_times)),
        slow_blinks=int(n_slow_blinks),
        soft_lid_max=round(float(musical_intent.interp(musical_intent.soft_lid, times).max()), 3) if musical_intent is not None else 0.0,
        blinks_per_min=round(float((len(blink_times) + n_slow_blinks) / dur_min), 1),
    )
    return out
