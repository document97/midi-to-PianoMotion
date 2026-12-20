"""Two-tier quick outer-key reach & flick gesture engine.

Captures two pianist outer-reach micro-mechanics:

1. **Tier 1 — Wide / Extreme Quick Flick-Reach**:
   Triggered when a hand quickly reaches out over a long distance (or into the extreme bass/treble
   register) for a short-duration outer note — predominantly with the little finger (digit 5) and
   less commonly with the ring finger (digit 4):
   - **Outward forearm-aligned palm slant**: instead of dragging the wrist all the way to the extreme
     key squared at 0 deg (stretching the arm and folding the wrist ulnarly), the palm turns smoothly
     outward along the forearm while digit 5 (or 4) extends to gain 2.5–4.5 cm of horizontal reach.
   - **C2 buoyant lift-off rebound**: light touch followed by a gentle upward wrist float (+14..24 mm)
     and soft wrist-led pitch release (-6..-10 deg) as the hand rebounds inward.
   - **Free-finger poise**: on digit-5 flicks, free inner fingers float in a soft cascade; on digit-4
     flicks, the free pinky (digit 5) lifts and curls slightly outward smoothly without popping.
   - **Coordinated waist + mild shoulder tilt**: exports smooth transient flick events to ``Torso`` so
     the waist and reaching shoulder assist the wide sweep without cyclic oscillation.

2. **Tier 2 — Wrist-Led Short-Time Micro-Reach**:
   Triggered on medium-distance quick outer reaches within comfortable wrist travel speed
   (5.5–13.5 cm excursion, short duration, predominantly digit 5, occasionally digit 4):
   - **Minimal upper-arm / zero torso disturbance**: torso and shoulders stay still; by combining
     modest outward palm turn (9–15 deg) with slight outer-finger extension, the wrist travels
     ~1.5–2.5 cm less laterally, reducing upper-arm and elbow excursion.
   - **Crisp micro-rebound**: gentle buoyant wrist lift (+6..11 mm) and light pitch release (-3..-5 deg)
     with C2 motion curves.
"""
from dataclasses import dataclass
import math

import numpy as np

from .kinematics import DIGITS, FLOAT


# ---------- Detection thresholds ----------
MICRO_MIN_DX = 0.055           # m (~2.5 white keys): minimum outward excursion for Tier-2 wrist micro-reach
WIDE_MIN_DX = 0.205            # m (~9 white keys): non-extreme outward leap threshold for Tier-1 wide flick
EXTREME_KEY_X = 0.325          # m (<= E2 / >= C6): outer register where quick reaches trigger Tier-1 rescue
MICRO_MAX_DT = 0.58            # s: short-time window (in or out) for Tier-2 wrist micro-reach
WIDE_MAX_DT = 0.72             # s: short-time window for Tier-1 wide flick
MICRO_MAX_DUR = 0.85           # s: short note hold ceiling for Tier-2
WIDE_MAX_DUR = 0.95            # s: short note hold ceiling for non-extreme Tier-1 (extreme bass/treble allows up to 1.85 s)
EXTREME_MAX_DUR = 1.85         # s: pedal-held extreme bass/treble strikes that still leap in/out quickly
HOME_WINDOW_S = 1.35           # s: neighbourhood window for computing the hand's local home register X

# ---------- Tier-1 (wide/extreme flick) kinematic amplitudes ----------
WIDE_YAW_MAX_DEG = 24.0        # deg outward palm slant along forearm (-side * deg)
WIDE_ROLL_RELEASE_DEG = 5.0    # deg subtle outward roll buoyancy on flick release
WIDE_LIFT_Z_M = 0.015          # m peak C2 wrist float on release rebound ("挑", velvety & non-jerky)
WIDE_APPROACH_Z_M = 0.005      # m light gliding approach clearance
WIDE_PITCH_APPROACH_DEG = -4.5 # deg gentle downward reach slant on approach
WIDE_PITCH_FLICK_DEG = -8.0    # deg soft wrist-led trailing droop on buoyant flick lift-off
WIDE_DIP_KEEP = 0.35           # keep only 35% of heavy arm-weight dip so the touch reads light ("轻")
WIDE_ELBOW_ARC_DEG = 12.5      # deg smooth outward elbow float on elbow_circle (whole-arm sweeping arc!)

# ---------- Tier-2 (Wrist-led micro-reach) kinematic amplitudes ----------
MICRO_YAW_MAX_DEG = 14.0       # deg modest outward palm turn (saves ~1.5-2.5 cm wrist & upper-arm travel)
MICRO_ROLL_RELEASE_DEG = 2.4   # deg gentle buoyant roll micro-release
MICRO_LIFT_Z_M = 0.006         # m subtle wrist micro-lift rebound (keeps upper arm & elbow calm!)
MICRO_APPROACH_Z_M = 0.002     # m tiny gliding clearance
MICRO_PITCH_APPROACH_DEG = -2.0
MICRO_PITCH_FLICK_DEG = -3.8
MICRO_DIP_KEEP = 0.60

# ---------- Finger articulation targets (deg: lateral, MCP lift, PIP, DIP) ----------
# Playing outer finger elongates gracefully to gain horizontal reach without clawing
REACH_PLAY_SHAPE = {
    5: np.array([0., -13., 15., 12.], dtype=FLOAT),
    4: np.array([0., -14., 16., 13.], dtype=FLOAT),
}
# Free-finger poise during digit-5 flick (soft cascade, never rigid/flat)
FLICK5_FREE = {
    1: np.array([0., -3., 10., 12.], dtype=FLOAT),
    2: np.array([0., -15., 20., 15.], dtype=FLOAT),
    3: np.array([0., -19., 24., 17.], dtype=FLOAT),
    4: np.array([0., -16., 22., 16.], dtype=FLOAT),
}
# Free-finger poise when digit 4 reaches out to strike an outer key:
# digit 5 floats delicately lifted & subtly splayed outward with a soft tip curve; 1-3 stay airy & poised.
ORCHID4_FREE = {
    1: np.array([0., -5., 12., 14.], dtype=FLOAT),
    2: np.array([0., -13., 19., 15.], dtype=FLOAT),
    3: np.array([0., -14., 21., 16.], dtype=FLOAT),
    5: np.array([10., -2., 20., 15.], dtype=FLOAT),   # lateral sign adjusted per hand in free_finger_blend()
}


@dataclass(frozen=True)
class QuickReach:
    hand: str
    note_id: int
    digit: int              # 5 (common) or 4 (less common, triggers orchid-hand nuance)
    tier: int               # 1 = wide/extreme outer flick, 2 = wrist-led micro-reach
    strength: float         # continuous 0..1 intensity
    onset: float
    touch: float
    release: float
    key_x: float
    home_x: float
    out_dx: float           # positive m outward from local home register
    extreme: bool           # True when rescuing extreme bass/treble register
    chord_size: int


def _ease5(x):
    x = np.clip(x, 0., 1.)
    return x * x * x * (10. + x * (-15. + 6. * x))


def _bell_asym(t, t_peak, tau_rise, tau_fall):
    """C-infinity smooth asymmetric Gaussian bell peaking at 1.0 at ``t_peak``."""
    dt = t - t_peak
    sigma = np.where(dt < 0., tau_rise, tau_fall)
    return np.exp(-0.5 * (dt / np.maximum(sigma, 1e-4)) ** 2)


def _key_x(regions, pitch):
    return float(regions.centre(int(pitch))[0])


def detect_quick_reaches(notes, solvers, rig):
    """Detect Tier-1 (wide/extreme outer flick) and Tier-2 (wrist-led micro-reach) events per hand from planned notes.

    Only triggers on genuinely short-time outward reaches led by digit 5 (primary) or digit 4 (secondary),
    suppressing stationary repetitive ostinatos and dense block chords so calm middle-register playing stays
    completely undisturbed.
    """
    out = {'L': [], 'R': []}
    ref_x = {}
    if rig.data.get('torso') and rig.data['torso'].get('reference'):
        ref_x = {h: float(rig.data['torso']['reference'][h][0][3]) for h in 'LR'}
    else:
        ref_x = {h: float(rig.neutral_wrist[h][0]) for h in 'LR'}

    for h in 'LR':
        side = -1.0 if h == 'L' else 1.0
        regions = solvers[h].regions
        mine = sorted((n for n in notes.values() if n.hand == h), key=lambda n: (n.onset, n.pitch))
        if not mine:
            continue

        # Cluster simultaneous notes (within 30 ms) so we understand chord context cleanly
        clusters = []
        for n in mine:
            if clusters and abs(n.onset - clusters[-1][0].onset) < 0.030:
                clusters[-1].append(n)
            else:
                clusters.append([n])

        c_times = np.array([c[0].onset for c in clusters], dtype=float)
        c_mid_x = np.array([float(np.mean([_key_x(regions, n.pitch) for n in c])) for c in clusters], dtype=float)

        events = []
        for idx, cl in enumerate(clusters):
            # Outermost note of this cluster (lowest pitch for L, highest for R)
            outer = min(cl, key=lambda n: n.pitch) if h == 'L' else max(cl, key=lambda n: n.pitch)
            if outer.digit not in (4, 5):
                continue
            # Dense 3+ note block chords are weight chords, not nimble flick/micro-reaches
            if len(cl) >= 3:
                continue

            t_on = float(outer.onset)
            t_touch = float(outer.touch)
            t_rel = float(outer.release)
            dur = max(0., t_rel - t_on)
            kx = _key_x(regions, outer.pitch)
            extreme = (side * kx) >= EXTREME_KEY_X

            # Compute local home register X from surrounding clusters (excluding this cluster)
            near = (np.abs(c_times - t_on) <= HOME_WINDOW_S)
            near[idx] = False
            if np.any(near):
                w = np.exp(-0.5 * ((c_times[near] - t_on) / 0.55) ** 2)
                home_x = float(np.sum(c_mid_x[near] * w) / max(float(np.sum(w)), 1e-6))
            else:
                home_x = ref_x[h]

            dt_in = (t_on - float(c_times[idx - 1])) if idx > 0 else 9.9
            dt_out = (float(c_times[idx + 1]) - t_on) if idx + 1 < len(clusters) else 9.9
            dx_in = side * (kx - float(c_mid_x[idx - 1])) if idx > 0 else side * (kx - home_x)
            dx_out = side * (kx - float(c_mid_x[idx + 1])) if idx + 1 < len(clusters) else 0.
            out_dx = side * (kx - home_x)

            # Effective outward leap combines excursion from home AND immediate jump-in/jump-out
            leap_dx = max(out_dx, 0.85 * dx_in)
            if leap_dx < MICRO_MIN_DX and not (extreme and max(out_dx, dx_in) >= 0.035):
                continue

            # Reject sustained stationary passages sitting on the same outer key (must actually leap in OR out!)
            if max(dx_in, dx_out) < 0.038 and not extreme:
                continue

            # For 2-note chords (e.g. an extreme bass octave F1+F2 or treble E6+E7), only treat as Tier-1
            # flick-rescue when genuinely extreme or a wide leap; Tier-2 micro-reach is strictly single-note
            # (or octave-free outer melody).
            if len(cl) == 2:
                if not (extreme or leap_dx >= WIDE_MIN_DX):
                    continue

            # Arm reach ratio from neutral shoulder for extreme classification
            arm = rig.arms[h]
            sh_ref = np.array(rig.data['torso']['reference'][h])[:3, 3] if rig.data.get('torso') else rig.neutral_wrist[h]
            est_wrist = np.array([kx - side * 0.045, rig.neutral_wrist[h][1], rig.neutral_wrist[h][2]], dtype=float)
            reach_r = float(np.linalg.norm(est_wrist - sh_ref)) / max(arm.l1 + arm.l2, 1e-4)

            is_quick_wide = (min(dt_in, dt_out) <= WIDE_MAX_DT) or (dx_in >= WIDE_MIN_DX and dt_in <= 1.1)
            # Suppress flicks when the hand is already camping in a sustained outer-register phrase/ostinato:
            # count nearby clusters within +-0.90 s that also sit in the same outer zone (not a one-shot leap!).
            outer_camp_cnt = 0
            if extreme:
                near_ext = (np.abs(c_times - t_on) <= 0.90)
                near_ext[idx] = False
                outer_camp_cnt = int(np.sum((side * c_mid_x[near_ext]) >= (EXTREME_KEY_X - 0.045)))
            # Require a genuine departure from the hand's local home register (not rapid treble/bass ostinatos)
            genuine_ext_leap = (out_dx >= 0.075) and (outer_camp_cnt < 2)
            is_tier1 = False
            if extreme and genuine_ext_leap and (dur <= EXTREME_MAX_DUR) and (min(dt_in, dt_out) <= 0.85 or max(dx_in, dx_out) >= 0.14):
                is_tier1 = True
            elif leap_dx >= WIDE_MIN_DX and out_dx >= 0.11 and is_quick_wide and dur <= WIDE_MAX_DUR:
                is_tier1 = True
            elif reach_r >= 0.94 and genuine_ext_leap and dur <= EXTREME_MAX_DUR:
                is_tier1 = True

            if is_tier1:
                # Continuous strength in [0.45, 1.0] scaling smoothly with distance & extremity
                s_dist = float(np.clip((leap_dx - 0.08) / 0.14, 0., 1.))
                s_ext = float(np.clip((side * kx - 0.30) / 0.22, 0., 1.))
                s_rch = float(np.clip((reach_r - 0.84) / 0.16, 0., 1.))
                strength = float(np.clip(0.45 + 0.55 * max(s_dist, s_ext, s_rch), 0.45, 1.0))
                # Ring finger (4) naturally happens slightly less often and with slightly gentler amplitude than 5
                if outer.digit == 4:
                    strength *= 0.88
                events.append(QuickReach(
                    hand=h, note_id=outer.id, digit=outer.digit, tier=1, strength=strength,
                    onset=t_on, touch=t_touch, release=t_rel, key_x=kx, home_x=home_x,
                    out_dx=float(max(out_dx, leap_dx)), extreme=bool(extreme or reach_r >= 0.90),
                    chord_size=len(cl),
                ))
            elif len(cl) == 1 and out_dx >= MICRO_MIN_DX and outer_camp_cnt < 2 and min(dt_in, dt_out) <= MICRO_MAX_DT and dur <= MICRO_MAX_DUR:
                # Tier 2: Common wrist-led short-time micro-reach (less upper arm, nimble wrist+pinky)
                # Require genuine outward-and-back or leap-in motion (not a steady scale walking outward)
                if max(dx_in, dx_out) < 0.048:
                    continue
                s_dist = float(np.clip((leap_dx - MICRO_MIN_DX) / (WIDE_MIN_DX - MICRO_MIN_DX), 0., 1.))
                s_spd = float(np.clip(1.0 - min(dt_in, dt_out) / MICRO_MAX_DT, 0., 1.))
                strength = float(np.clip(0.40 + 0.45 * s_dist + 0.15 * s_spd, 0.38, 0.95))
                if outer.digit == 4:
                    strength *= 0.82
                events.append(QuickReach(
                    hand=h, note_id=outer.id, digit=outer.digit, tier=2, strength=strength,
                    onset=t_on, touch=t_touch, release=t_rel, key_x=kx, home_x=home_x,
                    out_dx=float(max(out_dx, leap_dx)), extreme=False, chord_size=1,
                ))

        # Suppress rapid-fire overlapping Tier-1 flicks within 0.55 s (Tier-2 within 0.25 s) so arms flow smoothly
        filtered = []
        for ev in events:
            min_gap = 0.55 if ev.tier == 1 else 0.25
            if filtered and ev.onset - filtered[-1].onset < min_gap:
                if ev.tier < filtered[-1].tier or (ev.tier == filtered[-1].tier and ev.strength > filtered[-1].strength):
                    filtered[-1] = ev
            else:
                filtered.append(ev)
        out[h] = filtered
    return out


def elbow_flick_arc(times, events, hand):
    """Coordinated whole-arm elbow swing offset (rad on ``arm.elbow_circle``) for Tier-1 outer-flick gestures.

    Remember ``elbow_circle``'s horizontal ``q`` axis points toward world ``-X`` (left) on BOTH hands:
    so ``-side * deg`` floats the elbow smoothly OUTWARD (``-X`` for L, ``+X`` for R) and slightly buoyant
    across a broad C2 bell (``tau_rise=0.18 s, tau_fall=0.28 s``) — turning Tier-1 flicks into a
    unified upper-arm + elbow + forearm + wrist sweep instead of a wrist-only twitch.
    Strictly 0.0 for Tier-2 wrist-led micro-reaches so the upper arm stays calm & quiet!
    """
    times = np.asarray(times, dtype=float)
    out = np.zeros(len(times), dtype=float)
    if not events or len(times) < 2:
        return out
    side = -1.0 if hand == 'L' else 1.0
    max_rad = math.radians(WIDE_ELBOW_ARC_DEG)
    for ev in events:
        if ev.tier != 1:
            continue
        t_peak = float(ev.release) + 0.04
        bell = _bell_asym(times, t_peak, 0.18, 0.28) * float(ev.strength)
        out = np.maximum(out, bell)
    # Soft-cap combined overlapping arcs smoothly and orient outward (-side)
    return (-side * max_rad * np.tanh(out)).astype(float)


def anchor_yaw_bias(anchors, quick_reaches, notes):
    """Return ``{id(anchor): (dyaw_deg, droll_deg, x_inward_m)}`` for quick-reach anchors.

    Biases the initial anchor orientation outward along the forearm (-side * dyaw) so the LM settle
    places the wrist 1.5–4.0 cm further INWARD while digit 5 (or 4) extends cleanly to the key:
    - Tier 1 (outer flick): saves 2.5–4.5 cm of arm reach and straightens the wrist on extreme bass/treble keys;
    - Tier 2 (micro-reach): saves 1.5–2.5 cm of lateral wrist travel so the upper arm moves noticeably less!
    """
    by_note = {ev.note_id: ev for hs in quick_reaches.values() for ev in hs}
    out = {}
    for a in anchors:
        matched = [by_note[k] for k in a.incoming if k in by_note]
        if not matched:
            continue
        ev = min(matched, key=lambda e: (e.tier, -e.strength))
        side = -1.0 if a.hand == 'L' else 1.0
        # World yaw convention: -yaw turns +Y toward +X (right), +yaw turns +Y toward -X (left)
        if ev.tier == 1:
            dyaw = -side * (WIDE_YAW_MAX_DEG * ev.strength)
            droll = side * (2.5 * ev.strength)
            x_inward = -side * (0.032 * ev.strength)
        else:
            dyaw = -side * (MICRO_YAW_MAX_DEG * ev.strength)
            droll = side * (1.2 * ev.strength)
            x_inward = -side * (0.018 * ev.strength)
        out[id(a)] = (float(dyaw), float(droll), float(x_inward))
    return out


def flick_note_ids(quick_reaches):
    """Map ``{note_id: dip_keep_share}`` so ``WristPath.set_accents`` lightens arm-weight dip on flick notes."""
    out = {}
    for hs in quick_reaches.values():
        for ev in hs:
            out[ev.note_id] = WIDE_DIP_KEEP if ev.tier == 1 else MICRO_DIP_KEEP
    return out


def torso_flick_events(quick_reaches):
    """Export Tier-1 wide/extreme outer reaches for Torso's waist and mild shoulder-tilt assist.

    Returns array (M, 5): ``(onset, release, side(-1/+1), strength, key_x)`` — strictly Tier-1 only
    so Tier-2 wrist micro-reaches NEVER disturb the shoulders or torso!
    """
    rows = []
    for h in 'LR':
        side = -1.0 if h == 'L' else 1.0
        for ev in quick_reaches.get(h, ()):
            if ev.tier == 1:
                rows.append((ev.onset, ev.release, side, ev.strength, ev.key_x))
    if not rows:
        return np.zeros((0, 5), dtype=float)
    return np.asarray(rows, dtype=float)


def build_wrist_flick_curves(times, events, hand, notes_hand):
    """Build C2-smooth per-frame wrist Z float, palm-pitch flick, and roll-buoyancy curves for one hand.

    Strictly zero while ANY finger of this hand is pressing a key (``touch .. release``) for Z and roll,
    so key-contact precision (0 mm pad error) is NEVER degraded; the buoyant "挑" rebound blooms right at
    lift-off and glides smoothly through the free recovery window!
    """
    times = np.asarray(times, dtype=float)
    n = len(times)
    dz = np.zeros(n, dtype=float)
    dpitch = np.zeros(n, dtype=float)
    droll = np.zeros(n, dtype=float)
    if not events or n < 2:
        return dz, dpitch, droll

    side = -1.0 if hand == 'L' else 1.0
    # Compute smooth free-hand mask (0 while any key is pressed, ramping cleanly over 35 ms at edges)
    free_mask = np.ones(n, dtype=float)
    for note in notes_hand.values():
        t0 = float(note.touch)
        t1 = float(note.release)
        inside = (times >= t0) & (times <= t1)
        free_mask[inside] = 0.0
        pre = (times >= t0 - 0.035) & (times < t0)
        if np.any(pre):
            free_mask[pre] = np.minimum(free_mask[pre], 1.0 - _ease5((times[pre] - (t0 - 0.035)) / 0.035))
        post = (times > t1) & (times <= t1 + 0.035)
        if np.any(post):
            free_mask[post] = np.minimum(free_mask[post], _ease5((times[post] - t1) / 0.035))

    for ev in events:
        s = float(ev.strength)
        if ev.tier == 1:
            z_app, z_reb = WIDE_APPROACH_Z_M * s, WIDE_LIFT_Z_M * s
            p_app, p_reb = WIDE_PITCH_APPROACH_DEG * s, WIDE_PITCH_FLICK_DEG * s
            r_reb = side * WIDE_ROLL_RELEASE_DEG * s
            t_app_peak = ev.touch - 0.10
            t_reb_peak = ev.release + 0.12
            b_app = _bell_asym(times, t_app_peak, 0.095, 0.065)
            b_reb = _bell_asym(times, t_reb_peak, 0.085, 0.175)
        else:
            z_app, z_reb = MICRO_APPROACH_Z_M * s, MICRO_LIFT_Z_M * s
            p_app, p_reb = MICRO_PITCH_APPROACH_DEG * s, MICRO_PITCH_FLICK_DEG * s
            r_reb = side * MICRO_ROLL_RELEASE_DEG * s
            t_app_peak = ev.touch - 0.075
            t_reb_peak = ev.release + 0.090
            b_app = _bell_asym(times, t_app_peak, 0.065, 0.048)
            b_reb = _bell_asym(times, t_reb_peak, 0.065, 0.125)

        dz = np.maximum(dz, z_app * b_app + z_reb * b_reb)
        # Pitch flick: gentle downward slant into reach, buoyant trailing droop on release lift-off
        dp_ev = p_app * b_app + p_reb * b_reb
        dpitch = np.where(np.abs(dp_ev) > np.abs(dpitch), dp_ev, dpitch)
        dr_ev = r_reb * b_reb
        droll = np.where(np.abs(dr_ev) > np.abs(droll), dr_ev, droll)

    # Zero Z/roll/pitch perturbation strictly during active key press so contacts remain 0.0 mm exact
    dz *= free_mask
    dpitch *= free_mask
    droll *= free_mask
    return dz.astype(FLOAT), dpitch.astype(FLOAT), droll.astype(FLOAT)


def apply_flick_finger_nuance(t, hand, values, riding_digits, events, rig):
    """Apply subtle, C2-smooth reach extension and free-finger poise around quick outer reaches.

    Never modifies a finger currently riding a key (``d in riding_digits``), preserving exact 0 mm contacts!
    Returns updated ``values`` dict (or original dict when no quick-reach window is active at ``t``).
    """
    if not events:
        return values

    # Find strongest active quick-reach window around ``t`` (fast linear scan; typically <= 40 events/hand)
    best_ev, best_w = None, 0.0
    for ev in events:
        t0 = ev.touch - (0.16 if ev.tier == 1 else 0.11)
        t1 = ev.release + (0.26 if ev.tier == 1 else 0.18)
        if t < t0 or t > t1:
            continue
        if t < ev.touch:
            w = float(_ease5((t - t0) / max(ev.touch - t0, 1e-4)))
        elif t <= ev.release:
            w = 1.0
        else:
            w = float(1.0 - _ease5((t - ev.release) / max(t1 - ev.release, 1e-4)))
        eff = w * ev.strength
        if eff > best_w:
            best_w = eff
            best_ev = ev

    if best_ev is None or best_w < 1e-3:
        return values

    out = dict(values)
    fingers = rig.fingers[hand]
    wsign = rig.web_sign(hand)
    # Tier 1 gets fuller expressiveness; Tier 2 stays lighter & crisper
    scale = 0.72 if best_ev.tier == 1 else 0.45
    blend = float(np.clip(best_w * scale, 0., 0.80))

    if best_ev.digit == 4:
        # Ring-finger flick -> gentle poise on free pinky (digit 5) and inner fingers
        for d, target in ORCHID4_FREE.items():
            if d in riding_digits:
                continue
            tgt = target.copy()
            if d == 5:
                # Outward splay of pinky away from ring finger using rig's own lateral sign convention
                side_s = 1.0 if hand == 'R' else -1.0
                tgt[0] = -side_s * float(wsign[5]) * 10.0 * (1.0 if best_ev.tier == 1 else 0.65)
                # Slightly stronger blend on the signature floating pinky
                b_d = float(np.clip(best_w * (0.85 if best_ev.tier == 1 else 0.52), 0., 0.88))
            else:
                b_d = blend * 0.65
            v_new = out[d] * (1. - b_d) + tgt * b_d
            out[d] = np.clip(v_new, fingers[d].lower, fingers[d].upper).astype(FLOAT)
    elif best_ev.digit == 5:
        # Pinky flick -> soft airy cascade on free inner fingers (1..4)
        for d, target in FLICK5_FREE.items():
            if d in riding_digits:
                continue
            b_d = blend * (0.55 if d in (3, 4) else 0.40)
            v_new = out[d] * (1. - b_d) + target * b_d
            out[d] = np.clip(v_new, fingers[d].lower, fingers[d].upper).astype(FLOAT)

    # Also softly lengthen the playing outer finger (5 or 4) during its free approach/lift-off trailing phase
    if best_ev.digit not in riding_digits and best_ev.digit in REACH_PLAY_SHAPE:
        d = best_ev.digit
        b_p = float(np.clip(best_w * (0.45 if best_ev.tier == 1 else 0.30), 0., 0.50))
        tgt = REACH_PLAY_SHAPE[d].copy()
        tgt[0] = out[d][0]   # keep Spacing / Stroke lateral aim untouched
        v_new = out[d] * (1. - b_p) + tgt * b_p
        out[d] = np.clip(v_new, fingers[d].lower, fingers[d].upper).astype(FLOAT)

    return out
