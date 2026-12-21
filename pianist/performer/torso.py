"""Full-body pianist performance engine: multi-segment flexible spine, reach-urgency ergonomic lean & ribcage yaw,
reluctant bench slide, anatomical scapulohumeral clavicle coupling, and musical phrasing/breathing/spinal-wave motion.

Style presets (``PIANOMOTION_BODY_STYLE``):
  - ``soloist`` (default): graceful, restrained concert soloist phrasing (4-6 deg forte immersion, ±3-4 deg sway,
    subtle breathing, relaxed shoulder drops, and reluctant seat shifts only on sustained extreme reaches).
  - ``expressive``: wider dynamic phrasing (6-8.5 deg immersion, ±5-6 deg sway).
  - ``calm``: minimal academic phrasing (±1.5-2 deg sway), primarily ergonomic support.
"""
import math
import os

import numpy as np

from .kinematics import FLOAT, axis_matrix, mat3_q
from . import torso_fast as _TF

FAST_TORSO = os.environ.get('PIANOMOTION_FAST_TORSO', '1') != '0'

# ---------- Style preset selection ----------
BODY_STYLE = os.environ.get('PIANOMOTION_BODY_STYLE', 'soloist').strip().lower()
_STYLE_CFG = {
    'calm': dict(
        forward_max=1.8, sway_lat_deg=0.0, sway_yaw_deg=0.0,
        chord_dip_deg=0.4, breath_deg=0.35, wave_lag=0.06,
    ),
    'soloist': dict(
        forward_max=3.0, sway_lat_deg=0.0, sway_yaw_deg=0.0,
        chord_dip_deg=0.65, breath_deg=0.45, wave_lag=0.08,
    ),
    'expressive': dict(
        forward_max=5.0, sway_lat_deg=0.0, sway_yaw_deg=0.0,
        chord_dip_deg=1.1, breath_deg=0.65, wave_lag=0.10,
    ),
}
STYLE = _STYLE_CFG.get(BODY_STYLE, _STYLE_CFG['soloist'])

# ---------- Waist-first vs legacy slide fallback ----------
# Real pianists keep their sit-bones planted on the bench and absorb high/low register reaches with
# lumbar/waist lateral lean, organic mild shoulder tilt, thoracic ribcage yaw, and clavicle protraction;
# bench sliding is reserved strictly as a last resort for sustained extreme-register overflow.
WAIST_FIRST = os.environ.get('PIANOMOTION_WAIST_FIRST', '1') != '0'

# ---------- Base posture & reach geometry ----------
FORWARD_LEAN_DEGREES = 3.0      # poised neutral upright-forward seated posture
REACH_EASY, REACH_FULL = .82, .96
LEAN_SHIFT = .116               # m max combined ergonomic lateral displacement (calm mid-register, full outer reach)
WAIST_TRANS_MAX = .072 if WAIST_FIRST else .046          # m max pure waist S-curve horizontal translation
WAIST_SCURVE_LIMIT_DEG = 20.5 if WAIST_FIRST else 16.0   # deg max lower-lumbar S-curve bend (counter-leveled by upper chest)
SHOULDER_TILT_LIMIT_DEG = 6.8 if WAIST_FIRST else 5.2    # deg soft ceiling on organic mild shoulder-line tilt
LEAN_LIMIT_DEGREES = 12.5       # legacy compat alias (used only on single-bone fallback spines)
LEAN_NEAR = .190                # m deadband around neutral shoulder x (scaled with rig arm length in _curves)
LEAN_GAIN = .72                 # progressive ergonomic lateral follow gain past deadband
LEAN_TAU, LEAN_RATE, LEAN_STEP = .92, .050, .05   # s, m/s, s: steady phrase-level commitment (zero cyclic rowing)
TURN_DEGREES = 4.5 if WAIST_FIRST else 3.2               # deg calm ergonomic ribcage yaw toward active outer register
CROSS_YAW_DEGREES = 5.5 if WAIST_FIRST else 4.5          # deg clockwise chest turn when L crosses right of center
YAW_UNWIND_REACH = .90                                   # reach ratio above which chest yaw unwinds to preserve far-shoulder reach
HEAD_STEADY = .85               # fraction of spine side-lean & yaw counter-compensated by the neck

# ---------- Grounded hip/seat shift (high bench friction, last-resort only) ----------
# Sit-bones stay planted across normal & outer-register passages; waist S-curve + natural shoulder tilt +
# thoracic yaw + clavicle protraction absorb lateral reaches first. Bench slide only triggers on sustained
# extreme overflow that exceeds full upper-body lateral reach.
SLIDE_SHARE = .30               # max slide share of hip spacing (capped at SLIDE_MAX_CAP)
SLIDE_MAX_CAP = .020 if WAIST_FIRST else .044            # m hard cap on bench shift (<= 2.0 cm subtle weight shift in waist-first mode)
SLIDE_TRIGGER_REACH = .955 if WAIST_FIRST else .88       # reach ratio above which long sustained outer sections unlock a calm seat shift
SLIDE_SHIFT_THRESHOLD = .080 if WAIST_FIRST else .028    # m sustained lateral shift desire before hips consider a calm shift
SLIDE_CORRIDOR_MARGIN = (WAIST_TRANS_MAX + 0.020) if WAIST_FIRST else 0.032  # m lateral reach absorbed by waist+tilt before corridor forces hip slide
SLIDE_SECONDS = 3.5             # s macro-section Gaussian window: brief bass/treble leaps NEVER yank the hips!
SLIDE_AHEAD, SLIDE_BACK = 1.8, 5.0
SLIDE_DEADBAND = .016 if WAIST_FIRST else .028
SLIDE_HYST = .008 if WAIST_FIRST else .012
SLIDE_DWELL = 20.0 if WAIST_FIRST else 9.0
SLIDE_TAU = 1.15
SLIDE_GRID = .010
SLIDE_STEP = .05
SEAT_YIELD_TAU, SEAT_YIELD_RATE = .90, .022
SEAT_YIELD_STEP = .04

# ---------- Anatomical scapulohumeral clavicle limits ----------
# Clavicles remain anchored in normal play; protraction engages smoothly on extreme reaches, crosses, and outer flicks.
SHOULDER_FORWARD, SHOULDER_UP = .080, .012       # used by reach_window (planner compatibility)
COLLAR_PROTRACT_MAX_DEG = 7.8   # deg max forward protraction (engages strictly at extreme reaches >0.87 / crosses)
COLLAR_ELEV_MAX_DEG = 1.8       # deg max upward elevation
COLLAR_DROP_MAX_DEG = 1.5       # deg max relaxed downward drop (accent arm-weight transfer)
COLLAR_TAU = .34                # s smooth response
COLLAR_MAX_DEG_S = 18.0         # deg/s rate cap (graceful, non-jittery shoulders)

# Legacy compat constant (unused by default full-body engine; kept in case external callers import it)
BODY_STILL = float(os.environ.get('PIANOMOTION_BODY_STILL', '0'))
BODY_STILL_SCALE = 1.0


def _gauss_time(values, step, tau):
    """Zero-phase Gaussian smoothing over a uniform series with linear end extrapolation."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or tau <= step * 0.25:
        return values.copy()
    r = max(1, min(len(values) - 1, int(round(tau / step * 2.2))))
    k = np.arange(-r, r + 1) * step
    w = np.exp(-.5 * (k / tau) ** 2)
    w /= w.sum()
    pad = np.concatenate([values[0] + (values[0] - values[1]) * np.arange(r, 0, -1), values,
                          values[-1] + (values[-1] - values[-2]) * np.arange(1, r + 1)])
    return np.convolve(pad, w, mode='valid')


def _rate_limit(values, step, max_rate):
    out = np.array(values, dtype=float, copy=True)
    lim = max_rate * step
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        if abs(d) > lim:
            out[i] = out[i - 1] + math.copysign(lim, d)
    return out


def _about(point, rotation):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = point - rotation @ point
    return m


def _half(rotation, share):
    """``share`` of a 3x3 rotation about its axis."""
    axis = np.array([rotation[2, 1] - rotation[1, 2],
                     rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]], dtype=float)
    n = float(np.linalg.norm(axis))
    angle = math.atan2(0.5 * n, (float(np.trace(rotation)) - 1.0) * 0.5)
    if angle < 1e-9 or n < 1e-12:
        return np.eye(3)
    return axis_matrix(axis / n, angle * share).astype(float)


def _spine_weights(n, mode):
    """Anatomically distributed per-segment shares along an n-bone spine (lowest/lumbar first)."""
    if n <= 1:
        return np.array([1.0], dtype=float)
    if mode == 'side':
        # Waist initiates side lean; keeps shoulder line level while carrying chest over smoothly
        w = np.arange(n, 0., -1.)
    elif mode == 'yaw':
        # Thoracic ribcage carries ~75% of axial rotation; lumbar spine barely twists
        w = np.linspace(0.45, 1.35, n)
    elif mode == 'pitch':
        # Smooth forward curve distributed across lumbar -> mid -> upper thoracic
        w = np.linspace(1.15, 0.85, n)
    elif mode == 'breath':
        # Thoracic breathing concentrates in the upper ribcage (zero lumbar wobble)
        w = np.linspace(0.0, 1.0, n) ** 1.5
        if w.sum() <= 1e-9:
            w = np.ones(n)
    else:
        w = np.ones(n)
    return w / w.sum()


def _scurve_side_weights(n):
    """Zero-net-tilt lateral S-curve weights across an n-bone spine (lumbar/waist bends +theta, upper chest
    counter-bends -theta so the shoulder line translates horizontally with 0 deg tilt)."""
    if n <= 1:
        return np.array([1.0], dtype=float)
    if n == 2:
        return np.array([1.0, -1.0], dtype=float)
    if n == 3:
        # Lumbar initiates lateral shift (+1.0), mid-waist glides (+0.10), upper thoracic counter-levels (-1.10).
        return np.array([1.0, 0.10, -1.10], dtype=float)
    w = np.linspace(1.0, -1.0, n)
    w -= w.mean()
    w /= max(abs(w[0]), 1e-6)
    return w


def spine_transforms(shift, turn, heads, top, height, offset=(0., 0., 0.), sway=0.,
                     per_bone_pitch=None, per_bone_side=None, per_bone_yaw=None, tilt_rad=None):
    """Cumulative world transforms of the spine bones (lowest/waist first).

    Explicitly separates the two shoulder states across the waist + thoracic chain:
    - **Horizontal translation**: ``shift`` (m) drives an anatomical waist S-curve (lower lumbar
      bends laterally while upper thoracic counter-levels so net shoulder-line roll stays ~0 deg), cooperating
      with pelvis/hip ``offset[0]`` translation on the bench.
    - **Mild shoulder tilt**: ``tilt_rad`` (rad, + right shoulder slightly lower) adds a clean,
      bounded gentle tilt (<= SHOULDER_TILT_LIMIT_DEG) distributed smoothly from waist up to chest.
    When ``tilt_rad is None`` (legacy/reach_window calls), ``shift`` smoothly splits into waist S-curve
    translation first (up to WAIST_TRANS_MAX) and mild shoulder tilt for any remaining lateral reach.
    """
    heads = np.asarray(heads, float)
    n = len(heads)
    side_shares = _spine_weights(n, 'side')
    yaw_shares = _spine_weights(n, 'yaw')
    pitch_shares = _spine_weights(n, 'pitch')
    rise = np.maximum(top[2] - heads[:, 2], 1e-4)

    if n >= 2:
        sc_w = _scurve_side_weights(n)
        h_eff = max(float(np.sum(sc_w * rise)), 0.05)
        sc_lim = math.radians(WAIST_SCURVE_LIMIT_DEG)
        tilt_lim = math.radians(SHOULDER_TILT_LIMIT_DEG)
        tilt_arm = max(float(np.sum(side_shares * rise)), 0.05)
        if tilt_rad is None:
            # Auto-decompose shift into pure level waist S-curve translation + bounded mild tilt
            trans_x = float(np.clip(shift, -WAIST_TRANS_MAX, WAIST_TRANS_MAX))
            rem_x = float(shift) - trans_x
            theta_sc = sc_lim * math.tanh((trans_x / h_eff) / max(sc_lim, 1e-6))
            theta_tilt = tilt_lim * math.tanh((rem_x / tilt_arm) / max(tilt_lim, 1e-6))
        else:
            theta_sc = sc_lim * math.tanh((float(shift) / h_eff) / max(sc_lim, 1e-6))
            theta_tilt = tilt_lim * math.tanh(float(tilt_rad) / max(tilt_lim, 1e-6))
        base_side_per_bone = theta_sc * sc_w + theta_tilt * side_shares
    else:
        limit = math.radians(LEAN_LIMIT_DEGREES)
        base_ang = limit * math.tanh(math.asin(float(np.clip(shift / max(.05, height), -1., 1.))) / max(limit, 1e-6))
        if tilt_rad is not None:
            base_ang = float(np.clip(base_ang + float(tilt_rad), -limit, limit))
        base_side_per_bone = np.array([base_ang], dtype=float)

    # Neutral forward lean + intro/outro sway (sway > 0 = back, < 0 = forward; world +X rotation pitches forward when negative)
    base_pitch_rad = math.radians(-FORWARD_LEAN_DEGREES + sway)

    t = np.eye(4)
    t[:3, 3] = offset
    out = []
    for i, head in enumerate(heads):
        here = (t @ np.r_[head, 1.])[:3]
        p_ang = base_pitch_rad * pitch_shares[i]
        if per_bone_pitch is not None:
            p_ang -= float(per_bone_pitch[i])   # positive expressive forward immersion -> negative world X rotation
        s_ang = float(base_side_per_bone[i])
        if per_bone_side is not None:
            s_ang += float(per_bone_side[i])
        y_ang = turn * yaw_shares[i]
        if per_bone_yaw is not None:
            y_ang += float(per_bone_yaw[i])
        r = (axis_matrix((0., 1., 0.), s_ang).astype(float)
             @ axis_matrix((0., 0., 1.), y_ang).astype(float)
             @ axis_matrix((1., 0., 0.), p_ang).astype(float))
        t = _about(here, r) @ t
        out.append(t)
    return out


def slide_max(torso):
    """m the seat may slide along the bench: bounded by SLIDE_MAX_CAP and SLIDE_SHARE of hip spacing."""
    hips = (torso or {}).get('hips')
    if not hips:
        return 0.
    return min(SLIDE_MAX_CAP, SLIDE_SHARE * float(np.linalg.norm(np.subtract(hips[0], hips[1]))))


def reach_window(solver, torso, relaxed):
    """(lowest, highest) key x the hand reaches within REACH_FULL of its arm from the standard seat,
    accounting for hip-coupled full-body translation, waist S-curve + mild shoulder tilt, and outward
    flick (digit 5/4 outward-yawed) reach on the extreme bass and treble ends."""
    from .posture import standard_shoulder
    arm, wrist = solver.arm, np.asarray(solver.rig.neutral_wrist[solver.hand], FLOAT)
    length = arm.l1 + arm.l2
    shoulder = standard_shoulder(solver)
    ahead = wrist - shoulder
    ahead[2] = 0.
    ahead /= np.linalg.norm(ahead)
    forward = shoulder + length * (SHOULDER_FORWARD * ahead + SHOULDER_UP * np.array([0., 0., 1.], dtype=FLOAT))
    palm = solver.palm(wrist, 0., 0.)
    beside = [float(np.asarray(solver.pad_world(d, relaxed, palm)).reshape(-1, 3)[:, 0].mean() - wrist[0]) for d in relaxed]
    # Measure outward flick fingertip reach (digit 5 extended at forearm-aligned outward yaw -side * 32 deg)
    out_side = float(arm.side)
    wsign = solver.rig.web_sign(solver.hand)
    palm_flick = solver.palm(wrist, -out_side * 32.0, out_side * 8.0)
    v_ext = {d: relaxed[d].copy() for d in relaxed}
    v_ext[5] = np.array([-out_side * float(wsign[5]) * 14.0, -6., 12., 8.], dtype=FLOAT)
    flick_dx = float(np.asarray(solver.pad_world(5, v_ext, palm_flick)).reshape(-1, 3)[:, 0].mean() - wrist[0])
    ends = []
    for side in (-1., 1.):
        moved = forward
        if torso is not None and torso.get('spine') and torso.get('neck'):
            move = shoulder - np.array(torso['reference'][solver.hand], dtype=float)[:3, 3]
            height = np.mean([np.array(m, dtype=FLOAT)[2, 3] for m in torso['reference'].values()]) - float(torso['pivot'][2])
            heads = [np.array(b['head'], float) + move for b in torso['spine']]
            last = spine_transforms(side * WAIST_TRANS_MAX, -side * math.radians(TURN_DEGREES), heads,
                                    np.array(torso['neck']['head'], float) + move, height,
                                    (side * slide_max(torso), 0., 0.),
                                    sway=-(STYLE['forward_max'] + 3.2),
                                    tilt_rad=side * math.radians(SHOULDER_TILT_LIMIT_DEG * 0.92))[-1]
            moved = (last @ np.r_[forward, 1.])[:3]
        elif torso is not None:
            moved = forward + np.array([side * (WAIST_TRANS_MAX + slide_max(torso)), 0., 0.], dtype=FLOAT)
        # Outer flick-rescue reach permits up to 0.990 arm extension (soft-kneed in _frames)
        r_lim = 0.990 if (side * out_side > 0) else REACH_FULL
        across = (r_lim * length) ** 2 - (wrist[1] - moved[1]) ** 2 - (wrist[2] - moved[2]) ** 2
        reach = math.sqrt(max(across, 0.))
        # Outer direction of this hand gains the extra outward-yawed digit-5 reach
        if side * out_side > 0:
            finger_ext = max(max(beside), flick_dx) if side > 0 else min(min(beside), flick_dx)
        else:
            finger_ext = max(beside) if side > 0 else min(beside)
        ends.append(moved[0] + side * reach + finger_ext)
    return tuple(ends)


def bimanual_span_limit(solvers, torso, r_lim=0.955, compliance_m=0.032):
    """Maximum simultaneous two-hand wrist X span (m) with torso centered between both hands.

    Unlike single-hand ``reach_window`` (which grants each hand the full torso lateral lean + slide),
    simultaneous extreme-bass + extreme-treble notes lock the torso near center. Derived directly
    from the rig's 3D shoulder-to-wrist geometry under forward chest immersion.
    """
    from .posture import standard_shoulder
    if 'L' not in solvers or 'R' not in solvers:
        return None
    ends = {}
    for h, sign in (('L', -1.0), ('R', 1.0)):
        s = solvers[h]
        arm, wrist = s.arm, np.asarray(s.rig.neutral_wrist[h], FLOAT)
        length = float(arm.l1 + arm.l2)
        shoulder = standard_shoulder(s)
        ahead = wrist - shoulder
        ahead[2] = 0.0
        n_a = float(np.linalg.norm(ahead))
        if n_a > 1e-6:
            ahead = ahead / n_a
        fwd = shoulder + length * (SHOULDER_FORWARD * ahead + SHOULDER_UP * np.array([0.0, 0.0, 1.0], dtype=FLOAT))
        moved = fwd
        if torso is not None and torso.get('spine') and torso.get('neck'):
            move = shoulder - np.array(torso['reference'][h], dtype=float)[:3, 3]
            height = float(np.mean([np.array(m, dtype=FLOAT)[2, 3] for m in torso['reference'].values()]) - float(torso['pivot'][2]))
            heads = [np.array(b['head'], float) + move for b in torso['spine']]
            last = spine_transforms(
                0.0, 0.0, heads, np.array(torso['neck']['head'], float) + move, height,
                (0.0, 0.0, 0.0), sway=-(STYLE['forward_max'] + 3.2), tilt_rad=0.0,
            )[-1]
            moved = (last @ np.r_[fwd, 1.0])[:3]
        across = (r_lim * length) ** 2 - (wrist[1] - moved[1]) ** 2 - (wrist[2] - moved[2]) ** 2
        hx = math.sqrt(max(float(across), 0.0))
        ends[h] = float(moved[0]) + sign * hx
    return float(ends['R'] - ends['L'] + compliance_m)


class Torso:
    """Full-body pianist spine, ribcage, reluctant seat slide, and scapulohumeral clavicle controller."""

    def __init__(self, data, arms, calm_still=False):
        self.data = data
        self.calm_still = bool(calm_still)
        self.bone = data['bone']
        self.pivot = np.array(data['pivot'], dtype=FLOAT)
        self.pre_inverse = np.linalg.inv(np.array(data['pre'], dtype=FLOAT))
        self.world = np.array(data['world'], dtype=FLOAT)
        self.reference = {h: np.array(m, dtype=FLOAT) for h, m in data['reference'].items()}
        self.arm_lengths = {h: float(arms[h].l1 + arms[h].l2) for h in 'LR'}
        self.height = float(np.mean([m[2, 3] for m in self.reference.values()]) - self.pivot[2])
        self.rows = np.zeros((0, 3))
        self.reach = {h: np.zeros((0, 3)) for h in 'LR'}
        self.events = None            # optional (N, 6): onset, release, velocity, hand_sign(-1/+1), wrist_x, reach
        self.flick_events = None      # optional (M, 5): onset, release, side(-1/+1), strength, key_x (Tier-1 flicks)
        self.musical_intent = None    # optional MusicalIntent from full-score MIDI analysis
        self.cap = None
        self.cap_slopes = None
        self.yield_rows = None
        self.yield_slopes = None
        self.slide_yield_rows = None
        self.slide_yield_slopes = None
        self.slide_yield_smooth = None
        self.sway_rows = None
        self.sway_slopes = None
        self.slide_return = None
        self.slide_max = slide_max(data)
        self.first = self.last = 0.
        self._world_cache = {}
        self._curves_cache = None
        self.spine = [dict(bone=b['bone'], head=np.array(b['head'], float),
                           pre_inverse=np.linalg.inv(np.array(b['pre'], float)),
                           world=np.array(b['world'], float)) for b in data.get('spine', [])]
        if not self.spine:
            self.spine = [dict(bone=self.bone, head=self.pivot.astype(float),
                               pre_inverse=self.pre_inverse.astype(float),
                               world=self.world.astype(float))]
        n = data.get('neck')
        self.has_neck = (n is not None)
        if n is not None:
            self.neck = dict(bone=n['bone'], head=np.array(n['head'], float),
                             pre_inverse=np.linalg.inv(np.array(n['pre'], float)),
                             world=np.array(n['world'], float))
        else:
            neck_head = self.pivot.astype(float) + np.array([0., 0., max(self.height, 0.15)], float)
            self.neck = dict(bone=self.bone, head=neck_head,
                             pre_inverse=self.pre_inverse.astype(float),
                             world=self.world.astype(float))
        self.shoulders = {}
        for h, s in data.get('shoulders', {}).items():
            head = np.array(s['head'], dtype=float)
            ref_pos = np.array(self.reference[h][:3, 3], dtype=float)
            clav_len = max(float(np.linalg.norm(ref_pos - head)), 0.06)
            self.shoulders[h] = dict(
                bone=s['bone'],
                head=head.astype(FLOAT),
                pre_inverse=np.linalg.inv(np.array(s['pre'], dtype=FLOAT)),
                world=np.array(s['world'], dtype=FLOAT),
                side=-1.0 if h == 'L' else 1.0,
                clav_len=clav_len,
            )

    def set_notes(self, rows, first, last, reach=None, events=None, flick_events=None, musical_intent=None):
        """Register piece notes/reaches/musical events and invalidate precomputed performance curves.

        ``events`` (optional): sequence of ``(onset, release, velocity, hand_sign, wrist_x, reach)`` rows
        driving musical phrasing, breathing, chord weight-drop, crossing turn, and reach-urgency weighting.
        ``flick_events`` (optional): sequence of ``(onset, release, side, strength, key_x)`` rows for Tier-1
        wide/extreme flick gestures driving waist + mild shoulder-tilt + clavicle assist.
        ``musical_intent`` (optional): full-score ``MusicalIntent`` driving 3-layer energy+phrase+reach
        immersion, proximal-lead accent dips, phrase-locked breathing, and non-periodic melodic phrasing.
        """
        self.rows = np.array(rows, dtype=float, copy=True).reshape(-1, 3)
        self.first, self.last = float(first), float(last)
        self.reach = {h: np.zeros((0, 3)) for h in 'LR'}
        for h, r in (reach or {}).items():
            self.reach[h] = np.array(r, dtype=float, copy=True).reshape(-1, 3)
        if events is not None and len(events):
            self.events = np.array(events, dtype=float, copy=True).reshape(-1, 6)
        else:
            self.events = None
        if flick_events is not None and len(flick_events):
            self.flick_events = np.array(flick_events, dtype=float, copy=True).reshape(-1, 5)
        else:
            self.flick_events = None
        self.musical_intent = musical_intent
        self._rows_ver = getattr(self, '_rows_ver', 0) + 1
        self._curves_cache = None
        self._invalidate_world_cache()

    def set_cap(self, times, shares):
        times = np.array(times, dtype=float, copy=True)
        shares = np.array(shares, dtype=float, copy=True)
        old = self.cap
        if (FAST_TORSO and old is not None and old[0].shape == times.shape
                and np.array_equal(old[0], times) and np.array_equal(old[1], shares)):
            return
        self.cap = (times, shares)
        self.cap_slopes = self._pchip_slopes_1d(self.cap[0], self.cap[1])
        self._invalidate_world_cache()

    @staticmethod
    def _pchip_slopes_1d(times, vals):
        try:
            from . import elbows_render_fast as _RF
            if _RF.available():
                return _RF.slopes(times, vals[:, None])
        except Exception:
            pass
        from .motion import pchip_slopes
        return pchip_slopes(times, vals[:, None])

    @staticmethod
    def _hermite_eval_batch(times, vals, slopes, queries):
        q = np.ascontiguousarray(queries, dtype=np.float64)
        try:
            from . import elbows_render_fast as _RF
            if _RF.available():
                out = np.empty(len(q), dtype=np.float64)
                _RF._eval_many(np.ascontiguousarray(times, dtype=np.float64),
                               np.ascontiguousarray(vals, dtype=np.float64).reshape(len(times), 1),
                               np.ascontiguousarray(slopes, dtype=np.float64).reshape(len(times), 1),
                               q, out)
                return out
        except Exception:
            pass
        from .motion import hermite_eval
        v2 = vals[:, None]
        return np.array([float(hermite_eval(times, v2, slopes, float(t))[0]) for t in q], dtype=np.float64)

    @staticmethod
    def smooth_yield_array(times, shifts):
        """Apply the exact same smoothing as `set_yield` without mutating a Torso instance."""
        shifts = np.array(shifts, dtype=float, copy=True)
        if len(times) >= 6:
            dt = float(np.median(np.diff(times)))
            if dt > 1e-4:
                shifts = _rate_limit(_gauss_time(shifts, dt, 0.55), dt, 0.030)
                shifts = _gauss_time(shifts, dt, 0.18)
        return shifts

    @staticmethod
    def smooth_slide_yield_table(times, offsets):
        """Build the exact same smoothed `(g, smooth, slopes)` table as `set_slide_yield`."""
        if len(times) >= 2 and times[-1] - times[0] >= SEAT_YIELD_STEP:
            g = np.arange(times[0], times[-1] + SEAT_YIELD_STEP, SEAT_YIELD_STEP)
            if len(g) >= 2:
                raw = np.interp(g, times, offsets)
                smooth = _rate_limit(_gauss_time(raw, SEAT_YIELD_STEP, SEAT_YIELD_TAU), SEAT_YIELD_STEP, SEAT_YIELD_RATE)
                return (g, smooth, Torso._pchip_slopes_1d(g, smooth))
        return None

    def _invalidate_world_cache(self):
        if getattr(self, '_world_cache', None) is not None:
            self._world_cache.clear()

    def _cap(self, t):
        if self.cap is None:
            return 1.
        from .motion import hermite_eval
        return float(np.clip(hermite_eval(self.cap[0], self.cap[1][:, None], self.cap_slopes, t)[0], 0., 1.))

    def set_yield(self, times, shifts):
        times = np.array(times, dtype=float, copy=True)
        shifts = self.smooth_yield_array(times, shifts)
        old = self.yield_rows
        if (FAST_TORSO and old is not None and old[0].shape == times.shape
                and np.array_equal(old[0], times) and np.array_equal(old[1], shifts)):
            return
        old_zero = (old is None) or (not np.any(old[1]))
        new_zero = not np.any(shifts)
        self.yield_rows = (times, shifts)
        self.yield_slopes = self._pchip_slopes_1d(self.yield_rows[0], self.yield_rows[1])
        if not (old_zero and new_zero):
            self._invalidate_world_cache()

    def clear_yield(self):
        old_zero = (self.yield_rows is None) or (not np.any(self.yield_rows[1]))
        self.yield_rows = self.yield_slopes = None
        if not old_zero:
            self._invalidate_world_cache()

    def set_slide_yield(self, times, offsets):
        times = np.array(times, dtype=float, copy=True)
        offsets = np.array(offsets, dtype=float, copy=True)
        old = self.slide_yield_rows
        if (FAST_TORSO and old is not None and old[0].shape == times.shape
                and np.array_equal(old[0], times) and np.array_equal(old[1], offsets)):
            return
        old_zero = (old is None) or (not np.any(old[1]))
        new_zero = not np.any(offsets)
        self.slide_yield_rows = (times, offsets)
        self.slide_yield_slopes = self._pchip_slopes_1d(self.slide_yield_rows[0], self.slide_yield_rows[1])
        self.slide_yield_smooth = self.smooth_slide_yield_table(times, offsets)
        if not (old_zero and new_zero):
            self._invalidate_world_cache()

    def clear_slide_yield(self):
        old_zero = (self.slide_yield_rows is None) or (not np.any(self.slide_yield_rows[1]))
        self.slide_yield_rows = self.slide_yield_slopes = None
        self.slide_yield_smooth = None
        if not old_zero:
            self._invalidate_world_cache()

    def set_slide_return(self, s0, s1):
        self.slide_return = (float(s0), float(s1))
        self._invalidate_world_cache()

    def set_sway(self, times, degrees):
        self.sway_rows = (np.array(times, dtype=float, copy=True), np.array(degrees, dtype=float, copy=True))
        from .motion import pchip_slopes
        self.sway_slopes = pchip_slopes(self.sway_rows[0], self.sway_rows[1][:, None])
        self._invalidate_world_cache()

    def _sway(self, t):
        if self.sway_rows is None:
            return 0.
        from .motion import hermite_eval
        return float(hermite_eval(self.sway_rows[0], self.sway_rows[1][:, None], self.sway_slopes, t)[0])

    def _slide_yield(self, t, smooth=True):
        if self.slide_yield_rows is None:
            return 0.
        from .motion import hermite_eval
        if smooth and self.slide_yield_smooth is not None:
            g, s, slopes = self.slide_yield_smooth
            v = float(hermite_eval(g, s[:, None], slopes, t)[0])
        else:
            v = float(hermite_eval(self.slide_yield_rows[0], self.slide_yield_rows[1][:, None],
                                   self.slide_yield_slopes, t)[0])
        env = self._smooth((t - self.first + .85) / .65) * (1 - self._smooth((t - self.last) / .7))
        # Damp elbow-ask seat yield to <= 35% of slide_max so elbows never make the hips fidget
        lim = min(self.slide_max * .35, .015) if self.slide_max else 0.
        return float(np.clip(v, -lim, lim)) * env

    def _yield(self, t):
        if self.yield_rows is None:
            return 0.
        from .motion import hermite_eval
        v = float(hermite_eval(self.yield_rows[0], self.yield_rows[1][:, None], self.yield_slopes, t)[0])
        env = self._smooth((t - self.first + .85) / .65) * (1 - self._smooth((t - self.last) / .7))
        # Keep any residual elbow-ask waist yield gentle (<= 2.0 cm) so elbows never yank the torso
        return float(np.clip(v * .45, -.020, .020)) * env

    @staticmethod
    def _smooth(x):
        x = np.clip(x, 0., 1.)
        return x * x * x * (10. + x * (-15. + 6. * x))

    # ---------- Full-body curve synthesizer (computed once per piece) ----------
    def _curves(self):
        """Synthesize all smooth, rate-limited full-body curves on a uniform 20 Hz grid once per note set."""
        key = (getattr(self, '_rows_ver', 0), self.first, self.last, self.slide_max)
        if self._curves_cache is not None and self._curves_cache['key'] == key:
            return self._curves_cache

        step = LEAN_STEP
        t0 = min(self.first - 2.0, -5.0)
        t1 = max(self.last + SLIDE_BACK + 2.0, self.first + 2.0)
        times = np.arange(t0, t1 + step, step, dtype=float)
        n = len(times)
        play_env = self._smooth((times - (self.first - 0.55)) / 0.85) * (1.0 - self._smooth((times - (self.last + 0.15)) / 1.1))

        # 1. Reach-urgency-weighted lateral shift, hip-coupled translation,
        #    waist S-curve translation, and mild shoulder tilt
        erg_shift = np.zeros(n, dtype=float)       # total desired horizontal shoulder shift (m)
        erg_yaw = np.zeros(n, dtype=float)         # rad (+ left, - right)
        cross_yaw = np.zeros(n, dtype=float)       # rad clockwise turn when L crosses right of center
        slide_ask = np.zeros(n, dtype=float)       # m hip/seat bench translation desire
        reach_curve = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}
        cross_l = np.zeros(n, dtype=float)         # 0..1 when L plays right of center
        corridor_lo = np.full(n, -LEAN_SHIFT, dtype=float)
        corridor_hi = np.full(n, LEAN_SHIFT, dtype=float)

        if self.events is not None and len(self.events):
            ev = self.events
            ev_on, ev_rel, ev_vel, ev_hs, ev_wx, ev_rch = ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3], ev[:, 4], ev[:, 5]
            ref_x = {'L': float(self.reference['L'][0, 3]), 'R': float(self.reference['R'][0, 3])}
            # Build held samples so sustained chords anchor the body steadily
            samp_t, samp_dx, samp_hs, samp_rch, samp_w, samp_wx, samp_arm = [], [], [], [], [], [], []
            for on, rel, vel, hs, wx, rch in ev:
                h_key = 'L' if hs < 0 else 'R'
                dx = wx - ref_x[h_key]
                arm_len = float(self.arm_lengths[h_key])
                base_w = (max(vel, 15.0) / 127.0) ** 0.6
                ts = np.arange(on, max(on + 1e-4, rel), 0.30)
                if not len(ts):
                    ts = np.array([on])
                for tt in ts:
                    samp_t.append(tt)
                    samp_dx.append(dx)
                    samp_hs.append(hs)
                    samp_rch.append(rch)
                    samp_w.append(base_w)
                    samp_wx.append(wx)
                    samp_arm.append(arm_len)
            st = np.asarray(samp_t, float)
            sdx = np.asarray(samp_dx, float)
            shs = np.asarray(samp_hs, float)
            srch = np.asarray(samp_rch, float)
            sw = np.asarray(samp_w, float)
            swx = np.asarray(samp_wx, float)
            sarm = np.asarray(samp_arm, float)

            # Smooth C2 excess-reach lateral torso lean boost for petite arms on extreme registers
            # (engages smoothly past |wx - sh_x| > 0.82 * (l1 + l2), zero inside normal range).
            exc_x = np.maximum(0.0, np.abs(sdx) - 0.76 * sarm)
            exc_boost = np.sign(sdx) * 1.15 * (exc_x * exc_x) / (exc_x + 0.025)

            # Urgency weight: engages on far reaches (>0.85, e.g. C6+/G2-/crosses) and extreme-register
            # excess reach so middle-register playing stays calm while outer registers get full body support.
            urg = (
                1.0
                + 18.0 * np.maximum(0.0, (srch - 0.85) / 0.14) ** 2
                + 28.0 * (exc_x / 0.06) ** 2
            )
            eff_w = sw * urg
            # Rig-proportional lateral deadband: forearm-arc swing absorbs local/medium register cleanly
            # without rowing the shoulders; torso engages smoothly past ~0.44*arm_len or high reach.
            base_db = np.maximum(LEAN_NEAR, 0.44 * sarm)
            if self.calm_still:
                near_db = np.where(srch > 0.84, base_db, base_db + 0.040)
            else:
                near_db = base_db
            lean_des = np.sign(sdx) * LEAN_GAIN * np.maximum(0.0, np.abs(sdx) - near_db) + exc_boost
            lean_des = np.clip(lean_des, -LEAN_SHIFT, LEAN_SHIFT)

            # Horizontal reach capacity at 0.96 extension derived from actual rig shoulder-to-keyboard geometry
            # (accounting for ~35 mm forward chest immersion during wide spans — universal across all rig scales!)
            horiz_cap = {}
            for h_key in ('L', 'R'):
                ref_p = self.reference[h_key][:3, 3]
                dy_est = max(0.18, abs(float(ref_p[1])) - 0.085)
                dz_est = max(0.14, float(ref_p[2]) - 0.79)
                yz2 = dy_est ** 2 + dz_est ** 2
                horiz_cap[h_key] = math.sqrt(max((0.96 * self.arm_lengths[h_key]) ** 2 - yz2, 0.03))

            win_erg = 1.25 if self.calm_still else 1.8
            sig_erg = 0.48 if self.calm_still else 0.72
            sig_cl = 0.30 if self.calm_still else 0.42
            if _TF.available():
                ord_s = np.argsort(st, kind='mergesort')
                st = np.ascontiguousarray(st[ord_s], dtype=np.float64)
                sdx = np.ascontiguousarray(sdx[ord_s], dtype=np.float64)
                shs = np.ascontiguousarray(shs[ord_s], dtype=np.float64)
                srch = np.ascontiguousarray(srch[ord_s], dtype=np.float64)
                eff_w = np.ascontiguousarray(eff_w[ord_s], dtype=np.float64)
                lean_des = np.ascontiguousarray(lean_des[ord_s], dtype=np.float64)
                swx = np.ascontiguousarray(swx[ord_s], dtype=np.float64)
                erg_shift, corridor_lo, corridor_hi, rL, rR, cross_l = _TF._curves_events_nb(
                    times, st, sdx, shs, srch, eff_w, lean_des, swx,
                    float(win_erg), float(sig_erg), float(sig_cl), float(LEAN_SHIFT),
                    float(ref_x['L']), float(ref_x['R']), float(horiz_cap['L']), float(horiz_cap['R']),
                )
                reach_curve['L'] = rL
                reach_curve['R'] = rR
            else:
                for i, t in enumerate(times):
                    dt = st - t
                    m = np.abs(dt) < win_erg
                    if not m.any():
                        continue
                    # Phrase-level Gaussian window: rides smoothly over arpeggios/ostinatos without cyclic bobbing
                    gw = np.exp(-0.5 * (dt[m] / sig_erg) ** 2)
                    w_m = eff_w[m] * gw
                    raw_sh = float(np.sum(lean_des[m] * w_m) / (0.42 + np.sum(w_m)))

                    # Two-hand geometric safe corridor: never shift so far toward one hand that the OTHER hand over-extends!
                    m_near = np.abs(dt) < 0.42
                    mL = m_near & (shs < 0)
                    mR = m_near & (shs > 0)
                    lo_c, hi_c = -LEAN_SHIFT, LEAN_SHIFT
                    if mL.any():
                        min_wx_L = float(np.min(swx[mL]))
                        hi_c = min(hi_c, (min_wx_L + horiz_cap['L']) - ref_x['L'])
                    if mR.any():
                        max_wx_R = float(np.max(swx[mR]))
                        lo_c = max(lo_c, (max_wx_R - horiz_cap['R']) - ref_x['R'])
                    if lo_c > hi_c:
                        mid = 0.5 * (lo_c + hi_c)
                        lo_c = hi_c = float(np.clip(mid, -LEAN_SHIFT, LEAN_SHIFT))
                    corridor_lo[i], corridor_hi[i] = lo_c, hi_c
                    erg_shift[i] = float(np.clip(raw_sh, lo_c, hi_c))

                    # Per-hand smooth max reach & crossing signal
                    for h_key, h_sgn in (('L', -1.0), ('R', 1.0)):
                        mh = m & (shs * h_sgn > 0)
                        if mh.any():
                            gh = np.exp(-0.5 * (dt[mh] / 0.45) ** 2)
                            reach_curve[h_key][i] = float(np.max(srch[mh] * gh))
                            if h_key == 'L':
                                gc = np.exp(-0.5 * (dt[mh] / sig_cl) ** 2)
                                cross_l[i] = float(np.clip(np.max((swx[mh] - 0.06) / 0.10 * gc), 0.0, 1.0))

        elif len(self.rows):
            rt, rl, rw = self.rows[:, 0], self.rows[:, 1], self.rows[:, 2]
            if _TF.available():
                ord_r = np.argsort(rt, kind='mergesort')
                erg_shift = _TF._curves_rows_nb(
                    times, np.ascontiguousarray(rt[ord_r], dtype=np.float64),
                    np.ascontiguousarray(rl[ord_r], dtype=np.float64),
                    np.ascontiguousarray(rw[ord_r], dtype=np.float64),
                )
                for h_key in ('L', 'R'):
                    rr = self.reach[h_key]
                    if len(rr):
                        o_h = np.argsort(rr[:, 0], kind='mergesort')
                        reach_curve[h_key] = _TF._curves_reach_nb(
                            times, np.ascontiguousarray(rr[o_h, 0], dtype=np.float64),
                            np.ascontiguousarray(rr[o_h, 1], dtype=np.float64),
                        )
            else:
                for i, t in enumerate(times):
                    dt = rt - t
                    m = np.abs(dt) < 0.9
                    if m.any():
                        w_m = np.exp(-0.5 * (dt[m] / 0.38) ** 2) * rw[m]
                        erg_shift[i] = float(np.sum(rl[m] * w_m) / (0.25 + np.sum(w_m)))
                for h_key in ('L', 'R'):
                    rr = self.reach[h_key]
                    if len(rr):
                        for i, t in enumerate(times):
                            dt = rr[:, 0] - t
                            m = np.abs(dt) < 0.9
                            if m.any():
                                reach_curve[h_key][i] = float(np.max(rr[m, 1] * np.exp(-0.5 * (dt[m] / 0.38) ** 2)))

        # Smooth & rate-limit phrase-level lateral displacement (calm, zero cyclic whip)
        erg_shift = np.clip(erg_shift, -LEAN_SHIFT, LEAN_SHIFT) * play_env
        if self.calm_still and n > 2:
            # Gentle hold-hysteresis: keep current ergonomic offset steady during calm mid-reach holds
            # instead of creeping back to center while a hand is holding still (never violates corridor_lo..hi!).
            held_sh = np.empty(n, dtype=float)
            cur_sh = float(erg_shift[0])
            for i in range(n):
                des = float(erg_shift[i])
                max_r_i = max(float(reach_curve['L'][i]), float(reach_curve['R'][i]))
                if max_r_i > 0.85 or cross_l[i] > 0.12 or abs(des - cur_sh) > 0.024 or play_env[i] < 0.5:
                    cur_sh = des
                cur_sh = float(np.clip(cur_sh, corridor_lo[i], corridor_hi[i]))
                held_sh[i] = cur_sh
            erg_shift = held_sh * play_env
        tau_erg = 0.70 if self.calm_still else LEAN_TAU
        tau_cl = 0.22 if self.calm_still else 0.30
        erg_shift = _rate_limit(_gauss_time(erg_shift, step, tau_erg), step, LEAN_RATE)
        erg_shift = _gauss_time(erg_shift, step, 0.18 if self.calm_still else 0.22)
        cross_l = _gauss_time(cross_l * play_env, step, tau_cl)

        # Tier-1 wide/extreme outer-flick transient impulses:
        # Smooth waist lunge, mild shoulder tilt, subtle ribcage yaw, and clavicle protraction.
        flick_waist = np.zeros(n, dtype=float)
        flick_tilt = np.zeros(n, dtype=float)      # rad (+ right tilt, - left tilt)
        flick_yaw = np.zeros(n, dtype=float)       # rad (+ left, - right)
        flick_collar = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}
        if self.flick_events is not None and len(self.flick_events):
            for on, rel, f_side, f_str, f_kx in self.flick_events:
                t_pk = float(on) + 0.04
                dt_f = times - t_pk
                sig = np.where(dt_f < 0.0, 0.28, 0.38)
                bell = np.exp(-0.5 * (dt_f / sig) ** 2) * float(f_str) * play_env
                flick_waist += float(f_side) * 0.012 * bell
                flick_tilt += float(f_side) * math.radians(1.5) * bell
                flick_yaw += -float(f_side) * math.radians(2.0) * bell
                h_f = 'L' if f_side < 0 else 'R'
                flick_collar[h_f] = np.maximum(flick_collar[h_f], bell)
            flick_waist = _rate_limit(_gauss_time(np.clip(flick_waist, -0.016, 0.016), step, 0.22), step, 0.032)
            flick_tilt = _rate_limit(_gauss_time(np.clip(flick_tilt, -math.radians(2.0), math.radians(2.0)), step, 0.22), step, math.radians(5.0))
            flick_yaw = _rate_limit(_gauss_time(np.clip(flick_yaw, -math.radians(2.5), math.radians(2.5)), step, 0.22), step, math.radians(6.0))

        # Extreme-register transient waist lean for petite arms on genuine outer-register forays
        # (3D reach > 0.89 or |wx - sh_x| > 0.78 * arm_len): respects corridor_lo..hi, calm in normal play.
        ext_waist = np.zeros(n, dtype=float)
        if self.events is not None and len(self.events):
            ext_pos = np.zeros(n, dtype=float)
            ext_neg = np.zeros(n, dtype=float)
            for on, rel, vel, hs, wx, rch in self.events:
                h_e = 'L' if hs < 0 else 'R'
                dx_e = float(wx) - ref_x[h_e]
                exc_r = float(rch) - 0.85
                exc_x = (abs(dx_e) - 0.72 * self.arm_lengths[h_e]) / max(self.arm_lengths[h_e], 0.25)
                exc_e = max(exc_r, exc_x)
                if exc_e <= 0.0:
                    continue
                t_pk = 0.5 * (float(on) + min(float(rel), float(on) + 0.22))
                dt_e = times - t_pk
                sig_e = np.where(dt_e < 0.0, 0.28, 0.38)
                bell_e = np.exp(-0.5 * (dt_e / sig_e) ** 2) * play_env
                amp_e = 0.045 * min(1.0, exc_e / 0.10)
                if dx_e > 0.0:
                    ext_pos = np.maximum(ext_pos, amp_e * bell_e)
                else:
                    ext_neg = np.maximum(ext_neg, amp_e * bell_e)
            ext_raw = np.clip(ext_pos - ext_neg, -0.045, 0.045)
            if np.any(np.abs(ext_raw) > 1e-5):
                ext_waist = _rate_limit(_gauss_time(ext_raw, step, 0.16), step, 0.11)

        # Grounded hip displacement: only sustained outer-register sections engage a modest bench shift
        # (<= 4.4 cm), held for >= SLIDE_DWELL seconds to prevent back-and-forth seat drift.
        slide_vals = np.zeros(n, dtype=float)
        if self.slide_max > 1e-4:
            # 1a. Macro-section lateral shift (3.2 s Gaussian filters out all brief leaps/dips!)
            macro_shift = _gauss_time(erg_shift + ext_waist, step, SLIDE_SECONDS * 0.65)
            excess_sh = np.sign(macro_shift) * np.maximum(0.0, np.abs(macro_shift) - SLIDE_SHIFT_THRESHOLD)
            if WAIST_FIRST:
                slide_from_shift = np.clip(0.65 * excess_sh, -self.slide_max, self.slide_max)
            else:
                slide_from_shift = np.clip(0.55 * excess_sh + np.sign(macro_shift) * np.minimum(np.abs(macro_shift), SLIDE_SHIFT_THRESHOLD) * 0.30 * (np.abs(macro_shift) > SLIDE_SHIFT_THRESHOLD),
                                           -self.slide_max, self.slide_max)
            # 1b. Direct sustained reach-urgency ask on long outer passages (legacy mode only; waist-first relies on genuine overflow above)
            if (not WAIST_FIRST) and self.events is not None and len(self.events):
                if _TF.available():
                    slide_ask = _TF._curves_slide_ask_nb(
                        times, st, sdx, srch, float(SLIDE_TRIGGER_REACH), float(self.slide_max),
                    )
                else:
                    for i, t in enumerate(times):
                        dt = st - t
                        m = np.abs(dt) < 1.6
                        if not m.any():
                            continue
                        m_over = srch[m] > SLIDE_TRIGGER_REACH
                        if m_over.any():
                            over = np.clip((srch[m][m_over] - SLIDE_TRIGGER_REACH) / 0.14, 0.0, 1.0) ** 1.4
                            gf = np.exp(-0.5 * (dt[m][m_over] / 0.90) ** 2) * over
                            want_x = np.sign(sdx[m][m_over]) * np.minimum(np.abs(sdx[m][m_over]) * 0.28, self.slide_max)
                            ask = float(np.sum(want_x * gf) / (0.18 + np.sum(gf)))
                            slide_ask[i] = float(np.clip(ask, -self.slide_max, self.slide_max))
            slide_comb = np.where(np.abs(slide_ask) > np.abs(slide_from_shift), slide_ask, slide_from_shift)

            if np.any(np.abs(slide_comb) > 1e-4):
                sustained = _gauss_time(slide_comb, step, SLIDE_SECONDS * 0.65)
                ahead_n = max(1, int(round(SLIDE_AHEAD / step)))
                back_n = max(1, int(round(SLIDE_BACK / step)))
                if _TF.available():
                    raw_s = _TF._curves_slide_env_nb(
                        np.ascontiguousarray(sustained, dtype=np.float64),
                        np.ascontiguousarray(corridor_lo, dtype=np.float64),
                        np.ascontiguousarray(corridor_hi, dtype=np.float64),
                        int(back_n), int(ahead_n), float(self.slide_max), float(SLIDE_CORRIDOR_MARGIN),
                    )
                else:
                    raw_s = np.zeros(n, dtype=float)
                    for i in range(n):
                        i0 = max(0, i - back_n)
                        i1 = min(n, i + ahead_n + 1)
                        # Use median/mean-biased sustained envelope rather than raw peak so brief 0.3s leaps never yank hips
                        seg = sustained[i0:i1]
                        pos = float(np.percentile(seg, 80)) if seg.max() > 0 else 0.0
                        neg = float(np.percentile(seg, 20)) if seg.min() < 0 else 0.0
                        val = pos if abs(pos) >= abs(neg) else neg
                        s_lo = max(-self.slide_max, float(np.percentile(corridor_lo[i0:i1], 85)) - SLIDE_CORRIDOR_MARGIN)
                        s_hi = min(self.slide_max, float(np.percentile(corridor_hi[i0:i1], 15)) + SLIDE_CORRIDOR_MARGIN)
                        if s_lo > s_hi:
                            s_lo = s_hi = float(np.clip(0.5 * (s_lo + s_hi), -self.slide_max, self.slide_max))
                        raw_s[i] = float(np.clip(val, s_lo, s_hi))
                raw_s = raw_s * play_env
                place, held_t = 0.0, times[0] - SLIDE_DWELL
                committed = np.zeros(n, dtype=float)
                for i, t in enumerate(times):
                    away = abs(raw_s[i] - place)
                    if away > SLIDE_DEADBAND and (t - held_t) >= SLIDE_DWELL:
                        j = min(i + 1, n - 1)
                        if away > SLIDE_DEADBAND + SLIDE_HYST or (raw_s[j] - raw_s[i]) * (raw_s[i] - place) >= 0:
                            place = round(float(raw_s[i]) / SLIDE_GRID) * SLIDE_GRID
                            if abs(place) < SLIDE_DEADBAND * 0.85:
                                place = 0.0
                            held_t = t
                    committed[i] = place
                slide_vals = _rate_limit(_gauss_time(committed, step, SLIDE_TAU), step, SEAT_YIELD_RATE)
                slide_vals = _gauss_time(slide_vals, step, 0.35)

        # Decompose remaining upper-body lateral displacement into:
        #   (A) Waist S-curve horizontal translation (level shoulder line, ~0 deg roll)
        #   (B) Mild shoulder tilt (bounded <= 6.2 deg, rate-limited <= 8.5 deg/s)
        total_lat = erg_shift + 0.044 * cross_l + flick_waist + ext_waist
        total_lat = np.clip(total_lat, corridor_lo, corridor_hi) * play_env
        rem_lat = total_lat - slide_vals
        waist_trans = np.clip(rem_lat, -WAIST_TRANS_MAX, WAIST_TRANS_MAX)
        waist_trans = _rate_limit(_gauss_time(waist_trans, step, 0.28), step, 0.068)
        waist_trans = _gauss_time(waist_trans, step, 0.16)

        # Organic mild shoulder tilt: pairs naturally with waist lateral lean so high/low register reaches
        # look like a grounded concert pianist leaning into the melody rather than a flat horizontal slider.
        overflow_x = rem_lat - np.clip(rem_lat, -WAIST_TRANS_MAX, WAIST_TRANS_MAX)
        tilt_overflow = np.arcsin(np.clip(overflow_x / max(self.height, 0.22), -0.3, 0.3))
        tilt_lean = math.radians(2.2) * np.tanh(waist_trans / 0.045) if WAIST_FIRST else 0.0
        ext_r = self._smooth((reach_curve['R'] - 0.88) / 0.14)
        ext_l = self._smooth((reach_curve['L'] - 0.88) / 0.14)
        tilt_ext = math.radians(2.8) * (ext_r - ext_l)
        tilt_cross = math.radians(1.8) * cross_l
        tilt_lim = math.radians(SHOULDER_TILT_LIMIT_DEG)
        shoulder_tilt = tilt_lim * np.tanh((tilt_overflow + tilt_lean + tilt_ext + tilt_cross + flick_tilt) / max(tilt_lim, 1e-6)) * play_env
        shoulder_tilt = _rate_limit(_gauss_time(shoulder_tilt, step, 0.32), step, math.radians(8.5))
        shoulder_tilt = _gauss_time(shoulder_tilt, step, 0.16)

        # Ergonomic ribcage yaw: natural thoracic turn toward active outer register + clockwise assist for L_over_R crosses + Tier-1 flick yaw
        unwind_r = 1.0 - 0.85 * self._smooth((reach_curve['R'] - YAW_UNWIND_REACH) / 0.14)
        unwind_l = 1.0 - 0.85 * self._smooth((reach_curve['L'] - YAW_UNWIND_REACH) / 0.14)
        unwind = np.where(total_lat >= 0.0, unwind_r, unwind_l)
        yaw_from_shift = -math.radians(TURN_DEGREES) * np.tanh(total_lat / max(LEAN_SHIFT * 0.78, 1e-6)) * unwind
        cross_yaw = -math.radians(CROSS_YAW_DEGREES) * cross_l
        yaw_lim = math.radians(7.0)
        erg_yaw = yaw_lim * np.tanh((yaw_from_shift + cross_yaw + flick_yaw) / yaw_lim)
        erg_yaw = _rate_limit(_gauss_time(erg_yaw, step, 0.34), step, math.radians(10.0))

        # 2. Musical Phrasing Engine (energy immersion, chord weight-drop, organic sway, breathing)
        expr_pitch = np.zeros(n, dtype=float)  # rad (>0 forward immersion into keys)
        expr_side = np.zeros(n, dtype=float)   # rad (>0 lateral sway right)
        expr_yaw = np.zeros(n, dtype=float)    # rad (>0 gentle left yaw)
        breath = np.zeros(n, dtype=float)      # -1..+1 thoracic breathing cycle
        chord_drop = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}  # 0..1 shoulder drop impulse

        # Physiological or phrase-locked breathing, disabled in calm_still mode
        if not self.calm_still:
            if self.musical_intent is not None:
                breath = self.musical_intent.interp(self.musical_intent.torso_breath, times) * play_env
            else:
                phase_b = 2.0 * math.pi * 0.23 * (times - self.first)
                breath = 0.75 * np.sin(phase_b) + 0.25 * np.sin(phase_b * 0.53 + 0.8)

        if self.events is not None and len(self.events):
            max_r_all = np.maximum(reach_curve['L'], reach_curve['R'])
            span_fwd = (
                4.6 * self._smooth((max_r_all - 0.88) / 0.16)
                + 4.4 * self._smooth((max_r_all - 0.96) / 0.12)
            )
            if (not self.calm_still) and (self.musical_intent is not None):
                # 3-layer MusicalIntent immersion: macro section energy + 3-act phrase arch + proximal-lead
                # accent dips + ergonomic wide-span assist (never freezes on compact mid-register climaxes!)
                mi = self.musical_intent
                mi_fwd = mi.interp(mi.torso_fwd_deg, times)
                mi_sway = mi.interp(mi.torso_sway_deg, times)
                mi_yaw = mi.interp(mi.torso_yaw_deg, times)
                for h_key in ('L', 'R'):
                    chord_drop[h_key] = mi.interp(mi.shoulder_drop[h_key], times) * play_env
                fwd_deg = mi_fwd + span_fwd
                expr_pitch = math.radians(1.0) * _gauss_time(fwd_deg * play_env, step, 0.22)
                expr_pitch = _rate_limit(expr_pitch, step, math.radians(10.5))
                expr_pitch = _gauss_time(expr_pitch, step, 0.08)
                # Subtle, restrained concert-pianist melodic sway & chest yaw (never swings shoulders wide)
                expr_side = _rate_limit(_gauss_time(0.45 * np.radians(mi_sway) * play_env, step, 0.42), step, math.radians(3.0))
                expr_yaw = _rate_limit(_gauss_time(0.45 * np.radians(mi_yaw) * play_env, step, 0.42), step, math.radians(3.5))
            else:
                ev = self.events
                ev_on, ev_rel, ev_vel, ev_hs, ev_wx = ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3], ev[:, 4]
                if _TF.available():
                    ord_e = np.argsort(ev_on, kind='mergesort')
                    ev_on_s = np.ascontiguousarray(ev_on[ord_e], dtype=np.float64)
                    ev_vel_s = np.ascontiguousarray(ev_vel[ord_e], dtype=np.float64)
                    ev_hs_s = np.ascontiguousarray(ev_hs[ord_e], dtype=np.float64)
                    ev_wx_s = np.ascontiguousarray(ev_wx[ord_e], dtype=np.float64)
                    energy, density, recent_onset, centroid_x = _TF._curves_energy_nb(
                        times, ev_on_s, ev_vel_s, ev_wx_s,
                    )
                    inhale, dip_raw, drop_L, drop_R = _TF._curves_pulses_nb(
                        times, float(times[0]), 1.0 / float(step), ev_on_s, ev_on_s, ev_vel_s, ev_hs_s,
                    )
                    inhale = np.clip(inhale, 0.0, 1.0) * play_env
                    chord_drop['L'] = drop_L
                    chord_drop['R'] = drop_R
                else:
                    # Per-frame musical energy (velocity + local note density) & onset activity
                    energy = np.zeros(n, dtype=float)
                    density = np.zeros(n, dtype=float)
                    recent_onset = np.zeros(n, dtype=float)
                    inhale = np.zeros(n, dtype=float)
                    centroid_x = np.zeros(n, dtype=float)

                    for i, t in enumerate(times):
                        dt = ev_on - t
                        m = np.abs(dt) < 2.2
                        if m.any():
                            g_e = np.exp(-0.5 * (dt[m] / 0.85) ** 2)
                            v_norm = np.clip((ev_vel[m] - 25.0) / 85.0, 0.0, 1.2)
                            energy[i] = float(np.sum(v_norm * g_e) / (0.65 + np.sum(g_e)))
                            density[i] = float(np.clip(np.sum(np.exp(-0.5 * (dt[m] / 0.45) ** 2)) / 5.5, 0.0, 1.0))
                            g_c = np.exp(-0.5 * (dt[m] / 1.4) ** 2) * (0.3 + v_norm)
                            centroid_x[i] = float(np.sum(ev_wx[m] * g_c) / (0.3 + np.sum(g_c)))
                        if np.any((ev_on <= t + 0.15) & (ev_on >= t - 1.1)):
                            recent_onset[i] = 1.0

                    sorted_on = np.sort(ev_on)
                    for k in range(len(sorted_on)):
                        gap = sorted_on[k] - sorted_on[k - 1] if k > 0 else 2.0
                        if gap >= 0.70:
                            t_in = sorted_on[k] - 0.50
                            inhale += np.exp(-0.5 * ((times - t_in) / 0.28) ** 2)
                    inhale = np.clip(inhale, 0.0, 1.0) * play_env

                    dip_raw = np.zeros(n, dtype=float)
                    for on, rel, vel, hs, wx, rch in ev:
                        if vel >= 86.0:
                            amp = np.clip((vel - 82.0) / 36.0, 0.0, 1.0) ** 1.3
                            dt_c = times - (on + 0.05)
                            pulse = np.where(dt_c >= -0.10,
                                             np.where(dt_c < 0.0,
                                                      np.exp(-0.5 * (dt_c / 0.055) ** 2),
                                                      np.exp(-0.5 * (dt_c / 0.28) ** 2)),
                                             0.0)
                            dip_raw = np.maximum(dip_raw, amp * pulse)
                            h_key = 'L' if hs < 0 else 'R'
                            chord_drop[h_key] = np.maximum(chord_drop[h_key], amp * pulse)

                raw_int = 0.68 * energy + 0.32 * density
                p10, p95 = float(np.percentile(raw_int[play_env > 0.5], 10)) if np.any(play_env > 0.5) else 0.0, \
                           float(np.percentile(raw_int[play_env > 0.5], 95)) if np.any(play_env > 0.5) else 1.0
                span = max(p95 - p10, 0.25)
                intensity = np.clip((raw_int - p10) / span, 0.0, 1.15)
                intensity = _gauss_time(intensity, step, 1.15)
                rest_lift = _gauss_time(1.0 - recent_onset, step, 0.65)
                dip_smooth = _gauss_time(dip_raw, step, 0.14)

                if self.calm_still:
                    fwd_deg = span_fwd
                else:
                    fwd_deg = (STYLE['forward_max'] * (0.10 + 0.90 * intensity)
                               + span_fwd
                               - 0.9 * rest_lift
                               - 0.6 * inhale
                               + STYLE['chord_dip_deg'] * dip_smooth)
                expr_pitch = math.radians(1.0) * _gauss_time(fwd_deg * play_env, step, 0.55)
                expr_pitch = _rate_limit(expr_pitch, step, math.radians(6.0))
                expr_side[:] = 0.0
                expr_yaw[:] = 0.0

        # 3. Anatomical Scapulohumeral Clavicle Curves (protract_rad, elev_rad per hand)
        collar_pro = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}
        collar_elv = {'L': np.zeros(n, dtype=float), 'R': np.zeros(n, dtype=float)}
        for h_key in ('L', 'R'):
            r_h = _gauss_time(reach_curve[h_key], step, 0.30)
            fl_h = _gauss_time(flick_collar[h_key], step, 0.14)
            # Protraction: zero in normal play; engages only on genuine extreme reach (>0.87) or L_over_R cross
            pro_raw = (
                COLLAR_PROTRACT_MAX_DEG
                * (0.80 * self._smooth((r_h - 0.87) / 0.12) + 0.45 * self._smooth((r_h - 0.95) / 0.08))
                + 2.2 * fl_h
            )
            if h_key == 'L':
                pro_raw = pro_raw + 3.5 * cross_l
            pro_deg = COLLAR_PROTRACT_MAX_DEG * np.tanh(pro_raw / max(COLLAR_PROTRACT_MAX_DEG, 1e-6)) * play_env
            pro_deg = _rate_limit(_gauss_time(pro_deg, step, COLLAR_TAU), step, COLLAR_MAX_DEG_S)

            # Elevation: relaxed baseline (-0.3 deg), subtle breathing, ff chord weight drop,
            # and slight lift on L_over_R cross or outer-reach flick.
            drop_h = _gauss_time(chord_drop[h_key], step, 0.18)
            if self.calm_still:
                elv_raw = (-0.3 * play_env
                           + (1.6 * cross_l if h_key == 'L' else 0.0)
                           + 1.3 * fl_h * play_env
                           + 0.9 * self._smooth((r_h - 0.88) / 0.14) * play_env)
            else:
                elv_raw = (-0.3 * play_env
                           + 0.25 * breath
                           - COLLAR_DROP_MAX_DEG * 0.72 * drop_h * play_env
                           + (1.6 * cross_l if h_key == 'L' else 0.0)
                           + 1.3 * fl_h * play_env
                           + 0.9 * self._smooth((r_h - 0.88) / 0.14) * play_env)
            elv_deg = np.clip(elv_raw, -COLLAR_DROP_MAX_DEG, COLLAR_ELEV_MAX_DEG)
            elv_deg = _rate_limit(_gauss_time(elv_deg, step, COLLAR_TAU), step, COLLAR_MAX_DEG_S)

            collar_pro[h_key] = np.radians(pro_deg)
            collar_elv[h_key] = np.radians(elv_deg)

        self._curves_cache = dict(
            key=key, times=times, play_env=play_env,
            waist_trans=waist_trans, shoulder_tilt=shoulder_tilt,
            erg_shift=waist_trans, erg_yaw=erg_yaw, slide=slide_vals,
            expr_pitch=expr_pitch, expr_side=expr_side, expr_yaw=expr_yaw,
            breath=breath, collar_pro=collar_pro, collar_elv=collar_elv,
        )
        return self._curves_cache

    def opening_slide(self):
        """World-space (+x, m) opening seat offset."""
        if not self.slide_max:
            return 0.
        c = self._curves()
        return float(c['slide'][0])

    def slide(self, t):
        """World-space (+x, m) reluctant bench slide at ``t``."""
        if not self.slide_max:
            return 0.
        c = self._curves()
        v = float(np.interp(t, c['times'], c['slide']))
        if self.slide_return is not None and t > self.slide_return[0]:
            s0, s1 = self.slide_return
            w = self._smooth((t - s0) / max(s1 - s0, 1e-6))
            v = v * (1. - w) + float(c['slide'][0]) * w
        return v

    def _lean(self, t, cap=1., smooth=True):
        """(waist_trans_m, shoulder_tilt_rad, erg_yaw_rad, seat_offset) at ``t``."""
        c = self._curves()
        waist_trans = float(np.interp(t, c['times'], c['waist_trans']))
        tilt = float(np.interp(t, c['times'], c['shoulder_tilt']))
        yaw = float(np.interp(t, c['times'], c['erg_yaw']))
        sl = self.slide(t) + self._slide_yield(t, smooth)
        if self.slide_max:
            sl = float(np.clip(sl, -self.slide_max, self.slide_max))
        waist_trans = float(np.clip(waist_trans * cap + self._yield(t), -WAIST_TRANS_MAX * 1.15, WAIST_TRANS_MAX * 1.15))
        tilt = tilt * cap
        yaw = yaw * cap
        return waist_trans, tilt, yaw, np.array([sl, 0., 0.], dtype=FLOAT)

    def _breath_rad(self):
        if (not self.calm_still) and (self.musical_intent is not None):
            return math.radians(float(self.musical_intent.profile.get('torso_breath_deg', STYLE['breath_deg'])))
        return math.radians(STYLE['breath_deg'])

    def _spine_chain(self, t, cap=1., smooth=True):
        """Compute per-bone world transforms of the flexible spine (waist S-curve translation + mild shoulder tilt)."""
        c = self._curves()
        times = c['times']
        shift, tilt, yaw, offset = self._lean(t, cap, smooth=smooth)
        sway = self._sway(t)
        heads = [b['head'] for b in self.spine]
        n = len(heads)
        lag_max = STYLE['wave_lag']
        p_w = _spine_weights(n, 'pitch')
        s_w = _spine_weights(n, 'side')
        y_w = _spine_weights(n, 'yaw')
        b_w = _spine_weights(n, 'breath')
        breath_rad = self._breath_rad()

        per_pitch = np.empty(n, dtype=float)
        per_side = np.empty(n, dtype=float)
        per_yaw = np.empty(n, dtype=float)
        for i in range(n):
            ti = float(t) - (lag_max * (i / max(n - 1, 1)) if n > 1 else 0.0)
            ep = float(np.interp(ti, times, c['expr_pitch']))
            es = float(np.interp(ti, times, c['expr_side'])) * cap
            ey = float(np.interp(ti, times, c['expr_yaw'])) * cap
            br = float(np.interp(ti, times, c['breath']))
            # Breath: positive breath gently opens/lifts upper chest slightly (-pitch), exhale settles forward (+pitch)
            per_pitch[i] = ep * p_w[i] - breath_rad * br * b_w[i]
            per_side[i] = es * s_w[i]
            per_yaw[i] = ey * y_w[i]

        chain = spine_transforms(
            shift, yaw, heads, self.neck['head'], self.height, offset, sway,
            per_bone_pitch=per_pitch, per_bone_side=per_side, per_bone_yaw=per_yaw,
            tilt_rad=tilt,
        )
        return chain, offset, shift, yaw, sway, per_pitch, per_side, per_yaw

    def _shoulders(self, t, chain_top, only=None, pre_only=False):
        """Anatomical scapulohumeral clavicle transforms (bounded protraction + elevation/drop)."""
        c = self._curves()
        times = c['times']
        pre, collar = {}, {}
        for h, m in self.reference.items():
            if only is not None and h != only:
                continue
            turn = np.eye(4, dtype=FLOAT)
            s = self.shoulders.get(h)
            if s is not None:
                pro = float(np.interp(t, times, c['collar_pro'][h]))
                elv = float(np.interp(t, times, c['collar_elv'][h]))
                side = s['side']  # -1 for L, +1 for R
                # Protraction (+pro) swings the shoulder joint forward (+Y):
                #   for L (clavicle points -X): rotate about -Z (+pro -> +Y)
                #   for R (clavicle points +X): rotate about +Z (+pro -> +Y)
                # Elevation (+elv) lifts the shoulder joint upward (+Z):
                #   for L (-X): rotate about +Y (+elv -> +Z)
                #   for R (+X): rotate about -Y (+elv -> +Z)
                r_pro = axis_matrix((0., 0., 1.), side * pro).astype(float)
                r_elv = axis_matrix((0., 1., 0.), -side * elv).astype(float)
                r_clav = r_pro @ r_elv
                turn[:3, :3] = r_clav.astype(FLOAT)
                turn[:3, 3] = (s['head'] - r_clav.astype(FLOAT) @ s['head']).astype(FLOAT)
                if not pre_only:
                    collar[h] = mat3_q(s['pre_inverse'] @ turn @ s['world'])
            pre[h] = (chain_top @ turn @ m).astype(FLOAT)
        return pre, collar

    def protraction(self, h, t):
        """Normalized clavicle protraction share (0..1) at ``t`` (diagnostic compatibility)."""
        c = self._curves()
        pro = float(np.interp(t, c['times'], c['collar_pro'][h]))
        return float(np.clip(pro / max(math.radians(COLLAR_PROTRACT_MAX_DEG), 1e-6), 0., 1.))

    def _neck_steady_delta(self, chain_top, shift, yaw, sway, per_pitch):
        """Neck counter-rotation keeping the head level & steady against lateral waist lean & excess yaw."""
        heads = [b['head'] for b in self.spine]
        # Pure pitch-only reference (zero side lean, zero tilt, zero yaw)
        pitch_only = spine_transforms(0., 0., heads, self.neck['head'], self.height,
                                      sway=sway, per_bone_pitch=per_pitch, tilt_rad=0.)[-1][:3, :3]
        lean_only = chain_top[:3, :3] @ np.linalg.inv(pitch_only)
        steady = np.eye(4)
        steady[:3, :3] = _half(lean_only, HEAD_STEADY).T
        return steady

    def neck_world(self, t):
        """Rigid world delta (4x4) of the neck bone at ``t`` (exact match to ``pose(t)``, used by eyes.py)."""
        cap = self._cap(t)
        chain, offset, shift, yaw, sway, per_pitch, _, _ = self._spine_chain(t, cap, smooth=True)
        top = chain[-1]
        steady = self._neck_steady_delta(top, shift, yaw, sway, per_pitch)
        neck_moved = (top @ np.r_[self.neck['head'], 1.0])[:3]
        return _about(neck_moved, steady[:3, :3]) @ top

    def pose(self, t):
        """({bone: local quaternion} of spine & neck, {hand: shoulder pre-matrix},
        {hand: collarbone local quaternion}, seat slide world offset)."""
        cap = self._cap(t)
        chain, offset, shift, yaw, sway, per_pitch, _, _ = self._spine_chain(t, cap, smooth=True)
        spine_q, below = {}, np.eye(4)
        below[:3, 3] = offset
        for b, moved in zip(self.spine, chain):
            spine_q[b['bone']] = mat3_q((b['pre_inverse'] @ np.linalg.inv(below) @ moved @ b['world']).astype(FLOAT))
            below = moved
        top = chain[-1]
        if self.has_neck:
            steady = self._neck_steady_delta(top, shift, yaw, sway, per_pitch)
            n = self.neck
            spine_q[n['bone']] = mat3_q((n['pre_inverse'] @ np.linalg.inv(top) @ steady @ top @ n['world']).astype(FLOAT))
        pre, collar = self._shoulders(t, top)
        return spine_q, pre, collar, offset

    def shoulder_world(self, h, t, cap=None):
        """The hand's shoulder pre-matrix at ``t`` for a lean ``cap`` (used by elbows/attitude)."""
        c_val = self._cap(t) if cap is None else float(cap)
        if not FAST_TORSO:
            chain = self._spine_chain(t, c_val, smooth=True)[0]
            return self._shoulders(t, chain[-1], only=h, pre_only=True)[0][h]
        key = (0, h, float(t), None if cap is None else c_val)
        hit = self._world_cache.get(key)
        if hit is not None:
            return hit
        chain = self._spine_chain(t, c_val, smooth=True)[0]
        out = self._shoulders(t, chain[-1], only=h, pre_only=True)[0][h]
        self._world_cache[key] = out
        return out

    def trunk_world(self, t, cap=None):
        """The lowest trunk bone's world matrix at ``t`` for ``elbows.py`` outline clearance."""
        c_val = self._cap(t) if cap is None else float(cap)
        if not FAST_TORSO:
            chain = self._spine_chain(t, c_val, smooth=True)[0]
            return (chain[0] @ self.spine[0]['world']).astype(FLOAT)
        key = (1, float(t), None if cap is None else c_val)
        hit = self._world_cache.get(key)
        if hit is not None:
            return hit
        chain = self._spine_chain(t, c_val, smooth=True)[0]
        out = (chain[0] @ self.spine[0]['world']).astype(FLOAT)
        self._world_cache[key] = out
        return out

    def _packed_rig(self):
        """Immutable rig geometry arrays for compiled batch evaluators."""
        p = getattr(self, '_rig_pack', None)
        if p is not None:
            return p
        heads = np.ascontiguousarray(np.array([b['head'] for b in self.spine], dtype=np.float64))
        n_sp = len(heads)
        side_w = np.ascontiguousarray(_spine_weights(n_sp, 'side'), dtype=np.float64)
        yaw_w = np.ascontiguousarray(_spine_weights(n_sp, 'yaw'), dtype=np.float64)
        pitch_w = np.ascontiguousarray(_spine_weights(n_sp, 'pitch'), dtype=np.float64)
        breath_w = np.ascontiguousarray(_spine_weights(n_sp, 'breath'), dtype=np.float64)
        sc_w = np.ascontiguousarray(_scurve_side_weights(n_sp), dtype=np.float64)
        rise = np.maximum(self.neck['head'][2] - heads[:, 2], 1e-4)
        h_eff = max(float(np.sum(sc_w * rise)), 0.05)
        tilt_arm = max(float(np.sum(side_w * rise)), 0.05)
        spine_pre_inv3 = np.ascontiguousarray(np.array([b['pre_inverse'][:3, :3] for b in self.spine], dtype=np.float64))
        spine_world3 = np.ascontiguousarray(np.array([b['world'][:3, :3] for b in self.spine], dtype=np.float64))
        spine0_world = np.ascontiguousarray(self.spine[0]['world'], dtype=np.float64)
        neck_head = np.ascontiguousarray(self.neck['head'], dtype=np.float64)
        neck_pre_inv3 = np.ascontiguousarray(self.neck['pre_inverse'][:3, :3], dtype=np.float64)
        neck_world3 = np.ascontiguousarray(self.neck['world'][:3, :3], dtype=np.float64)

        def _pack_sh(h):
            s = self.shoulders.get(h)
            ref_m = np.ascontiguousarray(self.reference[h], dtype=np.float64)
            if s is None:
                return (False, np.zeros(3, dtype=np.float64), -1.0 if h == 'L' else 1.0,
                        np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64), ref_m)
            return (True, np.ascontiguousarray(s['head'], dtype=np.float64), float(s['side']),
                    np.ascontiguousarray(s['pre_inverse'][:3, :3], dtype=np.float64),
                    np.ascontiguousarray(s['world'][:3, :3], dtype=np.float64), ref_m)

        p = dict(
            heads=heads, n_sp=n_sp, sc_w=sc_w, side_w=side_w, yaw_w=yaw_w, pitch_w=pitch_w, breath_w=breath_w,
            h_eff=h_eff, tilt_arm=tilt_arm,
            spine_pre_inv3=spine_pre_inv3, spine_world3=spine_world3, spine0_world=spine0_world,
            neck_head=neck_head, neck_pre_inv3=neck_pre_inv3, neck_world3=neck_world3,
            sh_L=_pack_sh('L'), sh_R=_pack_sh('R'),
        )
        self._rig_pack = p
        return p

    def _eval_batch_inputs(self, ts, cap=None, yield_override=None, slide_yield_override=None, smooth_slide_yield=True):
        """Prepare contiguous `(cap_arr, y_arr, sy_arr, sw_arr)` on query times `ts` without mutating `self`."""
        n = len(ts)
        if cap is None:
            if self.cap is None:
                cap_arr = np.ones(n, dtype=np.float64)
            else:
                cap_arr = np.clip(self._hermite_eval_batch(self.cap[0], self.cap[1], self.cap_slopes, ts), 0.0, 1.0)
        elif np.ndim(cap) == 0:
            cap_arr = np.full(n, float(cap), dtype=np.float64)
        else:
            cap_arr = np.ascontiguousarray(cap, dtype=np.float64)

        if yield_override is None:
            if self.yield_rows is None:
                y_arr = np.zeros(n, dtype=np.float64)
            else:
                y_arr = self._hermite_eval_batch(self.yield_rows[0], self.yield_rows[1], self.yield_slopes, ts)
        elif np.ndim(yield_override) == 0:
            y_arr = np.full(n, float(yield_override), dtype=np.float64)
        else:
            y_arr = np.ascontiguousarray(yield_override, dtype=np.float64)

        if slide_yield_override is None:
            if self.slide_yield_rows is None:
                sy_arr = np.zeros(n, dtype=np.float64)
            elif smooth_slide_yield and self.slide_yield_smooth is not None:
                g, s, sl = self.slide_yield_smooth
                sy_arr = self._hermite_eval_batch(g, s, sl, ts)
            else:
                sy_arr = self._hermite_eval_batch(self.slide_yield_rows[0], self.slide_yield_rows[1], self.slide_yield_slopes, ts)
        elif np.ndim(slide_yield_override) == 0:
            sy_arr = np.full(n, float(slide_yield_override), dtype=np.float64)
        else:
            sy_arr = np.ascontiguousarray(slide_yield_override, dtype=np.float64)

        if self.sway_rows is None:
            sw_arr = np.zeros(n, dtype=np.float64)
        else:
            sw_arr = self._hermite_eval_batch(self.sway_rows[0], self.sway_rows[1], self.sway_slopes, ts)
        return cap_arr, y_arr, sy_arr, sw_arr

    def _pack_for_nb(self):
        """Build typed ``(TorsoCurvesPack, TorsoRigPack)`` once per batch call."""
        c = self._curves()
        p = self._packed_rig()
        c_times = c['times']
        c_t0 = float(c_times[0])
        c_inv_step = 1.0 / float(c_times[1] - c_times[0]) if len(c_times) > 1 else 20.0
        curves = _TF.TorsoCurvesPack(
            t0=c_t0, inv_step=c_inv_step,
            waist=c['waist_trans'], tilt=c['shoulder_tilt'], yaw=c['erg_yaw'], slide=c['slide'],
            ep=c['expr_pitch'], es=c['expr_side'], ey=c['expr_yaw'], br=c['breath'],
            pro_L=c['collar_pro']['L'], elv_L=c['collar_elv']['L'],
            pro_R=c['collar_pro']['R'], elv_R=c['collar_elv']['R'],
        )
        has_sr = self.slide_return is not None
        sr0 = float(self.slide_return[0]) if has_sr else 0.0
        sr1 = float(self.slide_return[1]) if has_sr else 1.0
        slide_0 = float(c['slide'][0]) if len(c['slide']) else 0.0
        sh_L = _TF.ShoulderPack(*p['sh_L'])
        sh_R = _TF.ShoulderPack(*p['sh_R'])
        rig_pack = _TF.TorsoRigPack(
            has_slide_ret=has_sr, sr0=sr0, sr1=sr1, slide_0=slide_0, slide_max=float(self.slide_max),
            first_t=float(self.first), last_t=float(self.last), waist_trans_max=float(WAIST_TRANS_MAX),
            heads=p['heads'], spine_pre_inv3=p['spine_pre_inv3'], spine_world3=p['spine_world3'], n_sp=int(p['n_sp']),
            neck_head=p['neck_head'], neck_pre_inv3=p['neck_pre_inv3'], neck_world3=p['neck_world3'],
            head_steady=float(HEAD_STEADY),
            sc_w=p['sc_w'], side_w=p['side_w'], yaw_w=p['yaw_w'], pitch_w=p['pitch_w'], breath_w=p['breath_w'],
            h_eff=float(p['h_eff']), tilt_arm=float(p['tilt_arm']), height=float(self.height),
            sc_lim=float(math.radians(WAIST_SCURVE_LIMIT_DEG)),
            tilt_lim=float(math.radians(SHOULDER_TILT_LIMIT_DEG)),
            lean_lim=float(math.radians(LEAN_LIMIT_DEGREES)),
            fwd_lean_deg=float(FORWARD_LEAN_DEGREES), lag_max=float(STYLE['wave_lag']),
            breath_rad=float(self._breath_rad()),
            sh_L=sh_L, sh_R=sh_R, spine0_world=p['spine0_world'],
        )
        return curves, rig_pack

    def eval_kin_batch(self, times, cap=None, yield_override=None, slide_yield_override=None,
                       smooth_slide_yield=True, need_pre=False, need_trunk=True, allow_parallel=True):
        """Compiled single-pass evaluation of ``(S_L, S_R, trunk_M)`` (or ``(pre_L, pre_R, trunk_M)`` if ``need_pre=True``)
        at all timestamps ``times``. Stateless and thread-safe when overrides are provided."""
        ts = np.ascontiguousarray(np.atleast_1d(np.asarray(times, dtype=np.float64)))
        n = len(ts)
        if not _TF.available():
            out_L = np.empty((n, 4, 4) if need_pre else (n, 3), dtype=np.float64)
            out_R = np.empty((n, 4, 4) if need_pre else (n, 3), dtype=np.float64)
            out_T = np.empty((n, 4, 4), dtype=np.float64) if need_trunk else None
            saved_y = (self._yield_t, self._yield_v) if yield_override is not None else None
            saved_sy = (self._slide_yield_t, self._slide_yield_v) if slide_yield_override is not None else None
            try:
                if yield_override is not None:
                    self._yield_t, self._yield_v = yield_override
                if slide_yield_override is not None:
                    self._slide_yield_t, self._slide_yield_v = slide_yield_override
                for i, t in enumerate(ts):
                    cv = None if cap is None else (float(cap) if np.ndim(cap) == 0 else float(cap[i]))
                    mL = self.shoulder_world('L', float(t), cap=cv)
                    mR = self.shoulder_world('R', float(t), cap=cv)
                    out_L[i] = mL if need_pre else mL[:3, 3]
                    out_R[i] = mR if need_pre else mR[:3, 3]
                    if need_trunk:
                        out_T[i] = self.trunk_world(float(t), cap=cv)
            finally:
                if saved_y is not None:
                    self._yield_t, self._yield_v = saved_y
                if saved_sy is not None:
                    self._slide_yield_t, self._slide_yield_v = saved_sy
            return out_L, out_R, out_T

        curves, rig_pack = self._pack_for_nb()
        cap_arr, y_arr, sy_arr, sw_arr = self._eval_batch_inputs(
            ts, cap=cap, yield_override=yield_override,
            slide_yield_override=slide_yield_override, smooth_slide_yield=smooth_slide_yield,
        )
        out_SL = np.empty((n, 3), dtype=np.float64)
        out_SR = np.empty((n, 3), dtype=np.float64)
        out_preL = np.empty((n, 4, 4), dtype=np.float64) if need_pre else np.empty((1, 4, 4), dtype=np.float64)
        out_preR = np.empty((n, 4, 4), dtype=np.float64) if need_pre else np.empty((1, 4, 4), dtype=np.float64)
        out_trunk = np.empty((n, 4, 4), dtype=np.float64) if need_trunk else np.empty((1, 4, 4), dtype=np.float64)
        args_tail = (
            ts, cap_arr, y_arr, sy_arr, sw_arr,
            curves, rig_pack, bool(need_pre), bool(need_trunk),
            out_SL, out_SR, out_preL, out_preR, out_trunk,
        )
        if allow_parallel:
            _TF._dispatch_chunks(_TF._eval_kin_chunk, n, args_tail, min_parallel=1024)
        else:
            _TF._eval_kin_chunk(0, n, *args_tail)
        return (out_preL if need_pre else out_SL,
                out_preR if need_pre else out_SR,
                out_trunk if need_trunk else None)

    def pose_batch(self, times):
        """Compiled single-pass evaluation of all spine/neck/collar quaternions, shoulder pre-matrices,
        seat slide, and ``neck_world`` (exact match to ``pose(t)`` + ``neck_world(t)``)."""
        ts = np.ascontiguousarray(np.atleast_1d(np.asarray(times, dtype=np.float64)))
        n = len(ts)
        if not _TF.available():
            spine_q = {b['bone']: np.zeros((n, 4), dtype=FLOAT) for b in self.spine}
            if self.has_neck:
                spine_q[self.neck['bone']] = np.zeros((n, 4), dtype=FLOAT)
            pre = {'L': np.zeros((n, 4, 4), dtype=FLOAT), 'R': np.zeros((n, 4, 4), dtype=FLOAT)}
            collar = {h: np.zeros((n, 4), dtype=FLOAT) for h in self.shoulders}
            slide = np.zeros((n, 3), dtype=FLOAT)
            neck_w = np.zeros((n, 4, 4), dtype=np.float64)
            for i, t in enumerate(ts):
                sq, pr, col, off = self.pose(float(t))
                for k, q in sq.items():
                    spine_q[k][i] = q
                for h in 'LR':
                    pre[h][i] = pr[h]
                    if h in col:
                        collar[h][i] = col[h]
                slide[i] = off
                neck_w[i] = self.neck_world(float(t))
            return spine_q, pre, collar, slide, neck_w

        curves, rig_pack = self._pack_for_nb()
        cap_arr, y_arr, sy_arr, sw_arr = self._eval_batch_inputs(ts)
        out_spine_q = np.empty((n, rig_pack.n_sp, 4), dtype=np.float64)
        out_neck_q = np.empty((n, 4), dtype=np.float64)
        out_preL = np.empty((n, 4, 4), dtype=np.float64)
        out_preR = np.empty((n, 4, 4), dtype=np.float64)
        out_colL = np.zeros((n, 4), dtype=np.float64)
        out_colR = np.zeros((n, 4), dtype=np.float64)
        out_slide = np.empty((n, 3), dtype=np.float64)
        out_neck_w = np.empty((n, 4, 4), dtype=np.float64)

        args_tail = (
            ts, cap_arr, y_arr, sy_arr, sw_arr, curves, rig_pack,
            out_spine_q, out_neck_q, out_preL, out_preR, out_colL, out_colR, out_slide, out_neck_w,
        )
        _TF._dispatch_chunks(_TF._eval_pose_chunk, n, args_tail, min_parallel=1024)

        spine_q = {b['bone']: out_spine_q[:, bi].astype(FLOAT) for bi, b in enumerate(self.spine)}
        if self.has_neck:
            spine_q[self.neck['bone']] = out_neck_q.astype(FLOAT)
        pre = {'L': out_preL.astype(FLOAT), 'R': out_preR.astype(FLOAT)}
        collar = {}
        if rig_pack.sh_L.has_sh:
            collar['L'] = out_colL.astype(FLOAT)
        if rig_pack.sh_R.has_sh:
            collar['R'] = out_colR.astype(FLOAT)
        return spine_q, pre, collar, out_slide.astype(FLOAT), out_neck_w
