"""The hand's natural orientation on the arm: it continues the forearm part of the way, and the forearm
is not fully pronated.

A reference pianist (FurElise dataset, performance 060) keeps the palm nearly square to the keys,
turned slightly inward, with the little-finger side ~7 deg lower. With the elbows hanging a little wide
(arm.ELBOW_OUT) the forearm points inward in front of the body; the hand follows HAND_FOLLOW of that
angle and the wrist (ulnar deviation) takes the rest.
"""
import math
import os

import numpy as np

from .arm import closest_elbow, standard_shoulder as _standard_shoulder
from .kinematics import FLOAT
from .pose import ROLL_BOUNDS, hand_roll_bounds

HAND_FOLLOW = .3                # share of the forearm's inward angle the palm follows
# The forearm the hand's orientation follows is taken from a standard seat (arm.STANDARD_SHOULDER), not the scene's:
# the hand's plan (fingering, poses, wrist path) is the same wherever the performer sits within reach, the arm
# reaching to it from the actual seat.
LITTLE_SIDE_DOWN = 13.5         # deg: radial-high relaxed metacarpal tilt so Index MCP is highest (2 > 3 > 4 > 5)
PALM_SOFT_DEG = 160.            # sustained comfort line (pianists keep ~10-15 deg of ulnar deviation)
PALM_DAMP_START = 168.          # deg below which progressive wrist-bend damping engages smoothly
PALM_FLOOR_DEG = 135.           # hard anatomical limit: wrist MUST NEVER bend past 135 deg
PALM_HARD_LIMIT = 135.          # alias for clarity in damping barriers
# The corridor is an A/B switch too: PIANOMOTION_PALM_CORRIDOR=0 gives the hand the 11.11 behaviour (HAND_FOLLOW
# only), for comparing a run against an older one without editing code
PALM_CORRIDOR = os.environ.get('PIANOMOTION_PALM_CORRIDOR', '1').lower() not in ('0', 'off', 'false', 'no')
# Key aiming with progressive nonlinear wrist damping: small forearm angles align near-1:1 with the keys,
# while larger forearm angles smoothly encounter increasing resistance and saturate well above the 135 deg limit.
KEY_AIM = os.environ.get('PIANOMOTION_KEY_AIM', '1').lower() not in ('0', 'off', 'false', 'no')
KEY_TOL = 4.                    # deg the fingers may sit off the damped target and still count as aligned
KEY_FLOOR = 148.                # deg floor for voluntary key-aiming (135..148 deg is high-damping emergency reserve)
KEY_STEP = 1.                   # deg per yaw step while searching around relaxed/target yaw
KEY_TRAVEL = 42.                # deg search radius so rescue can always unwind even severely bent poses
KEY_DAMP_CAP_ULNAR = 24.        # deg tanh asymptote for voluntary ulnar key-aim bend (~156 deg sustained)
KEY_DAMP_CAP_RADIAL = 14.       # deg tanh asymptote for voluntary radial key-aim bend (~166 deg sustained)
SETTLE_YAW_BOUNDS = (-42., 42.) # world keyboard yaw bounds (allows palm to follow angled forearm on crosses/extremes)
KEY_RADIAL_MAX = 14.            # deg max radial deviation (thumb side) during voluntary key-aiming
KEY_ULNAR_MAX = 24.             # deg max ulnar deviation (little-finger side) during voluntary key-aiming


def wrist_bend_residual(palm_deg):
    """Progressive nonlinear damping residual toward the 135 deg anatomical limit.

    Free above 165 deg; gentle resistance 165 -> 152 deg (zero pull on key contacts);
    rapidly stiffening 152 -> 140 deg; steep barrier approaching 135 deg (~14 units at 135 deg:
    overrides every soft preference cleanly while keeping wide chords <= 1.5 mm on their keys).
    """
    if palm_deg >= 165.0:
        return 0.
    u = 165.0 - palm_deg
    hi = max(0., 152.0 - palm_deg)
    rem = max(palm_deg - 134.0, 1.5)
    return u / 18.0 + 1.1 * (hi / rem)


def damped_palm_yaw(forearm_yaw, side=0.):
    """Progressively damped palm world yaw (deg, + right) when aiming toward keys (0 deg) on ``forearm_yaw``.

    Small forearm angles align nearly straight down the keys; as forearm angle grows, progressive tanh
    damping makes further wrist bending harder and harder, smoothly saturating well above the 135 deg limit.
    """
    cap = KEY_DAMP_CAP_RADIAL if (side and forearm_yaw * side > 0.) else KEY_DAMP_CAP_ULNAR
    alpha_req = abs(forearm_yaw)
    alpha_eff = cap * math.tanh(alpha_req / max(cap, 1e-6))
    return math.copysign(max(0., alpha_req - alpha_eff), forearm_yaw)


def palm_forearm_deg(solver, wrist, yaw, roll, shoulder, elbow=None, pitch=None):
    """The palm's long axis vs the forearm's, interior angle in degrees (180 straight): exactly what arm.pose
    stores per frame ({h}_palm_deg), predicted here from the plan (the same palm_q and elbow geometry).
    ``elbow``: a placed elbow (the swing curve's) instead of the natural hang -- the prediction at the forearm
    the rendered elbow actually takes."""
    from .kinematics import q_mat3
    arm = solver.arm
    palm = q_mat3(arm.palm_q(yaw, roll, pitch)) @ np.array([0., 1., 0.], dtype=FLOAT)
    if elbow is None:
        try:
            elbow = closest_elbow(shoulder, np.asarray(wrist, FLOAT), arm.l1, arm.l2, arm.side)
        except ValueError:              # beyond the unstretched arm: the forearm is the wrist's own direction
            return 180.
    forearm = np.asarray(wrist, FLOAT) - elbow
    return 180. - math.degrees(math.acos(np.clip(float(palm @ forearm) / max(np.linalg.norm(forearm), 1e-9), -1., 1.)))


def palm_vs(arm, yaw, roll, forearm, pitch=None):
    """The palm's long axis vs a forearm vector, interior angle in degrees (180 straight)."""
    from .kinematics import q_mat3
    palm = q_mat3(arm.palm_q(yaw, roll, pitch)) @ np.array([0., 1., 0.], dtype=FLOAT)
    forearm = np.asarray(forearm, FLOAT)
    return 180. - math.degrees(math.acos(np.clip(float(palm @ forearm) / max(np.linalg.norm(forearm), 1e-9), -1., 1.)))


def finger_deg(arm, yaw, roll, pitch=None):
    """Where the fingers point, in deg off the keys' length: 0 is straight down the keyboard, +-90 across the keys,
    and past 90 the hand points back at the player (which a keyboard never wants). The palm's world orientation is
    q(yaw, roll) alone -- the elbow enters the wrist's comfort, not where the fingers point."""
    from .kinematics import q_mat3
    axis = q_mat3(arm.palm_q(yaw, roll, pitch)) @ np.array([0., 1., 0.], dtype=FLOAT)
    return math.degrees(math.atan2(float(axis[0]), float(axis[1])))


def radial_dev(arm, yaw, roll, forearm, side, pitch=None):
    """Deg the palm's long axis leans toward the thumb side (+) or the little-finger side (-) of the forearm:
    the wrist's lateral bend, measured on the palm axis the way the render has it. +side*0 is never right: the
    thumb sits toward the keys' far end on each hand, so the thumb direction is -side on the world x."""
    from .kinematics import q_mat3
    p = q_mat3(arm.palm_q(yaw, roll, pitch)) @ np.array([0., 1., 0.], dtype=FLOAT)
    f = np.asarray(forearm, FLOAT)
    fn = float(np.linalg.norm(f))
    if fn < 1e-9:
        return 0.
    f = f / fn
    p = p - (p @ f) * f
    th = np.array([-side, 0., 0.], dtype=FLOAT)
    th = th - (th @ f) * f
    n = np.linalg.norm(th)
    if n < 1e-9:
        return 0.
    return math.degrees(math.asin(max(-1., min(1., float(p @ th) / n))))


def turn_to_keys(arm, wrist, yaw, roll, elbow, tol=KEY_TOL, floor=KEY_FLOOR,
                 travel=KEY_TRAVEL, step=KEY_STEP, rolls=(0.,), strict=False,
                 side=0., radial_max=KEY_RADIAL_MAX, ulnar_max=KEY_ULNAR_MAX,
                 yaw_bounds=SETTLE_YAW_BOUNDS):
    """((yaw, roll), palm-vs-forearm deg) for a hand at ``wrist`` on the forearm from ``elbow``: aims toward the
    progressively damped palm yaw ``damped_palm_yaw(forearm_yaw, side)`` instead of blindly folding the wrist
    all the way down to ``floor`` to chase 0 deg on the keys.

    CRITICAL SAFETY INVARIANT: Never returns a broken pose below ``floor`` when a straighter legal pose exists
    inside ``yaw_bounds`` (even when ``strict=True``!). If even the straightest pose inside ``yaw_bounds`` sits
    below ``floor``, returns the straightest legal pose (maximum ``palm_vs``) rather than leaving the wrist folded.
    """
    forearm = np.asarray(wrist, FLOAT)[:3] - np.asarray(elbow, FLOAT)
    fn = float(np.linalg.norm(forearm))
    f = forearm / max(fn, 1e-9)
    forearm_yaw = math.degrees(math.atan2(float(forearm[0]), float(forearm[1]))) if fn > 1e-9 else 0.
    target_pyaw = damped_palm_yaw(forearm_yaw, side)

    r_lo, r_hi = hand_roll_bounds(side) if side else ROLL_BOUNDS
    roll = float(np.clip(roll, r_lo, r_hi))
    yaw_c = float(np.clip(yaw, yaw_bounds[0], yaw_bounds[1]))
    here_err = abs(finger_deg(arm, yaw_c, roll) - target_pyaw)
    here_palm = palm_vs(arm, yaw_c, roll, forearm)
    here_dev = radial_dev(arm, yaw_c, roll, f, side) if side else 0.
    here_ok = (here_palm >= floor) and (not side or (-ulnar_max <= here_dev <= radial_max))
    if here_err <= tol and here_ok:
        return (yaw_c, roll), here_palm

    # Build a complete candidate yaw grid inside yaw_bounds (covering both local steps and full rescue range)
    y_lo, y_hi = float(yaw_bounds[0]), float(yaw_bounds[1])
    y_grid = np.arange(math.ceil(y_lo / step) * step, y_hi + 1e-9, step)
    if len(y_grid) == 0:
        y_grid = np.array([yaw_c])
    # Sort nearest current yaw first so ties preserve smooth motion
    y_order = y_grid[np.argsort(np.abs(y_grid - yaw_c))]

    best_ok = None          # (score, y, r, d) for poses satisfying palm >= floor and dev caps
    best_floor = None       # (score, y, r, d) for poses satisfying palm >= floor (ignoring radial/ulnar cap)
    best_straight = (here_palm, yaw_c, roll)   # fallback: straightest possible wrist inside yaw_bounds

    for droll in rolls:
        r = roll + droll
        if not (r_lo <= r <= r_hi):
            continue
        r_pen = abs(droll) * 0.35
        for y in y_order:
            y = float(y)
            d = palm_vs(arm, y, r, forearm)
            if d > best_straight[0] + 1e-6:
                best_straight = (d, y, r)
            if d < floor:
                continue
            err = abs(finger_deg(arm, y, r) - target_pyaw)
            # Progressive score: stay near damped target, penalize losing wrist angle below 162 deg, stay near current yaw
            sc = err + r_pen + 0.12 * abs(y - yaw_c) + 0.45 * wrist_bend_residual(d)
            if best_floor is None or sc < best_floor[0]:
                best_floor = (sc, y, r, d)
            dev = radial_dev(arm, y, r, f, side) if side else 0.
            if side and (dev > radial_max or -dev > ulnar_max):
                continue
            if best_ok is None or sc < best_ok[0]:
                best_ok = (sc, y, r, d)

    if best_ok is not None:
        return (best_ok[1], best_ok[2]), best_ok[3]
    if best_floor is not None:
        return (best_floor[1], best_floor[2]), best_floor[3]
    # Even if strict=True, never keep a wrist stuck below floor when a straighter legal pose exists
    if best_straight[0] > here_palm + 0.5 or not strict:
        return (best_straight[1], best_straight[2]), best_straight[0]
    return (yaw_c, roll), here_palm


def _palm_angles(solver, yaw, roll):
    """(palm yaw: + fingers toward the high keys, little-finger side tilt: + higher), deg."""
    from .motion import Spacing
    if not hasattr(solver, '_spacing_lateral'):
        solver._spacing_lateral = Spacing(solver).lateral
    palm = solver.palm(np.zeros(3, dtype=FLOAT), yaw, roll)[:3, :3]
    forward, across = palm @ np.array([0., 1., 0.], dtype=FLOAT), palm @ solver._spacing_lateral
    return (math.degrees(math.atan2(forward[0], forward[1])),
            math.degrees(math.asin(across[2] / np.linalg.norm(across))))


def _calibration(solver):
    """Linear map of the (yaw, roll) parameters onto palm yaw and tilt (exact for yaw; roll near linear)."""
    if not hasattr(solver, '_orientation_map'):
        y0, t0 = _palm_angles(solver, 0., 0.)
        y1, _ = _palm_angles(solver, 1., 0.)
        _, t1 = _palm_angles(solver, 0., 1.)
        solver._orientation_map = (y0, y1 - y0, t0, t1 - t0)
    return solver._orientation_map


def standard_shoulder(solver):
    """The shoulder of the standard seat (``STANDARD_SHOULDER``) for this hand."""
    return _standard_shoulder(solver.arm, solver.rig.neutral_wrist[solver.hand])


def natural_orientation(solver, wrist, shoulder=None, elbow=None, keys=True):
    """(yaw, roll) parameters of the relaxed hand with the wrist at ``wrist`` (world), its forearm from ``shoulder``:
    the standard seat's (``standard_shoulder``) unless given (the hand on the lap: the actual body's).
    ``elbow`` (world) replaces the elbow the standard seat's natural hang predicts: the second orientation pass
    hands it the elbow the swing curve actually places, so the comfort corridor sees the arm the render will have
    (the trunk holds that elbow wide, and the forearm's own yaw grows from 4 deg to 11-39 -- the palm was left bent
    against it while the corridor, reading the natural hang, thought the wrist was straight).
    ``keys``: the hand is over the keyboard, so the yaw turns to the keys (``KEY_AIM``) instead of only continuing
    the forearm -- see the constant. False for the hand on the lap, where there is no keyboard to point down."""
    y0, dy, t0, dt = _calibration(solver)
    arm = solver.arm
    shoulder = standard_shoulder(solver) if shoulder is None else np.asarray(shoulder, FLOAT)
    if elbow is None:
        try:
            elbow = closest_elbow(shoulder, np.asarray(wrist, FLOAT), arm.l1, arm.l2, arm.side)
        except ValueError:
            elbow = None
    if elbow is None:
        forearm_yaw = 0.
    else:
        forearm = np.asarray(wrist, FLOAT) - np.asarray(elbow, FLOAT)
        forearm_yaw = math.degrees(math.atan2(forearm[0], forearm[1]))
    # Progressively damped default orientation: follows forearm strongly as forearm angle grows
    # so the wrist resists bending past ~155-160 deg and never casually drops toward 135 deg.
    if KEY_AIM and keys and elbow is not None:
        want_pyaw = damped_palm_yaw(forearm_yaw, arm.side)
        yaw = float(np.clip((want_pyaw - y0) / dy, SETTLE_YAW_BOUNDS[0], SETTLE_YAW_BOUNDS[1]))
    else:
        yaw = float(np.clip((HAND_FOLLOW * forearm_yaw - y0) / dy, SETTLE_YAW_BOUNDS[0], SETTLE_YAW_BOUNDS[1]))
    roll = (-LITTLE_SIDE_DOWN - t0) / dt
    key_aimed = bool(KEY_AIM and keys and elbow is not None)
    if key_aimed:
        (yaw, roll), _ = turn_to_keys(arm, wrist, yaw, roll, elbow, strict=False, side=arm.side)
    if PALM_CORRIDOR and abs(dy) > 1e-9 and elbow is not None:
        now = palm_forearm_deg(solver, wrist, yaw, roll, shoulder, elbow=elbow)
        soft = KEY_FLOOR if key_aimed else PALM_SOFT_DEG
        if now < soft:
            full = float(np.clip((forearm_yaw - y0) / dy, SETTLE_YAW_BOUNDS[0], SETTLE_YAW_BOUNDS[1]))
            far = palm_forearm_deg(solver, wrist, full, roll, shoulder, elbow=elbow)
            if far > now:
                frac = 1. if far <= soft else min(1., (soft - now) / max(far - now, 1e-6))
                yaw = yaw + frac * (full - yaw)
    return np.array([yaw, roll], dtype=FLOAT)
