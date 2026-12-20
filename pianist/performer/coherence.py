"""Hand poses that read as one movement: free early releases and orientation coherence.

Anchor poses are solved one touch at a time. A single-finger touch leaves the
wrist's yaw and roll almost free, so neighbouring anchors can turn the hand in
opposite directions and the path between them twists. ``settle`` re-solves a pose
from where it is, keeping every contact on its key, while pulling the wrist
toward a target vector (the neighbours' orientation, or the wrist path for an
intermediate pose). A few Jacobi rounds over all anchors run in parallel.

``free_releases`` lets a key go earlier only where the pedal keeps the sound
identical (``pedal_release``), when the wrist would otherwise have to rush to its
next position. The audio does not change.
"""
import math

import numpy as np

from .checks import stretched
from . import fast_settle
from .anchors import KEY_TRAVEL
from .kinematics import DIGITS, FLOAT
from .arm import closest_elbow
from .posture import SETTLE_YAW_BOUNDS, natural_orientation, standard_shoulder, wrist_bend_residual
from .motion import SIDEWAYS_FREE, pad_residual, sweeps, DEPART_DELAY, FLOOR_SCALE, MOVE_BASE_SECONDS, MOVE_SPEED, UNHURRIED, KeyFloor, KeySurface
from .pose import (CONTACT_TOLERANCE, HOVER_TOLERANCE, RELAXED, hand_shape, ROLL_BOUNDS, VALUE_SCALE, WEB_SCALE,
                   WHITE_BACK_MARGIN, YAW_BOUNDS, HandPose, PoseSolver, hand_roll_bounds, wrist_steps)

NEIGHBOUR_SECONDS = .6          # gaussian width of the orientation smoothing over anchors
COHERENCE_ROUNDS = 2
ORIENTATION_PULLS = (np.array([.08, .03, .015, 1., 1.], dtype=FLOAT),   # x, y, z (m), yaw, roll (deg) per unit, toward the
                     np.array([.08, .03, .015, 4., 4.], dtype=FLOAT))   # target: tight first, looser if a key would be lost
FIGURE_PULLS = (np.array([.002, .002, .002, .5, .5], dtype=FLOAT),      # stationary figure: hold one calm shared wrist pose
                np.array([.005, .005, .005, 1.5, 1.5], dtype=FLOAT),
                np.array([.04, .03, .015, 4., 4.], dtype=FLOAT))
LATERAL_SCALE = 6.              # deg per unit: a playing finger stays square to the hand; the hand moves over its key
THUMB_LATERAL_SCALE = 25.       # ... the thumb reaches sideways under the hand by technique
LATERAL_FREE = SIDEWAYS_FREE    # deg a finger swings sideways on its key without strain (motion.SIDEWAYS_FREE) ...
WEB_STRAIN = 4.                 # deg per unit two contact fingers open beyond the web's free opening (Rig.web)
LATERAL_HINGE = 4.              # ... beyond it, deg per unit: the hand moves over the key instead. Soft against the
                                # contact (1 mm off the key = 5 units), and a settle that loses a key is not taken
NEUTRAL_ORIENTATION = np.array([15., 7.], dtype=FLOAT)                # pull yaw/roll toward natural forearm alignment & radial-high MCP arch
                                                         # orientation on its forearm (posture.natural_orientation)
RADIAL_CAP = 12.                # deg the palm may lean toward the thumb side while a key is played (posture.KEY_RADIAL_MAX):
                                # a modest thumb-side lean reads fine -- the user finds ten-odd degrees barely noticeable --
                                # but past that the hand reads wrenched; the render sat radial on 15% of the right hand's
                                # played frames (p50 8, p90 13, worst 33 deg) before the wall
ULNAR_CAP = 15.                 # deg the palm may lean toward the little finger side while a key is played (posture.KEY_ULNAR_MAX):
                                # the side real playing bends toward freely, yet the user's screenshot shows a deep ulnar kink
                                # (26 deg, palm 151) as by far the ugliest read -- a wall here is what makes the solve spend
                                # its wrist travel (+-5 cm) and move the forearm instead, which is exactly what a real player
                                # does (measured before the wall: 70% of the left hand's played frames past 15 deg, worst 44)
RADIAL_SCALE = 3.               # deg per unit past the cap: soft (1 mm off a key = 5 units) so a chord that truly needs it
                                # keeps its keys, but the solve now has a reason to spend its wrist travel and finger
                                # swing instead of wrenching the hand over
POSITION_TRAVEL = .05
PALM_HEIGHT = .032              # wrist poised cleanly above keys while PALM_PITCH (20.5 deg) domes the MCP bridge proudly above
PALM_SCALE = .004               # stays off the keys and the fingers reach down arched (m per unit, one-sided)
CENTRE_SCALE = .001             # pad pulled toward its key's centre line (m per unit): the finger's sides stay off the neighbours


def settle(solver, contacts, vector, values, target, pull, iterations=25, front=None, black_near=False, elbow=None):
    """Pose keeping ``contacts`` with the wrist pulled toward ``target`` (x, y, z, yaw, roll); ``front``: white-key
    pads preferably within this of their key's front edge (m) instead of ``WHITE_FRONT_CLEAR`` before the black keys.
    ``elbow`` (optional world 3-vector): the placed elbow from ``elbow_swing`` so progressive wrist-bend damping
    acts against the exact rendered forearm.

    The contact fingers' skin stays above the key tops, seen as a continuous surface (``KeySurface``,
    bilinear), so a finger pressing a white key rises over the black keys behind it, raising the
    wrist when it must; the flat-topped cell lookup of the anchor solve would stall this local solve."""
    if not hasattr(solver, 'key_surface'):
        solver.key_surface = KeySurface(solver.heightfield) if solver.heightfield is not None else None
    surface = solver.key_surface
    if not hasattr(solver, 'white_top'):
        solver.white_top = KeyFloor(solver.regions).white_top
    vector = np.asarray(vector, FLOAT)
    target = np.asarray(target, FLOAT)
    values = {d: np.array(v, FLOAT) for d, v in values.items()}
    digits = sorted({c.digit for c in contacts})
    fingers = solver.rig.fingers[solver.hand]
    travel = 0.075 if elbow is not None else POSITION_TRAVEL
    r_lo, r_hi = hand_roll_bounds(solver.arm.side)
    lower = np.r_[vector[:3] - travel, SETTLE_YAW_BOUNDS[0], r_lo,
                  np.concatenate([fingers[d].lower for d in digits]) if digits else []]
    upper = np.r_[vector[:3] + travel, SETTLE_YAW_BOUNDS[1], r_hi,
                  np.concatenate([fingers[d].upper for d in digits]) if digits else []]
    # start just inside the joint limits: a joint starting on its limit stalls the bounded solve (every step the
    # clip bends back fails), and the pose stays where it began
    margin = np.r_[np.zeros(3), np.full(len(lower) - 3, START_MARGIN)]
    x = np.clip(np.r_[vector, np.concatenate([values[d] for d in digits]) if digits else []], lower + margin, upper - margin)
    depths = {c.pitch: max(0., c.depth) for c in contacts}
    stretch = stretched(depths)
    vals = dict(values)
    natural = natural_orientation(solver, vector[:3], elbow=elbow)
    # The wrist's lateral-bend wall + progressive asymptotic 135 deg barrier: uses the placed elbow when provided
    # (stages 4.6 reaim & 4.65 attitude), else the standard seat's natural hang (stage 3).
    radial = None
    try:
        arm = solver.arm
        el = (np.asarray(elbow, FLOAT) if elbow is not None
              else closest_elbow(standard_shoulder(solver), np.asarray(vector[:3], FLOAT),
                                 arm.l1, arm.l2, arm.side))
        f = (np.asarray(vector[:3], FLOAT) - el)
        f /= max(np.linalg.norm(f), 1e-9)
        thumb = np.array([-arm.side, 0., 0.], dtype=FLOAT)
        thumb -= (thumb @ f) * f
        n = np.linalg.norm(thumb)
        if n > 1e-9:
            thumb /= n
            # [0:3]=f_unit, [3:6]=thumb_unit, [6]=rcap, [7]=ucap, [8]=scale, [9]=enabled,
            # [10:13]=live elbow xyz, [13]=live_elbow_enabled (gives LM exact 3D d(palm_deg)/d(x,y,z)!)
            radial = np.array([*f, *thumb, RADIAL_CAP, ULNAR_CAP, RADIAL_SCALE, 1.,
                               float(el[0]), float(el[1]), float(el[2]), 1. if elbow is not None else 0.], dtype=FLOAT)
    except ValueError:
        pass
    free_digits = [d for d in DIGITS if d not in digits]
    shape = hand_shape(solver.span(depths))
    # free fingers preferably clear the keys keeping their curve (the knuckle opened FREE_CURVED_LIFT), so the wrist
    # stays high enough for them where the chord allows it; never at a cost to the contacts (re-settled without)
    curved_free = {d: shape[d] + np.array([0., FREE_CURVED_LIFT, 0., 0.], dtype=FLOAT) for d in free_digits}
    curved = [True]
    web_hard = solver.web_limit(digits)
    web_free = solver.web_limit(digits, solver.rig.web(solver.hand)[2])
    # Inside a stationary figure or fast mixed black/white passage (e.g. arpeggios, La Campanella leaps),
    # white keys may play up to WHITE_BACK_MARGIN (4 mm) in front of the black keys so the wrist keeps a
    # calm constant depth instead of sawing +-25 mm back and forth in Y (KeySurface 3D clearance stays full).
    white_clear = (WHITE_BACK_MARGIN if (black_near or any(c.depth < 0. and solver.regions.is_black(c.pitch) for c in contacts))
                   else WHITE_FRONT_CLEAR)

    def unpack(v):
        for i, d in enumerate(digits):
            vals[d] = v[5 + 4 * i: 9 + 4 * i]
        return solver.palm(v[:3], v[3], v[4])

    def residuals(v):
        palm = unpack(v)
        out = []
        if surface is not None:
            # every skin the key surface is asked about this evaluation, looked up together (KeySurface.many)
            skins, owns = {}, {}
            for c in contacts:
                skins[c.digit] = (palm @ solver.local_clearance(c.digit, vals))[:3].T
                owns[c.digit] = c.pitch
            for d in free_digits:
                skins[('lifted', d)] = (palm @ solver.local_clearance(d, {**vals, d: FREE_LIFTED[d != 1]}))[:3].T
                owns[('lifted', d)] = None
                if curved[0]:
                    skins[('curved', d)] = (palm @ solver.local_clearance(d, {**vals, d: curved_free[d]}))[:3].T
                    owns[('curved', d)] = None
            keys = list(skins)
            hits = dict(zip(keys, surface.many([(skins[k], owns[k]) for k in keys], depths)))
        for c in contacts:
            hover = c.depth < 0.
            point = solver.contact_point(solver.pad_world(c.digit, vals, palm))
            out.append(solver.regions.residual(c.pitch, c.depth, point) / (HOVER_TOLERANCE if hover else CONTACT_TOLERANCE))
            if not hover:
                out.append([(point[0] - solver.regions.centre(c.pitch)[0]) / CENTRE_SCALE])
                if not solver.regions.is_black(c.pitch):
                    # a white key played close to the black keys catches their corners with the fingertip's sides
                    edge = (solver.regions.black_front - white_clear if front is None
                            else solver.regions.keys[c.pitch]['bounds_min'][1] + front)
                    out.append([max(0., point[1] - edge) / WHITE_FRONT_SCALE])
                else:
                    # a black key pressed at its very front edge: the pad slips off it, and its short travel is lost
                    edge = solver.regions.keys[c.pitch]['bounds_min'][1] + BLACK_FRONT_IN
                    out.append([max(0., edge - point[1]) / BLACK_FRONT_SCALE])
                out.append(pad_residual(solver, c.digit, vals[c.digit], palm))
                if c.digit == 1:
                    # the thumb's last phalanx runs along its key (it plays with the side of its tip at the key's front);
                    # lying across, its joint rides over the next key and sinks into it as the key goes down
                    out.append([thumb_tip_angle(solver, vals, palm) / THUMB_TIP_SCALE])
            if surface is not None:
                skin = skins[c.digit]
                out.append(surface.clearance_of(hits[c.digit], skin, c.pitch, brush=stretch) / FLOOR_SCALE)
        if surface is not None:
            # Room for the fingers not on a key: lifted (as far as a free finger lifts) they clear the keys,
            # so a hand rolled or lowered onto its little-finger side comes back up.
            for d in free_digits:
                skin = skins[('lifted', d)]
                out.append(np.maximum(0., hits[('lifted', d)][0] - skin[:, 2]) / FREE_CLEAR_SCALE)
                if curved[0]:
                    skin = skins[('curved', d)]
                    out.append(np.maximum(0., hits[('curved', d)][0] - skin[:, 2]) / FREE_CURVED_SCALE)
        out.append(_order(solver, contacts, vals))
        out.append(np.array([vals[c.digit][0] / (THUMB_LATERAL_SCALE if c.digit == 1 else LATERAL_SCALE) for c in contacts], dtype=FLOAT))
        out.append(lateral_hinge(digits, vals))
        # the web between the contact fingers: a wall at its limit, strain beyond its free opening
        out.append(web_hard(vals))
        out.append(web_free(vals) * (WEB_SCALE / WEB_STRAIN))
        out.append((v[:5] - target) / pull)
        out.append([max(0., solver.white_top + PALM_HEIGHT - v[2]) / PALM_SCALE])
        out.append((v[3:5] - natural) / NEUTRAL_ORIENTATION)
        if radial is not None:
            p = palm[:3, 1]
            p = p / max(float(np.linalg.norm(p)), 1e-9)
            if len(radial) >= 14 and radial[13] > 0.:
                f_live = v[:3] - radial[10:13]
                fn = float(np.linalg.norm(f_live))
                f_vec = f_live / max(fn, 1e-9)
                th = np.array([-solver.arm.side, 0., 0.], dtype=FLOAT)
                th = th - float(th @ f_vec) * f_vec
                tn = float(np.linalg.norm(th))
                th_vec = th / tn if tn > 1e-9 else radial[3:6]
            else:
                f_vec, th_vec = radial[:3], radial[3:6]
            pdot = float(p @ f_vec)
            pp = p - pdot * f_vec
            dev = math.degrees(math.asin(max(-1., min(1., float(pp @ th_vec)))))
            over = max(0., dev - radial[6]) + max(0., -dev - radial[7])   # + toward the thumb, - toward the little finger
            palm_deg = 180. - math.degrees(math.acos(max(-1., min(1., pdot))))
            out.append([over / radial[8], wrist_bend_residual(palm_deg)])
        for d in digits:
            out.append((vals[d] - shape[d]) / VALUE_SCALE)
        return np.concatenate(out)

    has_pressed = any(c.depth >= 0. for c in contacts)

    def contact_error(v):
        palm = unpack(v)
        return max((float(np.max(np.abs(solver.regions.residual(c.pitch, c.depth,
                                                                solver.contact_point(solver.pad_world(c.digit, vals, palm))))))
                    for c in contacts if c.depth >= 0. or not has_pressed), default=0.)

    steps = wrist_steps(len(digits))
    if elbow is not None:
        iterations = max(iterations, 40)
    start = x.copy()
    if surface is not None and fast_settle.require():
        # the same solve compiled (fast_settle), retry without the curved free fingers included
        ordered = sorted(contacts, key=lambda c: c.digit)
        edges, blacks = [], []
        for c in ordered:
            black = solver.regions.is_black(c.pitch)
            blacks.append(black)
            edges.append(solver.regions.keys[c.pitch]['bounds_min'][1] + BLACK_FRONT_IN if black
                         else solver.regions.black_front - white_clear if front is None
                         else solver.regions.keys[c.pitch]['bounds_min'][1] + front)
        prob = fast_settle.problem(ordered, digits, start, lower, upper, values, depths, edges, blacks,
                                   [solver.regions.centre(c.pitch)[0] for c in ordered], target, pull, natural, shape,
                                   curved_free, np.array(FREE_LIFTED), stretch, steps, iterations, True, radial)
        x, used = fast_settle.solve(fast_settle.pack(solver), prob)
        x = np.asarray(x, FLOAT)
    else:
        x, used = PoseSolver._levenberg_marquardt(residuals, start, lower, upper, steps, iterations)
        if free_digits and surface is not None and contact_error(x) > CONTACT_TOLERANCE * 2.5:
            curved[0] = False      # the curved free fingers held the hand off its keys (an octave's middle fingers)
            x, more = PoseSolver._levenberg_marquardt(residuals, start, lower, upper, steps, iterations)
            used += more
    palm = unpack(x)
    error, targets, clearance = 0., {}, 0.
    for c in contacts:
        point = solver.contact_point(solver.pad_world(c.digit, vals, palm))
        targets[c.digit] = point
        if c.depth >= 0. or not has_pressed:
            error = max(error, float(np.max(np.abs(solver.regions.residual(c.pitch, c.depth, point)))))
        pen = solver.clearance_residual(c.digit, vals, palm, depths, c.pitch)
        clearance = max(clearance, float(pen.max()) * .0005 if len(pen) else 0.)
    return HandPose(np.array(x[:3], dtype=FLOAT), float(x[3]), float(x[4]), {d: np.array(v, dtype=FLOAT) for d, v in vals.items()},
                    error, error <= CONTACT_TOLERANCE * 2.5, used, targets, clearance)


FREE_LIFTED = (np.array([0., 20., 8., 8.], dtype=FLOAT),     # a free thumb and finger lifted clear of the keys
               np.array([0., 20., 20., 10.], dtype=FLOAT))   # (lateral, lift, PIP, DIP)
FREE_CLEAR_SCALE = .002         # m per unit: its skin below the key tops
FREE_CURVED_LIFT = 10.          # deg a free finger keeping its curve opens its knuckle to clear the keys ...
FREE_CURVED_SCALE = .01         # ... m per unit (a preference: far below a contact, 1 mm off its key = 5 units)
WHITE_FRONT_CLEAR = .012        # white-key pads preferably this far in front of the black keys ...
WHITE_FRONT_SCALE = .002        # ... m per unit (soft: a chord may still need them further in)
BLACK_FRONT_IN = .012           # black-key pads preferably this far behind the black key's front ...
BLACK_FRONT_SCALE = .002        # ... m per unit (soft, like WHITE_FRONT_CLEAR)
THUMB_TIP_SCALE = 10.          # deg per unit: the thumb's last phalanx off its key's long axis
ORDER_SCALE = .002              # m per unit: chord fingers 2..5 keep their order across the palm


WIDE_STARTS = [np.array([0., dy, dz, dyaw, 0.], dtype=FLOAT)    # wrist starts tried for a stretched hand: back from the
               for dy in (0., -.02, -.04) for dz in (0., -.015, -.03) for dyaw in (-10., 0., 10.)]   # keys, lower, turned
WIDE_START_PULL = np.array([.005, .005, .005, 3., 3.], dtype=FLOAT)   # m, deg per unit: the wrist taken to a start
WIDE_FRONT = .012               # ... each also with its white-key pads near the key's front edge (an octave's thumb and
                                # little finger play the front of their keys: the hand's widest span is at the fingertips)
WIDE_COARSE_ITERATIONS = 15     # every start is taken this far and scored (its rank barely changes after) ...
WIDE_KEEP = 3                   # ... and the best few settled fully
WIDE_ITERATIONS = 60
THUMB_SINK_WEIGHT = 2.          # the thumb's side lying on the next key reads worst
START_MARGIN = .1               # deg: a settle starts its angles this far inside their limits (``settle``)
WIDE_CLEAN = 1.                 # mm: a stretched hand whose plain settle sinks no deeper than this is not searched
WIDE_CLEAN_CONTACT = .0005      # m: ... when it is this close to its keys (off them, it is searched anyway)


def sunk(solver, contacts, pose):
    """Per contact: mm its finger's skin is inside keys other than its own (``Heightfield.escape``)."""
    palm = solver.palm(pose.wrist, pose.yaw, pose.roll)
    depths = {c.pitch: max(0., c.depth) for c in contacts}
    out = []
    for c in contacts:
        skin = (palm @ solver.local_clearance(c.digit, pose.values))[:3].T
        out.append(float(solver.heightfield.escape(skin, depths, (c.pitch, np.ones(len(skin), bool))).max(initial=0.)) * 1000)
    return out


def sink(solver, contacts, pose):
    """Score of a pose: mm the contact fingers' skin sinks into keys other than their own (the thumb's weighted),
    plus a tenth of the thumb's last phalanx angle off its key (deg)."""
    score = sum(mm * (THUMB_SINK_WEIGHT if c.digit == 1 else 1.) for c, mm in zip(contacts, sunk(solver, contacts, pose)))
    if any(c.digit == 1 and c.depth >= 0. for c in contacts):
        score += abs(thumb_tip_angle(solver, pose.values, solver.palm(pose.wrist, pose.yaw, pose.roll))) / 10
    return score


def inner(contacts):
    """Indices of the contacts between the chord's lowest and highest key: the fingers the hand's span leaves free
    to choose (the outer two set the span)."""
    if len(contacts) < 3:
        return []
    pitches = [c.pitch for c in contacts]
    return [i for i, p in enumerate(pitches) if min(pitches) < p < max(pitches)]


def wide_settle(solver, contacts, vector, values, target, pull, limit, black_near=False, elbow=None):
    """``settle`` for a stretched hand (``stretched``: an octave). The local solve stays in the basin it starts in, and
    a wide hand has several: the thumb's joint lying across the next key, or the wrist back and low with the thumb
    along its key. Settle from each of ``WIDE_STARTS`` (and near the keys' front edge), then toward ``target``; keep
    the pose within ``limit`` whose fingers sink least (``sink``), else the closest. Every start is scored after
    ``WIDE_COARSE_ITERATIONS``; the ``WIDE_KEEP`` best go on. A plain settle on its keys (``WIDE_CLEAN_CONTACT``) that sinks
    nowhere (``WIDE_CLEAN``) is kept without the search; one off its keys is no reason to stop looking. None without a heightfield."""
    if solver.heightfield is None:
        return None
    vector = np.asarray(vector, FLOAT)
    plain = settle(solver, contacts, vector, values, target, pull, black_near=black_near, elbow=elbow)
    if plain.contact_error <= min(limit, WIDE_CLEAN_CONTACT) and max(sunk(solver, contacts, plain)) <= WIDE_CLEAN:
        return plain                     # on its keys and nothing sinks where it starts: no other basin to look for
    coarse = []
    for front in (None, WIDE_FRONT):
        for start in WIDE_STARTS:
            p = settle(solver, contacts, vector, values, vector + start, WIDE_START_PULL, WIDE_COARSE_ITERATIONS, front, black_near=black_near, elbow=elbow)
            coarse.append((sink(solver, contacts, p), front, p))
    coarse.sort(key=lambda c: c[0])
    return least_sunk(solver, contacts, [settle(solver, contacts, vector_of(p), p.values, target, pull, WIDE_ITERATIONS, front, black_near=black_near, elbow=elbow)
                                         for _, front, p in coarse[:WIDE_KEEP]], limit)


def least_sunk(solver, contacts, poses, limit):
    """Of ``poses``, the one within ``limit`` whose fingers sink least (``sink``), else the closest."""
    return min(poses, key=lambda p: (0, sink(solver, contacts, p)) if p.contact_error <= limit else (1, p.contact_error))


def thumb_tip_angle(solver, values, palm):
    """Top-view angle (deg) between the thumb's last bone and the keys' long axis."""
    name = solver.rig.fingers[solver.hand][1].names[-1]
    y = (palm @ solver.rig.bone_matrices(solver.hand, solver.identity, values, [name])[name])[:3, 1]
    return math.degrees(math.atan2(y[0], y[1]))


def lateral_hinge(digits, values):
    """Sideways swing of the contact fingers beyond ``LATERAL_FREE`` (scaled): an octave's spread is shared by the
    thumb and the little finger instead of one of them going to its limit."""
    return np.array([max(0., abs(values[d][0]) - LATERAL_FREE[d]) / LATERAL_HINGE for d in digits], dtype=FLOAT)


def _order(solver, contacts, vals):
    """Crossed or squeezed chord fingers (not the thumb): lateral gap of either finger half (proximal, distal)
    below 60% of relaxed (motion.Spacing.positions)."""
    if not hasattr(solver, 'spacing'):
        from .motion import Spacing
        solver.spacing = Spacing(solver)
    sp = solver.spacing
    digits = sorted(c.digit for c in contacts if c.digit >= 2)
    out = []
    for a, b in zip(digits, digits[1:]):
        need = sum(sp.whole_gaps[d] for d in range(a, b)) / .85 * .6
        out.append(np.maximum(0., need - (sp.positions(b, vals) - sp.positions(a, vals))) / ORDER_SCALE)
    return np.concatenate(out) if out else np.zeros(0, dtype=FLOAT)


def vector_of(pose):
    return np.r_[pose.wrist, pose.yaw, pose.roll]


def neighbour_targets(anchors, offsets=None, time_sigma=NEIGHBOUR_SECONDS, space_sigma=0.14, smooth_hover_xyz=True):
    """Per anchor (same hand, time order): own position, orientation smoothed over neighbours that are close in
    BOTH time (``time_sigma``) and keyboard position (``space_sigma``, m). Spatial gating prevents wide fast
    arpeggios (e.g. G2 -> B4 -> G2 in 0.3 s) from smearing bass yaw onto treble peaks and breaking wrist angles.
    ``offsets`` (yaw, roll per anchor) are added first."""
    out = []
    if not anchors:                 # a tail / single-hand clip can leave the other hand with no anchors
        return out
    times = np.array([a.time for a in anchors])
    vectors = np.array([vector_of(a.pose) for a in anchors], dtype=FLOAT)
    xs = vectors[:, 0]
    if offsets is not None:
        vectors[:, 3:] += np.asarray(offsets, FLOAT)
    for i, a in enumerate(anchors):
        wt = np.exp(-.5 * ((times - a.time) / max(time_sigma, 1e-4)) ** 2)
        wx = np.exp(-.5 * ((xs - xs[i]) / max(space_sigma, 1e-4)) ** 2) if space_sigma is not None else 1.0
        w = wt * wx
        target = vectors[i].copy()
        target[3:] = (w[:, None] * vectors[:, 3:]).sum(axis=0) / w.sum()
        # Inside a stationary figure (contiguous anchors sharing ``x_hint``), smooth wrist xyz too so the hand
        # stays centred over the figure instead of rocking toward whichever single finger happens to strike.
        if smooth_hover_xyz and a.hover:
            lo = i
            while lo > 0 and abs(anchors[lo - 1].x_hint - a.x_hint) <= 1e-4:
                lo -= 1
            hi = i
            while hi + 1 < len(anchors) and abs(anchors[hi + 1].x_hint - a.x_hint) <= 1e-4:
                hi += 1
            if hi > lo:
                wf = wt[lo:hi + 1]
                target[:3] = (wf[:, None] * vectors[lo:hi + 1, :3]).sum(axis=0) / wf.sum()
        out.append(target)
    return out


MOTION_CUT_SECONDS = 0.         # a key may sound at most this much shorter so the wrist is not forced to jump
# A key may lift before its note ends with the damper pedal down holding the sound (the score's sound is kept; the
# pedal is shown down from shortly before such a lift to the note's end): the hand leaves for its next position at a
# natural pace instead of flinging across at the last instant. Each key stays down at least PEDAL_MIN_PRESS, and
# through every pedal change of the score before its sound ends (and PEDAL_CHANGE_KEEP after it): a key already up
# when the pedal changes would be cut there, and the change would have to be hidden. A change within PEDAL_CHANGE_SLACK
# of the note's end is not held through: that is a legato note-off overlapping the next chord, cleared by the change.
PEDAL_MIN_PRESS = .1
RETURN_MIN_PRESS = .04           # ... but before the hand turns a figure back (motion.sweeps) it lets go this soon: the pedal
                                 # holds the sound and the hand comes back in the air, not over the keys
PEDAL_CHANGE_KEEP = .1
PEDAL_CHANGE_SLACK = .15


def free_releases(anchors, notes, strokes, max_cut=MOTION_CUT_SECONDS, pedal=True, pedal_changes=()):
    """Release keys earlier so the wrist can travel to its next position at a natural pace.

    Lifts that keep the sound identical (down to ``pedal_release``) are taken for an unhurried move.
    Where the wrist still could not make even its natural duration, the key is lifted earlier with
    an audible shortening of at most ``max_cut``, as a pianist does before a leap.
    ``anchors``: one hand's anchors with poses; ``strokes``: stroke timing by note.
    With ``pedal`` the key lifts for an unhurried move whatever the sound (held by the pedal, ``sound_release``),
    never before the score's last pedal change (``pedal_changes``: seconds of every damper up and down) before its end.
    Returns (sound-identical lifts, audible lifts, pedalled lifts)."""
    anchors = sorted(anchors, key=lambda a: a.time)
    changes = np.sort(np.asarray(pedal_changes, float))
    identical = audible = pedalled = 0
    turns = [back for _, back in sweeps(anchors, notes)]
    for (a, b), turn in zip(zip(anchors, anchors[1:]), turns):
        keep = set(b.held)
        ready = min((strokes[k].hover for k in b.incoming), default=b.time)
        natural = MOVE_BASE_SECONDS + float(np.linalg.norm(b.pose.wrist - a.pose.wrist)) / MOVE_SPEED
        unhurried_leave = ready - UNHURRIED * natural - DEPART_DELAY
        needed_leave = ready - natural - DEPART_DELAY
        for k in a.incoming + a.held:
            n = notes[k]
            if (k in keep and not (turn and pedal)) or n.release <= unhurried_leave:   # turning back: all let go
                continue
            lowest = max(n.earliest_release, n.onset + .05)
            if pedal:
                end = n.release - PEDAL_CHANGE_SLACK
                change = changes[np.searchsorted(changes, end) - 1] if len(changes) and changes[0] < end else -np.inf
                press = RETURN_MIN_PRESS if turn else PEDAL_MIN_PRESS
                new = min(n.release, max(unhurried_leave, n.onset + press, change + PEDAL_CHANGE_KEEP))
                if new < n.release - 1e-6:
                    if new >= n.pedal_release - 1e-9:
                        identical += 1
                    else:
                        pedalled += 1
                    n.release = new
                continue
            new = min(n.release, max(n.pedal_release, unhurried_leave, lowest))
            if new > needed_leave + 1e-6 and max_cut > 0:
                new = min(new, max(needed_leave, n.release - max_cut, lowest))
            if new < n.release - 1e-6:
                if new >= n.pedal_release - 1e-9:
                    identical += 1
                else:
                    audible += 1
                n.release = new
    for a in anchors:
        a.held = tuple(k for k in a.held if notes[k].held_at(a.time))
    return identical, audible, pedalled
