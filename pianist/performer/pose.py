"""Whole-hand pose solve: wrist (x, y, z, yaw, roll) and the four values of every contact finger.

Contacts are hard targets: the lowest point of the finger pad (a soft minimum over
the calibrated pad patch) lies on the key surface at the requested depth, inside
the key's playable region (the wide front part, or the narrow part between black
keys). Everything else is a soft preference toward the calibrated relaxed hand.
Bounded Levenberg-Marquardt in numpy; the wrist block of the Jacobian is exact
because pad points are rigid in the wrist frame for fixed finger values.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .checks import Heightfield, stretched
from .kinematics import DIGITS, FLOAT, SkinSet, q_mat3

PAD_SOFTMIN_METRES = .0005      # temperature of the pad's lowest-point soft minimum
X_MARGIN = .001                  # pad centre kept this far inside a key's side edges (neighbour contact is checked separately)
Y_FRONT_MARGIN = .006            # ... and behind the key's front edge
NARROW_TRANSITION = .002
WHITE_BACK_MARGIN = .004          # white-key pads stay this far in front of the black keys         # width of the front-to-narrow blend behind the black-key front
BLACK_DEPTH_REACH = .07          # how far into a key (from its front) a pad may land
CONTACT_TOLERANCE = .0002        # accepted pad-to-surface error (m)
HOVER_TOLERANCE = .0035          # soft target scale for free fingers hovering over a figure's other keys (m)
CLEARANCE_SCALE = .0005          # skin penetration into other keys, metres per residual unit

# Relaxed hand (contact_solver.HandModel.idle): thumb and the long fingers, keeping a natural convex MCP arch
# and gentle index-to-pinky flexion cascade (never flat/hyperextended +6 deg knuckles).
RELAXED = {
    1: np.array([0., -2., 8., 10.], dtype=FLOAT),
    2: np.array([0., -18., 22., 16.], dtype=FLOAT),
    3: np.array([0., -21., 25., 18.], dtype=FLOAT),
    4: np.array([0., -24., 28., 20.], dtype=FLOAT),
    5: np.array([0., -27., 31., 22.], dtype=FLOAT),
}
# The playing hand (values: sideways swing, knuckle lift, middle joint, last joint; a negative lift bends the knuckle
# down), the shape the contact fingers prefer and free fingers wait in. Its palm rises from the wrist
# (arm.PALM_PITCH = 20.5 deg) into a proud, vaulted MCP knuckle bridge (-24..-30 deg MCP flexion) while PIP/DIP stay
# soft and un-clawed (~26-29 / 20-21 deg) so the hand reads like an authentic concert pianist bridge, not flat or clawed.
# A hand spanning wide (an octave) flattens smoothly so the fingers lengthen while retaining a clean knuckle ridge.
ARCHED = {
    1: np.array([0., -4., 8., 10.], dtype=FLOAT),
    2: np.array([0., -24., 26., 20.], dtype=FLOAT),
    3: np.array([0., -27., 28., 21.], dtype=FLOAT),
    4: np.array([0., -29., 29., 21.], dtype=FLOAT),
    5: np.array([0., -30., 28., 20.], dtype=FLOAT),
}
FLAT = {
    1: np.array([0., 0., 6., 10.], dtype=FLOAT),
    2: np.array([0., -6., 22., 18.], dtype=FLOAT),
    3: np.array([0., -8., 22., 18.], dtype=FLOAT),
    4: np.array([0., -8., 22., 18.], dtype=FLOAT),
    5: np.array([0., -8., 22., 18.], dtype=FLOAT),
}
SPAN_ARCHED = .10                # m between the outermost keys' centres up to which the hand stays arched ...
SPAN_FLAT = .155                 # ... and from which it is flat (an octave's outer keys are ~.165 apart)


def span_share(span):
    """0 (arched) .. 1 (flat) for a hand whose outermost keys are ``span`` metres apart (smoothstep)."""
    x = min(max((span - SPAN_ARCHED) / (SPAN_FLAT - SPAN_ARCHED), 0.), 1.)
    return x * x * (3. - 2. * x)


def hand_shape(span):
    """{digit: preferred values} of a hand spanning ``span`` metres."""
    w = span_share(span)
    return {d: (ARCHED[d] + (FLAT[d] - ARCHED[d]) * w).astype(FLOAT) for d in DIGITS}
VALUE_SCALE = np.array([10., 18., 30., 25.], dtype=FLOAT)   # degrees per unit of preference residual (stiff lateral damping keeps fingers along palm axis)
WEB_SCALE = .5                  # degrees per unit two fingers open beyond the web's limit (kinematics.Rig.web): a wall
WRIST_SCALE = np.array([.04, .03, .025, 12., 5.], dtype=FLOAT)    # x, y, z (m), yaw, roll (deg; protects radial-high arch)
WRIST_TRAVEL = np.array([.08, .07, .05], dtype=FLOAT)
FOLLOW_WRIST_SCALE = np.array([.004, .004, .004, 2., 2.], dtype=FLOAT)   # frame correction: m and deg per unit
FOLLOW_VALUE_SCALE = 40.   # metres the wrist may leave its hint / neutral y, z
YAW_BOUNDS = (-25., 25.)   # wrist side bend; real hands ~-25 (thumb side) .. +35. +-15 stopped black-key octaves
SEEDS = ((0., 0., 0.), (0., 0., -.03), (-12., -.02, 0.), (12., .02, 0.))   # (yaw deg, wrist dx, dy m) starts
SEED_ITERATIONS = 12
SOLVE_ITERATIONS = 300     # cap of the finishing passes; a converged solve stops long before (bound_step)
WIDE_SEEDS = tuple((y, dx, dy) for y in (-12., 0., 12.) for dx in (-.03, 0., .03) for dy in (0., -.03))   # offline tables
ROLL_BOUNDS = (-20., 20.)


def hand_roll_bounds(side):
    """Anatomical radial-high roll bounds (deg) so the Index MCP stays highest (2 > 3 > 4 > 5) instead of
    hyper-pronating the pinky upward: L (side=-1) -> [-18, +3], R (side=+1) -> [-3, +18]."""
    return (-18., 3.) if side < 0 else (-3., 18.)
# Forward-difference steps: float32 resolves ~6e-8 m at the wrist's ~0.8 m, so a 10 um step (enough in float64)
# leaves the derivative ~1% noise; 50 um keeps it under 0.2%. Finger values (deg) keep their 0.01 deg.
POSITION_STEP = 5e-5
STEP_TOLERANCE = 1e-6    # LM stops when no variable moves more than this (float32 cannot resolve 1e-7 at 0.8 m)


def wrist_steps(fingers):
    """Difference steps for (x, y, z, yaw, roll) and four values per finger."""
    return np.r_[np.full(3, POSITION_STEP), 1e-2, 1e-2, np.full(4 * fingers, 1e-2)].astype(FLOAT)


@dataclass(frozen=True)
class Contact:
    digit: int
    pitch: int
    depth: float = 0.           # key travel below its top (0 .. anchors.KEY_TRAVEL m)


@dataclass
class HandPose:
    wrist: np.ndarray            # world position (m)
    yaw: float
    roll: float
    values: dict                 # digit -> 4 values (deg)
    contact_error: float = 0.    # worst pad-to-target error (m)
    ok: bool = True
    iterations: int = 0
    targets: dict = field(default_factory=dict)   # digit -> world pad point
    clearance: float = 0.        # worst skin penetration into another key (m)

    def vector(self):
        return np.r_[self.wrist, self.yaw, self.roll]


class KeyRegions:
    """Playable pad region of each key: wide front part, narrow part between black keys."""

    def __init__(self, keyboard):
        self.keys = {int(p): k for p, k in keyboard.items()}
        self.black_front = min(k['bounds_min'][1] for p, k in self.keys.items() if self._black(p))
        self.rows = {p: self._region(p) for p in self.keys}

    @staticmethod
    def _black(pitch):
        return (int(pitch) % 12) in (1, 3, 6, 8, 10)

    def is_black(self, pitch):
        return self._black(pitch)

    def _region(self, p):
        k = self.keys[p]
        lo, hi = k['bounds_min'], k['bounds_max']
        if self._black(p):
            wide = narrow = (lo[0] + X_MARGIN, hi[0] - X_MARGIN)
            return dict(top=hi[2], wide=wide, narrow=narrow, split=lo[1], y=(lo[1] + Y_FRONT_MARGIN, lo[1] + BLACK_DEPTH_REACH))
        # The rig's fingertips are wider than a white key's part between two black keys, so white
        # keys are played on their wide front part only (in front of the black keys).
        wide = (lo[0] + X_MARGIN, hi[0] - X_MARGIN)
        return dict(top=hi[2], wide=wide, narrow=wide, split=self.black_front,
                    y=(lo[1] + Y_FRONT_MARGIN, self.black_front - WHITE_BACK_MARGIN))

    def residual(self, pitch, depth, point):
        """(x, y, z) metres outside the region / off the surface."""
        r = self.rows[pitch]
        x, y, z = point
        s = 1. / (1. + math.exp(-max(-50., min(50., (y - r['split']) / NARROW_TRANSITION))))
        lo = (1 - s) * r['wide'][0] + s * r['narrow'][0]
        hi = (1 - s) * r['wide'][1] + s * r['narrow'][1]
        rx = max(0., lo - x) - max(0., x - hi)
        ry = max(0., r['y'][0] - y) - max(0., y - r['y'][1])
        return np.array([rx, ry, z - (r['top'] - depth)], dtype=FLOAT)

    def clamp(self, pitch, point):
        """``point`` moved onto the key's playable part (x, y; z kept)."""
        r = self.rows[pitch]
        x = min(max(float(point[0]), r['wide'][0]), r['wide'][1])
        y = min(max(float(point[1]), r['y'][0]), r['y'][1])
        return np.array([x, y, point[2]], dtype=FLOAT)

    def centre(self, pitch):
        r = self.rows[pitch]
        return np.array([(r['wide'][0] + r['wide'][1]) / 2, (r['y'][0] + r['split']) / 2, r['top']], dtype=FLOAT)


class PoseSolver:
    """One hand. ``rig``: kinematics.Rig."""

    def __init__(self, rig, hand, regions=None, heightfield=None):
        self.rig, self.hand = rig, hand
        self.heightfield = heightfield     # checks.Heightfield: contact fingers keep clear of other keys
        self.arm = rig.arms[hand]
        self.regions = regions or KeyRegions(rig.keyboard)
        self.identity = np.eye(4, dtype=FLOAT)
        self.neutral = rig.neutral_wrist[hand]
        self.wrist_travel = WRIST_TRAVEL.copy()   # per-solver: the raised playing wrist keeps the table's lower reach
        self._pad_cache = {}
        self._static = {}
        owner = rig.bone_owner[hand]
        self.pad_digits = {d: sorted({owner[b] for b in rig.fingers[hand][d].pad.bones if b in owner}) for d in DIGITS}
        self.clearance_skin = {}
        for d in DIGITS:
            skin = rig.fingers[hand][d].clearance
            own = [k for k, b in enumerate(skin.bones) if owner.get(b) == d]
            mask = skin.weights[:, own].sum(axis=1) >= .5      # the finger itself, not palm skin
            self.clearance_skin[d] = SkinSet(skin.bones, skin.weights[mask], skin.local[:, mask])
        self.clearance_digits = {d: sorted({owner[b] for b in self.clearance_skin[d].bones if b in owner})
                                 for d in DIGITS}

    # ----- geometry -----
    def span(self, pitches):
        """Metres between the centres of the outermost of ``pitches`` (0 for one key)."""
        xs = [self.regions.centre(p)[0] for p in pitches]
        return float(max(xs) - min(xs)) if xs else 0.

    def palm(self, wrist, yaw, roll, pitch=None):
        m = np.eye(4, dtype=FLOAT)
        m[:3, :3] = q_mat3(self.arm.palm_q(yaw, roll, pitch)) * self.arm.scale['wrist']
        m[:3, 3] = wrist
        return m

    def local_pad(self, digit, values):
        """Pad points (homogeneous) in the wrist frame; world = palm @ local."""
        return self._local('pad', digit, values)

    def local_clearance(self, digit, values):
        return self._local('clearance', digit, values)

    def _local(self, kind, digit, values):
        depends = self.pad_digits if kind == 'pad' else self.clearance_digits
        key = (kind, digit) + tuple(np.asarray(values[d]).tobytes() for d in depends[digit])
        hit = self._pad_cache.get(key)
        if hit is not None:
            return hit
        finger = self.rig.fingers[self.hand][digit]
        skin = finger.pad if kind == 'pad' else self.clearance_skin[digit]
        mats = self._skin_matrices(skin, values)
        acc = np.zeros((skin.weights.shape[0], 4), dtype=FLOAT)
        for k, name in enumerate(skin.bones):
            acc += skin.weights[:, k:k + 1] * (skin.local[k] @ mats[name].T)
        local = acc.T     # wrist-bone frame: world = arm_world @ W @ p = palm @ p, since palm = arm_world @ W
        if len(self._pad_cache) > 50000:
            self._pad_cache.clear()
        self._pad_cache[key] = local
        return local

    def _skin_matrices(self, skin, values):
        """rig.bone_matrices at the identity wrist (the wrist frame): the bones that move with the wrist are fixed,
        kept once per skin; the fingers' own come from their (memoised) chains."""
        static = self._static.get(id(skin))
        if static is None:
            rig, hand = self.rig, self.hand
            owner = rig.bone_owner[hand]
            static = self._static[id(skin)] = (
                {n: (self.identity if n == rig.wrist_bone[hand] else rig.neutral_wrist_inverse[hand] @ rig.neutral_bones[n])
                 for n in skin.bones if owner.get(n) is None},
                sorted({owner[n] for n in skin.bones if owner.get(n) is not None}))
        fixed, digits = static
        mats = dict(fixed)
        for d in digits:
            finger = self.rig.fingers[self.hand][d]
            mats.update(zip(finger.names, finger.local_matrices(values[d])))
        return mats

    def clearance_residual(self, digit, values, palm, depths, own_pitch, brush=False):
        """Escape distance of the finger's skin inside keys other than its own (scaled), fixed length."""
        if self.heightfield is None:
            return np.zeros(0, dtype=FLOAT)
        points = (palm @ self.local_clearance(digit, values))[:3].T
        own = None if own_pitch is None else (own_pitch, np.ones(len(points), bool))
        return self.heightfield.escape(points, depths, own, brush=brush) / CLEARANCE_SCALE

    @staticmethod
    def contact_point(points):
        """Soft lowest point of the pad: z by soft-min, x/y as its weighted centroid."""
        z = points[:, 2]
        w = np.exp(-(z - z.min()) / PAD_SOFTMIN_METRES)
        w /= w.sum()
        return w @ points

    def pad_world(self, digit, values, palm):
        return (palm @ self.local_pad(digit, values))[:3].T

    # ----- solve -----
    def solve(self, contacts, values=None, wrist=None, yaw=0., roll=0., x_hint=None, iterations=None, seeds=SEEDS,
              clearance=True):
        """Pose with every contact on its key; ``values`` seeds / fixes free fingers.

        Feasibility (``ok``) is the contacts alone. Key clearance of the contact fingers is minimised
        (``clearance=True``) and reported, not a gate: the key tops are piecewise flat and as a hard
        screen they make the search call reachable chords impossible."""
        iterations = SOLVE_ITERATIONS if iterations is None else iterations
        values = {d: np.array(v, FLOAT) for d, v in (values or {d: RELAXED[d] for d in DIGITS}).items()}
        for d in DIGITS:
            values.setdefault(d, RELAXED[d].copy())
        contacts = sorted(contacts, key=lambda c: c.digit)
        digits = [c.digit for c in contacts]
        if wrist is None:
            wrist = self.neutral.copy()
            if contacts:
                wrist[0] = np.mean([self.regions.centre(c.pitch)[0] for c in contacts]) \
                    - np.mean([self._reach_x(c.digit) for c in contacts])
        if x_hint is None:
            x_hint = wrist[0]
        fingers = self.rig.fingers[self.hand]
        r_lo, r_hi = hand_roll_bounds(self.arm.side)
        centre = np.array([x_hint, self.neutral[1], self.neutral[2] - .006], dtype=FLOAT)
        lower = np.r_[centre - self.wrist_travel, YAW_BOUNDS[0], r_lo,
                      np.concatenate([fingers[d].lower for d in digits]) if digits else []]
        upper = np.r_[centre + self.wrist_travel, YAW_BOUNDS[1], r_hi,
                      np.concatenate([fingers[d].upper for d in digits]) if digits else []]
        x = np.r_[wrist, yaw, roll, np.concatenate([values[d] for d in digits]) if digits else []]
        x = np.clip(x, lower, upper)
        # Natural radial-high playing roll prior (+10.5 deg on R, -10.5 deg on L -> Index MCP highest: 2 > 3 > 4 > 5)
        nat_roll = float(self.arm.side) * 10.5
        prior_wrist = np.r_[x_hint, self.neutral[1], self.neutral[2] - .006, 0., nat_roll]

        depths = {c.pitch: max(0., c.depth) for c in contacts}

        def unpack(v):
            vals = dict(values)
            for i, d in enumerate(digits):
                vals[d] = v[5 + 4 * i: 9 + 4 * i]
            return v[:3], v[3], v[4], vals

        stretch = stretched(c.pitch for c in contacts)
        web = self.web_limit(digits)
        shape = hand_shape(self.span(c.pitch for c in contacts))
        # the wrist's lateral-bend wall (coherence.RADIAL_CAP): the forearm from the rig's shoulder to this wrist,
        # the thumb direction folded into the forearm's plane -- the anchor pose too must earn a thumb-side lean
        from .arm import closest_elbow
        from .coherence import RADIAL_CAP, ULNAR_CAP, RADIAL_SCALE
        radial = None
        try:
            arm = self.arm
            elbow = closest_elbow(arm.pre_upper_world[:3, 3], np.asarray(wrist, FLOAT), arm.l1, arm.l2, arm.side)
            f = np.asarray(wrist, FLOAT) - np.asarray(elbow, FLOAT)
            f /= max(np.linalg.norm(f), 1e-9)
            thumb = np.array([-arm.side, 0., 0.], dtype=FLOAT)
            thumb -= (thumb @ f) * f
            n = np.linalg.norm(thumb)
            if n > 1e-9:
                thumb /= n
                radial = np.array([*f, *thumb, RADIAL_CAP, ULNAR_CAP, RADIAL_SCALE, 1.], dtype=FLOAT)
        except ValueError:
            pass

        def residuals(v, prior, clear):
            w, ya, ro, vals = unpack(v)
            palm = self.palm(w, ya, ro)
            out = [web(vals)]
            for c in contacts:
                point = self.contact_point(self.pad_world(c.digit, vals, palm))
                tol = HOVER_TOLERANCE if c.depth < 0. else CONTACT_TOLERANCE
                out.append(self.regions.residual(c.pitch, c.depth, point) / tol)
                if clear:
                    out.append(self.clearance_residual(c.digit, vals, palm, depths, c.pitch, stretch))
            out.append(prior * (v[:5] - prior_wrist) / WRIST_SCALE)
            if radial is not None:
                p = palm[:3, 1]
                pp = p - (p @ radial[:3]) * radial[:3]
                dev = math.degrees(math.asin(max(-1., min(1., float(pp @ radial[3:6])))))
                over = max(0., dev - radial[6]) + max(0., -dev - radial[7])   # + thumb side, - little-finger side
                out.append([prior * over / radial[8]])
            for d in digits:
                out.append(prior * (vals[d] - shape[d]) / VALUE_SCALE)
            return np.concatenate(out)

        steps = wrist_steps(len(digits))

        def touch(v):
            return residuals(v, .03, False)

        def reach(v):
            return residuals(v, .03, clearance)

        # The key surfaces are piecewise flat, so their clearance has poor gradients and stretched
        # chords have local minima: each wrist seed first reaches the keys, then adds key clearance;
        # the best seed is finished, and a last phase relaxes the hand while keeping both.
        from . import fast_settle       # (late: it reads this module's tables)
        if digits and self.heightfield is not None and fast_settle.require():
            # the same seeds, phases and solves compiled (fast_settle)
            x, it = fast_settle.solve_pose(fast_settle.pack(self), fast_settle.pose_problem(
                contacts, digits, x, lower, upper, values, depths, prior_wrist, shape, stretch, steps, seeds, SEED_ITERATIONS,
                iterations, clearance, radial))
            x = np.asarray(x, FLOAT)
        else:
            it, best = 0, None
            for yaw_seed, dx, dy in seeds:
                start = x.copy()
                start[0] += dx
                start[1] += dy
                start[3] = yaw_seed
                start = np.clip(start, lower, upper)
                trial, used = self._levenberg_marquardt(touch, start, lower, upper, steps, SEED_ITERATIONS)
                trial, more = self._levenberg_marquardt(reach, trial, lower, upper, steps, SEED_ITERATIONS) if clearance else (trial, 0)
                it += used + more
                r = reach(trial)
                if best is None or r @ r < best[0]:
                    best = (r @ r, trial)
                if r @ r < 1e-4:
                    break
            x, used = self._levenberg_marquardt(reach, best[1], lower, upper, steps, iterations)
            it += used
            x, used = self._levenberg_marquardt(lambda v: residuals(v, 1., clearance), x, lower, upper, steps, iterations // 2)
            it += used
        w, ya, ro, vals = unpack(x)
        palm = self.palm(w, ya, ro)
        error, targets = 0., {}
        worst_clearance = 0.
        has_pressed = any(c.depth >= 0. for c in contacts)
        for c in contacts:
            point = self.contact_point(self.pad_world(c.digit, vals, palm))
            targets[c.digit] = point
            if c.depth >= 0. or not has_pressed:
                error = max(error, float(np.max(np.abs(self.regions.residual(c.pitch, c.depth, point)))))
            pen = self.clearance_residual(c.digit, vals, palm, depths, c.pitch)
            worst_clearance = max(worst_clearance, float(pen.max()) * CLEARANCE_SCALE if len(pen) else 0.)
        return HandPose(np.array(w, dtype=FLOAT), float(ya), float(ro), {d: np.array(v, dtype=FLOAT) for d, v in vals.items()},
                        error, error <= CONTACT_TOLERANCE * 2.5, it, targets, worst_clearance)

    def web_limit(self, digits, limit=None):
        """Residual of the contact ``digits`` opening beyond the web between them (``kinematics.Rig.web``; ``limit``
        its hard or free table): vals -> (pairs,)."""
        rest, slope, free, hard = self.rig.web(self.hand)
        wsign = self.rig.web_sign(self.hand)
        limit = hard if limit is None else limit
        pairs = [(a, b) for i, a in enumerate(digits) for b in digits[i + 1:]]
        if not pairs:
            return lambda vals: np.zeros(0, dtype=FLOAT)
        a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        r, k, cap = rest[a, b], slope[a, b], limit[a, b]

        def residual(vals):
            lateral = {d: float(vals[d][0]) * float(wsign[d]) for d in digits}
            opening = r + k * np.array([lateral[y] - lateral[x] for x, y in pairs])
            return (np.maximum(0., opening - cap) / WEB_SCALE).astype(FLOAT)
        return residual

    def follow(self, points, vector, values, iterations=20, depths=None, pitches=None):
        """Hold every pad on its fixed world point, moving the wrist as little as possible from ``vector``.

        Used frame by frame when finger IK alone cannot keep a contact (touch lift, wrist travel
        while keys are held). ``points``: {digit: world point}; returns (wrist vector, values, error).
        """
        digits = sorted(points)
        fingers = self.rig.fingers[self.hand]
        base = np.asarray(vector, FLOAT)
        seed = {d: np.asarray(values[d], FLOAT) for d in digits}
        lower = np.r_[base[:3] - self.wrist_travel, YAW_BOUNDS[0], ROLL_BOUNDS[0], np.concatenate([fingers[d].lower for d in digits])]
        upper = np.r_[base[:3] + self.wrist_travel, YAW_BOUNDS[1], ROLL_BOUNDS[1], np.concatenate([fingers[d].upper for d in digits])]
        x = np.clip(np.r_[base, np.concatenate([seed[d] for d in digits])], lower, upper)
        vals = dict(values)

        def residuals(v):
            palm = self.palm(v[:3], v[3], v[4])
            out = [(v[:5] - base) / FOLLOW_WRIST_SCALE]
            for i, d in enumerate(digits):
                vals[d] = v[5 + 4 * i: 9 + 4 * i]
                out.append((vals[d] - seed[d]) / FOLLOW_VALUE_SCALE)
            for d in digits:
                out.append((self.contact_point(self.pad_world(d, vals, palm)) - points[d]) / CONTACT_TOLERANCE)
                if depths is not None:
                    out.append(self.clearance_residual(d, vals, palm, depths, pitches[d]))
            return np.concatenate(out)

        steps = wrist_steps(len(digits))
        x, _ = self._levenberg_marquardt(residuals, x, lower, upper, steps, iterations)
        residuals(x)
        palm = self.palm(x[:3], x[3], x[4])
        error = max(float(np.linalg.norm(self.contact_point(self.pad_world(d, vals, palm)) - points[d])) for d in digits)
        return x[:5], {d: np.array(v, dtype=FLOAT) for d, v in vals.items()}, error

    @staticmethod
    def _levenberg_marquardt(residuals, x, lower, upper, steps, iterations):
        x, lower, upper, steps = (np.asarray(a, FLOAT) for a in (x, lower, upper, steps))
        lam, r = 1e-2, np.asarray(residuals(x), FLOAT)
        cost = r @ r
        for it in range(1, iterations + 1):
            jac = np.empty((len(r), len(x)), dtype=FLOAT)
            for j in range(len(x)):
                trial = x.copy()
                trial[j] += steps[j]
                jac[:, j] = (residuals(trial) - r) / steps[j]
            g, h = jac.T @ r, jac.T @ jac
            # a variable at a bound the gradient pushes past stays there this step (bound_step): a full step clipped
            # back at the joint limits wasted the iteration and left the solve crawling, wherever it had stopped
            a, g = bound_step(h, g, x, lower, upper)
            improved = False
            for _ in range(10):
                delta = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-9), -g)
                trial = np.clip(x + delta, lower, upper)
                tr = np.asarray(residuals(trial), FLOAT)
                if tr @ tr < cost:
                    x, r, cost, lam, improved = trial, tr, tr @ tr, max(lam / 3, 1e-7), True
                    break
                lam *= 4
            if not improved or np.max(np.abs(trial - x if not improved else delta)) < STEP_TOLERANCE or cost < 1e-6:
                return x, it
        return x, iterations

    def _reach_x(self, digit):
        """Pad x offset from the wrist in the relaxed neutral hand (for the initial wrist)."""
        key = ('reach', digit)
        if key not in self._pad_cache:
            palm = self.palm(self.neutral, 0., 0.)
            point = self.contact_point(self.pad_world(digit, {d: RELAXED[d] for d in DIGITS}, palm))
            self._pad_cache[key] = point[0] - self.neutral[0]
        return self._pad_cache[key]


def bound_step(h, g, x, lower, upper):
    """Normal equations (J^T J, J^T r) with every variable held at a bound its gradient pushes past taken out
    (its row and column replaced by the identity, its gradient by zero): the step moves only the others."""
    held = ((x <= lower) & (g > 0)) | ((x >= upper) & (g < 0))
    if not held.any():
        return h, g
    free = ~held
    return h * np.outer(free, free) + np.diag(held.astype(h.dtype)), np.where(free, g, 0.).astype(g.dtype)


def hand_solvers(rig):
    """Both hands' solvers sharing one key height field."""
    heightfield = Heightfield(rig.data['key_meshes'])
    return {h: PoseSolver(rig, h, heightfield=heightfield) for h in 'LR'}
