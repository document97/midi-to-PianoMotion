"""The elbows kept out of the body.

The trunk's outline (trunk.json, exported by rig_export.neutral_scene: its skin in the trunk bone's frame as
convex hulls of 1 cm slices, and the arms' skin radii about their bones) hangs on the trunk bone's world matrix
the lean produces. On the elbow's IK circle (shoulder and wrist kept, arm.py.elbow_circle) the arm's two
capsules are sampled at every swing angle; the free arcs are where they clear the outline. Per arm one smooth
swing-angle curve for the whole piece is solved like the wrist paths (bounded least squares over windows,
motion.chunked): inside the free arcs, pulled toward the elbow's natural hang. Where no swing clears the trunk
the upper body leans less instead (the torso's cap, torso.Torso.set_cap: the body yields before the elbow is
raised above its natural hang), searched per sample and smoothed over time. And where a free arc exists but
excludes the natural hang, the swing it forces rotates the forearm away from the settled palm axis -- past the
wrist's comfort floor (posture.PALM_FLOOR_DEG) the body leans toward the hand instead (torso.Torso.set_yield:
the ask searches the least lean that opens the hang, then the scans re-read the moved body on it).

Solved once in the main process between the finger keyposes and the frames; the frames stage interpolates the
curve and hands the angle to arm.Arm.pose.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import elbows_fast, nb_pool
from .arm import closest_elbow_angle, elbow_circle
from .torso import REACH_FULL

SLICE = .01                      # m of outline per hull slice, along the trunk bone's y
AXIS, OTHERS = 1, (0, 2)         # the slices run along the bone's y; each hull lies in its x-z
ANGLE_STEP = 3.                  # deg between the sampled swing angles on the elbow's circle
TRUNK_ANG_DEG = np.arange(-180., 180., ANGLE_STEP)      # the sampled circle, degrees (the verify's interp grid)
TRUNK_ANG = np.radians(TRUNK_ANG_DEG)                   # ... and radians (the scan's, once instead of per sample)
TRUNK_COS = np.ascontiguousarray(np.cos(TRUNK_ANG), dtype=np.float64)
TRUNK_SIN = np.ascontiguousarray(np.sin(TRUNK_ANG), dtype=np.float64)
UP = np.linspace(.55, 1., 7)     # the upper arm's capsule: lower upper-arm & elbow (55%..100%). Excludes the deltoid &
                                 # armpit jacket seam (<=50%): demanding 35 mm puffy-sleeve clearance at s=0.36 gets
                                 # leveraged 2.8x into a 50 deg chicken-wing flare at the elbow!
UP_DISTAL = np.linspace(.66, 1., 6)  # distal upper-arm capsule (66%..100%): avoids mid-biceps garment false
                                     # flare leverage on cross-body reaches while keeping elbow & forearm clear
FO = np.linspace(0., 1., 12)     # ... the forearm's: shares of the elbow->wrist segment
CLEARANCE = 0.                   # m the arm keeps outside the outline. Zero: the outline is sampled, the skin is not,
                                 # and the necessary-swing study (median 12 deg, p90 25) was measured at touch level --
                                 # a margin here sits at the bounds' edge and multiplies into visible swings
RISE_LIMIT = .04                 # m the elbow may rise above its natural hang (an absolute wrist-relative cap would
                                 # bar the hang itself whenever the wrist rides low: hands entering or leaving)
WRIST_RISE_MAX = .042            # m hard ceiling on elbow height above wrist (keeps forearm relaxed & level, zero chicken-wing)
CURVE_STEP = .05                 # s between the swing curve's samples
DAMP_TAU = .13                   # s: velvety zero-phase damping on the elbow swing curve (eliminates fast elbow twitches)
MAX_SWING_RATE_DEG_S = 140.0     # deg/s hard angular velocity cap on elbow swing curve (zero 1-frame elbow teleports!)
                                 # the body ask's _ease). The curve is C1 on its .05 s grid and the frames' hermite is
                                 # C1 too, so the acceleration steps at every knot -- measured on dl34 at p95 576
                                 # deg/s^2 (L) / 219 (R), worst 4086 / 6939, which is what a stiff upper arm looks
                                 # like: the elbow turns, stops turning and turns again within two frames. Damping
                                 # costs 1.2-1.6 deg of angle and <=4 mm of elbow travel and takes those steps to
                                 # 88 / 30.
DAMP_SUB = 5                     # the damped curve's grid is CURVE_STEP/DAMP_SUB: fine enough that its own knots
                                 # sit under a frame's .0167 s, so the hermite's corners fall below what a frame
                                 # can show
CAP_LEVELS = 9                   # lean shares tried for a blocked sample, from no yield down to none left
CAP_ROUNDS = 3                   # blocked samples ask, the smoothed cap is re-checked, twice
CAP_PULL = .25                   # the cap's pull to no yield: calm body-speed recovery
CAP_JERK, CAP_ACC, CAP_VEL = 12., 2.0, .55   # body-inertia smoothness on cap (never whips 1->0->1 in 0.15s!)
JERK, ACC, VEL, PULL = 180., 30., 6., .45    # the swing curve's weights: smoother elbow motion, calm pull to relaxed hang
DWELL_SAMPLES = 5                # bounds samples a constraint must hold for (~0.2 s) before the solve believes it
TRACK_RATE = .25                 # m/s of wrist motion at which the curve's pull doubles: a hop is tracked in
                                 # step with the hand (a rigid chain, the elbow rides along), a hold is smoothed
SMOOTH_TAU = .3                  # s the constraint signals (bounds, natural hang) are smoothed over where the
                                 # wrist sits still: the body's own millimetre drift (a lean ramp) is amplified
                                 # near tangency into visible elbow sweeps -- smoothed the elbow follows the body
                                 # at body speed; where the wrist moves the signals are tracked exactly
INTRUDE_OK = .001                # m of outline intrusion the smoothing may add at the bounds (about a noise unit)
RISE_OK = .003                   # m of rise-cap slack the smoothing may add
                                 # (rad/s^3, rad/s^2, rad/s, rad off the natural hang)
YIELD_STEPS = (.012, .024)         # m the wrist-deviation ask leans: strictly gentle (<= 24 mm), never whips shoulders
YIELD_SLIDES = (.02, .035)         # m the ask slides the seat: strictly reluctant
YIELD_TAU = .60                    # s of gaussian on the ask's lean: calm phrase-level body speed
YIELD_SLIDE_TAU = .85              # s of gaussian on the ask's slide: slower than the lean
SWING_COST = .25                 # per deg^2 of swing growth a candidate's cost takes: the ask scores both hands, and
                                 # a body move that heals one by shoving the other's elbow into a sweep is no heal
                                 # (.25/deg^2 makes a 10 deg sweep growth cost as much as a 32 deg angle breach)
SWING_ENV_DEG = 25               # deg of the necessary-swing study's envelope (p90 25 at touch level): a hand whose
                                 # baseline swing stays inside it must stay inside it under the ask -- the body's
                                 # yielding may not manufacture a sweep the outline never demanded
SWING_ENV_MAX_DEG = 30           # deg the same hand's worst single sample may reach under the ask: the p90 above
                                 # is the study's own measure, this bounds its tail (a 40 deg sweep was the wreck)
MAX_HONEST = 12                  # (lean, slide) pairs per span tried by a real rescan: the per-sample forecast
                                 # cannot see the arcs move under the curve, and the realized swing exceeds it
RENDER_RATE = 60                 # Hz the honest scorer reads the rendered angles at: the frames stage
                                 # interpolates the swing curve at the render's own rate (pipeline.FRAME_RATE),
                                 # and the grid's .05 s samples miss the dips between them
ASK_LOG = None                   # dev hook: a list to append the honest trials' (pair, cost, reject) rows to

# Where the scan's time goes, for the full-piece runs (PIANOMOTION_ELBOW_PROFILE=1): a scan is two hands of hull
# tests, a build is one least-squares over the piece, and the wrist ask runs a full scan+build per candidate pair
# per run -- the counts say which of the two the piece is paying for.
PROFILE = os.environ.get('PIANOMOTION_ELBOW_PROFILE') == '1'
# Dev gate for the candidate-parallel experiment: a pool worker cannot see the previous candidate's yield arrays,
# so it computes ``moved`` against the baseline instead. Set to 1 to measure whether that changes the answer.
ASK_ISOLATE = os.environ.get('PIANOMOTION_ASK_ISOLATE') == '1'
# Spans/picks evaluated in parallel processes. Unset (None) = follow pipeline's --workers (default 1 when
# elbows.solve is called directly); 0 or 1 = force the serial path (opt-out gate for bit-exact A/B).
_ASK_WORKERS_ENV = os.environ.get('PIANOMOTION_ASK_WORKERS')
ASK_WORKERS = None if _ASK_WORKERS_ENV is None or _ASK_WORKERS_ENV == '' else int(_ASK_WORKERS_ENV)
_prof = {}


def _tick(key, dt=0.):
    if PROFILE:
        hit = _prof.get(key)
        _prof[key] = [hit[0] + 1, hit[1] + dt] if hit else [1, dt]


def _profile_line():
    if not (PROFILE and _prof):
        return None
    return 'ELBOW_PROFILE ' + json.dumps(profile_snapshot())


def profile_snapshot():
    """Diagnostics-only read of the per-substep call/seconds counters, or None if profiling was off.
    Exposed so bench/dev tools can drop structured hotspot data into JSON instead of scraping stdout."""
    if not (PROFILE and _prof):
        return None
    return {k: dict(calls=v[0], seconds=round(v[1], 2)) for k, v in sorted(_prof.items())}


def _ask_log(**row):
    if ASK_LOG is not None:
        ASK_LOG.append(row)


def _cross2(a, b):
    """z of the 2 d cross product (numpy 2 dropped ``np.cross`` for 2 d vectors)."""
    return float(a[0] * b[1] - a[1] * b[0])


def hull2d(points):
    """The convex hull of 2 d points, counter-clockwise (elbow_room's)."""
    p = np.unique(np.round(points, 6), axis=0)
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h
    return np.array(half(p)[:-1] + half(p[::-1])[:-1])


class Trunk:
    """The trunk's outline: hulls of 1 cm slices of its skin in the trunk bone's frame. A point's depth is how
    far in from the outline at its height it sits (positive inside, negative the clearance out). A slice too
    sparse for a hull is no hole: its band reads the nearer hulled slice's hull."""

    def __init__(self, local, radius, unit_frame=False):
        local = np.asarray(local, float)
        r = np.asarray(radius, float).reshape(2, 2).copy()         # per hand (upper arm, forearm)
        # Anatomical arm-flesh radius cap: matches bare-arm rigs (~25/21 mm) so puffy decorative anime
        # blouse sleeves & flared cuffs do not force a +20 deg extra elbow flare that breaks wrist angles
        # on wide left-hand chords while still keeping arm bones >= 25 mm clear of the trunk mesh.
        for hi in range(2):
            r[hi, 0] = min(r[hi, 0], 0.025)
            r[hi, 1] = min(r[hi, 1], r[hi, 0] * 0.85, 0.021)
        self.radius = r
        self.unit_frame = bool(unit_frame)
        self.lo = float(local[:, AXIS].min())
        self.step = SLICE
        self._fast = None                                           # the compiled kernel's arrays, built on first use
        buckets = {}
        for step in (SLICE, SLICE * 2., SLICE * 4.):
            buckets.clear()
            for k in range(int((local[:, AXIS].max() - self.lo) / step) + 1):
                s = local[(local[:, AXIS] >= self.lo + k * step) & (local[:, AXIS] < self.lo + (k + 1) * step)][:, OTHERS]
                if len(s) >= 6:
                    buckets[k] = hull2d(s)
            if buckets:
                self.step = step
                break
        if not buckets:
            if len(local) >= 3:
                buckets[0] = hull2d(local[:, OTHERS])
            else:
                raise ValueError('trunk outline has too few vertices to form a 2D hull')
        E = max(len(h) for h in buckets.values())
        self.keys = np.array(sorted(buckets))               # slices with a hull, lowest first
        self.origin, self.normal = np.zeros((len(self.keys), E, 2)), np.zeros((len(self.keys), E, 2))
        for i, (k, h) in enumerate(sorted(buckets.items())):
            e = np.roll(h, -1, axis=0) - h
            n = np.c_[e[:, 1], -e[:, 0]] / np.linalg.norm(e, axis=1)[:, None]
            if np.mean(((h - h.mean(0)) * n).sum(axis=1)) < 0:
                n = -n
            m = len(h)
            self.origin[i, :m], self.normal[i, :m] = h, n
            self.origin[i, m:], self.normal[i, m:] = h[0], n[0]

    @classmethod
    def from_dict(cls, data):
        radius = data['radius']
        if isinstance(radius, dict):
            radius = [radius[h] for h in 'LR']
        return cls(data['local'], radius, unit_frame=bool(data.get('unit_frame', False)))

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    def _packed(self):
        """The compiled kernel's copies of the hull tables, built once (requires numba)."""
        hit = self._fast
        if hit is None:
            hit = elbows_fast.pack(self)
            self._fast = hit
        return hit

    def _unit_rot(self, R):
        if not self.unit_frame:
            return R
        R = np.asarray(R, float)
        norms = np.linalg.norm(R, axis=-2, keepdims=True)
        return R / np.maximum(norms, 1e-12)

    def depth(self, points, matrix):
        """Signed depth (m) of world ``points`` in the outline, ``matrix`` the trunk bone's world matrix: -1 off
        the outline's height range; a point between hulled slices reads the nearer slice's hull (a slice the
        skin's bones leave too sparse for a hull is no hole: the surface runs on between its neighbours)."""
        R, o = self._unit_rot(matrix[:3, :3]), matrix[:3, 3]
        p = (np.asarray(points, float).reshape(-1, 3) - o) @ R
        k = np.floor((p[:, AXIS] - self.lo) / self.step).astype(int)
        out = np.full(len(p), -1.)
        ok = (k >= self.keys[0]) & (k <= self.keys[-1])
        kk = k[ok]
        j = np.searchsorted(self.keys, kk)
        j = np.minimum(j, len(self.keys) - 1)
        left = self.keys[np.maximum(j - 1, 0)]
        near = np.where(np.abs(kk - left) <= np.abs(self.keys[j] - kk), np.maximum(j - 1, 0), j)
        out[ok] = np.min(((self.origin[near] - p[ok][:, None, OTHERS]) * self.normal[near]).sum(-1), axis=1)
        return out

    def swing(self, shoulder, wrist, l1, l2, side, matrix, hand, up=None):
        """The arm's capsules' depth per swing angle (shoulder and wrist kept): (angles, depth, the elbow's rise
        above the wrist). Always runs compiled via elbows_fast (numba required)."""
        m = np.asarray(matrix, float)
        depth, rise, ok = self.swing_block(np.asarray(shoulder, float)[None], np.asarray(wrist, float)[None],
                                           m[None, :3, :3], m[None, :3, 3], l1, l2, side, hand, up=up)
        if not ok[0]:
            raise ValueError('Arm target outside unstretched reach')
        return TRUNK_ANG, depth[0], rise[0]

    def swing_block(self, S, W, R, O, l1, l2, side, hand, up=None, allow_parallel=True):
        """``swing`` for a whole scan at once: (depth, rise, ok), each (n, angles) / (n,) -- the compiled kernel,
        one sample per thread. ``S``/``W`` the shoulders and wrists (n, 3), ``R``/``O`` the trunk matrices'
        rotation and origin (n, 3, 3) / (n, 3). ``ok`` is False where the wrist is beyond the unstretched arm
        (swing raises there; a scan wants the whole grid's answer and its own way of handling the stretched
        sample -- the frames stage stretches it and the angle is unused)."""
        r_up, r_fo = self.radius[hand]
        up_arr = UP if up is None else up
        return elbows_fast.swing_block(self._packed(), S, W, self._unit_rot(R), O, l1, l2, side, r_up, r_fo,
                                       TRUNK_COS, TRUNK_SIN, up_arr, FO, allow_parallel=allow_parallel)


def _runs(free, ang):
    """The free mask's circular runs as (lo, hi) angle pairs, hi >= lo (a span may cross +-pi)."""
    n = len(free)
    s = int(np.argmin(free))            # start at a gap: no run wraps in the rolled mask
    rolled = np.roll(free, -s)
    out, i = [], 0
    while i < n:
        if rolled[i]:
            j = i
            while j < n and rolled[j]:
                j += 1
            lo = float(ang[(i + s) % n])
            out.append((lo, lo + (j - i - 1) * math.radians(ANGLE_STEP)))
            i = j
        else:
            i += 1
    return out


def _near(angle, anchor):
    """``angle`` shifted by whole turns to sit nearest ``anchor`` (the bounds are unwrapped along the curve)."""
    return angle + 2 * math.pi * round((anchor - angle) / (2 * math.pi))


def _shift_interval(lo, hi, anchor):
    """Shift (lo, hi) by a whole number of 2*pi turns so it covers or lies closest to ``anchor``."""
    span = hi - lo
    mid = lo + .5 * span
    base_k = round((anchor - mid) / (2 * math.pi))
    best = None
    best_key = None
    for dk in (-1, 0, 1):
        shift = 2 * math.pi * (base_k + dk)
        a, b = lo + shift, hi + shift
        dist = max(a - anchor, anchor - b, 0.)
        key = (dist, abs(.5 * (a + b) - anchor))
        if best_key is None or key < best_key:
            best_key, best = key, (a, b)
    return best


def _choose(runs, target, prev):
    """The run this sample is bounded to: the previous one while it lasts (the arcs move slowly, the curve does
    not jump between them), else the one nearest the pull target; unwrapped around ``prev`` or the target.
    Where the previous interval reaches into MORE than one run the continuity argument says nothing -- and taking
    the first one in angle order is arbitrary: canon 200.20-200.35 had the natural hang's own arc free (distance
    0 deg) beside a 6-12 deg sliver 60-73 deg below it, and the curve dove into the sliver, swung 70 deg in .2 s
    and sprang back (the user's 6145-6190). Nearest the hang wins there; the single-overlap case is unchanged."""
    anchor = (.5 * (prev[0] + prev[1])) if prev is not None else (target if np.isfinite(target) else 0.)
    if prev is not None:
        cands = []
        for lo, hi in runs:
            a = prev[0] + ((lo - prev[0]) % (2 * math.pi))       # the run starts inside the previous interval ...
            b = lo + ((prev[0] - lo) % (2 * math.pi))            # ... or the previous interval starts in the run
            if a <= prev[1] + 1e-9 or b <= hi + 1e-9:
                cands.append(_shift_interval(lo, hi, anchor))
        if cands:
            if len(cands) == 1 or not np.isfinite(target):
                return cands[0]
            def _tdist(c):
                t_u = _near(target, .5 * (c[0] + c[1]))
                return max(c[0] - t_u, t_u - c[1], 0.)
            return min(cands, key=_tdist)
    best, cost = None, None
    for lo, hi in runs:
        a, b = _shift_interval(lo, hi, anchor)
        if np.isfinite(target):
            t_u = _near(target, .5 * (a + b))
            d = max(a - t_u, t_u - b, 0.)
        else:
            d = 0.
        if cost is None or d < cost:
            best, cost = (a, b), d
    return best


def _rows(n, step, jerk, acc, vel, pull, target):
    """The swing curve's sparse least squares: minimum jerk, damped acceleration, no needless speed, pulled to
    the natural hang where it is known (solve_path's rows, one dimension). Smoothness applies directly to ``x``
    (zero RHS on d3/d2/d1) so high-frequency wrist dips are not differentiated into elbow twitching."""
    from scipy import sparse
    t = np.asarray(target, float)
    d3 = sparse.diags([-1., 3., -3., 1.], [0, 1, 2, 3], shape=(n - 3, n)) / step ** 3 / jerk
    d2 = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n)) / step ** 2 / acc
    if np.ndim(vel) == 0:
        d1 = sparse.diags([-1., 1.], [0, 1], shape=(n - 1, n)) / step / float(vel)
    else:
        inv_v = 1.0 / (step * np.asarray(vel, float))
        d1 = sparse.diags([-inv_v, inv_v], [0, 1], shape=(n - 1, n))
    has = np.isfinite(t)
    pull = np.broadcast_to(np.asarray(pull, float), (n,))
    pull_rows = sparse.diags(has.astype(float) / pull, 0, shape=(n, n)).tocsr()[has]
    A = sparse.vstack([d3, d2, d1, pull_rows]).tocsr()
    # Always minimize smoothness of `phi` directly (zero RHS on d3/d2/d1) so high-frequency wrist dips
    # or clipped target corners are NEVER differentiated and copied 1:1 into forearm/elbow twitching.
    b = np.r_[np.zeros(n - 3), np.zeros(n - 2), np.zeros(n - 1), t[has] / pull[has]]
    return A, b


def _eval_path_batch(path, ts):
    """Evaluate wrist path `path` at 1D array `ts` -> `(len(ts), 5 or 6)` float64."""
    ts = np.asarray(ts, dtype=np.float64)
    if hasattr(path, 'eval_batch'):
        return path.eval_batch(ts)
    n = len(ts)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float64)
    v0 = np.asarray(path(float(ts[0])), dtype=np.float64)
    dim = len(v0)
    out = np.empty((n, dim), dtype=np.float64)
    out[0] = v0
    for i in range(1, n):
        out[i] = np.asarray(path(float(ts[i])), dtype=np.float64)
    return out


def _trace_both(torso, paths, grid, kin, moved, cap_arr=None, y_arr=None, sy_arr=None, allow_parallel=True):
    """Trace BOTH hands' shoulders, wrists, and trunk matrix in a single `torso.eval_kin_batch` pass."""
    n = len(grid)
    gots = {}
    need_full = False
    for h in 'LR':
        got = None if kin is None else kin.get(h)
        if got is None or got['n'] != n or got['path'] is not paths[h] or got['grid'] is not grid:
            got = dict(n=n, path=paths[h], grid=grid, S=np.full((n, 3), np.nan), W=np.full((n, 3), np.nan),
                       M=np.zeros((n, 4, 4)), have=np.zeros(n, bool))
            if kin is not None:
                kin[h] = got
            need_full = True
        gots[h] = got
    todo = np.arange(n, dtype=np.int64) if (need_full or moved is None) else np.flatnonzero(moved)
    if len(todo):
        ts_t = grid[todo]
        cap_t = None if cap_arr is None else (cap_arr[todo] if np.ndim(cap_arr) > 0 else cap_arr)
        y_t = None if y_arr is None else (y_arr[todo] if np.ndim(y_arr) > 0 else y_arr)
        sy_t = None if sy_arr is None else (sy_arr[todo] if np.ndim(sy_arr) > 0 else sy_arr)
        S_L, S_R, M_t = torso.eval_kin_batch(
            ts_t, cap=cap_t, yield_override=y_t, slide_yield_override=sy_t,
            need_pre=False, need_trunk=True, allow_parallel=allow_parallel,
        )
        for h, S_h in (('L', S_L), ('R', S_R)):
            got = gots[h]
            got['S'][todo] = S_h
            got['M'][todo] = M_t
            if need_full or not got['have'][todo].all():
                W_h = _eval_path_batch(paths[h], ts_t)[:, :3]
                got['W'][todo] = W_h
                got['have'][todo] = True
    return {h: (gots[h]['S'], gots[h]['W'], gots[h]['M'], gots[h]['have']) for h in 'LR'}


def _trace(torso, path, grid, label, kin, moved, cap_arr=None, y_arr=None, sy_arr=None, allow_parallel=True):
    """The scan's per-sample kinematics -- the wrist, the shoulder, the trunk's world matrix, and whether the arm
    reaches at all -- traced once per paths and cap round (``kin``, keyed by hand) and thereafter only over
    ``moved``."""
    n = len(grid)
    got = None if kin is None else kin.get(label)
    if got is None or got['n'] != n or got['path'] is not path or got['grid'] is not grid:
        got = dict(n=n, path=path, grid=grid, S=np.full((n, 3), np.nan), W=np.full((n, 3), np.nan),
                   M=np.zeros((n, 4, 4)), have=np.zeros(n, bool))
        if kin is not None:
            kin[label] = got
        todo = np.arange(n, dtype=np.int64)
        need_w = True
    else:
        todo = np.arange(n, dtype=np.int64) if moved is None else np.flatnonzero(moved)
        need_w = False
    if len(todo):
        ts_t = grid[todo]
        cap_t = None if cap_arr is None else (cap_arr[todo] if np.ndim(cap_arr) > 0 else cap_arr)
        y_t = None if y_arr is None else (y_arr[todo] if np.ndim(y_arr) > 0 else y_arr)
        sy_t = None if sy_arr is None else (sy_arr[todo] if np.ndim(sy_arr) > 0 else sy_arr)
        S_L, S_R, M_t = torso.eval_kin_batch(
            ts_t, cap=cap_t, yield_override=y_t, slide_yield_override=sy_t,
            need_pre=False, need_trunk=True, allow_parallel=allow_parallel,
        )
        got['S'][todo] = S_L if label == 'L' else S_R
        got['M'][todo] = M_t
        if need_w or not got['have'][todo].all():
            got['W'][todo] = _eval_path_batch(path, ts_t)[:, :3]
            got['have'][todo] = True
    return got['S'], got['W'], got['M'], got['have']


def _least_lean(torso, t, wrist, label, hand, arm, trunk, prev, levels=CAP_LEVELS, up=None,
                cap_now=None, y_val=None, sy_val=None):
    """The least lean (share of the cap, 0..1) at which ``wrist`` is inside the arm's length AND some swing of the
    elbow clears the trunk: (share, bound, depth, rise, target, rise_cap), or None when even the upright body cannot
    reach it."""
    c_now = torso._cap(t) if cap_now is None else float(cap_now)
    shares = np.linspace(min(1., c_now), 0., levels)
    ts_l = np.full(levels, float(t), dtype=np.float64)
    S_L, S_R, M_l = torso.eval_kin_batch(
        ts_l, cap=shares, yield_override=y_val, slide_yield_override=sy_val,
        need_pre=False, need_trunk=True, allow_parallel=False,
    )
    S_l = S_L if label == 'L' else S_R
    W_l = np.broadcast_to(np.asarray(wrist, dtype=np.float64), (levels, 3))
    deeps, rises, oks = trunk.swing_block(S_l, W_l, M_l[:, :3, :3], M_l[:, :3, 3],
                                          arm.l1, arm.l2, arm.side, hand, up=up, allow_parallel=False)
    tgts, tok = elbows_fast.closest_elbow_angle_batch(S_l, W_l, oks, arm.l1, arm.l2, arm.side, allow_parallel=False)
    ang = TRUNK_ANG
    for k_s in range(levels):
        if not (oks[k_s] and tok[k_s]):
            continue
        deep = deeps[k_s]
        rise = rises[k_s]
        target = float(tgts[k_s])
        rise_cap = min(float(rise[int(np.argmin(np.abs(ang - target)))]) + RISE_LIMIT,
                       max(WRIST_RISE_MAX, float(rise.min()) + .015))
        free = (deep <= 0.) & (rise <= rise_cap)
        if not free.any():
            continue
        if free.all():
            return float(shares[k_s]), (-np.inf, np.inf), deep, rise, target, rise_cap
        bound = _choose(_runs(free, ang), target, prev)
        target = _near(target, .5 * (bound[0] + bound[1]))
        return float(shares[k_s]), bound, deep, rise, target, rise_cap
    return None


def _scan(torso, path, grid, arm, label, hand, trunk, clearance, kin=None, moved=None, decoupled_smooth=False,
          pretraced=None, cap_arr=None, y_arr=None, sy_arr=None, allow_parallel=True):
    """One hand's per-sample state over the grid: natural hang, trunk-free arcs, and lean-cap demands."""
    n = len(grid)
    st = None if kin is None else kin.get(('state', label))
    fresh = st is None or st['n'] != n
    if fresh:
        st = dict(n=n, have=np.zeros(n, bool), fine=np.zeros(n, bool), tight=np.zeros(n, bool),
                  raw_lo=np.zeros(n), raw_hi=np.zeros(n), raw_target=np.full(n, np.nan),
                  lo=np.zeros(n), hi=np.zeros(n), target=np.full(n, np.nan),
                  deep=np.full(n, np.nan), necessary=np.zeros(n), required=np.ones(n),
                  ws=np.full((n, 3), np.nan), depths=np.full((n, len(TRUNK_ANG_DEG)), np.nan),
                  rises=np.full((n, len(TRUNK_ANG_DEG)), np.nan), rise_caps=np.full(n, np.nan))
        if kin is not None:
            kin[('state', label)] = st
    lo, hi, target = st['lo'], st['hi'], st['target']
    raw_lo, raw_hi, raw_target = st['raw_lo'], st['raw_hi'], st['raw_target']
    fine, tight, required, necessary = st['fine'], st['tight'], st['required'], st['necessary']
    ws, depths, rises, rise_caps, deep = st['ws'], st['depths'], st['rises'], st['rise_caps'], st['deep']
    todo = np.arange(n, dtype=np.int64) if (moved is None or fresh) else np.flatnonzero(moved).astype(np.int64)
    if len(todo) == 0:
        return dict(lo=lo, hi=hi, target=target, required=required, deep=deep, necessary=necessary, tight=tight,
                    depths=depths, rises=rises, rise_caps=rise_caps)

    mask = np.zeros(n, bool)
    mask[todo] = True
    if pretraced is not None:
        S, W, M, have = pretraced
    else:
        S, W, M, have = _trace(torso, path, grid, label, kin, None if fresh else moved,
                               cap_arr=cap_arr, y_arr=y_arr, sy_arr=sy_arr, allow_parallel=allow_parallel)
    st['have'][todo] = have[todo]
    reach = st['have'].copy()
    ws[todo[reach[todo]]] = W[todo[reach[todo]]]
    ang = TRUNK_ANG
    up_use = UP_DISTAL if decoupled_smooth else UP
    tgt_all = np.full(n, np.nan, dtype=np.float64)
    tgt_ok = np.zeros(n, dtype=np.bool_)
    if (reach & mask).any():
        idx = np.flatnonzero(reach & mask)
        blk, ris, ok = trunk.swing_block(S[idx], W[idx], M[idx, :3, :3], M[idx, :3, 3],
                                         arm.l1, arm.l2, arm.side, hand, up=up_use, allow_parallel=allow_parallel)
        depths[idx], rises[idx] = blk, ris
        reach[idx[~ok]] = False
        ok_idx = idx[ok]
        if len(ok_idx):
            tg_sub, tok_sub = elbows_fast.closest_elbow_angle_batch(
                S[ok_idx], W[ok_idx], np.ones(len(ok_idx), dtype=np.bool_),
                arm.l1, arm.l2, arm.side, allow_parallel=allow_parallel,
            )
            tgt_all[ok_idx] = tg_sub
            tgt_ok[ok_idx] = tok_sub

    limit = REACH_FULL * (arm.l1 + arm.l2)
    status = np.zeros(n, dtype=np.int8)
    n_slow = elbows_fast._scan_classify_nb(
        todo, S, W, reach, depths, rises, tgt_all, tgt_ok,
        float(limit), float(clearance), float(RISE_LIMIT), float(WRIST_RISE_MAX), ang,
        rise_caps, deep, tight, status,
    )
    angle_step_rad = math.radians(ANGLE_STEP)

    if n_slow == 0:
        elbows_fast._scan_resolve_fast_nb(
            todo, bool(fresh), st['have'], status, depths, rises, rise_caps, tgt_all, tight,
            float(clearance), ang, angle_step_rad,
            raw_lo, raw_hi, raw_target, fine, required, necessary,
        )
    else:
        prev = None
        prev_idx = -2
        for i in todo:
            i = int(i)
            if i != prev_idx + 1:
                prev = None
                if not fresh and i > 0 and fine[i - 1] and st['have'][i - 1] and np.isfinite(raw_lo[i - 1]) and np.isfinite(raw_hi[i - 1]):
                    prev = (raw_lo[i - 1], raw_hi[i - 1])
            prev_idx = i
            required[i] = 1.
            necessary[i] = 0.
            anchor = (.5 * (prev[0] + prev[1])) if prev is not None else 0.
            st_i = int(status[i])
            if st_i == 1:
                raw_lo[i], raw_hi[i] = -np.inf, np.inf
                raw_target[i] = _near(float(tgt_all[i]), anchor) if prev is not None else float(tgt_all[i])
                fine[i] = False
                prev = None
                continue
            if st_i == 0:
                thr = 0. if tight[i] else -clearance
                free_i = (depths[i] <= thr) & (rises[i] <= rise_caps[i])
                blo, bhi = elbows_fast._choose_from_free_s(
                    free_i, ang, angle_step_rad, float(tgt_all[i]),
                    prev is not None, prev[0] if prev is not None else 0.0, prev[1] if prev is not None else 0.0,
                )
                raw_lo[i], raw_hi[i] = blo, bhi
                raw_target[i] = _near(float(tgt_all[i]), .5 * (blo + bhi))
                prev = (blo, bhi)
                fine[i] = True
                continue

            # Rare slow path (`status[i] == 2`): stretched, over REACH_FULL, or blocked at current cap
            t = float(grid[i])
            c_i = None if cap_arr is None else (float(cap_arr[i]) if np.ndim(cap_arr) > 0 else float(cap_arr))
            y_i = None if y_arr is None else (float(y_arr[i]) if np.ndim(y_arr) > 0 else float(y_arr))
            sy_i = None if sy_arr is None else (float(sy_arr[i]) if np.ndim(sy_arr) > 0 else float(sy_arr))
            tight[i] = False
            if not reach[i]:
                if st['have'][i]:
                    got = _least_lean(torso, t, W[i], label, hand, arm, trunk, prev, up=up_use,
                                      cap_now=c_i, y_val=y_i, sy_val=sy_i)
                    if got is not None:
                        share, bound, deep_i, rise, raw_target[i], rise_caps[i] = got
                        required[i] = share
                        raw_lo[i], raw_hi[i] = bound
                        deep[i] = float(deep_i.min())
                        depths[i], rises[i] = deep_i, rise
                        ws[i] = W[i]
                        if np.isfinite(bound[0]) and np.isfinite(bound[1]):
                            prev = bound
                            fine[i] = True
                        else:
                            prev = None
                            fine[i] = False
                        continue
                raw_lo[i], raw_hi[i] = anchor, anchor
                raw_target[i] = np.nan
                deep[i] = np.nan
                rise_caps[i] = np.nan
                fine[i] = False
                prev = None
                continue
            s, w, m_i = S[i], W[i], M[i]
            body_moved = False
            if np.linalg.norm(w - s) > limit:
                sL0, sR0, _ = torso.eval_kin_batch(np.array([t]), cap=0.0, yield_override=y_i, slide_yield_override=sy_i,
                                                   need_pre=False, need_trunk=False, allow_parallel=False)
                still = (sL0 if label == 'L' else sR0)[0]
                if float(np.dot(s - still, w - s)) < 0.:
                    now_c = torso._cap(t) if c_i is None else c_i
                    shares = np.linspace(now_c, 0., CAP_LEVELS)
                    sLs, sRs, Ms = torso.eval_kin_batch(np.full(CAP_LEVELS, t), cap=shares, yield_override=y_i,
                                                        slide_yield_override=sy_i, need_pre=False, need_trunk=True,
                                                        allow_parallel=False)
                    Ss = sLs if label == 'L' else sRs
                    for k_s in range(CAP_LEVELS):
                        if np.linalg.norm(w - Ss[k_s]) <= limit:
                            required[i] = float(shares[k_s])
                            s, m_i = Ss[k_s], Ms[k_s]
                            body_moved = True
                            break
            if body_moved:
                try:
                    _, deep_i, rise = trunk.swing(s, w, arm.l1, arm.l2, arm.side, m_i, hand, up=up_use)
                    tgt_i = closest_elbow_angle(s, w, arm.l1, arm.l2, arm.side)
                except ValueError:
                    got = _least_lean(torso, t, w, label, hand, arm, trunk, prev, up=up_use,
                                      cap_now=c_i, y_val=y_i, sy_val=sy_i)
                    if got is None:
                        raw_lo[i], raw_hi[i] = anchor, anchor
                        raw_target[i] = np.nan
                        deep[i] = np.nan
                        rise_caps[i] = np.nan
                        fine[i] = False
                        prev = None
                        continue
                    share, bound, deep_i, rise, raw_target[i], rise_caps[i] = got
                    required[i] = share
                    raw_lo[i], raw_hi[i] = bound
                    deep[i] = float(deep_i.min())
                    depths[i], rises[i] = deep_i, rise
                    ws[i] = w
                    if np.isfinite(bound[0]) and np.isfinite(bound[1]):
                        prev = bound
                        fine[i] = True
                    else:
                        prev = None
                        fine[i] = False
                    continue
                depths[i], rises[i] = deep_i, rise
            else:
                deep_i, rise = depths[i], rises[i]
                if not tgt_ok[i]:
                    raw_lo[i], raw_hi[i] = anchor, anchor
                    raw_target[i] = np.nan
                    deep[i] = np.nan
                    rise_caps[i] = np.nan
                    fine[i] = False
                    prev = None
                    continue
                tgt_i = float(tgt_all[i])
            raw_target[i] = tgt_i
            rise_caps[i] = min(float(rise[int(np.argmin(np.abs(ang - raw_target[i])))]) + RISE_LIMIT,
                               max(WRIST_RISE_MAX, float(rise.min()) + .015))
            deep[i] = float(deep_i.min())
            free = (deep_i <= -clearance) & (rise <= rise_caps[i])
            if free.all():
                raw_lo[i], raw_hi[i] = -np.inf, np.inf
                if prev is not None:
                    raw_target[i] = _near(raw_target[i], anchor)
                fine[i] = False
                prev = None
                continue
            if not free.any():
                free = (deep_i <= 0.) & (rise <= rise_caps[i])
                if not free.any() and (deep_i <= 0.).any():
                    relaxed_cap = min(rise_caps[i] + .015, max(WRIST_RISE_MAX + .010, float(rise.min()) + .020))
                    free_r = (deep_i <= 0.) & (rise <= relaxed_cap)
                    if free_r.any():
                        rise_caps[i] = relaxed_cap
                        free = free_r
                tight[i] = free.any()
            if free.any():
                if free.all():
                    raw_lo[i], raw_hi[i] = -np.inf, np.inf
                    if prev is not None:
                        raw_target[i] = _near(raw_target[i], anchor)
                    fine[i] = False
                    prev = None
                    continue
                bound = _choose(_runs(free, ang), raw_target[i], prev)
                raw_lo[i], raw_hi[i] = bound
                raw_target[i] = _near(raw_target[i], .5 * (bound[0] + bound[1]))
                prev = bound
                fine[i] = True
                continue
            now = torso._cap(t) if c_i is None else c_i
            shares = np.linspace(min(1., now), 0., CAP_LEVELS)
            sLs, sRs, Ms = torso.eval_kin_batch(np.full(CAP_LEVELS, t), cap=shares, yield_override=y_i,
                                                slide_yield_override=sy_i, need_pre=False, need_trunk=True,
                                                allow_parallel=False)
            Ss = sLs if label == 'L' else sRs
            in_lim = np.linalg.norm(w[None, :] - Ss, axis=1) <= limit
            found_cap = False
            if in_lim.any():
                W_c = np.broadcast_to(w, (CAP_LEVELS, 3))
                d_c, r_c, ok_c = trunk.swing_block(Ss, W_c, Ms[:, :3, :3], Ms[:, :3, 3],
                                                   arm.l1, arm.l2, arm.side, hand, up=up_use, allow_parallel=False)
                tg_c, tok_c = elbows_fast.closest_elbow_angle_batch(Ss, W_c, ok_c & in_lim, arm.l1, arm.l2, arm.side, allow_parallel=False)
                for k_s in range(CAP_LEVELS):
                    if not (in_lim[k_s] and ok_c[k_s] and tok_c[k_s]):
                        continue
                    deep2, rise2, tgt2 = d_c[k_s], r_c[k_s], float(tg_c[k_s])
                    rcap2 = min(float(rise2[int(np.argmin(np.abs(ang - tgt2)))]) + RISE_LIMIT,
                                max(WRIST_RISE_MAX, float(rise2.min()) + .015))
                    free2 = (deep2 <= 0.) & (rise2 <= rcap2)
                    if free2.any():
                        required[i] = float(shares[k_s])
                        rise_caps[i] = rcap2
                        deep[i] = float(deep2.min())
                        depths[i], rises[i] = deep2, rise2
                        if free2.all():
                            raw_lo[i], raw_hi[i] = -np.inf, np.inf
                            raw_target[i] = _near(tgt2, anchor) if prev is not None else tgt2
                            prev = None
                            fine[i] = False
                        else:
                            bound = _choose(_runs(free2, ang), tgt2, prev)
                            raw_lo[i], raw_hi[i] = bound
                            raw_target[i] = _near(tgt2, .5 * (bound[0] + bound[1]))
                            prev = bound
                            fine[i] = True
                        found_cap = True
                        break
            if not found_cap:
                in_rise = rise <= rise_caps[i]
                if in_rise.any():
                    idx_r = np.flatnonzero(in_rise)
                    best = float(ang[idx_r[int(np.argmin(deep_i[idx_r]))]])
                else:
                    best = float(ang[int(np.argmin(deep_i))])
                raw_lo[i] = raw_hi[i] = _near(best, anchor)
                raw_target[i] = _near(raw_target[i], raw_lo[i])
                depths[i], rises[i] = deep_i, rise
                prev = (raw_lo[i], raw_hi[i])
                fine[i] = True

    W_pad = int(np.ceil(SMOOTH_TAU / CURVE_STEP)) + 1
    for b0, b1 in _blocks(todo):
        _relax(grid, lo, hi, target, fine, ws, depths, rises, rise_caps, clearance,
               raw=(raw_lo, raw_hi, raw_target), span=(b0, b1))
        a_n = max(0, b0 - W_pad - 1)
        b_n = min(n, b1 + W_pad + 2)
        fin_n = np.isfinite(target[a_n:b_n]) & np.isfinite(lo[a_n:b_n]) & np.isfinite(hi[a_n:b_n])
        nec_sl = np.zeros(b_n - a_n, dtype=np.float64)
        if fin_n.any():
            nec_sl[fin_n] = np.maximum(0., np.maximum(lo[a_n:b_n][fin_n] - target[a_n:b_n][fin_n],
                                                      target[a_n:b_n][fin_n] - hi[a_n:b_n][fin_n]))
        necessary[a_n:b_n] = nec_sl
    return dict(lo=lo, hi=hi, target=target, required=required, deep=deep, necessary=necessary, tight=tight,
                depths=depths, rises=rises, rise_caps=rise_caps)


def _blocks(idx):
    """The contiguous runs of ``idx`` as (start, stop) pairs: the rescan's smoothing runs per run, not over the
    gap between two spans of the piece it did not touch."""
    out = []
    for i in idx:
        i = int(i)
        if out and i == out[-1][1]:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _relax(grid, lo, hi, target, fine, ws, depths, rises, rise_caps, clearance, raw=None, span=None):
    """Smooth the scan's constraint signals along the grid where the wrist sits still and verify each smoothed bound."""
    n = len(grid)
    W = int(np.ceil(SMOOTH_TAU / CURVE_STEP)) + 1
    r0, r1 = (0, n) if span is None else (max(0, span[0] - W - 1), min(n, span[1] + W + 2))
    if raw is None:
        r_lo, r_hi, r_tgt = lo.copy(), hi.copy(), target.copy()
    else:
        r_lo, r_hi, r_tgt = raw
    elbows_fast._relax_and_verify_nb(
        grid, lo, hi, target, fine, ws, depths, rises, rise_caps,
        r_lo, r_hi, r_tgt, int(r0), int(r1), int(W),
        float(CURVE_STEP), float(SMOOTH_TAU), float(TRACK_RATE),
        float(ANGLE_STEP), float(INTRUDE_OK), float(RISE_OK),
    )


def _verified(smooth, true, depth, rise, rise_cap, clearance):
    """``smooth`` pulled back toward ``true`` until it breaks the sample's clearance no more than ``true`` plus
    the slack: near tangency the true edge is the deepest legal point, off it the geometry is shallow."""
    if not np.isfinite(depth).all() or not np.isfinite(rise).all() or not np.isfinite(rise_cap):
        return smooth
    xs = np.r_[TRUNK_ANG_DEG, 180.]     # the circle's sample grid closed up (the seam reads the first sample)
    depth, rise = np.r_[depth, depth[0]], np.r_[rise, rise[0]]
    span = true - smooth
    lim_d = float(np.interp(_wrap_deg(true), xs, depth)) + INTRUDE_OK
    lim_r = min(float(np.interp(_wrap_deg(true), xs, rise)) + RISE_OK, rise_cap)

    def breaks(a):
        return (float(np.interp(_wrap_deg(a), xs, depth)) > lim_d or
                float(np.interp(_wrap_deg(a), xs, rise)) > lim_r)
    if not breaks(smooth):
        return smooth
    a, b = 0., 1.                       # smooth + (true - smooth) * s: s = 1 is the true bound (legal by construction)
    for _ in range(8):
        m = (a + b) / 2
        if breaks(smooth + span * m):
            a = m
        else:
            b = m
    return smooth + span * b


def _wrap_deg(angle):
    """An unwrapped angle (rad) into the trunk sample grid's range, degrees in [-180, 180)."""
    return -180. + ((math.degrees(angle) + 180.) % 360.)


def _cap_curve(required, n):
    """The body's shared yield over time: pulled to no yield (1), never above what the samples ask (required),
    smooth at genuine body-inertia speed so the torso never whips back and forth."""
    required = np.clip(np.asarray(required, float), 0., 1.)
    if n < 4:
        return required
    from .motion import chunked
    A, b = _rows(n, CURVE_STEP, CAP_JERK, CAP_ACC, CAP_VEL, CAP_PULL, np.ones(n))
    return chunked(A, b, np.zeros(n), required)


def _ease(values, step, tau=YIELD_TAU):
    """A gaussian over time (``tau``): the ask's body motion ramps at body speed."""
    r = max(1, int(round(tau / step * 2.)))
    x = np.arange(-r, r + 1) * step
    w = np.exp(-.5 * (x / tau) ** 2)
    w /= w.sum()
    padded = np.concatenate([np.full(r, values[0]), values, np.full(r, values[-1])])
    return np.convolve(padded, w, mode='valid')


def _sample(curve, times):
    """The curve's swing angle (rad) at ``times``, read through the frames' own hermite."""
    from . import elbows_render_fast as RF
    node = np.asarray(curve['times'], dtype=np.float64)
    ang = np.asarray(curve['angles'], dtype=np.float64)
    return RF.eval_many(node, ang[:, None], np.atleast_1d(np.asarray(times, dtype=np.float64)))


def _damped(curve, tau=DAMP_TAU, sub=DAMP_SUB):
    """The swing curve resampled ``sub`` times finer, angular-rate-limited, and C2 Gaussian-smoothed over time:
    eliminates knot acceleration steps and any fast 1-frame elbow jumps while keeping exact timing."""
    node = np.asarray(curve['times'], float)
    if len(node) < 3:
        return curve
    step = float(np.median(np.diff(node)))
    h = step / sub
    fine = np.arange(node[0], node[-1] + h * .5, h)
    dense = _sample(curve, fine)
    # Bidirectional angular rate limit before Gaussian smoothing so the elbow never whips in 1 frame
    lim = math.radians(MAX_SWING_RATE_DEG_S) * h
    dense = elbows_fast.rate_limit_bidir(dense, lim)
    r = max(1, int(round(tau / h * 2.)))
    x = np.arange(-r, r + 1) * h
    w = np.exp(-.5 * (x / tau) ** 2)
    w /= w.sum()
    left = dense[0] + (dense[0] - dense[1]) * np.arange(r, 0, -1)
    right = dense[-1] + (dense[-1] - dense[-2]) * np.arange(1, r + 1)
    return dict(times=fine, angles=np.convolve(np.concatenate([left, dense, right]), w, mode='valid'))


def _rendered(torso, curve, times, path, h, arm, solver,
              cap_arr=None, y_arr=None, sy_arr=None, pre_W=None, allow_parallel=True):
    """The rendered palm-vs-forearm angle at ``times`` (deg) using compiled batch kernels."""
    from . import elbows_render_fast as RF
    tq = np.atleast_1d(np.asarray(times, dtype=np.float64))
    if len(tq) == 0:
        return np.zeros(0, dtype=np.float64)
    phi_all = RF.eval_many(curve['times'], curve['angles'][:, None], tq)
    W_all = _eval_path_batch(path, tq) if pre_W is None else pre_W
    S_L, S_R, _ = torso.eval_kin_batch(
        tq, cap=cap_arr, yield_override=y_arr, slide_yield_override=sy_arr,
        need_pre=False, need_trunk=False, allow_parallel=allow_parallel,
    )
    S_h = S_L if h == 'L' else S_R
    pit = W_all[:, 5] if W_all.shape[1] >= 6 else None
    return elbows_fast.rendered_batch(S_h, W_all[:, :3], W_all[:, 3], W_all[:, 4], pit, phi_all, arm,
                                      allow_parallel=allow_parallel)


def _swing_of(data, curve):
    """The realized swing per sample: the curve's phi off the natural hang (0 where the hand is beyond its arm)."""
    tgt = np.asarray(data['target'], float)
    phi = np.asarray(curve['angles'], float)
    return np.where(np.isfinite(tgt), phi - tgt, 0.)


def _dwell(bound, width=DWELL_SAMPLES):
    """The scan's per-sample bounds median-filtered over ``width`` samples: a constraint that the geometry
    asserts for under ~0.2 s is a transient of the moving body (the forearm skims the outline for two
    samples and the arc snaps shut), not a place the elbow can stay -- left in, the solve dives to meet it
    and springs past the target when it lifts (a 33 deg S-swing around a 16 deg target, measured). The
    median keeps every constraint the geometry holds for keeps."""
    from scipy.ndimage import median_filter
    return median_filter(np.asarray(bound, float), size=width, mode='nearest')


def _smooth_finite_1d(arr, step, sigma):
    """Gaussian low-pass filter on finite values of a 1D array, preserving NaN gaps cleanly."""
    out = np.asarray(arr, float).copy()
    fin = np.isfinite(out)
    if fin.sum() < 4 or sigma <= step * 0.3:
        return out
    # Fill NaNs linearly inside convex hull only for convolution, then mask back
    idx = np.arange(len(out))
    filled = np.interp(idx, idx[fin], out[fin])
    sm = _ease(filled, step, sigma)
    out[fin] = sm[fin]
    return out


def _cartesian_smooth_target(S, W, phi_raw, l1, l2, side, step, sigma):
    """Smooth the natural elbow target in world Cartesian (X, Y, Z) space, then project back onto
    each sample's instantaneous elbow circle.

    Unlike polar-angle ``phi`` low-pass filtering (which freezes ``phi`` while ``|W - S|`` shrinks
    during rightward/cross-shoulder leaps, causing ``d(elbX)/d(Wx) < 0`` backward elbow bulges),
    Gaussian smoothing in world Cartesian space is positivity/monotonicity-preserving: the elbow
    glides smoothly along the hand's travel direction while ``phi`` automatically tucks inward to
    compensate elbow-circle radius changes.
    """
    phi = np.asarray(phi_raw, dtype=np.float64).copy()
    fin = np.isfinite(phi) & np.all(np.isfinite(S), axis=1) & np.all(np.isfinite(W), axis=1)
    if fin.sum() < 4 or sigma <= step * 0.3:
        return phi
    n = len(phi)
    idx = np.arange(n)
    phi_fill = np.interp(idx, idx[fin], phi[fin])
    S_c = np.ascontiguousarray(S, dtype=np.float64)
    W_c = np.ascontiguousarray(W, dtype=np.float64)
    E_raw, ok_e = elbows_fast.elbow_pos_batch(S_c, W_c, phi_fill, float(l1), float(l2), float(side), allow_parallel=False)
    valid = fin & ok_e
    if valid.sum() < 4:
        return _smooth_finite_1d(phi, step, sigma)
    E_sm = np.full((n, 3), np.nan, dtype=np.float64)
    for ax in range(3):
        col = np.where(valid, E_raw[:, ax], np.nan)
        E_sm[:, ax] = _smooth_finite_1d(col, step, sigma)

    # Project E_sm back onto each valid sample's elbow circle (C, r, t_vec, q_vec)
    Sv = S_c[valid]
    Wv = W_c[valid]
    Ev = E_sm[valid]
    d = Wv - Sv
    dist = np.linalg.norm(d, axis=1)
    u = d / np.maximum(dist[:, None], 1e-9)
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * np.maximum(dist, 1e-9))
    C = Sv + a[:, None] * u
    # Downward tangent t_vec matching arm.elbow_circle exactly
    dn = -u[:, 2]
    tx = -u[:, 0] * dn
    ty = -u[:, 1] * dn
    tz = -1.0 - u[:, 2] * dn
    tn = np.sqrt(tx * tx + ty * ty + tz * tz)
    small = tn < 0.01
    if np.any(small):
        us = u[small]
        tx[small] = side - us[:, 0] * side * us[:, 0]
        ty[small] = -us[:, 1] * side * us[:, 0]
        tz[small] = -us[:, 2] * side * us[:, 0]
        tn[small] = np.sqrt(tx[small] ** 2 + ty[small] ** 2 + tz[small] ** 2)
    inv_tn = 1.0 / np.maximum(tn, 1e-9)
    t_vec = np.stack([tx * inv_tn, ty * inv_tn, tz * inv_tn], axis=1)
    q_vec = np.cross(u, t_vec)
    ed = Ev - C
    phi_proj = np.arctan2(np.sum(ed * q_vec, axis=1), np.sum(ed * t_vec, axis=1))
    # Unwrap each projected angle to sit nearest the raw unwrapped target (zero 2*pi wrap jumps)
    ref = phi[valid]
    phi_unwrap = ref + ((phi_proj - ref + math.pi) % (2.0 * math.pi) - math.pi)
    out = phi.copy()
    out[valid] = phi_unwrap
    return out


def _build(data, paths, grid, cache=None, prev=None, dirty=None, flick_arcs=None, decoupled_smooth=False, arms=None):
    """The swing curves from one scan's bounds: the least-jerk phi inside them. ``flick_arcs`` (optional
    ``{hand: (n,)}`` rad from reach_flick.elbow_flick_arc) adds coordinated outer-reach elbow sweeps
    smoothly inside the trunk-free corridor.
    When ``decoupled_smooth=True``: smooths the natural elbow target in world Cartesian (X, Y, Z)
    space before projecting onto each sample's elbow circle (preventing mid-leap backward elbow
    bulges) while keeping stillness velocity locking on static holds/rests."""
    from .motion import chunked
    n = len(grid)
    out = {}
    for h in 'LR':
        d = data[h]
        tgt = np.asarray(d['target'], float)
        if flick_arcs is not None and h in flick_arcs:
            tgt = np.where(np.isfinite(tgt), tgt + flick_arcs[h], tgt)
        if n >= 8:
            got = None if cache is None else cache.get(('pts', h))
            if got is None or got[0] is not grid:
                pts = _eval_path_batch(paths[h], grid)[:, :3]
                got = (grid, pts, np.r_[np.linalg.norm(np.diff(pts, axis=0), axis=1)[0],
                                        np.linalg.norm(np.diff(pts, axis=0), axis=1)] / CURVE_STEP)
                if cache is not None:
                    cache[('pts', h)] = got
            pts_h, speed = got[1], got[2]
            lo, hi = _dwell(d['lo']), _dwell(d['hi'])
            if decoupled_smooth:
                from scipy.ndimage import minimum_filter1d
                # 1. Smooth natural elbow path in world Cartesian (X,Y,Z) space (sigma = 0.14 s) and
                #    project back to phi so cross-shoulder leaps automatically tuck phi inward with
                #    monotonic world elbow travel (no outward buoy pushing left elbow backward!).
                tr_h = None if cache is None else cache.get(h)
                if arms is not None and tr_h is not None and 'S' in tr_h and 'W' in tr_h and len(tr_h['S']) == n:
                    arm_h = arms[h]
                    tgt = _cartesian_smooth_target(
                        tr_h['S'], tr_h['W'], tgt, arm_h.l1, arm_h.l2, arm_h.side, CURVE_STEP, 0.14,
                    )
                else:
                    tgt = _smooth_finite_1d(tgt, CURVE_STEP, 0.14)
                # 2. Detect stationary-wrist holds/rests (eroded 0.15 s at edges so transitions stay fluid)
                raw_still = (speed < 0.018).astype(float)
                still_el = _ease(minimum_filter1d(raw_still, size=7, mode='nearest'), CURVE_STEP, 0.10)
                tgt_c = np.where(np.isfinite(tgt), np.clip(tgt, lo, np.maximum(hi, lo)), tgt)
                # Responsive tracking of Cartesian-smoothed elbow during leaps + strong velocity lock on holds
                still_mid = 0.5 * (still_el[:-1] + still_el[1:])
                vel_arr = (VEL * 1.45) / (1.0 + 4.5 * still_mid)
                pull_arr = 0.12 * (1.0 + 14.0 * still_el)
                A, b = _rows(n, CURVE_STEP, JERK * 1.45, ACC * 1.35, vel_arr, pull_arr, tgt_c)
            else:
                tgt = _smooth_finite_1d(tgt, CURVE_STEP, 0.20)
                tgt_c = np.where(np.isfinite(tgt), np.clip(tgt, lo, np.maximum(hi, lo)), tgt)
                A, b = _rows(n, CURVE_STEP, JERK, ACC, VEL, PULL, tgt_c)
            phi = chunked(A, b, lo, np.maximum(hi, lo + 1e-12),
                          x0=None if prev is None else prev[h]['angles'], dirty=dirty)
        else:
            phi = np.where(np.isfinite(tgt), tgt, 0.)
        out[h] = dict(times=grid, angles=phi)
    return out


# --- candidate-parallel ask -----------------------------------------------------------------------------------
# The 79 body-yield spans are independent: each one sets its own lean/slide on its own samples, then clears it.
# Measured on a 40 s slice, evaluating every candidate from the baseline instead of from the previous candidate's
# yield arrays gives bit-identical output (11 arrays, 2953 frames, max diff 0.0), because ``traced`` only decides
# which samples a rescan recomputes -- it is a cache key, not an input. So the spans can run in separate processes;
# each worker keeps its own torso and kinematic cache and starts every span from the baseline body.
_ASK_CTX = None


def _ask_init(ctx):
    global _ASK_CTX
    # Avoid numba thread oversubscription across worker processes: each worker evaluates tiny moved spans
    # (18-40 samples), so 1 numba thread per worker keeps all CPU cores busy without thread-pool contention.
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass
    grid, paths = ctx['grid'], ctx['paths']
    kin = ctx.get('kin') or {}
    # Ensure identity checks in _trace/_build (``got['path'] is path``, ``got['grid'] is grid``) stay true
    # after unpickling, and snapshot the baseline arrays so each candidate starts from an exact baseline.
    base_kin = {}
    for h in 'LR':
        if h in kin:
            kin[h]['path'] = paths[h]
            kin[h]['grid'] = grid
            base_kin[h] = {k: v.copy() for k, v in kin[h].items() if isinstance(v, np.ndarray) and k != 'grid'}
        st_key = ('state', h)
        if st_key in kin:
            base_kin[st_key] = {k: v.copy() for k, v in kin[st_key].items() if isinstance(v, np.ndarray)}
        pts_key = ('pts', h)
        if pts_key in kin:
            kin[pts_key] = (grid, kin[pts_key][1], kin[pts_key][2])
    ctx['kin'] = kin
    ctx['base_kin'] = base_kin
    _ASK_CTX = ctx


def _pick_job(ks):
    """Evaluate the cheap per-sample forecast for a chunk of breaching grid indices in a worker process."""
    from . import posture
    from .arm import closest_elbow, closest_elbow_angle
    c = _ASK_CTX
    grid, floor, room = c['grid'], c['floor'], c['room']
    paths, rig, trunk, clearance, solvers = c['paths'], c['rig'], c['trunk'], c['clearance'], c['solvers']
    base_ang_g, base_sw, leans, slides = c['base_ang_g'], c['base_sw'], c['leans'], c['slides']
    torso = c['torso']

    def cheap(k, ln, sl):
        if abs(sl) > room[k]:
            return None
        t = float(grid[k])
        torso.set_yield(np.array([t - 1., t + 1.]), np.full(2, ln))
        torso.set_slide_yield(np.array([t - 1., t + 1.]), np.full(2, sl))
        cost, swings = 0., []
        for i, h in enumerate('LR'):
            arm, solver = rig.arms[h], solvers[h]
            try:
                v = np.asarray(paths[h](t), float)
                w = v[:3]
                s2 = torso.shoulder_world(h, t)[:3, 3]
                tgth = closest_elbow_angle(s2, w, arm.l1, arm.l2, arm.side)
                angb, deep2, rise2 = trunk.swing(s2, w, arm.l1, arm.l2, arm.side, torso.trunk_world(t), i,
                                                 up=UP_DISTAL if c.get('decoupled_smooth', False) else UP)
                cap2 = float(rise2[int(np.argmin(np.abs(angb - tgth)))]) + RISE_LIMIT
                free2 = (deep2 <= -clearance) & (rise2 <= cap2)
                if not free2.any():
                    free2 = (deep2 <= 0.) & (rise2 <= cap2)
                if not free2.any():
                    return None
                if free2.all():
                    realized2 = tgth
                else:
                    lo2, hi2 = _choose(_runs(free2, angb), tgth, None)
                    tgth_u = _near(tgth, .5 * (lo2 + hi2))
                    realized2 = min(max(tgth_u, lo2), hi2)
                    tgth = tgth_u
                e2 = closest_elbow(s2, w, arm.l1, arm.l2, arm.side, angle=realized2)
                a = posture.palm_forearm_deg(solver, w, v[3], v[4], s2, elbow=e2, pitch=float(v[5]) if len(v) >= 6 else None)
            except ValueError:
                return None
            cost += max(0., floor - a) ** 2
            swings.append(realized2 - tgth)
        return cost, swings

    def grown(g, k):
        return g[0] + SWING_COST * sum(max(0., math.degrees(abs(sw) - abs(base_sw[h][k]))) ** 2
                                       for h, sw in zip('LR', g[1]))

    out = []
    try:
        for k in ks:
            base_cost = sum(max(0., floor - base_ang_g[h][k]) ** 2 for h in 'LR')
            best = (0., 0., base_cost)
            best_ln = (0., base_cost)
            best_sl = (0., base_cost)
            for ln in leans:
                g = cheap(k, ln, 0.)
                if g is not None:
                    gc = grown(g, k)
                    if gc < best_ln[1] - 1e-9:
                        best_ln = (ln, gc)
                    if gc < best[2] - 1e-9:
                        best = (ln, 0., gc)
            for sl in slides:
                g = cheap(k, 0., sl)
                if g is not None:
                    gc = grown(g, k)
                    if gc < best_sl[1] - 1e-9:
                        best_sl = (sl, gc)
                    if gc < best[2] - 1e-9:
                        best = (0., sl, gc)
            if best_ln[0] and best_sl[0]:
                g = cheap(k, best_ln[0], best_sl[0])
                if g is not None and grown(g, k) < best[2] - 1e-9:
                    best = (best_ln[0], best_sl[0], grown(g, k))
            if best[2] < base_cost - 1e-9 and (best[0] or best[1]):
                out.append((k, (best[0], best[1])))
    finally:
        torso.clear_yield()
        torso.clear_slide_yield()
    return out


def _ask_job(task):
    """Evaluate one span's candidates with a real rescan each, in a worker process: (idx, best_pair, best_cost)."""
    idx, run, cands = task
    c = _ASK_CTX
    n, grid, ft, floor = c['n'], c['grid'], c['ft'], c['floor']
    paths, rig, trunk, clearance, solvers = c['paths'], c['rig'], c['trunk'], c['clearance'], c['solvers']
    base_ang, base_sw, shield, env = c['base_ang'], c['base_sw'], c['shield'], c['env']
    caps, curves = c['caps'], c['curves']
    torso, kin, base_kin = c['torso'], c['kin'], c['base_kin']
    torso.clear_yield()
    torso.clear_slide_yield()
    W = int(np.ceil(SMOOTH_TAU / CURVE_STEP)) + 1
    kf = (ft >= float(grid[run[0]]) - .5 / RENDER_RATE) & (ft <= float(grid[run[-1]]) + .5 / RENDER_RATE)
    base_span = float(sum(float(np.sum(np.maximum(0., floor - base_ang[h][kf][np.isfinite(base_ang[h][kf])]) ** 2))
                          for h in 'LR'))

    def rescan(moved):
        torso.set_cap(grid, caps)
        required = np.ones(n)
        d = {}
        for i, h in enumerate('LR'):
            d[h] = _scan(torso, paths[h], grid, rig.arms[h], h, i, trunk, clearance, kin=kin, moved=moved,
                         decoupled_smooth=c.get('decoupled_smooth', False))
            required = np.minimum(required, d[h]['required'])
        span = None if moved is None or not moved.any() else (
            max(0, int(np.argmax(moved)) - W - 2),
            min(n - 1, int(len(moved) - 1 - np.argmax(moved[::-1])) + W + 2))
        return d, _build(d, paths, grid, cache=kin, prev=curves if span is not None else None, dirty=span, decoupled_smooth=c.get('decoupled_smooth', False), arms=rig.arms), required

    def restore_kin(moved):
        if not base_kin or moved is None:
            return
        nz = np.flatnonzero(moved)
        if not len(nz):
            return
        r0 = max(0, int(nz[0]) - W - 1)
        r1 = min(n, int(nz[-1]) + W + 3)
        for key, snap in base_kin.items():
            dst = kin[key]
            for k, arr in snap.items():
                dst[k][r0:r1] = arr[r0:r1]

    def honest(p):
        ln, sl = p
        rows = np.zeros(n)
        rows[run] = ln
        srows = np.zeros(n)
        srows[run] = sl
        ky = _ease(rows, CURVE_STEP)
        ks_ = _ease(srows, CURVE_STEP, YIELD_SLIDE_TAU)
        torso.set_yield(grid, ky)
        torso.set_slide_yield(grid, ks_)
        moved = (ky != 0.) | (ks_ != 0.)        # the baseline body: no previous candidate to diff against
        try:
            cdata, ccurves, _ = rescan(moved)
            cost = 0.
            inside = np.zeros(len(grid), bool)
            inside[run] = True
            for h in 'LR':
                ang = base_ang[h].copy()
                moved_t = np.abs(ccurves[h]['angles'] - curves[h]['angles'])
                moved_t[inside] = 0.
                moved_t[~np.isfinite(moved_t)] = np.inf
                j = np.flatnonzero(moved_t > 1e-5)
                if len(j):
                    extra = ((ft >= float(grid[j[0]]) - .5 / RENDER_RATE)
                             & (ft <= float(grid[j[-1]]) + .5 / RENDER_RATE) & ~kf)
                    if extra.any():
                        ang[extra] = _rendered(torso, ccurves[h], ft[extra], paths[h], h, rig.arms[h], solvers[h])
                ang[kf] = _rendered(torso, ccurves[h], ft[kf], paths[h], h, rig.arms[h], solvers[h])
                sw = _swing_of(cdata[h], ccurves[h])
                if shield[h] and ((ang[kf] < floor - 1e-9).any() or (ang[~kf] < floor - 1e-9).any()
                                  or (np.isfinite(base_ang[h]) & ~np.isfinite(ang)).any()):
                    return None
                if env[h] and (np.percentile(np.abs(sw[run]), 90) > math.radians(SWING_ENV_DEG) + 1e-12
                               or np.abs(sw[run]).max() > math.radians(SWING_ENV_MAX_DEG) + 1e-12):
                    return None
                fin = np.isfinite(ang[kf])
                cost += float(np.sum(np.maximum(0., floor - ang[kf][fin]) ** 2))
                cost += SWING_COST * float(np.sum(np.degrees(np.maximum(0., np.abs(sw[run]) - np.abs(base_sw[h][run]))) ** 2))
            return cost
        finally:
            restore_kin(moved)
            torso.clear_yield()
            torso.clear_slide_yield()

    best_pair, best_cost = None, base_span
    for p in cands:
        got = honest(p)
        if got is not None and got < best_cost - 1e-9:
            best_cost, best_pair = got, p
    return idx, best_pair, best_cost, base_span


def _wrist_ask(torso, data, curves, grid, paths, rig, trunk, clearance, solvers, rescan, kin=None, traced=None,
               caps=None, workers=1, decoupled_smooth=False):
    """The wrist-deviation ask (torso.Torso.set_yield / set_slide_yield) using compiled batched picks
    and stateless thread-pool honest rescans (zero process spawn, zero torso mutation)."""
    from concurrent.futures import as_completed
    import queue
    from . import posture
    from . import elbows_render_fast as _RF
    from .torso import Torso

    n = len(grid)
    floor = posture.PALM_FLOOR_DEG
    up_use = UP_DISTAL if decoupled_smooth else UP
    ft = np.arange(float(grid[0]), float(grid[-1]) + 1. / RENDER_RATE * .5, 1. / RENDER_RATE)
    t_part = time.perf_counter()

    # Pre-evaluate wrist paths on `grid` and `ft` ONCE for all baseline, pick, and honest evaluations
    W_grid = {h: _eval_path_batch(paths[h], grid) for h in 'LR'}
    W_ft = {h: _eval_path_batch(paths[h], ft) for h in 'LR'}
    cap_grid = np.ones(n, dtype=np.float64) if caps is None else np.ascontiguousarray(caps, dtype=np.float64)
    if torso.cap is not None:
        cap_ft = np.clip(Torso._hermite_eval_batch(torso.cap[0], torso.cap[1], torso.cap_slopes, ft), 0.0, 1.0)
    else:
        cap_ft = np.ones(len(ft), dtype=np.float64)

    base_ang_g = {h: _rendered(torso, curves[h], grid, paths[h], h, rig.arms[h], solvers[h],
                               cap_arr=cap_grid, pre_W=W_grid[h]) for h in 'LR'}
    base_ang = {h: _rendered(torso, curves[h], ft, paths[h], h, rig.arms[h], solvers[h],
                             cap_arr=cap_ft, pre_W=W_ft[h]) for h in 'LR'}
    base_sw = {h: _swing_of(data[h], curves[h]) for h in 'LR'}
    print(f'[elbows]   baseline {time.perf_counter() - t_part:.1f}s ({len(ft)} frames x 2 hands)', flush=True)
    shield = {h: not (base_ang[h] < floor).any() for h in 'LR'}
    env = {h: np.abs(base_sw[h]).max() <= math.radians(SWING_ENV_DEG) for h in 'LR'}

    plan_slide = torso.slide
    room = np.zeros(n)
    if torso.slide_max:
        c_t = torso._curves()
        sl_g = np.interp(grid, c_t['times'], c_t['slide'])
        if torso.slide_return is not None:
            s0, s1 = torso.slide_return
            m_sr = grid > s0
            if m_sr.any():
                w_sr = Torso._smooth((grid[m_sr] - s0) / max(s1 - s0, 1e-6))
                sl_g[m_sr] = sl_g[m_sr] * (1. - w_sr) + float(c_t['slide'][0]) * w_sr
        room = np.maximum(0., torso.slide_max - np.abs(sl_g))

    leans = [0.] + [sgn * m for m in YIELD_STEPS for sgn in (1., -1.)]
    slides = [0.] + ([sgn * m for m in YIELD_SLIDES for sgn in (1., -1.)] if torso.slide_max else [])

    arm_L, arm_R = rig.arms['L'], rig.arms['R']
    has_pL = W_grid['L'].shape[1] >= 6
    has_pR = W_grid['R'].shape[1] >= 6
    arm_pL = elbows_fast.pack_arm_slim(arm_L)
    arm_pR = elbows_fast.pack_arm_slim(arm_R)
    angle_step_rad = math.radians(ANGLE_STEP)

    def _eval_cheap_batch(ks_arr, ln_arr, sl_arr):
        """Compiled multi-threaded batch evaluator for `cheap(k, ln, sl)`."""
        m = len(ks_arr)
        valid = np.zeros(m, dtype=np.bool_)
        cost = np.zeros(m, dtype=np.float64)
        swL = np.zeros(m, dtype=np.float64)
        swR = np.zeros(m, dtype=np.float64)
        if m == 0:
            return valid, cost, swL, swR
        in_room = np.abs(sl_arr) <= room[ks_arr]
        sub = np.flatnonzero(in_room)
        if not len(sub):
            return valid, cost, swL, swR
        ks_s = ks_arr[sub]
        ts_s = grid[ks_s]
        S_L, S_R, M_s = torso.eval_kin_batch(
            ts_s, cap=cap_grid[ks_s], yield_override=ln_arr[sub], slide_yield_override=sl_arr[sub],
            need_pre=False, need_trunk=True, allow_parallel=True,
        )
        WL = W_grid['L'][ks_s]
        WR = W_grid['R'][ks_s]
        dL, rL, okL = trunk.swing_block(S_L, WL[:, :3], M_s[:, :3, :3], M_s[:, :3, 3],
                                        arm_L.l1, arm_L.l2, arm_L.side, 0, up=up_use, allow_parallel=True)
        dR, rR, okR = trunk.swing_block(S_R, WR[:, :3], M_s[:, :3, :3], M_s[:, :3, 3],
                                        arm_R.l1, arm_R.l2, arm_R.side, 1, up=up_use, allow_parallel=True)
        tgL, tokL = elbows_fast.closest_elbow_angle_batch(S_L, WL[:, :3], okL, arm_L.l1, arm_L.l2, arm_L.side, allow_parallel=True)
        tgR, tokR = elbows_fast.closest_elbow_angle_batch(S_R, WR[:, :3], okR, arm_R.l1, arm_R.l2, arm_R.side, allow_parallel=True)
        ns = len(sub)
        v_s = np.zeros(ns, dtype=np.bool_)
        c_s = np.zeros(ns, dtype=np.float64)
        sL_s = np.zeros(ns, dtype=np.float64)
        sR_s = np.zeros(ns, dtype=np.float64)
        pL_s = np.ascontiguousarray(WL[:, 5], dtype=np.float64) if has_pL else np.zeros(1, dtype=np.float64)
        pR_s = np.ascontiguousarray(WR[:, 5], dtype=np.float64) if has_pR else np.zeros(1, dtype=np.float64)
        hand_pL = elbows_fast.ElbowProbeHand(
            S=S_L, W=np.ascontiguousarray(WL[:, :3]), yaw=np.ascontiguousarray(WL[:, 3]),
            roll=np.ascontiguousarray(WL[:, 4]), pitch=pL_s, has_pitch=has_pL,
            depth=dL, rise=rL, tgt=tgL, ok=okL & tokL, arm=arm_pL,
        )
        hand_pR = elbows_fast.ElbowProbeHand(
            S=S_R, W=np.ascontiguousarray(WR[:, :3]), yaw=np.ascontiguousarray(WR[:, 3]),
            roll=np.ascontiguousarray(WR[:, 4]), pitch=pR_s, has_pitch=has_pR,
            depth=dR, rise=rR, tgt=tgR, ok=okR & tokR, arm=arm_pR,
        )
        elbows_fast._score_cheap_probes_nb(
            hand_pL, hand_pR, TRUNK_ANG, angle_step_rad, float(clearance), float(RISE_LIMIT), float(floor),
            v_s, c_s, sL_s, sR_s,
        )
        valid[sub] = v_s
        cost[sub] = c_s
        swL[sub] = sL_s
        swR[sub] = sR_s
        return valid, cost, swL, swR

    def grown_scalar(c_val, sL_v, sR_v, k):
        gL = max(0., math.degrees(abs(sL_v) - abs(base_sw['L'][k])))
        gR = max(0., math.degrees(abs(sR_v) - abs(base_sw['R'][k])))
        return c_val + SWING_COST * (gL * gL + gR * gR)

    picks = [None] * n
    t_pick = time.perf_counter()
    phi_grid = {h: _RF.eval_many(curves[h]['times'], curves[h]['angles'][:, None], grid) for h in 'LR'}
    cand_breach = np.flatnonzero((base_ang_g['L'] < floor) | (base_ang_g['R'] < floor))
    breach_ks = []
    if len(cand_breach):
        S_bL, S_bR, _ = torso.eval_kin_batch(
            grid[cand_breach], cap=cap_grid[cand_breach], need_pre=False, need_trunk=False, allow_parallel=True,
        )
        cal_map = {h: posture._calibration(solvers[h]) for h in 'LR'}
        el_b = {}
        ok_b = {}
        for h, Sb in (('L', S_bL), ('R', S_bR)):
            arm = rig.arms[h]
            el_b[h], ok_b[h] = elbows_fast.elbow_pos_batch(
                Sb, W_grid[h][cand_breach, :3], phi_grid[h][cand_breach],
                arm.l1, arm.l2, arm.side, allow_parallel=True,
            )
        for bi, k in enumerate(cand_breach):
            k = int(k)
            unavoidable = False
            for h in 'LR':
                if not (base_ang_g[h][k] < floor) or not ok_b[h][bi]:
                    continue
                arm = rig.arms[h]
                v = W_grid[h][k]
                f = v[:3] - el_b[h][bi]
                fyaw = math.degrees(math.atan2(float(f[0]), float(f[1])))
                y0, dy, _, _ = cal_map[h]
                y_align = float(np.clip((fyaw - y0) / dy, -38., 38.)) if abs(dy) > 1e-6 else float(v[3])
                best_deg = posture.palm_vs(arm, y_align, float(v[4]), f, pitch=float(v[5]) if len(v) >= 6 else None)
                if best_deg < floor + 2.0:
                    unavoidable = True
                    break
            if unavoidable:
                breach_ks.append(k)

    if breach_ks:
        nb = len(breach_ks)
        b_arr = np.asarray(breach_ks, dtype=np.int64)
        n_ln = len(leans)
        n_sl = len(slides)
        # Pass 1: evaluate ALL (k, ln, 0) and (k, 0, sl) probes in ONE compiled multi-threaded batch!
        ks_p = np.concatenate([np.repeat(b_arr, n_ln), np.repeat(b_arr, n_sl)])
        ln_p = np.concatenate([np.tile(np.asarray(leans, dtype=np.float64), nb), np.zeros(nb * n_sl, dtype=np.float64)])
        sl_p = np.concatenate([np.zeros(nb * n_ln, dtype=np.float64), np.tile(np.asarray(slides, dtype=np.float64), nb)])
        val_p, cost_p, swL_p, swR_p = _eval_cheap_batch(ks_p, ln_p, sl_p)

        best_per = []
        comb_idx = []
        comb_k = []
        comb_ln = []
        comb_sl = []
        off_sl = nb * n_ln
        for bi, k in enumerate(breach_ks):
            base_cost = sum(max(0., floor - base_ang_g[h][k]) ** 2 for h in 'LR')
            best = [0., 0., base_cost]
            best_ln = [0., base_cost]
            best_sl = [0., base_cost]
            base_i = bi * n_ln
            for li, ln in enumerate(leans):
                pi = base_i + li
                if val_p[pi]:
                    gc = grown_scalar(cost_p[pi], swL_p[pi], swR_p[pi], k)
                    if gc < best_ln[1] - 1e-9:
                        best_ln[0] = ln; best_ln[1] = gc
                    if gc < best[2] - 1e-9:
                        best[0] = ln; best[1] = 0.; best[2] = gc
            base_j = off_sl + bi * n_sl
            for si, sl in enumerate(slides):
                pi = base_j + si
                if val_p[pi]:
                    gc = grown_scalar(cost_p[pi], swL_p[pi], swR_p[pi], k)
                    if gc < best_sl[1] - 1e-9:
                        best_sl[0] = sl; best_sl[1] = gc
                    if gc < best[2] - 1e-9:
                        best[0] = 0.; best[1] = sl; best[2] = gc
            best_per.append((k, base_cost, best))
            if best_ln[0] and best_sl[0]:
                comb_idx.append(bi)
                comb_k.append(k)
                comb_ln.append(best_ln[0])
                comb_sl.append(best_sl[0])

        # Pass 2: evaluate combined (best_ln, best_sl) pairs in ONE tiny batch
        if comb_k:
            vc, cc, sLc, sRc = _eval_cheap_batch(
                np.asarray(comb_k, dtype=np.int64),
                np.asarray(comb_ln, dtype=np.float64),
                np.asarray(comb_sl, dtype=np.float64),
            )
            for ci, bi in enumerate(comb_idx):
                if vc[ci]:
                    k = comb_k[ci]
                    gc = grown_scalar(cc[ci], sLc[ci], sRc[ci], k)
                    if gc < best_per[bi][2][2] - 1e-9:
                        best_per[bi][2][0] = comb_ln[ci]
                        best_per[bi][2][1] = comb_sl[ci]
                        best_per[bi][2][2] = gc

        for k, base_cost, best in best_per:
            if best[2] < base_cost - 1e-9 and (best[0] or best[1]):
                picks[k] = (best[0], best[1])

    _tick('picks', time.perf_counter() - t_pick)
    print(f'[elbows]   picks {time.perf_counter() - t_pick:.1f}s, {sum(p is not None for p in picks)} of {n} samples '
          f'want a body move', flush=True)

    ask = np.zeros(n)
    sask = np.zeros(n)
    trig = [k for k in range(n) if picks[k] is not None]
    runs = []
    for k in trig:
        if runs and k - runs[-1][-1] <= 4:
            runs[-1].append(k)
        else:
            runs.append([k])
    if not runs:
        return ask, sask

    ladder_L = [(0., .05), (0., .08), (0., .11), (-.016, .05), (-.016, .08), (-.032, .05), (-.032, .08)]
    ladder_R = [(0., -.05), (0., -.08), (0., -.11), (.016, -.05), (.016, -.08), (.032, -.05), (.032, -.08)]

    def candidates_of(run):
        seen = []
        for k in run:
            if picks[k] not in seen:
                seen.append(picks[k])
        l_bad = any(base_ang_g['L'][k] < floor for k in run)
        r_bad = any(base_ang_g['R'][k] < floor for k in run)
        lad = (ladder_L if l_bad else []) + (ladder_R if r_bad else [])
        if torso.slide_max <= 0.:
            lad = [(ln, 0.) for ln, _ in lad if ln != 0.]
        else:
            max_room = float(np.min(room[run])) if len(run) else float(torso.slide_max)
            lad = [p for p in lad if abs(p[1]) <= max_room + 1e-9]
        cands = seen + [p for p in lad if p not in seen]
        if len(cands) > MAX_HONEST:
            worst = sorted(run, key=lambda k: min(base_ang_g['L'][k], base_ang_g['R'][k]))[:3]
            ks_w = np.repeat(np.asarray(worst, dtype=np.int64), len(cands))
            ln_w = np.tile(np.asarray([p[0] for p in cands], dtype=np.float64), len(worst))
            sl_w = np.tile(np.asarray([p[1] for p in cands], dtype=np.float64), len(worst))
            vw, cw, sLw, sRw = _eval_cheap_batch(ks_w, ln_w, sl_w)
            scores = np.zeros(len(cands), dtype=np.float64)
            for wi, kw in enumerate(worst):
                off = wi * len(cands)
                for pi in range(len(cands)):
                    scores[pi] += grown_scalar(cw[off + pi], sLw[off + pi], sRw[off + pi], kw) if vw[off + pi] else 1e9
            order = np.argsort(scores, kind='mergesort')[:MAX_HONEST]
            cands = [cands[int(i)] for i in order]
        cands.sort(key=lambda p: abs(p[0]) + abs(p[1]))
        return cands

    # Snapshot baseline `kin` so each worker slot stays isolated and `kin` itself stays clean!
    base_kin = {}
    if kin is not None:
        for h in 'LR':
            if h in kin:
                base_kin[h] = {k: v.copy() for k, v in kin[h].items() if isinstance(v, np.ndarray) and k != 'grid'}
            st_key = ('state', h)
            if st_key in kin:
                base_kin[st_key] = {k: v.copy() for k, v in kin[st_key].items() if isinstance(v, np.ndarray)}

    def _clone_kin():
        c_k = {}
        for h in 'LR':
            if h in kin:
                c_k[h] = {k: (v.copy() if isinstance(v, np.ndarray) and k != 'grid' else v) for k, v in kin[h].items()}
            st_key = ('state', h)
            if st_key in kin:
                c_k[st_key] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kin[st_key].items()}
            pts_key = ('pts', h)
            if pts_key in kin:
                c_k[pts_key] = kin[pts_key]
        return c_k

    W = int(np.ceil(SMOOTH_TAU / CURVE_STEP)) + 1

    def _restore_slot(slot_kin, moved):
        nz = np.flatnonzero(moved)
        if not len(nz):
            return
        r0 = max(0, int(nz[0]) - W - 1)
        r1 = min(n, int(nz[-1]) + W + 3)
        for key, snap in base_kin.items():
            dst = slot_kin[key]
            for k, arr in snap.items():
                dst[k][r0:r1] = arr[r0:r1]

    def _eval_span_stateless(task, slot_kin, allow_inner_par):
        idx, run, cands = task
        kf = (ft >= float(grid[run[0]]) - .5 / RENDER_RATE) & (ft <= float(grid[run[-1]]) + .5 / RENDER_RATE)
        base_span = float(sum(float(np.sum(np.maximum(0., floor - base_ang[h][kf][np.isfinite(base_ang[h][kf])]) ** 2))
                              for h in 'LR'))
        inside = np.zeros(n, bool)
        inside[run] = True
        ks = np.asarray(run)
        best_pair, best_cost = None, base_span

        for p in cands:
            ln, sl = p
            rows = np.zeros(n)
            rows[run] = ln
            srows = np.zeros(n)
            srows[run] = sl
            ky = _ease(rows, CURVE_STEP)
            ks_ = _ease(srows, CURVE_STEP, YIELD_SLIDE_TAU)
            moved = (ky != 0.) | (ks_ != 0.)

            y_sm = Torso.smooth_yield_array(grid, ky)
            y_sl = Torso._pchip_slopes_1d(grid, y_sm)
            sy_tbl = Torso.smooth_slide_yield_table(grid, ks_)
            if sy_tbl is not None:
                sy_grid = Torso._hermite_eval_batch(sy_tbl[0], sy_tbl[1], sy_tbl[2], grid)
            else:
                sy_grid = ks_
            try:
                tr = _trace_both(torso, paths, grid, slot_kin, moved,
                                 cap_arr=cap_grid, y_arr=y_sm, sy_arr=sy_grid, allow_parallel=allow_inner_par)
                cdata = {}
                for i_h, h in enumerate('LR'):
                    cdata[h] = _scan(
                        torso, paths[h], grid, rig.arms[h], h, i_h, trunk, clearance,
                        kin=slot_kin, moved=moved, decoupled_smooth=decoupled_smooth,
                        pretraced=tr[h], cap_arr=cap_grid, y_arr=y_sm, sy_arr=sy_grid, allow_parallel=allow_inner_par,
                    )
                span = None if not moved.any() else (
                    max(0, int(np.argmax(moved)) - W - 2),
                    min(n - 1, int(len(moved) - 1 - np.argmax(moved[::-1])) + W + 2),
                )
                ccurves = _build(cdata, paths, grid, cache=slot_kin, prev=curves if span is not None else None,
                                 dirty=span, decoupled_smooth=decoupled_smooth, arms=rig.arms)

                cost = 0.
                rejected = False
                for h in 'LR':
                    ang = base_ang[h].copy()
                    moved_t = np.abs(ccurves[h]['angles'] - curves[h]['angles'])
                    moved_t[inside] = 0.
                    moved_t[~np.isfinite(moved_t)] = np.inf
                    j = np.flatnonzero(moved_t > 1e-5)
                    if len(j):
                        extra = ((ft >= float(grid[j[0]]) - .5 / RENDER_RATE)
                                 & (ft <= float(grid[j[-1]]) + .5 / RENDER_RATE) & ~kf)
                        if extra.any():
                            ft_e = ft[extra]
                            y_e = Torso._hermite_eval_batch(grid, y_sm, y_sl, ft_e)
                            sy_e = (Torso._hermite_eval_batch(sy_tbl[0], sy_tbl[1], sy_tbl[2], ft_e)
                                    if sy_tbl is not None else np.zeros(len(ft_e)))
                            ang[extra] = _rendered(torso, ccurves[h], ft_e, paths[h], h, rig.arms[h], solvers[h],
                                                   cap_arr=cap_ft[extra], y_arr=y_e, sy_arr=sy_e,
                                                   pre_W=W_ft[h][extra], allow_parallel=allow_inner_par)
                    ft_k = ft[kf]
                    y_k = Torso._hermite_eval_batch(grid, y_sm, y_sl, ft_k)
                    sy_k = (Torso._hermite_eval_batch(sy_tbl[0], sy_tbl[1], sy_tbl[2], ft_k)
                            if sy_tbl is not None else np.zeros(len(ft_k)))
                    ang[kf] = _rendered(torso, ccurves[h], ft_k, paths[h], h, rig.arms[h], solvers[h],
                                        cap_arr=cap_ft[kf], y_arr=y_k, sy_arr=sy_k,
                                        pre_W=W_ft[h][kf], allow_parallel=allow_inner_par)
                    sw = _swing_of(cdata[h], ccurves[h])
                    if shield[h] and ((ang[kf] < floor - 1e-9).any() or (ang[~kf] < floor - 1e-9).any()
                                      or (np.isfinite(base_ang[h]) & ~np.isfinite(ang)).any()):
                        rejected = True
                        break
                    if env[h] and (np.percentile(np.abs(sw[ks]), 90) > math.radians(SWING_ENV_DEG) + 1e-12
                                   or np.abs(sw[ks]).max() > math.radians(SWING_ENV_MAX_DEG) + 1e-12):
                        rejected = True
                        break
                    fin = np.isfinite(ang[kf])
                    cost += float(np.sum(np.maximum(0., floor - ang[kf][fin]) ** 2))
                    cost += SWING_COST * float(np.sum(np.degrees(np.maximum(0., np.abs(sw[ks]) - np.abs(base_sw[h][ks]))) ** 2))
                if (not rejected) and cost < best_cost - 1e-9:
                    best_cost, best_pair = cost, p
            finally:
                _restore_slot(slot_kin, moved)
        return idx, best_pair, best_cost, base_span

    tasks = [(i, run, candidates_of(run)) for i, run in enumerate(runs)]
    t_runs = time.perf_counter()
    if ASK_WORKERS is not None:
        pool_workers = ASK_WORKERS
    elif int(workers or 1) <= 1:
        pool_workers = 1
    else:
        pool_workers = nb_pool.DEFAULT_WORKERS

    results = {}
    if pool_workers > 1 and len(tasks) > 1:
        ordered = sorted(tasks, key=lambda t: len(t[2]) * len(t[1]), reverse=True)
        n_slots = min(pool_workers, len(ordered))
        slot_q = queue.Queue()
        for _ in range(n_slots):
            slot_q.put(_clone_kin())

        def _run_one(task):
            sl_k = slot_q.get()
            try:
                return _eval_span_stateless(task, sl_k, allow_inner_par=False)
            finally:
                slot_q.put(sl_k)

        pool = nb_pool.get_outer_pool()
        futs = [pool.submit(_run_one, t) for t in ordered]
        done = 0
        for fut in as_completed(futs):
            idx, best_pair, best_cost, base_span = fut.result()
            results[idx] = (best_pair, best_cost, base_span)
            done += 1
            if len(runs) >= 20 and done % max(1, len(runs) // 10) == 0:
                print(f'[elbows]   ask {done}/{len(runs)} runs {time.perf_counter() - t_runs:.1f}s', flush=True)
    else:
        slot_k = _clone_kin()
        for done, task in enumerate(tasks, 1):
            if len(runs) >= 20 and done % max(1, len(runs) // 10) == 0:
                print(f'[elbows]   ask {done}/{len(runs)} runs {time.perf_counter() - t_runs:.1f}s', flush=True)
            idx, best_pair, best_cost, base_span = _eval_span_stateless(task, slot_k, allow_inner_par=True)
            results[idx] = (best_pair, best_cost, base_span)

    for idx, run in enumerate(runs):
        best_pair, best_cost, base_span = results[idx]
        if best_pair is not None:
            _ask_log(chosen=best_pair, span=(run[0], run[-1]), base=round(base_span, 1), cost=round(best_cost, 1))
            ask[run] = best_pair[0]
            sask[run] = best_pair[1]
    return ask, sask


def solve(torso, paths, t0, t1, rig, trunk, clearance=CLEARANCE, solvers=None, workers=1, quick_reaches=None, decoupled_smooth=False):
    """Both arms' swing curves over the piece (times t0..t1): ({hand: dict(times, angles)}, report). The torso's
    cap is set on ``torso`` (the body yields where no swing clears), and where the forced swing would bend the
    rendered wrist past the comfort floor the body leans and slides instead (the wrist-deviation ask,
    torso.set_yield / set_slide_yield, ``solvers`` given); the scans then re-read the moved body. The ask is
    searched against the settled ask-free solution (the honest baseline) and accepted only by a real rescan.
    ``quick_reaches`` (optional) adds coordinated outer-reach outward elbow sweeps inside trunk-free bounds.
    The frames stage interpolates ``angles`` and hands them to arm.Arm.pose."""
    from .motion import chunked
    grid = np.arange(t0, t1 + CURVE_STEP * .5, CURVE_STEP)
    n = len(grid)
    flick_arcs = None
    if quick_reaches:
        from .reach_flick import elbow_flick_arc
        flick_arcs = {h: elbow_flick_arc(grid, quick_reaches.get(h) or (), h) for h in 'LR'}
    caps = np.ones(n)
    data, curves, report = {}, {}, {}
    asked = 0

    kin = {}        # the traced kinematics per hand, valid while the cap and the body's own move hold
    traced = {}     # the ask arrays the cache was traced on (what a rescan's ``moved`` is measured against)

    W_dirty = int(np.ceil(SMOOTH_TAU / CURVE_STEP)) + 1

    def scan_build(moved=None):
        torso.set_cap(grid, caps)       # the scans read the shared cap from the torso
        required = np.ones(n)
        d = {}
        t_ = time.perf_counter()
        pretr = _trace_both(torso, paths, grid, kin, moved, cap_arr=caps, allow_parallel=True)
        for i, h in enumerate('LR'):
            d[h] = _scan(torso, paths[h], grid, rig.arms[h], h, i, trunk, clearance, kin=kin, moved=moved,
                         decoupled_smooth=decoupled_smooth, pretraced=pretr[h], cap_arr=caps, allow_parallel=True)
            required = np.minimum(required, d[h]['required'])
        _tick('scan', time.perf_counter() - t_)
        t_ = time.perf_counter()
        span = None if moved is None or not moved.any() else (
            max(0, int(np.argmax(moved)) - W_dirty - 2),
            min(n - 1, int(len(moved) - 1 - np.argmax(moved[::-1])) + W_dirty + 2))
        curve = _build(d, paths, grid, cache=kin, prev=curves if (span is not None and curves) else None, dirty=span,
                       flick_arcs=flick_arcs, decoupled_smooth=decoupled_smooth, arms=rig.arms)
        _tick('build', time.perf_counter() - t_)
        _tick('scan_build')
        return d, curve, required

    # 1. the ask-free solution settles the body-yield (the honest baseline the ask is searched against)
    t_phase = time.perf_counter()

    def phase(name):
        nonlocal t_phase
        now = time.perf_counter()
        print(f'[elbows] {name} {now - t_phase:.1f}s', flush=True)
        t_phase = now

    req_acc = np.ones(n)
    cap_moved = None
    for round_ in range(CAP_ROUNDS + 2):
        data, curves, required = scan_build(moved=cap_moved)
        req_acc = np.minimum(req_acc, required)
        if required.min() >= 1. or round_ == CAP_ROUNDS + 1:
            break
        new_caps = _cap_curve(req_acc, n)
        if np.allclose(new_caps, caps, atol=1e-4):
            break
        cap_moved = np.abs(new_caps - caps) > 1e-6
        caps = new_caps
        if not cap_moved.any():
            break
    phase(f'cap ({round_ + 1} scans, min {float(required.min()):.2f})')
    if solvers is not None:
        base_data = {h: {k: v.copy() for k, v in data[h].items()} for h in 'LR'}
        t_ask = time.perf_counter()
        ys, ss = _wrist_ask(torso, data, curves, grid, paths, rig, trunk, clearance, solvers, scan_build,
                            kin=kin, traced=traced, caps=caps, workers=workers, decoupled_smooth=decoupled_smooth)
        _tick('wrist_ask', time.perf_counter() - t_ask)
        phase('wrist ask')
        if ys.any() or ss.any():
            ys = _ease(ys, CURVE_STEP)
            torso.set_yield(grid, ys)       # the ask rides on the re-check: the next scans read it
            ss_eased = None
            if ss.any():
                ss_eased = _ease(ss, CURVE_STEP, YIELD_SLIDE_TAU)
                torso.set_slide_yield(grid, ss_eased)
            asked = int(((ys != 0.) | (ss != 0.)).sum())
            # 2. the cap re-checks on the moved body (incremental: only re-trace timestamps where yield/slide moved!)
            y_sm_grid = torso.yield_rows[1] if torso.yield_rows is not None else np.zeros(n)
            if torso.slide_yield_smooth is not None:
                sy_g = torso._hermite_eval_batch(torso.slide_yield_smooth[0], torso.slide_yield_smooth[1],
                                                 torso.slide_yield_smooth[2], grid)
            elif ss_eased is not None:
                sy_g = ss_eased
            else:
                sy_g = np.zeros(n)
            rec_moved = (np.abs(y_sm_grid) > 1e-9) | (np.abs(sy_g) > 1e-9)
            req_acc = caps.copy()
            for round_ in range(CAP_ROUNDS + 2):
                data, curves, required = scan_build(moved=rec_moved if rec_moved.any() else None)
                req_acc = np.minimum(req_acc, required)
                if required.min() >= 1. or round_ == CAP_ROUNDS + 1:
                    break
                new_caps = _cap_curve(req_acc, n)
                if np.allclose(new_caps, caps, atol=1e-4):
                    break
                rec_moved = np.abs(new_caps - caps) > 1e-6
                caps = new_caps
                if not rec_moved.any():
                    break
            phase(f'recheck ({round_ + 1} scans, min {float(required.min()):.2f})')
        else:
            data = base_data
    damped = {h: _damped(curves[h], tau=0.060 if decoupled_smooth else DAMP_TAU) for h in 'LR'}   # what the frames will read; the report below follows it
    phase('damped')
    if os.environ.get('PIANOMOTION_DEBUG_ELBOWS'):       # diagnosis only: the swing curve against its bounds
        import json as _json
        if os.environ.get('PIANOMOTION_DEBUG_ELBOWS_ALL'):   # the whole grid (locating a report's excess peaks)
            sel = np.ones(n, bool)
        else:
            raw = [float(x) for x in (os.environ.get('PIANOMOTION_DEBUG_AT') or '').split(',') if x.strip()]
            sel = np.zeros(n, bool)
            for win in (raw or [0.]):
                sel |= (grid > win - 1.2) & (grid < win + 1.2)
        rows = {}
        for h in 'LR':
            d = data[h]
            ang = _sample(damped[h], grid[sel])
            rows[h] = [[float(t), math.degrees(lo), math.degrees(hi), math.degrees(tg), math.degrees(nc), float(rq), float(a)]
                       for t, lo, hi, tg, nc, rq, a in zip(grid[sel], d['lo'][sel], d['hi'][sel], d['target'][sel],
                                                           d['necessary'][sel], d['required'][sel], ang)]
        with open(os.environ['PIANOMOTION_DEBUG_ELBOWS'], 'a') as f:
            _json.dump(rows, f)
    ym = float(np.abs(torso.yield_rows[1]).max() * 1000.) if asked else 0.
    sm = float(np.abs(torso.slide_yield_rows[1]).max() * 1000.) if asked and torso.slide_yield_rows is not None else 0.
    for i, h in enumerate('LR'):
        d = data[h]
        off = np.abs(_sample(damped[h], grid) - d['target'])[np.isfinite(d['target'])]
        ex = np.degrees(np.maximum(off - d['necessary'][np.isfinite(d['target'])], 0.))
        report[h] = dict(samples=n, blocked=int((d['required'] < 1.).sum()), tight=int(d['tight'].sum()),
                         stretch=int(np.isnan(d['target']).sum()),
                         yield_min=round(float(caps.min()), 2), asked=asked, yield_max_mm=round(ym, 1),
                         slide_max_mm=round(sm, 1),
                         swing_p95_deg=round(float(np.degrees(np.percentile(off, 95))), 1) if len(off) else 0.,
                         excess_p50_deg=round(float(np.percentile(ex, 50)), 1) if len(ex) else 0.,
                         excess_p95_deg=round(float(np.percentile(ex, 95)), 1) if len(ex) else 0.,
                         excess_max_deg=round(float(ex.max()), 1) if len(ex) else 0.,
                         clear_p10_mm=round(float(np.nanpercentile(d['deep'], 10) * 1000), 1) if np.isfinite(d['deep']).any() else 0.)
    line = _profile_line()
    if line:
        print(line, flush=True)
    return damped, report


def load(rig_path):
    """The trunk outline beside a rig.json (rig_export writes it there), or None without one -- or with one traced
    from another rig: an outline from a different seat, character or export clears a body that is not there, and
    clearing the wrong body is worse than not clearing at all (no outline, no swing, as before the export existed).
    Pairs are checked on the rig's sha256 stamp; outlines that predate it on the trunk bone's world matrix, which
    both files already carry."""
    rig_path = Path(rig_path)
    # <rig stem>.trunk.json first (one outline per rig, so seats sharing a directory cannot shadow each other),
    # then the bare trunk.json that exports before this naming and rig.json itself still use.
    for path in (rig_path.with_name(rig_path.stem + '.trunk.json'), rig_path.with_name('trunk.json')):
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        stale = _stale_reason(data, rig_path)
        if stale:
            print(f'TRUNK_STALE {path}: {stale}', flush=True)
            continue
        return Trunk.from_dict(data)
    return None


def _stale_reason(data, rig_path):
    """Why the outline and the rig do not belong together, or None when they do (or when the older outline carries
    nothing to check against: a stale-looking pair is no proof of a stale one)."""
    want = data.get('rig_sha256')
    if want:
        try:
            have = hashlib.sha256(rig_path.read_bytes()).hexdigest()
        except OSError:
            return f'{rig_path} is unreadable'
        return None if have == want else f'traced from rig {want[:12]}, this rig is {have[:12]}'
    rig = json.loads(rig_path.read_text(encoding='utf-8'))
    traced, bone = data.get('matrix'), data.get('bone')
    neutral, world = rig.get('neutral_bones', {}).get(bone), rig.get('arm_world')
    if traced is None or neutral is None or world is None:
        return None
    seat = np.asarray(world, float) @ np.asarray(neutral, float)
    gap = float(np.abs(np.asarray(traced, float) - seat).max())
    return None if gap < 1e-3 else f'traced at another seat (trunk bone {gap * 1000:.0f} mm off)'
