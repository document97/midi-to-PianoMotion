"""The palm points down the keys, on the forearm the render actually has.

posture.natural_orientation plans the hand's orientation from the *standard seat's* elbow -- the hand's plan must not
depend on where the performer sits -- while the elbows solve then places that elbow where the trunk's outline allows.
Those are not the same elbow: on the daylight piece the rendered forearm's own yaw comes out p50 11 deg, p95 39 deg
where the corridor's prediction sat at 4.

The corridor's objective was the wrist itself ("keep palm and forearm near straight"), and a straight wrist says
nothing about where the hand points: measured on the daylight piece, the fingers sit p50 13 deg, p95 27 deg off the
keys' length while the palm-vs-forearm angle is a comfortable 160 -- the hand is square to its own arm and crooked on
the keyboard, which is the angle the eye reads. So the objective here is the keyboard: the fingers point down the
keys (along the keyboard's length), and the palm-vs-forearm angle is a floor the turn may not cross (MIN_DEG), not a
target. Aligning the fingers costs almost nothing on that floor: p50 needs a 12.5 deg yaw turn (p95 27.5), and the
resulting angle is p5 145, p50 160 -- as comfortable as now, and better on the left hand's p5.

Two things are offered here, both reading the elbow the swing curve places (arm.closest_elbow with its angle):

* ``aim`` -- for the orientation pass: every anchor's relaxed orientation on that forearm, fed back through
  posture.natural_orientation's ``elbow``. The settle then moves the wrist and the palm together, so the fingers keep
  their keys; aiming the palm alone (turning the yaw at a fixed wrist) does not -- measured on the first 12 s, a
  17 deg turn pushed the fingers 49 mm off their keys.
* ``targets`` -- for the attitude refine: per frame, the yaw that puts the fingers on the keys, which is where the
  refine inserts an anchor (the wrist moves with the palm, by the settle's own pull).
"""
import math
import os

import numpy as np

from .kinematics import FLOAT
from .posture import finger_deg, palm_vs as _palm_deg

MIN_DEG = 148.           # voluntary key-aiming comfort floor (135..148 deg is high-damping emergency reserve)
RESCUE_DEG = 144.        # threshold below which reaim & attitude refine enter wrist-rescue mode
HARD_LIMIT_DEG = 135.    # absolute anatomical wrist limit
REAIM_TURN = 10.         # deg the bulk re-aim may ask per anchor for normal key alignment
REAIM_RESCUE_TURN = 38.  # deg the bulk re-aim may ask when rescuing a wrist folded below MIN_DEG
REAIM_ROLL = 5.          # ... and on the roll
ALIGN_TOL = 4.           # deg the fingers may sit off the damped target and still count as aligned
STEP = .1                # s of the targets grid
DEG_STEP = 1.            # deg per yaw step while walking out from the path's own yaw
YAW_TRAVEL = 42.         # deg search radius so rescue can always reach the forearm line


def _curve(data, h):
    """The swing curve as the frames read it: (knots, angles, slopes), the slopes cached on the curve."""
    from .motion import pchip_slopes
    got = data[h].get('_slopes')
    node = np.asarray(data[h]['times'], float)
    ang = np.asarray(data[h]['angles'], float)[:, None]
    if (got is None or got[0] is not data[h]['angles'] or got[1] is not data[h]['times']
            or got[2].shape != ang.shape):
        got = (data[h]['angles'], data[h]['times'], pchip_slopes(node, ang))
        data[h]['_slopes'] = got
    return node, ang, got[2]


def placed_elbow(solver, torso, curves, hand, wrist, t):
    """World elbow position placed by ``curves`` and ``torso`` at ``t``, or None if out of reach."""
    from .arm import closest_elbow
    from .motion import hermite_eval
    node, ang, slopes = _curve(curves, hand)
    arm = solver.arm
    phi = float(hermite_eval(node, ang, slopes, float(t))[0])
    shoulder = torso.shoulder_world(hand, float(t))[:3, 3]
    try:
        return closest_elbow(shoulder, np.asarray(wrist, float)[:3], arm.l1, arm.l2, arm.side, angle=phi)
    except ValueError:
        return None


def palm_at(solver, torso, curves, hand, v, t):
    """The rendered palm-vs-forearm angle (deg) for a wrist vector ``v`` at ``t``: the guard the attitude refine
    checks its anchors against -- a pose that turns the palm but folds the wrist further is not taken."""
    elbow = placed_elbow(solver, torso, curves, hand, v[:3], t)
    if elbow is None:
        return 0.
    return _palm_deg(solver.arm, float(v[3]), float(v[4]), np.asarray(v[:3], float) - elbow)


def finger_at(solver, v):
    """|deg| the fingers sit off the keys' length for a wrist vector ``v``: the refine's check that an anchor actually
    straightened the hand on the keyboard, not only on its own arm. (The palm's world orientation is q(yaw, roll)
    alone -- the elbow enters the wrist's comfort, not where the fingers point.)"""
    return abs(finger_deg(solver.arm, float(v[3]), float(v[4])))


def _frame_yaw(arm, v, elbow, y0=0., dy=0.):
    """((yaw, roll), palm-vs-forearm deg) for this frame: the least turn of the path's own wrist that puts the fingers
    down the keys (posture.turn_to_keys, walked out one degree at a time, nearest first).

    Roll is searched with the yaw, a few degrees either side, because the two trade against each other: a yaw ask the
    hand cannot meet in the plane is met by rolling the forearm (the settle took roll to its -20 bound on the 30 s
    test and folded the wrist to 132 deg), so a target that names only the yaw is a target the settle answers by
    folding. Where the plane cannot give the turn, the unrolled hand can.

    The floor bounds both: a pose that folds the wrist past MIN_DEG is not taken, even where it straightens the hand
    on the keyboard -- the two asks trade off at the extremes and the comfort floor wins. Where the travel runs out
    before the fingers are on the keys (the forearm comes in from too far sideways) the least crooked feasible pose is
    returned, so the hand still ends up closer than the path had it."""
    from .posture import turn_to_keys
    return turn_to_keys(arm, v[:3], float(v[3]), float(v[4]), elbow, tol=ALIGN_TOL, floor=MIN_DEG,
                        travel=YAW_TRAVEL, step=DEG_STEP, rolls=(0., -3., 3., -6., 6.), side=arm.side)


def aim(solvers, anchors, curves, torso, return_elbows=False):
    """{id(anchor): (yaw, roll)} (and optionally {id(anchor): elbow_world}): where each anchor's palm should turn
    on the forearm the elbow curve actually places.

    Uses progressive damping (turn_to_keys) and raises the turn limit from REAIM_TURN to REAIM_RESCUE_TURN
    whenever an anchor currently sits below MIN_DEG so bent wrists are rescued cleanly in a single pass.
    """
    from .arm import closest_elbow
    from .motion import hermite_eval
    from .coherence import vector_of
    from .posture import _calibration
    out, elbows = {}, {}
    for h in 'LR':
        node, ang, slopes = _curve(curves, h)
        arm = solvers[h].arm
        y0, dy, _, _ = _calibration(solvers[h])
        for a in (a for a in anchors if a.hand == h):
            try:
                phi = float(hermite_eval(node, ang, slopes, a.time)[0])
                shoulder = torso.shoulder_world(h, a.time)[:3, 3]
                elbow = closest_elbow(shoulder, a.pose.wrist, arm.l1, arm.l2, arm.side, angle=phi)
            except ValueError:
                continue
            elbows[id(a)] = np.asarray(elbow, dtype=FLOAT)
            v = np.asarray(vector_of(a.pose), float)
            here_palm = _palm_deg(arm, float(v[3]), float(v[4]), v[:3] - elbow)
            (y, r), _ = _frame_yaw(arm, v, elbow, y0, dy)
            lim_y = REAIM_RESCUE_TURN if here_palm < MIN_DEG else REAIM_TURN
            y = v[3] + float(np.clip(y - v[3], -lim_y, lim_y))
            r = v[4] + float(np.clip(r - v[4], -REAIM_ROLL, REAIM_ROLL))
            out[id(a)] = np.array([y, r], dtype=FLOAT)
    return (out, elbows) if return_elbows else out


def guard_wrist_limit(paths, curves, torso, solvers, t0, t1, aim_z=None, hand_notes=None, rate=1. / 60.,
                      knee_deg=150.0, asymptote_deg=138.2, hard_floor_deg=136.8,
                      play_max_shift_deg=4.0, chord_max_shift_deg=2.0, max_yaw_rate_deg_s=110.0):
    """Smooth C-infinity progressive damping guard on ``paths`` right BEFORE ``apply_yield`` and FingerIK (Stage 4.7).

    Leaves comfortable wrist angles (>= ``knee_deg``) AND all lap/intro/outro rest poses completely untouched,
    progressively damps bends approaching ``asymptote_deg`` via tanh compression toward the placed forearm,
    bounds post-settle yaw shifts on active key-contact frames (full touch..release envelope, tighter on chords)
    so fingertips never swing off their keys, and rate-limits + smooths the final correction so wrists never snap.
    """
    from .arm import closest_elbow
    from .motion import hermite_eval
    from .posture import _calibration
    times = np.arange(float(t0), float(t1) + rate * .5, rate)
    if len(times) < 2:
        return {}
    alpha_knee = 180.0 - float(knee_deg)
    alpha_lim = 180.0 - float(asymptote_deg)
    span = max(alpha_lim - alpha_knee, 1.0)
    stats = {}
    for h in 'LR':
        node, ang, slopes = _curve(curves, h)
        arm = solvers[h].arm
        y0, dy, _, _ = _calibration(solvers[h])
        if abs(dy) < 1e-6:
            continue
        cur = np.array([np.asarray(paths[h](float(t)), float) for t in times])
        yaw_raw = cur[:, 3].copy()
        roll_raw = cur[:, 4].copy()
        yaw_want = yaw_raw.copy()
        # Protect intro/outro lap poses & low-altitude peel/landing so fitted palm-parallel-to-thigh rest is exact!
        leave_t = getattr(paths[h], 'trip_leave', None)
        land_t = getattr(paths[h], 'trip_land', None)
        outro_t = getattr(paths[h], 'trip_outro', None)
        lap_locked = np.zeros(len(times), bool)
        if leave_t is not None:
            intro_guard_end = float(land_t) - 0.15 if land_t is not None else float(leave_t) + 1.5
            lap_locked |= times <= max(float(leave_t) + 0.10, intro_guard_end)
        else:
            lap_locked[:] = True
        if outro_t is not None:
            lap_locked |= times >= float(outro_t) - 0.05
        if aim_z is not None:
            lap_locked |= cur[:, 2] < float(aim_z) - 0.025

        # Full key-contact window (touch..release) plus simultaneous-note count for chord protection
        playing_count = np.zeros(len(times), int)
        if hand_notes and h in hand_notes:
            for n in hand_notes[h].values():
                m = (times >= n.touch - 0.035) & (times <= n.release + 0.035)
                playing_count[m] += 1
        playing = playing_count > 0
        # Also detect tight bursts between consecutive notes (< 0.16s gap) so the wrist cannot whip +-40 deg between 8th notes
        pad_n = max(1, int(round(0.08 / rate)))
        near_play = np.convolve(playing.astype(int), np.ones(2 * pad_n + 1, dtype=int), mode='same') > 0
        shift_cap = np.where(playing_count >= 2, float(chord_max_shift_deg),
                             np.where(playing, float(play_max_shift_deg),
                                      np.where(near_play, 10.0, 48.0)))
        n_damped = 0

        def _solve_yaw_for_deg(y_cur, y_tgt, roll_v, f_vec, target_deg):
            if _palm_deg(arm, y_cur, roll_v, f_vec) >= target_deg:
                return y_cur
            if _palm_deg(arm, y_tgt, roll_v, f_vec) <= target_deg:
                return y_tgt
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if _palm_deg(arm, y_cur + mid * (y_tgt - y_cur), roll_v, f_vec) >= target_deg:
                    hi = mid
                else:
                    lo = mid
            return y_cur + hi * (y_tgt - y_cur)

        for i, t in enumerate(times):
            if lap_locked[i]:
                continue
            w = cur[i, :3]
            try:
                phi = float(hermite_eval(node, ang, slopes, float(t))[0])
                sh = torso.shoulder_world(h, float(t))[:3, 3]
                el = closest_elbow(sh, w, arm.l1, arm.l2, arm.side, angle=phi)
            except ValueError:
                continue
            f = w - el
            fn = float(np.linalg.norm(f))
            if fn < 1e-6:
                continue
            pdeg = _palm_deg(arm, float(yaw_raw[i]), float(roll_raw[i]), f)
            fyaw = math.degrees(math.atan2(float(f[0]), float(f[1])))
            y_align = float(np.clip((fyaw - y0) / dy, -48.0, 48.0))
            alpha = 180.0 - pdeg
            if alpha > alpha_knee:
                alpha_new = alpha_knee + span * math.tanh((alpha - alpha_knee) / span)
                target_deg = max(float(hard_floor_deg), 180.0 - alpha_new)
                y_new = _solve_yaw_for_deg(float(yaw_raw[i]), y_align, float(roll_raw[i]), f, target_deg)
                cap_i = float(shift_cap[i])
                y_new = float(yaw_raw[i]) + float(np.clip(y_new - float(yaw_raw[i]), -cap_i, cap_i))
                yaw_want[i] = y_new
                n_damped += 1

        delta = yaw_want - yaw_raw
        if np.any(np.abs(delta) > 1e-4):
            # Apply bounds & lap mask BEFORE smoothing so note/lap boundaries never inject 1-frame yaw steps!
            delta_c = np.clip(delta, -shift_cap, shift_cap)
            delta_c[lap_locked] = 0.0
            delta_s = _rate_limit(_gauss(delta_c, rate, 0.055), rate, float(max_yaw_rate_deg_s))
            delta_s = _gauss(delta_s, rate, 0.030)
            # Softly taper out on lap-locked frames (3-frame ramp at boundary) instead of hard 1-frame chop
            lap_allow = _gauss((~lap_locked).astype(float), rate, 0.035)
            delta_s = delta_s * np.where(lap_locked, 0.0, lap_allow)
            paths[h].set_attitude(times, yaw_raw + delta_s, roll_raw)
        stats[h] = dict(damped_frames=n_damped, max_shift_deg=round(float(np.abs(delta).max()), 1))
    return stats


def idle_attitude(path, want, busy, rate=1. / 60., tau=.15, gate=3., speed=90., aim_z=None):
    """(times, yaw, roll) for a path whose *idle* stretches (``busy`` false) turn the palm onto the forearm: no key
    is held there, so nothing is bought by keeping the path's own yaw -- the wrist is simply folded in the air, which
    reads as a stiff hand. The playing frames keep the path's yaw exactly; the turn is smoothed and rate-limited so
    the hand comes off a chord already turning, not a frame after it. ``aim_z``: the wrist height below which the
    hand stops aiming -- a hand still on the lap (the piece has not started, or it is over) keeps its own relaxed
    yaw instead of snapping keyboardward at the first frame; the aim engages as the hand rises past it, so the turn
    reads as part of the lift, the way a real hand turns while it travels to the keys."""
    if len(want[0]) < 2:
        return np.asarray(want[0], float), np.zeros(len(want[0])), np.zeros(len(want[0]))
    times = np.arange(want[0][0], want[0][-1], rate)
    if len(times) < 2:
        cur = np.array([np.asarray(path(float(t)), float) for t in times]).reshape(len(times), 5)
        return times, cur[:, 3], cur[:, 4]
    cur = np.array([np.asarray(path(float(t)), float) for t in times])
    playing = np.interp(times, want[0], busy.astype(float)) > .05      # any overlap counts: a key is being kept
    aiming = np.ones(len(times), bool) if aim_z is None else cur[:, 2] >= aim_z
    if os.environ.get('PIANOMOTION_DEBUG_ATTITUDE'):       # diagnosis only: the idle-aim chase's inputs
        import json as _json
        raw = [float(x) for x in (os.environ.get('PIANOMOTION_DEBUG_AT') or '').split(',') if x.strip()]
        sel = np.zeros(len(times), bool)
        for win in (raw or [0.]):
            sel |= (times > win - 1.5) & (times < win + 1.5)
        with open(os.environ['PIANOMOTION_DEBUG_ATTITUDE'], 'a') as f:
            _json.dump(dict(rows=[[float(t), float(g), float(o), bool(p), bool(a)]
                                  for t, g, o, p, a in zip(times[sel], np.interp(times, want[0], want[1])[sel],
                                                           cur[sel, 3], playing[sel], aiming[sel])]), f)
    # Interpolate yaw & roll safely: non-finite samples in ``want`` fall back to ``own`` instead of poisoning
    # _gauss and latching _follow to NaN for the rest of the piece.
    own_y, own_r = cur[:, 3], cur[:, 4]
    goals = []
    for k, own in ((1, own_y), (2, own_r)):
        g = np.interp(times, want[0], want[k])
        goals.append(np.where(np.isfinite(g), g, own))
    gy, gr = goals
    # Joint Schmitt gate across (yaw, roll), reset outside active idle stretches so state never leaks across
    # playing/lap windows and a compensating +-3 deg roll from _frame_yaw stays coupled with its yaw.
    on_mask = np.zeros(len(times), bool)
    on = False
    for i in range(len(times)):
        if playing[i] or not aiming[i]:
            on = False
            continue
        gap = max(abs(float(gy[i]) - float(own_y[i])), abs(float(gr[i]) - float(own_r[i])))
        if not on and gap >= gate:
            on = True
        elif on and gap < gate * .25:
            on = False
        on_mask[i] = on
    out = []
    locked = playing | ~aiming
    for g, own in ((gy, own_y), (gr, own_r)):
        v = np.where(on_mask, g, own)
        target = np.where(locked, own, _gauss(v, rate, tau))
        out.append(_follow(own, target, speed * rate, locked=locked))
    return times, out[0], out[1]      # playing frames track the path's own wrist without speed clipping


def _gauss(values, step, tau):
    if len(values) < 2:
        return np.array(values, float)
    r = max(1, int(round(tau / step * 2.)))
    k = np.arange(-r, r + 1) * step
    w = np.exp(-.5 * (k / tau) ** 2)
    w /= w.sum()
    pad = np.concatenate([values[0] + (values[0] - values[1]) * np.arange(r, 0, -1), values,
                          values[-1] + (values[-1] - values[-2]) * np.arange(1, r + 1)])
    return np.convolve(pad, w, mode='valid')


def _rate_limit(values, step, rate):
    limit = rate * step
    out = values.copy()
    for i in range(1, len(out)):
        out[i] = min(max(out[i], out[i - 1] - limit), out[i - 1] + limit)
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(max(out[i], out[i + 1] - limit), out[i + 1] + limit)
    return out


def _follow(cur, goal, limit, locked=None):
    """``cur`` chased toward ``goal`` at ``limit`` per step: smooth across playing/idle transitions, while
    allowing locked (playing) frames already on ``cur`` to follow fast settled wrist turns unclipped."""
    out = np.empty_like(cur)
    prev = float(cur[0])
    out[0] = prev
    for i in range(1, len(cur)):
        g = float(goal[i])
        if not math.isfinite(g):
            g = float(cur[i])
        if locked is not None and locked[i] and abs(prev - float(cur[i - 1])) <= 1e-6:
            prev = float(cur[i])
        else:
            prev += min(max(g - prev, -limit), limit)
        out[i] = prev
    return out


_ATT_CTX = None


def _att_init(ctx):
    global _ATT_CTX
    _ATT_CTX = ctx


def _att_chunk(job):
    from .arm import closest_elbow
    from .motion import hermite_eval
    h, times = job
    c = _ATT_CTX
    path, (node, ang, slopes), torso, arm, y0, dy = c['paths'][h], c['curves'][h], c['torso'], c['arms'][h], c['cal'][h][0], c['cal'][h][1]
    yaw = np.full(len(times), np.nan)
    roll = np.full(len(times), np.nan)
    for i, t in enumerate(times):
        v = np.asarray(path(float(t)), float)
        try:
            phi = float(hermite_eval(node, ang, slopes, float(t))[0])
            shoulder = torso.shoulder_world(h, float(t))[:3, 3]
            elbow = closest_elbow(shoulder, v[:3], arm.l1, arm.l2, arm.side, angle=phi)
        except ValueError:
            continue
        (yaw[i], roll[i]), _ = _frame_yaw(arm, v, elbow, y0, dy)
    return h, yaw, roll


def targets(paths, curves, torso, solvers, t0, t1, step=STEP, workers=1):
    """{hand: (times, yaw, roll)}: where the wrist would sit at each grid time if the fingers pointed down the keys on
    the elbow the swing curve places -- the attitude refine inserts an anchor wherever this sits far from the path."""
    from .arm import closest_elbow
    from .motion import hermite_eval
    from .posture import _calibration
    times = np.arange(t0, t1, step)
    if workers and workers > 1 and len(times) >= 128:
        from concurrent.futures import ProcessPoolExecutor
        c_curves = {h: _curve(curves, h) for h in 'LR'}
        c_arms = {h: solvers[h].arm for h in 'LR'}
        c_cal = {h: _calibration(solvers[h])[:2] for h in 'LR'}
        torso._invalidate_world_cache()
        ctx = dict(paths=paths, curves=c_curves, torso=torso, arms=c_arms, cal=c_cal)
        splits = [c for c in np.array_split(times, max(2, workers * 2)) if len(c)]
        jobs = [(h, c) for h in 'LR' for c in splits]
        parts = {'L': [], 'R': []}
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_att_init, initargs=(ctx,)) as ex:
            for h, y, r in ex.map(_att_chunk, jobs):
                parts[h].append((y, r))
        return {h: (times, np.concatenate([p[0] for p in parts[h]]), np.concatenate([p[1] for p in parts[h]]))
                for h in 'LR'}
    out = {}
    for h in 'LR':
        node, ang, slopes = _curve(curves, h)
        arm = solvers[h].arm
        y0, dy, _, _ = _calibration(solvers[h])
        yaw = np.full(len(times), np.nan)
        roll = np.full(len(times), np.nan)
        for i, t in enumerate(times):
            v = np.asarray(paths[h](float(t)), float)
            try:
                phi = float(hermite_eval(node, ang, slopes, float(t))[0])
                shoulder = torso.shoulder_world(h, float(t))[:3, 3]
                elbow = closest_elbow(shoulder, v[:3], arm.l1, arm.l2, arm.side, angle=phi)
            except ValueError:
                continue
            (yaw[i], roll[i]), _ = _frame_yaw(arm, v, elbow, y0, dy)
        out[h] = (times, yaw, roll)
    return out
