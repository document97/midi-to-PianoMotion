"""Beam search over onset groups: hand, finger, key lift and omission.

Per group, each hand independently proposes (incoming subset, finger tuple)
candidates against its own state; hand pairs with disjoint subsets are then
combined. Held keys are lifted lazily: a key keeps sounding (through the
pedal where possible) and is lifted only when its finger, its key or the
wrist is needed. All geometry goes through the hand model interface
(hand_model.py), so a motion-aware model can replace the geometric one.
"""
from dataclasses import dataclass, field, replace
import heapq
from itertools import combinations
import math

from .hand_model import GeometricHandModel, RigHandModel, WristPose
from .instrument import FINGERS, HANDS
from .music import KEY_RETURN_SECONDS, MINIMUM_DOWNSTROKE_SECONDS, hand_split_pitches

INF = math.inf
CROSSING_SECONDS = .8
REPEAT_SECONDS = .5             # a finger hopping to another key sooner than this costs repeat_finger
KEY_REPEAT_SECONDS = 1.05       # a key played again sooner than this by another finger costs key_finger_change
CROSSING_AGAIN_SECONDS = .6
HANDS_NEAR_SECONDS = .4         # a hand's keys of this recent past still mark full-strength finger occupancy
HANDS_PARK_SECONDS = 1.25       # an idle hand remains physically parked on its latest pose with tapering occupancy
KEY_HAND_SWAP_MIN_SECONDS = .14 # faster than this is a deliberate alternating-hand rapid repetition/trill
HAND_EDGE = .01                 # a hand reaches this far beyond the finger next to the other hand (m)
VOICE_HANDOFF_SECONDS = .24     # max inter-onset gap of a rapid single-note pattern (16th-note ostinato / arpeggio)
VOICE_HANDOFF_PITCH = 7         # max semitone step within one comfortable hand position
VOICE_HANDOFF_VEL = 14          # max velocity delta for consecutive notes in the same dynamic voice
CROSS_ACTIVE_SECONDS = .6       # under-hand R must have played/held within this window for L_over_R crossing
CROSS_COMFORT_X = .18           # m right of keyboard center beyond which L_over_R torso twist costs extra strain
REPEAT_MAX_COST = 3.            # a finger hop costs at most this: well under an omitted note (omission >= 8)
ARCH_PEAK_SECONDS = .8          # a same-finger hop this long squeezes the whole relax cycle (lift .3 + prepare .22,
                                # motion.py) into the gap: the full up-and-down arch lands inside the phrase and reads
                                # as a flick. Below the glide window the finger barely leaves its key (a glide);
                                # above the fade the arch gets its dwell and reads as natural relaxation
ARCH_FADE_SECONDS = 1.4         # the flick charge fades out by this gap


def _thumb_reach(finger):
    """Weight of the thumb passing ``finger``: under the index or middle finger by technique, the ring finger
    hardly, beyond the little finger only by moving the whole hand."""
    return 1. + 2. * max(0, finger - 3)


def _crossed(direction, f1, p1, f2, p2):
    """Two non-thumb fingers whose order across the hand contradicts their keys' order."""
    return f1 >= 2 and f2 >= 2 and f1 != f2 and p1 != p2 and direction * (p1 - p2) * (f1 - f2) < 0


def _arch_squeeze(gap):
    """(0..1) how visibly the same finger's relax cycle is compressed between two keys: 0 below the glide
    window (the finger barely leaves its key), rising to the peak where the fixed lift+prepare cycle just
    fits into the gap with no dwell left, easing back to 0 once the arch reads as unhurried relaxation."""
    lo, peak, hi = REPEAT_SECONDS, ARCH_PEAK_SECONDS, ARCH_FADE_SECONDS
    if gap <= lo or gap >= hi:
        return 0.
    x = (gap - lo) / (peak - lo) if gap <= peak else (hi - gap) / (hi - peak)
    return x * x * (3. - 2. * x)          # smoothstep: no cliff at either end


@dataclass(frozen=True)
class Weights:
    omission: float = 8.             # per omitted note, scaled by importance
    wrist_metre: float = 10.         # per metre of wrist travel
    soft_speed: float = 1.5          # m/s average wrist speed above which travel costs more
    speed_excess: float = 4.         # per m/s above soft_speed
    hard_speed: float = 4.           # m/s average; above it is rejected
    lift_speed: float = 4.           # m/s average the release timing plans for (keys are held until the wrist must
                                     # leave at this speed); lower values buy unhurried hand travel with sound
    stretch_metre: float = 40.       # per metre beyond a relaxed finger spacing (without the rig's pair strain)
    strain_unit: float = 9.          # per unit of the rig hand's strain holding a shape (hand_model.shape_strain) ...
    strain_free: float = 0.          # ... beyond this many: none, as the planner compares fingerings (a finger swung
                                     # to its sideways limit is only AWKWARD_SIDEWAYS units, under the performer's free)
    finger_spacing: float = .0235    # relaxed spacing per finger index, fingers 2..5 (one white key; the performer
                                     # measures its rig's hand instead)
    thumb_spacing: float = .0235     # relaxed thumb-to-index spacing
    outer_on_black: float = .6       # thumb or little finger on a black key
    thumb_crossing: float = .8       # thumb passing under/over a held finger, or right after its key
    black_thumb_crossing: float = 1.6  # extra cost when the thumb is on a black key during a crossing (pivoting over a black-key thumb is awkward)
    crossing_again: float = 2.8      # another thumb crossing soon after the last one (CROSSING_AGAIN_SECONDS):
                                     # a scale passes the thumb now and then, a fast figure must not every note
    early_release: float = .05       # lifting before note-off with identical sound
    shortening: float = .35           # share of a note's omission cost for cutting all of its sustain (preserves full duration when playable, without sacrificing subsequent note onsets to hold a long bass)
    repeat_finger: float = 3.        # same finger on a different key soon after (REPEAT_SECONDS): more the sooner
                                     # and the further it jumps (a finger hopping in a fast figure)
    key_finger_change: float = 1.8   # a key played again soon after (KEY_REPEAT_SECONDS) by another finger: a repeated
                                     # note of a figure keeps its finger, so the hand keeps its place
    key_hand_swap: float = 3.0       # stealing the exact same key from the other hand while it is still parked there
                                     # (KEY_HAND_SWAP_MIN_SECONDS < dt <= KEY_REPEAT_SECONDS); halved if the other hand moves away
    finger_crossing: float = 3.2     # fingers 2..5 crossing each other (sequence within CROSSING_SECONDS, or over a held key);
                                     # only the thumb passes under the hand by technique
    wrong_side: float = 3.           # per octave beyond the local hand split
    hands_overlap: float = 100.      # per metre the hands' finger ranges (keys held or just played, widened by the
                                     # fingers on the inner side) overlap: one hand must not land on the other
    hand_crossing_enter: float = 2.2 # ergonomic threshold to enter L_over_R crossing (saves a major leap/omission/ostinato split)
    hand_crossing_step: float = .20  # small per-group cost while holding L_over_R so hands naturally uncross when the phrase ends
    crossing_finger_gap: float = 60. # penalty when simultaneously active L and R keys are closer than 2 semitones during crossing
    crossing_torso_reach: float = 12. # per metre L's wrist reaches right of CROSS_COMFORT_X during L_over_R (blocks awkward C6 hand swaps)
    crossing_simultaneous: float = 1.5 # extra coordination cost when both hands strike simultaneously while crossed
    voice_handoff: float = 2.5       # penalty for splitting a rapid, close-pitch, uniform-velocity single-note pattern across hands
    score_hand_mismatch: float = 1.6 # gentle preference for MIDI track L/R label in 'soft' hand-split mode (0 in 'auto')
    lift_pedalled: bool = True       # a held key the pedal already sustains (lifting it sounds the same) is let go
                                     # when the hand plays on: it does not shape the hand (stretch, crossings)
    key_return_seconds: float = KEY_RETURN_SECONDS


@dataclass(frozen=True, slots=True)
class Held:
    note: int
    finger: int
    pitch: int
    end: float
    pedal: float     # earliest lift with identical sound
    earliest: float  # earliest permitted lift


@dataclass(frozen=True, slots=True)
class HandState:
    pose: object = None          # hand-model pose; None before the first touch
    last_touch: float = -INF
    pin_release: float = -INF    # latest lift of a key that pinned the pose since last_touch
    held: tuple = ()
    last_finger_use: tuple = ()  # ((finger, pitch, touch), ...): each finger's latest key
    last_release: tuple = ()     # ((finger, pitch, lift), ...): each finger's latest key let go, and when
    last_crossing: float = -INF  # touch of the hand's latest thumb crossing
    _sig: object = field(default=None, init=False, repr=False, compare=False, hash=False)

    def signature(self):
        sig = self._sig
        if sig is not None:
            return sig
        pose = -1 << 30 if self.pose is None else self.pose.signature()   # sortable
        cut = self.last_touch - KEY_REPEAT_SECONDS - 1e-9
        recent = tuple((f, p) for f, p, t in self.last_finger_use if t >= cut)
        sig = (pose, tuple((h.finger, h.pitch) for h in self.held), recent)
        object.__setattr__(self, '_sig', sig)
        return sig


@dataclass(frozen=True, slots=True)
class Decision:
    group: int
    assignment: tuple          # ((note, hand, finger), ...); notes not listed are omitted
    releases: tuple            # ((note, lift time), ...) for keys lifted before note-off
    poses: tuple               # ((hand, pose), ...) placed in this group
    crossed: bool = False      # True when L is playing/holding right of R (L_over_R crossing)


@dataclass(slots=True)
class State:
    cost: float
    hands: dict
    trail: tuple = None        # (Decision, parent trail): shared persistent list
    crossed: bool = False
    uncross_t: float = -INF    # touch time when L last uncrossed from upper Z-plane (not in signature)

    def signature(self):
        return (self.hands['L'].signature(), self.hands['R'].signature(), self.crossed)

    def decisions(self):
        out, node = [], self.trail
        while node is not None:
            out.append(node[0])
            node = node[1]
        return out[::-1]


@dataclass(frozen=True, slots=True)
class HandOption:
    cost: float
    state: HandState
    releases: tuple
    fingers: tuple


def initial_state(rest_x=None):
    """``rest_x``: {hand: wrist x (m)} where each hand rests before the piece: its first touch travels from there
    (without it a hand's first key costs no travel, and an idle hand takes a note far from its own register)."""
    return State(0., {h: HandState(pose=None if rest_x is None else WristPose(rest_x[h])) for h in HANDS})


class Planner:
    def __init__(self, score, instrument, weights=Weights(), beam_width=48, finger_options=4, model=None,
                 outer_voice_bonus=1., pair_table=None, pair_strain=None, shape_penalty=None, rest_x=None, reach_x=None,
                 hand_split='soft', allow_crossing=True, bimanual_span_max=None, arm_len=None):
        """``pair_table``: two-finger feasibility of the animated rig (performer.reach_table); without it
        the fixed-palm screens are used. ``shape_penalty``: {(hand, frozenset of (note, finger) on the keys)}: cost
        of the animated hand's awkwardness in that shape (performer.pipeline.awkward_shapes); the search weighs it
        against other fingers, an omitted note or a held key let go early. ``reach_x``: {hand: (lowest, highest) key
        centre x} the hand reaches (performer.torso.reach_window); a key beyond both hands' reach is omitted.
        ``hand_split``: 'score' (lock MIDI track L/R), 'soft' (prefer MIDI track L/R, allow re-split/crossing when
        clearly better), or 'auto' (ignore MIDI track labels, full auto hand-splitting). ``allow_crossing``: enable
        L_over_R hand crossing when physically reachable and cost-effective."""
        self.score, self.w = score, weights
        outer = score.outer_voice_notes()
        self.voice_scale = [outer_voice_bonus if i in outer else 1. for i in range(len(score.notes))]
        self.model = model or (RigHandModel(instrument, pair_table, pair_strain) if pair_table is not None
                               else GeometricHandModel(instrument))
        self.beam_width, self.finger_options = beam_width, finger_options
        self.split = hand_split_pitches(score)
        self.shape_penalty = shape_penalty or {}
        self.rest_x = rest_x
        self.reach_x = reach_x or {}
        self.bimanual_span_max = None if bimanual_span_max is None else float(bimanual_span_max)
        self.arm_len = None if arm_len is None else float(arm_len)
        self.hand_split = hand_split
        self.allow_crossing = allow_crossing
        self.last_reason = None
        # Precomputed flat per-note Python tuples for O(1) zero-attribute-chase inner loops
        s_notes = score.notes
        self._n_pitch = tuple(n.pitch for n in s_notes)
        self._n_hand = tuple(n.hand for n in s_notes)
        self._n_start = tuple(n.start for n in s_notes)
        self._n_end = tuple(n.end for n in s_notes)
        self._n_pedal = tuple(n.pedal_release for n in s_notes)
        self._n_earliest = tuple(n.earliest_release for n in s_notes)
        self._n_vel = tuple(n.velocity for n in s_notes)
        self._n_imp = tuple(
            (1. + .5 * n.velocity / 127. + .5 * min(n.end - n.start, 2.) / 2.) * self.voice_scale[i]
            for i, n in enumerate(s_notes)
        )
        self._n_omit = tuple(weights.omission * v for v in self._n_imp)
        self._has_shape_strain = hasattr(self.model, 'shape_strain')
        self._reach_p = {}
        for h in HANDS:
            if h in self.reach_x:
                lo_r, hi_r = self.reach_x[h]
                self._reach_p[h] = tuple(lo_r <= self.model.key_center(p) <= hi_r if 21 <= p <= 108 else False for p in range(128))
            else:
                self._reach_p[h] = (True,) * 128

    def initial_state(self):
        return initial_state(self.rest_x)

    def _reject(self, reason):
        self.last_reason = reason
        return None

    def _importance(self, note):
        return self._n_imp[note]

    # ---------- state normalisation ----------
    def _advance(self, hs, touch):
        """Drop keys whose natural lift and key return finished before ``touch``."""
        if not hs.held:
            return hs
        kret = self.w.key_return_seconds
        cut = touch + 1e-9
        kept, pin = [], hs.pin_release
        changed = False
        for h in hs.held:
            if h.end + kret <= cut:
                if h.end > pin:
                    pin = h.end
                changed = True
            else:
                kept.append(h)
        if not changed:
            return hs
        return replace(hs, held=tuple(kept), pin_release=pin)

    def _lift_cost(self, held, release):
        """Small cost for any early lift, plus the musical cost of sound actually cut."""
        score = self.score
        start = score.notes[held.note].start
        cost = self.w.early_release * (held.end - release) / max(held.end - start, 1e-6)
        if release < held.pedal - 1e-9:
            # The string sounds on until the damper closes (pedal up), not just until the lift.
            lost = score.audible_shortening(held.note, release) / score.sounding_seconds(held.note)
            cost += self.w.shortening * self.w.omission * self._importance(held.note) * lost
        return cost

    def _lift_time(self, held, touch, clearance=None):
        """Latest lift before ``touch`` with identical damper sound where possible."""
        if clearance is None:
            clearance = self.w.key_return_seconds
        return min(held.end, max(held.earliest, min(held.pedal, touch - clearance)))

    def _clear_seconds(self, held, incoming):
        """Key-return buffer required before ``incoming``."""
        kret = self.w.key_return_seconds
        return kret if any(held.finger == f or held.pitch == p for f, p in incoming) else 0.

    # ---------- one hand ----------
    def _conflicts(self, hand, held, incoming):
        """True if a held key cannot coexist with the incoming (finger, pitch) set."""
        direction = 1 if hand == 'R' else -1
        for finger, pitch in incoming:
            if held.finger == finger or held.pitch == pitch:
                return True
            if not self.model.pair_feasible(hand, held.finger, held.pitch, finger, pitch):
                return True
            # Existing configured non-thumb preparation order.
            if held.finger != 1 and finger != 1 and direction * (pitch - held.pitch) * (finger - held.finger) < 0:
                return True
        return False

    def evaluate_hand(self, hand, hs, group, notes, fingers):
        """HandOption for ``hand`` playing ``notes`` with ``fingers``; None if infeasible."""
        w, model = self.w, self.model
        n_pitch = self._n_pitch
        touch = group.touch
        deadline = group.start - MINIMUM_DOWNSTROKE_SECONDS
        incoming = [(f, n_pitch[n]) for n, f in zip(notes, fingers)]
        kret = w.key_return_seconds
        cut_t = touch + 1e-9
        for used_finger, used_pitch, rel in hs.last_release:
            if rel + kret > cut_t and any(f == used_finger or p == used_pitch for f, p in incoming):
                return self._reject('key_or_finger_returning')
        window = model.chord_window(hand, incoming)
        if window is None:
            return self._reject('incoming_span')
        w0, w1 = window
        lifted, kept = [], []
        key_win = model.key_window
        lift_ped = w.lift_pedalled
        for h in hs.held:
            a, b = key_win(hand, h.finger, h.pitch)
            need = kret if any(h.finger == f or h.pitch == p for f, p in incoming) else 0.
            compatible = (a <= w1 and b >= w0) and not self._conflicts(hand, h, incoming)
            pedalled = lift_ped and h.earliest <= h.pedal <= touch - need + 1e-9
            if compatible and not pedalled:
                kept.append(h)
            else:
                lifted.append(h)
        if lifted:
            for h in lifted:
                need = kret if any(h.finger == f or h.pitch == p for f, p in incoming) else 0.
                if h.earliest + need > cut_t:
                    return self._reject('held_key_not_liftable')
        if self.shape_penalty:
            kept, freed, awkward = self._awkward_lift(hand, kept, notes, fingers, touch)
            lifted += freed
        else:
            awkward = 0.
        keys = [(h.finger, h.pitch) for h in kept] + incoming if kept else incoming
        placement = model.place(hand, hs.pose, keys)
        if placement is None:
            return self._reject('held_span')
        direction = 1 if hand == 'R' else -1
        lt_cut = hs.last_touch - 1e-9
        recent = [(f, p) for f, p, t in hs.last_finger_use
                  if t >= lt_cut and all(p != q for _, q in keys)]
        if recent:
            crossed_recent = any(direction * (p - q) * (f - g) < 0 for f, p in keys for g, q in recent)
            if crossed_recent or model.chord_window(hand, keys + recent) is None:
                cx_r = model.comfortable_x(hand, recent)
                moved = abs(model.comfortable_x(hand, keys) - cx_r) if cx_r is not None else 0.
                if moved > placement.travel_metres:
                    placement = replace(placement, travel_metres=moved)
        if lifted:
            releases = [(h.note, self._lift_time(h, touch, kret if any(h.finger == f or h.pitch == p for f, p in incoming) else 0.)) for h in lifted]
        else:
            releases = []
        travel = placement.travel_metres
        cost = w.wrist_metre * travel
        if travel > 1e-6:
            latest_start = deadline - travel / w.hard_speed
            planned_start = deadline - travel / min(w.lift_speed, w.hard_speed)
            if releases:
                releases = [(h.note, max(h.earliest, min(r, planned_start))) for h, (_, r) in zip(lifted, releases)]
                start = max(hs.last_touch, hs.pin_release, max(r for _, r in releases))
            else:
                start = hs.last_touch if hs.last_touch >= hs.pin_release else hs.pin_release
            if start > latest_start + 1e-9:
                return self._reject('travel_too_fast')
            avg_spd = travel / max(deadline - start, 1e-4)
            spd = avg_spd - w.soft_speed
            if spd > 0.:
                cost += w.speed_excess * spd
            # Rig-proportional ballistic arm-leap angular-velocity guard: short hand shifts
            # (<= 0.38 * arm_len) are cushioned by fingers/wrist, whereas large ballistic leaps must
            # be carried by the elbow/upper-arm where peak angular velocity scales as avg_spd / arm_len.
            # Evaluate against earliest feasible departure (pedalled notes may lift earlier without
            # audible shortening) so held-to-deadline pedalled notes are never falsely penalized.
            if self.arm_len is not None and travel > 0.38 * self.arm_len:
                earliest_start = hs.last_touch if hs.last_touch >= hs.pin_release else hs.pin_release
                for h in lifted:
                    if h.earliest > earliest_start:
                        earliest_start = h.earliest
                min_spd = travel / max(deadline - earliest_start, 1e-4)
                v_norm = min_spd / self.arm_len
                if v_norm > 4.0:
                    ex = v_norm - 4.0
                    cost += 16.0 * ex + 36.0 * ex * ex
        for h, (_, r) in zip(lifted, releases):
            cost += self._lift_cost(h, r)
        shape_cost, crossed = self._shape_cost(hand, hs, group, kept, incoming)
        cost += shape_cost + awkward
        n_end = self._n_end; n_ped = self._n_pedal; n_ear = self._n_earliest
        new_held = [Held(n, f, n_pitch[n], n_end[n], n_ped[n], n_ear[n]) for n, f in zip(notes, fingers)]
        lfu_map = {u[0]: u for u in hs.last_finger_use}
        for f, p in incoming:
            lfu_map[f] = (f, p, touch)
        if lifted:
            lrel_map = {u[0]: u for u in hs.last_release}
            for h, (_, r) in zip(lifted, releases):
                lrel_map[h.finger] = (h.finger, h.pitch, r)
            new_lrel = tuple(sorted(lrel_map.values()))
        else:
            new_lrel = hs.last_release
        state = HandState(pose=placement.pose, last_touch=touch, pin_release=-INF,
                          last_crossing=touch if crossed else hs.last_crossing,
                          held=tuple(sorted(kept + new_held, key=lambda h: (h.finger, h.pitch))),
                          last_finger_use=tuple(sorted(lfu_map.values())),
                          last_release=new_lrel)
        return HandOption(cost, state, tuple(releases), tuple(fingers))

    def _awkward_lift(self, hand, kept, notes, fingers, touch):
        """(kept, lifted early, awkwardness cost): the held keys whose early lift (at its sound cost) makes the
        shape's awkwardness (``shape_penalty``) cheapest; none when keeping them all costs least."""
        if not self.shape_penalty:
            return kept, [], 0.
        playing = frozenset(zip(notes, fingers))

        def penalty(held):
            return self.shape_penalty.get((hand, playing | {(h.note, h.finger) for h in held}), 0.)

        best_pen = penalty(kept)
        best = (best_pen, best_pen, kept, [])
        if best[0] <= 0.:
            return kept, [], 0.
        liftable = [h for h in kept if h.earliest <= touch + 1e-9]
        for size in range(1, len(liftable) + 1):
            for gone in combinations(liftable, size):
                stay = [h for h in kept if h not in gone]
                p_stay = penalty(stay)
                l_cost = sum(self._lift_cost(h, self._lift_time(h, touch, 0.)) for h in gone)
                tot = p_stay + l_cost
                if tot < best[0] - 1e-9:
                    best = (tot, p_stay, stay, list(gone))
        return best[2], best[3], best[1]

    def _shape_cost(self, hand, hs, group, kept, incoming):
        w, model = self.w, self.model
        cost = 0.
        # Notes that have already ended (or been handed to the sustain pedal) before ``group.start`` only remain in
        # ``kept`` because their 72 ms key-return tail overlaps ``group.touch``. They are sequential notes, not a
        # simultaneously held chord, so do not price them as simultaneous multi-key shape strain.
        active_kept = [h for h in kept if h.end > group.start + 1e-9
                       and (not w.lift_pedalled or h.pedal > group.start + 1e-9)]
        shape = sorted([(h.finger, h.pitch) for h in active_kept] + incoming)
        strain = model.shape_strain(hand, shape) if len(shape) > 1 and hasattr(model, 'shape_strain') else None
        if strain is not None:
            # how strained the animated hand holds the shape (measured on the rig, as the performer prices it)
            cost += w.strain_unit * max(0., strain - w.strain_free)
        else:
            for (f1, p1), (f2, p2) in zip(shape, shape[1:]):
                gap = abs(model.key_center(p2) - model.key_center(p1))
                relaxed = (w.thumb_spacing + (f2 - 2) * w.finger_spacing) if f1 == 1 else (f2 - f1) * w.finger_spacing
                cost += w.stretch_metre * max(0., gap - relaxed * 1.6)
        # Sequential notes played rapidly from one hand position (e.g. a pedalled arpeggio) still form one hand
        # shape across adjacent touches: lightly prefer comfortable consecutive finger-key spans (1-2-3-5 over
        # 1-3-4-5 or 2-3-4-5) without ever pricing a leap or causing a note omission. Also penalise cramping
        # skipped fingers into too narrow an interval (e.g. 1->5 across a whole step F5->G5 instead of 1->2).
        direction = 1 if hand == 'R' else -1
        held_pairs = {(h.finger, h.pitch) for h in active_kept}
        for f, p in incoming:
            for uf, up, ut in hs.last_finger_use:
                if ut < hs.last_touch - 1e-9 or uf == f or up == p or (uf, up) in held_pairs:
                    continue
                if group.touch - ut <= .45:
                    if hasattr(model, 'shape_strain') and model.pair_feasible(hand, uf, up, f, p):
                        ps = model.shape_strain(hand, sorted([(uf, up), (f, p)]))
                        if ps is not None and math.isfinite(ps) and ps > .5:
                            cost += min(1.5 * (ps - .5), 2.5)
                    gap_f = abs(f - uf)
                    if gap_f >= 2 and direction * (p - up) * (f - uf) > 0:
                        min_span = 2 * (gap_f - 1) + (1 if gap_f == 2 else 0)
                        span = abs(p - up)
                        if span < min_span:
                            cost += .80 * (min_span - span)
        split = self.split[group.index]
        # The whole hand shifting (an octave or a chord moved as one shape) is wrist travel, not a finger hopping.
        last = {u[0]: u[1] for u in hs.last_finger_use if u[2] >= hs.last_touch - 1e-9}
        moved = {p - last[f] for f, p in incoming if f in last}
        shifted = len(incoming) >= 2 and all(f in last for f, _ in incoming) and len(moved) == 1
        wide_shape = (len(shape) >= 2 and (shape[-1][1] - shape[0][1]) >= 9)
        crossings = 0
        black_crossings = 0
        nt_cross_cost = 0.0
        for f, p in incoming:
            p_blk = model.is_black(p)
            if f in (1, 5) and p_blk:
                # Context-aware black-key outer finger cost: wide chords/octaves (e.g. Eb-Eb) naturally use
                # thumb/pinky on black keys, whereas single-note melodies / narrow figures prefer d2..d4.
                if wide_shape:
                    cost += w.outer_on_black * 0.90
                elif f == 1:
                    cost += w.outer_on_black * 2.4
                else:
                    cost += w.outer_on_black * 1.4
            if f == 1:
                for h in kept:
                    if direction * (p - h.pitch) > 0:
                        crossings += _thumb_reach(h.finger)
                        if p_blk:
                            black_crossings += 1
            else:
                for h in kept:
                    if h.finger == 1 and direction * (h.pitch - p) > 0:
                        crossings += _thumb_reach(f)
                        if model.is_black(h.pitch):
                            black_crossings += 1
            for used_finger, used_pitch, used_touch in hs.last_finger_use:
                gap = group.touch - used_touch
                if used_finger == f and used_pitch != p and not shifted:
                    step_abs = abs(p - used_pitch)
                    hop = .5 + min(step_abs, 12) / 6.                 # a further jump costs more
                    soon = max(0., 1. - gap / REPEAT_SECONDS)         # a fast figure must not hop a finger
                    cost += min(w.repeat_finger * soon * hop, REPEAT_MAX_COST)
                    squeeze = _arch_squeeze(gap)                      # the compressed arch between keys: the
                    if squeeze > 0.:                                  # visible flick -- prefer a free finger
                        cost += min(w.repeat_finger * squeeze * hop, REPEAT_MAX_COST)
                    # Hunt-and-peck guard: hopping 1-4 semitones with the exact same finger inside a phrase
                    # instead of using the adjacent finger sitting right over the key looks mechanical.
                    if 1 <= step_abs <= 4 and gap < 0.55:
                        cost += (2.2 if len(incoming) == 1 else 1.1) * (1.0 - gap / 0.55)
                elif used_pitch == p and used_finger != f:
                    if gap < KEY_REPEAT_SECONDS:
                        # Allow rapid tremolo/trill finger alternation (< 0.14 s), otherwise keep stable finger
                        if gap >= 0.14:
                            stay_w = 1.0 if gap <= 0.45 else max(0., (KEY_REPEAT_SECONDS - gap) / max(KEY_REPEAT_SECONDS - 0.45, 0.1))
                            cost += w.key_finger_change * stay_w
                # Taubman in-and-out transition guard: black-key thumb immediately adjacent to white-key long finger
                if used_finger != f and gap < 0.30 and abs(p - used_pitch) <= 5:
                    u_blk = model.is_black(used_pitch)
                    if (f == 1 and p_blk and not u_blk and 2 <= used_finger <= 4) or (
                        used_finger == 1 and u_blk and not p_blk and 2 <= f <= 4
                    ):
                        cost += 0.45 * (1.0 - gap / 0.30)
                is_last_grp = (used_touch >= hs.last_touch - 1e-9)
                if not is_last_grp:
                    # Catch non-thumb crossings across alternating single-note figures within 0.42 s
                    if len(incoming) == 1 and _crossed(direction, f, p, used_finger, used_pitch) and gap < 0.42:
                        sep = 1.0 + 0.35 * (abs(f - used_finger) - 1)
                        nt_cross_cost += w.finger_crossing * 0.45 * sep * (1.0 - gap / 0.42)
                    continue                     # thumb crossings: the hand's last group only
                if 1 in (f, used_finger) and f != used_finger and not any(h.pitch == used_pitch for h in kept)                         and direction * (p - used_pitch) * (f - used_finger) < 0 and gap < CROSSING_SECONDS:
                    other_f = max(f, used_finger)
                    tr = _thumb_reach(other_f)
                    # Passing d3/d4 over thumb on a tiny 1-2 semitone step (e.g. F4(1)->G4(3)) is awkward
                    if other_f >= 3 and abs(p - used_pitch) <= 2:
                        tr += 0.9
                    crossings += tr
                    thumb_p = p if f == 1 else used_pitch
                    if model.is_black(thumb_p):
                        black_crossings += 1
                if _crossed(direction, f, p, used_finger, used_pitch) and gap < CROSSING_SECONDS:
                    sep = 1.0 + 0.35 * (abs(f - used_finger) - 1)
                    speed_mult = 1.0 + 0.75 * max(0., 1. - gap / CROSSING_SECONDS)
                    chopin_pass = (abs(f - used_finger) == 1 and (p_blk != model.is_black(used_pitch)))
                    nt_cross_cost += w.finger_crossing * sep * speed_mult * (0.65 if chopin_pass else 1.0)
            nt_cross_cost += w.finger_crossing * 1.2 * sum(_crossed(direction, f, p, h.finger, h.pitch) for h in kept)
        if nt_cross_cost > 0.0:
            # Cap per-group non-thumb crossing cost well under note omission cost (~10) so the planner
            # chooses cleaner fingerings without ever dropping chord notes in dense passages.
            cost += min(5.8, nt_cross_cost)
        if crossings:
            cost += w.thumb_crossing * crossings + w.black_thumb_crossing * black_crossings
            cost += w.crossing_again * max(0., 1. - (group.touch - hs.last_crossing) / CROSSING_AGAIN_SECONDS)
        return cost, crossings > 0

    def hand_candidates(self, hand, hs, group, playable):
        """Best finger tuples for every subset of ``playable`` notes (ascending pitch)."""
        out = {(): [HandOption(0., hs, (), ())]}
        if not playable:
            return out
        kret = self.w.key_return_seconds
        cut = group.touch + 1e-9
        blocked_f = 0
        blocked_p = 0
        for uf, up, rel in hs.last_release:
            if rel + kret > cut:
                blocked_f |= (1 << uf)
                blocked_p |= (1 << up)
        pool = FINGERS if hand == 'R' else FINGERS[::-1]   # chord fingers follow pitch order
        if blocked_f:
            pool = tuple(f for f in pool if not (blocked_f & (1 << f)))
            if not pool:
                return out
        n_pitch = self._n_pitch
        if blocked_p:
            playable = [n for n in playable if not (blocked_p & (1 << n_pitch[n]))]
            if not playable:
                return out
        model = self.model
        pair_ok = model.pair_feasible
        max_span = getattr(model, 'max_interval', 15)
        f_opt = self.finger_options
        f_opt1 = max(f_opt, 5)
        eval_h = self.evaluate_hand
        max_sz = min(len(playable), len(pool))
        for size in range(1, max_sz + 1):
            finger_tuples = tuple(combinations(pool, size))
            for subset in combinations(playable, size):
                if size > 1:
                    if n_pitch[subset[-1]] - n_pitch[subset[0]] > max_span:
                        continue
                    sub_p = tuple(n_pitch[n] for n in subset)
                    options = []
                    if size == 2:
                        p0, p1 = sub_p
                        for fingers in finger_tuples:
                            if not pair_ok(hand, fingers[0], p0, fingers[1], p1):
                                continue
                            o = eval_h(hand, hs, group, subset, fingers)
                            if o is not None:
                                options.append(o)
                    else:
                        for fingers in finger_tuples:
                            ok_p = True
                            for i in range(size):
                                fi = fingers[i]; pi = sub_p[i]
                                for j in range(i + 1, size):
                                    if not pair_ok(hand, fi, pi, fingers[j], sub_p[j]):
                                        ok_p = False
                                        break
                                if not ok_p:
                                    break
                            if not ok_p:
                                continue
                            o = eval_h(hand, hs, group, subset, fingers)
                            if o is not None:
                                options.append(o)
                else:
                    options = []
                    for fingers in finger_tuples:
                        o = eval_h(hand, hs, group, subset, fingers)
                        if o is not None:
                            options.append(o)
                if options:
                    options.sort(key=lambda o: (o.cost, o.fingers))
                    out[subset] = options[:f_opt1 if size == 1 else f_opt]
        return out

    # ---------- one group ----------
    def _restrike(self, hands, group):
        """Lift any held key that a group note restrikes; return (playable, lifts)."""
        kret = self.w.key_return_seconds
        playable, lifts = [], []
        for n in group.notes:
            note_obj = self.score.notes[n]
            pitch, blocked = note_obj.pitch, False
            n_touch = group.touch
            for hand in HANDS:
                for _, used_pitch, rel in hands[hand].last_release:
                    if used_pitch == pitch and rel + kret > n_touch + 1e-9:
                        blocked = True
                for held in hands[hand].held:
                    if held.pitch != pitch:
                        continue
                    if held.earliest + kret <= n_touch + 1e-9:
                        lift = self._lift_time(held, n_touch, kret)
                        lifts.append((held.note, lift))
                        hands[hand] = replace(hands[hand], pin_release=max(hands[hand].pin_release, lift),
                                              held=tuple(x for x in hands[hand].held if x is not held))
                    else:
                        blocked = True
            if not blocked:
                playable.append(n)
        return playable, lifts

    def _hand_edge(self, hs, sign, touch, uncross_t=-INF):
        """Single-hand inner finger edge & presence weight ``(edge_x, weight)`` (or ``None``).

        Keys held or touched/released within ``HANDS_NEAR_SECONDS`` carry full presence (1.0).
        If the hand is otherwise idle, its latest parked pose tapers linearly to 0 over
        ``(HANDS_NEAR_SECONDS, HANDS_PARK_SECONDS]`` so the planner does not pretend a resting
        hand vanishes in 0.4 s and send the other hand to shove it off its own key.
        """
        near_cut = touch - HANDS_NEAR_SECONDS
        f_sp = self.w.finger_spacing
        cx = self.model.key_center
        use_u = (sign > 0. and uncross_t > -INF)
        u_cut = uncross_t - 1e-9
        r_cut = uncross_t + 1e-9
        best = -INF if sign > 0. else INF
        found = False
        if sign > 0.:
            for h in hs.held:
                v = cx(h.pitch) + ((h.finger - 1) * f_sp + HAND_EDGE)
                if v > best:
                    best = v
                found = True
            for f, p, t in hs.last_finger_use:
                if t >= near_cut and (not use_u or t >= u_cut):
                    v = cx(p) + ((f - 1) * f_sp + HAND_EDGE)
                    if v > best:
                        best = v
                    found = True
            for f, p, t in hs.last_release:
                if t >= near_cut and (not use_u or t > r_cut):
                    v = cx(p) + ((f - 1) * f_sp + HAND_EDGE)
                    if v > best:
                        best = v
                    found = True
            if found:
                return best, 1.0
            dt_park = touch - hs.last_touch
            if HANDS_NEAR_SECONDS < dt_park < HANDS_PARK_SECONDS and (not use_u or hs.last_touch >= u_cut):
                lt_cut = hs.last_touch - 1e-9
                for f, p, t in hs.last_finger_use:
                    if t >= lt_cut:
                        v = cx(p) + ((f - 1) * f_sp + HAND_EDGE)
                        if v > best:
                            best = v
                        found = True
                if found:
                    w_park = (HANDS_PARK_SECONDS - dt_park) / (HANDS_PARK_SECONDS - HANDS_NEAR_SECONDS)
                    return best, w_park
            return None
        for h in hs.held:
            v = cx(h.pitch) - ((h.finger - 1) * f_sp + HAND_EDGE)
            if v < best:
                best = v
            found = True
        for f, p, t in hs.last_finger_use:
            if t >= near_cut:
                v = cx(p) - ((f - 1) * f_sp + HAND_EDGE)
                if v < best:
                    best = v
                found = True
        for f, p, t in hs.last_release:
            if t >= near_cut:
                v = cx(p) - ((f - 1) * f_sp + HAND_EDGE)
                if v < best:
                    best = v
                found = True
        if found:
            return best, 1.0
        dt_park = touch - hs.last_touch
        if HANDS_NEAR_SECONDS < dt_park < HANDS_PARK_SECONDS:
            lt_cut = hs.last_touch - 1e-9
            for f, p, t in hs.last_finger_use:
                if t >= lt_cut:
                    v = cx(p) - ((f - 1) * f_sp + HAND_EDGE)
                    if v < best:
                        best = v
                    found = True
            if found:
                w_park = (HANDS_PARK_SECONDS - dt_park) / (HANDS_PARK_SECONDS - HANDS_NEAR_SECONDS)
                return best, w_park
        return None

    def _reachable(self, hand, pitch):
        if hand not in self.reach_x:
            return True
        lo, hi = self.reach_x[hand]
        return lo <= self.model.key_center(pitch) <= hi

    def _forced_candidates(self, hands, group, playable, forced):
        candidates = {}
        for hand in HANDS:
            chosen = sorted(((n, f) for n, h, f in forced if h == hand), key=lambda x: self.score.notes[x[0]].pitch)
            if any(n not in playable for n, _ in chosen):
                return None
            if not chosen:
                candidates[hand] = {(): [HandOption(0., hands[hand], (), ())]}
                continue
            notes, fingers = zip(*chosen)
            option = self.evaluate_hand(hand, hands[hand], group, notes, fingers)
            if option is None:
                return None
            candidates[hand] = {notes: [option]}
        return candidates

    @staticmethod
    def _active_pitch_mask(hs, touch):
        """Bitmask of pitches held or touched within 60 ms (crossing fingertip clearance)."""
        m = 0
        for h in hs.held:
            m |= (1 << h.pitch)
        cut = touch - 0.06
        for _, p, t in hs.last_finger_use:
            if t >= cut:
                m |= (1 << p)
        return m

    def _expand_core(self, state, group, forced=None, cand_cache=None, best_ord=None, best_cr=None):
        """Single-source expansion kernel shared by ``expand`` (returns list) and ``Planner.run`` (dedups into dicts).

        When ``best_ord`` and ``best_cr`` are passed, deduplicates by state signature BEFORE allocating
        ``Decision``/``State`` objects; otherwise builds and returns the full list of successor ``State``s.
        """
        collect = (best_ord is None)
        touch = group.touch
        hands = {'L': self._advance(state.hands['L'], touch), 'R': self._advance(state.hands['R'], touch)}
        playable, lifts = self._restrike(hands, group)
        n_pitch = self._n_pitch
        n_hand = self._n_hand
        if forced is None:
            reach_p = self._reach_p
            if self.hand_split == 'score':
                pl_l = tuple(n for n in playable if n_hand[n] in (None, 'L') and reach_p['L'][n_pitch[n]])
                pl_r = tuple(n for n in playable if n_hand[n] in (None, 'R') and reach_p['R'][n_pitch[n]])
            else:
                pl_l = tuple(n for n in playable if reach_p['L'][n_pitch[n]])
                pl_r = tuple(n for n in playable if reach_p['R'][n_pitch[n]])
            if cand_cache is not None:
                kl = ('L', hands['L'], pl_l)
                cl = cand_cache.get(kl)
                if cl is None:
                    cl = self.hand_candidates('L', hands['L'], group, pl_l)
                    cand_cache[kl] = cl
                kr = ('R', hands['R'], pl_r)
                cr = cand_cache.get(kr)
                if cr is None:
                    cr = self.hand_candidates('R', hands['R'], group, pl_r)
                    cand_cache[kr] = cr
            else:
                cl = self.hand_candidates('L', hands['L'], group, pl_l)
                cr = self.hand_candidates('R', hands['R'], group, pl_r)
        else:
            candidates = self._forced_candidates(hands, group, playable, forced)
            if candidates is None:
                return [] if collect else None
            cl, cr = candidates['L'], candidates['R']

        split = self.split[group.index]
        r_prev = state.hands['R']
        r_active = bool(r_prev.held) or (touch - r_prev.last_touch <= CROSS_ACTIVE_SECONDS)
        r_recent_p = [h.pitch for h in r_prev.held] + [p for _, p, t in r_prev.last_finger_use if t >= touch - CROSS_ACTIVE_SECONDS]
        r_recent_max = max(r_recent_p) if r_recent_p else -1
        r_recent_min = min(r_recent_p) if r_recent_p else 999
        r_recent_any = bool(r_recent_p)

        w = self.w
        w_ws = w.wrong_side / 12.0
        w_mis = w.score_hand_mismatch if (self.hand_split == 'soft' and forced is None) else 0.0
        w_ho = w.hands_overlap
        w_khs = w.key_hand_swap if forced is None else 0.0
        l_park_pm = 0
        r_park_pm = 0
        if w_khs > 0.:
            lh_prev = hands['L']
            for h in lh_prev.held:
                l_park_pm |= (1 << h.pitch)
            dt_lp = touch - lh_prev.last_touch
            if KEY_HAND_SWAP_MIN_SECONDS < dt_lp <= KEY_REPEAT_SECONDS:
                lt_c = lh_prev.last_touch - 1e-9
                for _, p, t in lh_prev.last_finger_use:
                    if t >= lt_c:
                        l_park_pm |= (1 << p)
            rh_prev = hands['R']
            for h in rh_prev.held:
                r_park_pm |= (1 << h.pitch)
            dt_rp = touch - rh_prev.last_touch
            if KEY_HAND_SWAP_MIN_SECONDS < dt_rp <= KEY_REPEAT_SECONDS:
                rt_c = rh_prev.last_touch - 1e-9
                for _, p, t in rh_prev.last_finger_use:
                    if t >= rt_c:
                        r_park_pm |= (1 << p)
        w_cr_gap = w.crossing_finger_gap
        w_cr_gap2 = 2.0 * w_cr_gap
        w_cr_reach = w.crossing_torso_reach
        w_cr_sim = w.crossing_simultaneous
        allow_cr = self.allow_crossing
        st_crossed = state.crossed
        st_uncross = state.uncross_t
        uncross_if_ord = touch if st_crossed else st_uncross
        prev_lx = -INF if state.hands['L'].pose is None else state.hands['L'].pose.x
        lifts_t = tuple(lifts)
        g_idx = group.index
        base_cost = state.cost
        st_trail = state.trail

        # Bitmask indexing for O(1) subset disjointness, unison collision, and omission cost
        n_omit = self._n_omit
        g_notes_info = tuple((1 << i, 1 << n_pitch[n], n_omit[n]) for i, n in enumerate(group.notes))
        n_to_bit = {n: 1 << i for i, n in enumerate(group.notes)}

        # Precompute per-subset metadata + per-option overlap edge & crossing mask ONCE outside Cartesian loop
        hand_edge = self._hand_edge
        act_mask = self._active_pitch_mask
        l_prep = []
        for left_notes, left_options in cl.items():
            lm = 0; lpm = 0; wl = 0.0; ml = 0; l_min_p = 999
            for n in left_notes:
                lm |= n_to_bit[n]
                p = n_pitch[n]
                lpm |= (1 << p)
                if p < l_min_p:
                    l_min_p = p
                if p > split:
                    wl += w_ws * (p - split)
                if w_mis and n_hand[n] == 'R':
                    ml += 1
            l_opts_e = tuple(
                (lo, lo.state, lo.state.pose, -INF if lo.state.pose is None else lo.state.pose.x,
                 None if collect else lo.state.signature(),
                 hand_edge(lo.state, 1., touch, uncross_if_ord),
                 act_mask(lo.state, touch) if allow_cr else 0)
                for lo in left_options
            )
            l_prep.append((left_notes, len(left_notes), lm, lpm, wl, w_mis * ml, l_min_p, l_opts_e))

        r_prep = []
        for right_notes, right_options in cr.items():
            rm = 0; rpm = 0; wr = 0.0; mr = 0; r_min_p = 999; r_max_p = -1
            for n in right_notes:
                rm |= n_to_bit[n]
                p = n_pitch[n]
                rpm |= (1 << p)
                if p < r_min_p:
                    r_min_p = p
                if p > r_max_p:
                    r_max_p = p
                if split > p:
                    wr += w_ws * (split - p)
                if w_mis and n_hand[n] == 'L':
                    mr += 1
            r_opts_e = tuple(
                (ro, ro.state, ro.state.pose, INF if ro.state.pose is None else ro.state.pose.x,
                 None if collect else ro.state.signature(),
                 hand_edge(ro.state, -1., touch),
                 act_mask(ro.state, touch) if allow_cr else 0)
                for ro in right_options
            )
            r_prep.append((right_notes, len(right_notes), rm, rpm, wr, w_mis * mr, r_min_p, r_max_p, r_opts_e))

        do_handoff = (forced is None and w.voice_handoff > 0. and st_trail is not None and len(st_trail[0].assignment) == 1)
        if do_handoff:
            ho_prev_n, ho_prev_h, _ = st_trail[0].assignment[0]
            ho_prev_s = self._n_start[ho_prev_n]
            ho_prev_p = n_pitch[ho_prev_n]
            ho_prev_v = self._n_vel[ho_prev_n]
            w_vh = w.voice_handoff

        cr_enter_step = (w.hand_crossing_enter if not st_crossed else 0.) + w.hand_crossing_step
        successors = [] if collect else None
        mat = self._materialize_state

        for left_notes, n_ln, lm, lpm, wrong_l, mis_l, l_min_p, l_opts_e in l_prep:
            for right_notes, n_rn, rm, rpm, wrong_r, mis_r, r_min_p, r_max_p, r_opts_e in r_prep:
                if (lm & rm) or (lpm & rpm):
                    continue
                played_m = lm | rm
                sound_pm = lpm | rpm
                omission = 0.0
                for nb, pb, om_v in g_notes_info:
                    if not (played_m & nb) and not (sound_pm & pb):
                        omission += om_v
                handoff = 0.0
                if do_handoff and (n_ln + n_rn == 1):
                    curr_n, curr_h = (left_notes[0], 'L') if n_ln else (right_notes[0], 'R')
                    if curr_h != ho_prev_h:
                        dt_ho = self._n_start[curr_n] - ho_prev_s
                        dp_ho = abs(n_pitch[curr_n] - ho_prev_p)
                        if 0. < dt_ho <= VOICE_HANDOFF_SECONDS and 1 <= dp_ho <= VOICE_HANDOFF_PITCH and abs(self._n_vel[curr_n] - ho_prev_v) <= VOICE_HANDOFF_VEL:
                            handoff = w_vh
                swap_cost = 0.0
                if w_khs > 0.:
                    if l_park_pm and (rpm & l_park_pm):
                        swap_cost += (w_khs if n_ln == 0 else 0.5 * w_khs) * (rpm & l_park_pm).bit_count()
                    if r_park_pm and (lpm & r_park_pm):
                        swap_cost += (w_khs if n_rn == 0 else 0.5 * w_khs) * (lpm & r_park_pm).bit_count()
                pair_base = base_cost + omission + mis_l + mis_r + handoff + swap_cost
                side_ord = wrong_l + wrong_r
                rp_any = bool(n_rn) or r_recent_any
                rp_max = r_max_p if r_max_p > r_recent_max else r_recent_max
                rp_min = r_min_p if r_min_p < r_recent_min else r_recent_min
                cr_both_ok = allow_cr and (r_active or n_rn) and (not n_rn or r_min_p >= 57)

                for lo, lo_st, lo_pose, lo_x, lo_sig, l_edge, l_cmask in l_opts_e:
                    lo_c = pair_base + lo.cost
                    lo_none = lo_pose is None
                    for ro, ro_st, ro_pose, ro_x, ro_sig, r_edge, r_cmask in r_opts_e:
                        if lo_none or ro_pose is None or lo_x <= ro_x + 1e-9:
                            # Rig-derived simultaneous two-hand span limit: when both hands play/hold at
                            # opposite extremes, the torso cannot lean left and right simultaneously; omit
                            # the unreachable extreme note cleanly instead of forcing >800 deg/s elbow snaps.
                            if (
                                self.bimanual_span_max is not None
                                and (not lo_none) and (ro_pose is not None)
                                and (n_ln or lo_st.held) and (n_rn or ro_st.held)
                                and (ro_x - lo_x) > self.bimanual_span_max
                            ):
                                continue
                            if l_edge is not None and r_edge is not None and l_edge[0] > r_edge[0]:
                                w_e = l_edge[1] if l_edge[1] < r_edge[1] else r_edge[1]
                                apart = w_ho * w_e * (l_edge[0] - r_edge[0])
                            else:
                                apart = 0.0
                            tot = lo_c + ro.cost + apart + side_ord
                            if collect:
                                entry = (
                                    tot, None, lo_st, ro_st, uncross_if_ord,
                                    left_notes, right_notes, lo.fingers, ro.fingers,
                                    lifts_t, lo.releases, ro.releases, st_trail,
                                )
                                successors.append(mat(g_idx, entry, False))
                            else:
                                key = (lo_sig, ro_sig, False)
                                prev = best_ord.get(key)
                                if prev is None or tot < prev[0]:
                                    best_ord[key] = (
                                        tot, key, lo_st, ro_st, uncross_if_ord,
                                        left_notes, right_notes, lo.fingers, ro.fingers,
                                        lifts_t, lo.releases, ro.releases, st_trail,
                                    )
                        else:
                            if not cr_both_ok or ro_x < -.02:
                                continue
                            # Hard anatomical crossing safety: never cross L past its comfortable cross-body
                            # reach (avoids 165-180 deg elbow hyperextension on petite arms), and never strike
                            # L_over_R simultaneously over an active multi-note R chord (both wrists pinned at
                            # keybed height guarantees forearm-through-forearm penetration).
                            if lo_x > CROSS_COMFORT_X:
                                continue
                            if 'L' in self.reach_x and lo_x > self.reach_x['L'][1] - .06:
                                continue
                            if n_ln and (n_rn >= 2 or (r_cmask and r_cmask.bit_count() >= 2)):
                                continue
                            if not st_crossed:
                                if not n_ln or lo_x <= prev_lx + .02:
                                    continue
                                if not rp_any or l_min_p < rp_max + 2:
                                    continue
                            elif n_ln and rp_any and l_min_p < rp_min + 2:
                                continue
                            apart = cr_enter_step
                            if lo_x > CROSS_COMFORT_X:
                                apart += w_cr_reach * (lo_x - CROSS_COMFORT_X)
                            if n_ln and n_rn:
                                apart += w_cr_sim
                            if l_cmask and r_cmask:
                                if l_cmask & r_cmask:
                                    apart += w_cr_gap2
                                elif l_cmask & ((r_cmask << 1) | (r_cmask >> 1)):
                                    apart += w_cr_gap
                            tot = lo_c + ro.cost + apart + wrong_r
                            if collect:
                                entry = (
                                    tot, None, lo_st, ro_st, st_uncross,
                                    left_notes, right_notes, lo.fingers, ro.fingers,
                                    lifts_t, lo.releases, ro.releases, st_trail,
                                )
                                successors.append(mat(g_idx, entry, True))
                            else:
                                key = (lo_sig, ro_sig, True)
                                prev = best_cr.get(key)
                                if prev is None or tot < prev[0]:
                                    best_cr[key] = (
                                        tot, key, lo_st, ro_st, st_uncross,
                                        left_notes, right_notes, lo.fingers, ro.fingers,
                                        lifts_t, lo.releases, ro.releases, st_trail,
                                    )
        return successors

    def expand(self, state, group, forced=None, cand_cache=None):
        """Successor states; ``forced`` fixes the assignment (used to replay a plan)."""
        return self._expand_core(state, group, forced=forced, cand_cache=cand_cache)

    def _expand_into_best(self, state, group, cand_cache, best_ord, best_cr):
        """Fast path for ``Planner.run``: dedups directly by signature before allocating ``Decision``/``State``."""
        self._expand_core(state, group, forced=None, cand_cache=cand_cache, best_ord=best_ord, best_cr=best_cr)

    @staticmethod
    def _materialize_state(g_idx, entry, is_crossed):
        (tot, _, lo_st, ro_st, uncross_t,
         left_notes, right_notes, lo_f, ro_f,
         lifts_t, lo_rel, ro_rel, st_trail) = entry
        n_ln = len(left_notes); n_rn = len(right_notes)
        if not n_ln and not n_rn:
            assignment = ()
            poses = ()
        elif n_ln == 1 and not n_rn:
            assignment = ((left_notes[0], 'L', lo_f[0]),)
            poses = (('L', lo_st.pose),)
        elif n_rn == 1 and not n_ln:
            assignment = ((right_notes[0], 'R', ro_f[0]),)
            poses = (('R', ro_st.pose),)
        else:
            assignment = tuple(sorted(
                [(n, 'L', f) for n, f in zip(left_notes, lo_f)] +
                [(n, 'R', f) for n, f in zip(right_notes, ro_f)]
            ))
            poses = tuple(p for p in ((('L', lo_st.pose) if n_ln else None), (('R', ro_st.pose) if n_rn else None)) if p is not None)
        decision = Decision(g_idx, assignment, lifts_t + lo_rel + ro_rel, poses, is_crossed)
        return State(tot, {'L': lo_st, 'R': ro_st}, (decision, st_trail), is_crossed, uncross_t)

    def run(self, groups, state=None):
        beam = [state or self.initial_state()]
        # Reserve a small slice of the beam for crossed hypotheses so their upfront entry cost is not pruned
        # before the subsequent ostinato/melody steps pay it back.
        bw = self.beam_width
        reserve = max(4, bw // 6) if self.allow_crossing else 0
        expand_fast = self._expand_into_best
        mat = self._materialize_state
        for group in groups:
            cand_cache = {}
            best_ord = {}
            best_cr = {}
            for b in beam:
                expand_fast(b, group, cand_cache, best_ord, best_cr)
            if not best_ord and not best_cr:
                raise RuntimeError(f'No successor at group {group.index}')
            g_idx = group.index
            has_crossed = bool(best_cr)
            # Only extract the top-bw candidates from each pool using C-level heapq.nsmallest (no Python lambda!)
            top_ord = heapq.nsmallest(bw, best_ord.values(), key=lambda e: (e[0], e[1])) if len(best_ord) > bw else sorted(best_ord.values(), key=lambda e: (e[0], e[1]))
            if has_crossed:
                top_cr = heapq.nsmallest(bw, best_cr.values(), key=lambda e: (e[0], e[1])) if len(best_cr) > bw else sorted(best_cr.values(), key=lambda e: (e[0], e[1]))
                merged = sorted(
                    [(e[0], e[1], False, e) for e in top_ord] + [(e[0], e[1], True, e) for e in top_cr],
                    key=lambda x: (x[0], x[1]),
                )
                main_cap = (bw - reserve) if reserve > 0 else bw
                chosen = []
                crossed_kept = 0
                leftovers = []
                for item in merged:
                    is_cr = item[2]
                    if len(chosen) < main_cap:
                        chosen.append(item)
                        if is_cr:
                            crossed_kept += 1
                    elif is_cr and crossed_kept < reserve and len(chosen) < bw:
                        chosen.append(item)
                        crossed_kept += 1
                    else:
                        leftovers.append(item)
                    if len(chosen) >= bw:
                        break
                if len(chosen) < bw and leftovers:
                    chosen.extend(leftovers[:bw - len(chosen)])
                chosen.sort(key=lambda x: (x[0], x[1]))
                beam = [mat(g_idx, item[3], item[2]) for item in chosen]
            else:
                beam = [mat(g_idx, e, False) for e in top_ord]
        return beam
