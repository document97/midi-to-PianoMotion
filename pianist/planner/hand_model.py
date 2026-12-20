"""Hand model interface used by the search.

The search never manipulates wrist coordinates itself; it asks the hand model
to place a hand on a fingered chord from its previous pose. This is the seam
where note planning and motion merge: a motion-aware model can implement the
same methods by solving the actual wrist and finger pose (seeded from the
previous pose and cached by ``(hand, previous.signature(), keys)``), so poses
on the chosen path become motion keyframes instead of being solved again.

``GeometricHandModel`` implements the interface with the fixed-palm tables
(O(1) per key); its pose is the wrist x coordinate only.
"""
from dataclasses import dataclass

from .instrument import KEY_COUNT, LOWEST_PITCH

POSE_RESOLUTION_METRES = .005   # poses closer than this are the same search state


@dataclass(frozen=True, slots=True)
class WristPose:
    x: float

    def signature(self):
        return round(self.x / POSE_RESOLUTION_METRES)


@dataclass(frozen=True, slots=True)
class Placement:
    pose: object
    travel_metres: float        # wrist path length from the previous pose
    window: tuple               # admissible wrist range used (model specific)


_INF = float('inf')
_NEG_INF = -_INF


class GeometricHandModel:
    def __init__(self, instrument):
        self.instrument = instrument
        self._cx = instrument._center_x_128
        self._blk = instrument._is_black_128
        self._ww = instrument._wrist_win
        self._pair_ok_py = instrument._pair_ok_py

    # --- keyboard facts used by musical costs ---
    def key_center(self, pitch):
        return self._cx[pitch]

    def is_black(self, pitch):
        return self._blk[pitch]

    # --- necessary screens ---
    def pair_feasible(self, hand, f1, p1, f2, p2):
        i1 = p1 - LOWEST_PITCH
        i2 = p2 - LOWEST_PITCH
        if i1 < 0 or i1 >= KEY_COUNT or i2 < 0 or i2 >= KEY_COUNT:
            return False
        return self._pair_ok_py[hand][f1][f2][i1][i2]

    def key_window(self, hand, finger, pitch):
        """Wrist range in which ``finger`` can hold ``pitch``."""
        return self._ww[hand][finger][pitch]

    def chord_window(self, hand, keys):
        ww_h = self._ww[hand]
        low, high = _NEG_INF, _INF
        for finger, pitch in keys:
            a, b = ww_h[finger][pitch]
            if a > low:
                low = a
            if b < high:
                high = b
        return None if low > high else (low, high)

    # --- placement ---
    def place(self, hand, previous, keys):
        """Least-travel pose holding every (finger, pitch) in ``keys``; None if impossible."""
        window = self.chord_window(hand, keys)
        if window is None:
            return None
        low, high = window
        if previous is None:
            return Placement(WristPose((low + high) * 0.5), 0., window)
        px = previous.x
        x = low if px < low else (high if px > high else px)
        return Placement(WristPose(x), abs(x - px), window)

    def comfortable_x(self, hand, keys):
        """Wrist x where ``keys`` are comfortable (the middle of the range that holds them); None if impossible."""
        window = self.chord_window(hand, keys)
        return None if window is None else (window[0] + window[1]) * 0.5

    def hands_ordered(self, left, right):
        """Existing non-crossing fixed-palm style."""
        if left is None or right is None:
            return True
        return left.x <= right.x + 1e-9


class RigHandModel(GeometricHandModel):
    """Fixed-palm wrist windows, with two-finger feasibility of the real rig.

    ``pair_table[hand, f1-1, f2-1, p1 % 12, p2-p1+max]`` comes from the whole-hand
    pose solver that also generates the motion (performer.reach_table), so the
    planner never chooses a chord shape the animated hand cannot hold. ``pair_strain``, shaped like it
    (performer.pipeline.pair_awkwardness), is the performer's awkwardness of the rig's hand holding each pair.
    """

    def __init__(self, instrument, pair_table, pair_strain=None):
        super().__init__(instrument)
        self.pair_table = pair_table
        self.max_interval = (pair_table.shape[-1] - 1) // 2
        self.strain = pair_strain
        self._stride = pair_table.shape[-1]
        # Flatten pair_table and pair_strain into native Python tuples for O(1) zero-boxing lookups
        pt_py = {}
        ps_py = {} if pair_strain is not None else None
        for hi, hand in enumerate(('L', 'R')):
            rows_t = [None] * 6
            rows_s = [None] * 6 if ps_py is not None else None
            for f1 in range(1, 6):
                c_t = [None] * 6
                c_s = [None] * 6 if ps_py is not None else None
                for f2 in range(1, 6):
                    c_t[f2] = tuple(bool(v) for v in pair_table[hi, f1 - 1, f2 - 1].ravel())
                    if c_s is not None:
                        c_s[f2] = tuple(float(v) for v in pair_strain[hi, f1 - 1, f2 - 1].ravel())
                rows_t[f1] = tuple(c_t)
                if rows_s is not None:
                    rows_s[f1] = tuple(c_s)
            pt_py[hand] = tuple(rows_t)
            if ps_py is not None:
                ps_py[hand] = tuple(rows_s)
        self._pt = pt_py
        self._ps = ps_py

    def shape_strain(self, hand, keys):
        """Awkwardness units of the rig's hand holding ``keys`` ((finger, pitch), two or more): the sum over its
        neighbouring fingers' pairs; None without ``pair_strain``."""
        ps_map = self._ps
        if ps_map is None:
            return None
        ps_h = ps_map[hand]
        m = self.max_interval
        st = self._stride
        n = len(keys)
        if n > 2:
            keys = sorted(keys)
        elif n == 2 and keys[0] > keys[1]:
            keys = (keys[1], keys[0])
        units = 0.
        for i in range(n - 1):
            f1, p1 = keys[i]
            f2, p2 = keys[i + 1]
            iv = p2 - p1
            if f1 == f2 or iv == 0 or iv < -m or iv > m:
                return _INF
            units += ps_h[f1][f2][(p1 % 12) * st + iv + m]
        return units

    def pair_feasible(self, hand, f1, p1, f2, p2):
        iv = p2 - p1
        m = self.max_interval
        if f1 == f2 or iv == 0 or iv < -m or iv > m:
            return False
        return self._pt[hand][f1][f2][(p1 % 12) * self._stride + iv + m]

    def chord_window(self, hand, keys):
        n = len(keys)
        ww_h = self._ww[hand]
        if n == 1:
            f0, p0 = keys[0]
            return ww_h[f0][p0]
        pt_h = self._pt[hand]
        m = self.max_interval
        st = self._stride
        for i in range(n):
            f1, p1 = keys[i]
            pt_f1 = pt_h[f1]
            pc1_off = (p1 % 12) * st + m
            for j in range(i + 1, n):
                f2, p2 = keys[j]
                iv = p2 - p1
                if f1 == f2 or iv == 0 or iv < -m or iv > m or not pt_f1[f2][pc1_off + iv]:
                    return None
        low, high = _NEG_INF, _INF
        for finger, pitch in keys:
            a, b = ww_h[finger][pitch]
            if a > low:
                low = a
            if b < high:
                high = b
        return None if low > high else (low, high)
