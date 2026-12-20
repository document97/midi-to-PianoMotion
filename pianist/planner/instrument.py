"""Keyboard and fixed-palm hand tables for O(1) geometric screens.

Each table reproduces one existing necessary condition exactly:
- pad pair span: global_planning.pad_reach_bounds.impossible_hand_pairs
- fixed-palm pair span: global_planning.rotation_coverage.impossible_fixed_palm_pairs
- wrist interval: global_planning.transport_feasibility.wrist_interval
"""
import math

import numpy as np

LOWEST_PITCH = 21
KEY_COUNT = 88
HANDS = ('L', 'R')
FINGERS = (1, 2, 3, 4, 5)


class Instrument:
    def __init__(self, keyboard, envelopes, radii, numerical_reserve=.001):
        pitches = sorted(int(p) for p in keyboard)
        if pitches != list(range(LOWEST_PITCH, LOWEST_PITCH + KEY_COUNT)):
            raise ValueError('An 88-key keyboard from A0 is required')
        rows = [keyboard[str(p)] for p in pitches]
        self.low = np.array([r['bounds_min'][:2] for r in rows], dtype=float)
        self.high = np.array([r['bounds_max'][:2] for r in rows], dtype=float)
        self.center_x = np.array([r['center_x'] for r in rows], dtype=float)
        # Classify black keys by MIDI pitch class (invariant to world-Y placement of the piano).
        self.is_black = np.array([(p % 12) in (1, 3, 6, 8, 10) for p in pitches])
        self.wrist_low = {}
        self.wrist_high = {}
        self.pair_ok = {}
        # Native Python tuple lookup tables indexed directly by MIDI pitch (0..127) to avoid NumPy scalar boxing
        cx_128 = [0.0] * 128
        blk_128 = [False] * 128
        for i, p in enumerate(pitches):
            cx_128[p] = float(self.center_x[i])
            blk_128[p] = bool(self.is_black[i])
        self._center_x_128 = tuple(cx_128)
        self._is_black_128 = tuple(blk_128)
        self._wrist_win = {}
        self._pair_ok_py = {}
        for hand in HANDS:
            low = np.full((6, KEY_COUNT), -math.inf)
            high = np.full((6, KEY_COUNT), math.inf)
            win_by_f = [None] * 6
            for finger in FINGERS:
                envelope = envelopes[hand].get(str(finger))
                if envelope is None:
                    win_by_f[finger] = tuple((-math.inf, math.inf) for _ in range(128))
                    continue
                low[finger] = self.low[:, 0] - envelope['high_x']
                high[finger] = self.high[:, 0] - envelope['low_x']
                wf = [(-math.inf, math.inf)] * 128
                for i, p in enumerate(pitches):
                    wf[p] = (float(low[finger, i]), float(high[finger, i]))
                win_by_f[finger] = tuple(wf)
            self.wrist_low[hand], self.wrist_high[hand] = low, high
            self._wrist_win[hand] = tuple(win_by_f)
            pt = self._pair_table(envelopes[hand], radii[hand], numerical_reserve)
            self.pair_ok[hand] = pt
            # Flat nested Python tuples for fast GeometricHandModel.pair_feasible
            py_pt = [None] * 6
            for f1 in FINGERS:
                row_f1 = [None] * 6
                for f2 in FINGERS:
                    sub = pt[f1, :, f2, :]
                    row_f1[f2] = tuple(tuple(bool(v) for v in sub[i]) for i in range(KEY_COUNT))
                py_pt[f1] = tuple(row_f1)
            self._pair_ok_py[hand] = tuple(py_pt)

    def _pair_table(self, envelopes, radii, reserve):
        gap_x = np.maximum(0., np.maximum(self.low[:, None, 0] - self.high[None, :, 0],
                                          self.low[None, :, 0] - self.high[:, None, 0]))
        gap_y = np.maximum(0., np.maximum(self.low[:, None, 1] - self.high[None, :, 1],
                                          self.low[None, :, 1] - self.high[:, None, 1]))
        separation = np.hypot(gap_x, gap_y)
        table = np.ones((6, KEY_COUNT, 6, KEY_COUNT), dtype=bool)
        for f1 in FINGERS:
            for f2 in FINGERS:
                ok = np.ones((KEY_COUNT, KEY_COUNT), dtype=bool)
                r1, r2 = radii.get(str(f1)), radii.get(str(f2))
                if r1 is not None and r2 is not None:
                    ok &= separation <= r1 + r2 + 2 * reserve
                a, b = envelopes.get(str(f1)), envelopes.get(str(f2))
                if a is not None and b is not None:
                    maximum = max(abs(a['high_x'] - b['low_x']), abs(b['high_x'] - a['low_x']))
                    ok &= gap_x <= maximum
                if f1 != f2:
                    np.fill_diagonal(ok, False)
                table[f1, :, f2, :] = ok
        return table

    def index(self, pitch):
        return pitch - LOWEST_PITCH

    def wrist_interval(self, hand, finger, pitch):
        return self._wrist_win[hand][finger][pitch]

    def pair_feasible(self, hand, f1, p1, f2, p2):
        i1 = p1 - LOWEST_PITCH
        i2 = p2 - LOWEST_PITCH
        if i1 < 0 or i1 >= KEY_COUNT or i2 < 0 or i2 >= KEY_COUNT:
            return False
        return self._pair_ok_py[hand][f1][f2][i1][i2]
