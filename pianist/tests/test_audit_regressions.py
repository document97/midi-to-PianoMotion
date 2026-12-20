"""Regression tests for full-audit fixes across Batches A-C (kernels, pedal, MIDI, planner, schedule, fidelity)."""
from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.interpolate import BSpline

from midi_input.damper import DamperClock, infer_pedal
from performer.eyes import _hand_events, _neck_world_transforms
from performer.torso import Torso
from performer.livelier_faster_rewrite import kernels as K
from performer.livelier_faster_rewrite.intro_outro import V2WristPath, _IntroOutroPath
from performer.livelier_faster_rewrite.note_prep import build_adaptive_bspline
from performer.pedal import damper_depth, pedal_union
from performer.pipeline import sideways
from planner import fidelity
from planner.hand_model import GeometricHandModel
from planner.instrument import Instrument
from planner.search import Planner


@dataclass(frozen=True)
class _HeldStub:
    note: int
    finger: int
    earliest: float


class TestAuditRegressions(unittest.TestCase):
    def test_eval_idle_hover_contact_c1_continuity(self):
        """Idle hover attenuation is exact 1.0 inside max_h and C0/C1-smooth across adx=max_h and s_neck_open."""
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        keys_raw[:, 4] = 0.720
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        pi = 60 - 21  # C4 white key
        zones[2, pi, :] = [-0.010, 0.010, -0.050, 0.070, 0.720, -0.006, 0.006]
        kd128 = np.zeros(128, dtype=np.float64)
        black_front_y = 0.010

        # Smooth transition across adx = max_h = 0.030 (hover dx_gain=0.10)
        dxs = []
        xs = np.linspace(0.025, 0.035, 11)
        for cx in xs:
            dx, _, _, _ = K.eval_idle_hover_contact(
                2, float(cx), -0.020, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
                kd128, keys_raw, zones, black_front_y, 0.0, 0.10, 0.10,
            )
            dxs.append(dx)
        # Inside adx <= 0.030, h_att == 1.0 -> dx == cx * 0.10
        self.assertAlmostEqual(dxs[0], 0.025 * 0.10, places=12)
        self.assertAlmostEqual(dxs[5], 0.030 * 0.10, places=12)
        # No jump or slope kink across 0.030
        slope_left = (dxs[5] - dxs[4]) / (xs[5] - xs[4])
        slope_right = (dxs[6] - dxs[5]) / (xs[6] - xs[5])
        self.assertAlmostEqual(slope_left, slope_right, delta=0.015)

        # Smooth transition across s_neck_open (no 34 mm cliff when hovering at cy=0.040)
        dy_a = K.eval_idle_hover_contact(
            2, 0.0, 0.040, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.49, 0.10, 0.10,
        )[1]
        dy_b = K.eval_idle_hover_contact(
            2, 0.0, 0.040, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.51, 0.10, 0.10,
        )[1]
        self.assertLess(abs(dy_b - dy_a), 5e-4)

    def test_smooth_pad_to_key_gap_tau_pass_through(self):
        """smooth_pad_to_key_gap_n honors the passed tau rather than hardcoding 0.0015."""
        pts = np.array([
            [0.0, -0.02, 0.722],
            [0.0, -0.02, 0.724],
            [0.0, -0.02, 0.730],
        ], dtype=np.float64)
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        zones[2, 39, :] = [-0.010, 0.010, -0.050, 0.050, 0.720, -0.006, 0.006]
        dz_small = K.smooth_pad_to_key_gap_n(pts, 3, 2, 39, 0.0, zones, 0.010, 0.0005, 1.0)[2]
        dz_large = K.smooth_pad_to_key_gap_n(pts, 3, 2, 39, 0.0, zones, 0.010, 0.0050, 1.0)[2]
        self.assertGreater(dz_large, dz_small + 1e-4)

    def test_seg_seg_dist_scale_invariant_parallel(self):
        """Parallel millimeter-scale segments compute accurate separation without false degeneracy."""
        dist = K.seg_seg_dist(
            0.0, 0.0, 0.0,
            0.001, 0.0, 0.0,
            0.0, 0.002, 0.0,
            0.001, 0.002, 0.0,
        )
        self.assertAlmostEqual(dist, 0.002, places=9)

    def test_pedal_union_preserves_legato_and_damper_depth_skips_zero_span(self):
        """Score pedal intervals touching at t=1.0 stay separate (legato pedaling), and zero-span emits 0."""
        merged = pedal_union([(0.0, 1.0), (1.0, 2.0)], [])
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(float(merged[0, 1]), 1.0, places=9)
        self.assertAlmostEqual(float(merged[1, 0]), 1.0, places=9)

        times = np.linspace(0.0, 1.0, 101)
        depth = damper_depth([(0.5, 0.5)], times)
        self.assertTrue(np.allclose(depth, 0.0))

    def test_damper_clock_daw_reset_and_infer_pedal_edge_cases(self):
        """Standard DAW CC 121=0/66=0/123=0 are allowed; active CC 66>=64 is flagged; infer_pedal handles EOF."""
        tl_reset = {
            'events': [
                {'track': 0, 'order': 0, 'seconds': 0.0,
                 'message': {'type': 'control_change', 'channel': 0, 'control': 121, 'value': 0}},
                {'track': 0, 'order': 1, 'seconds': 0.0,
                 'message': {'type': 'control_change', 'channel': 0, 'control': 66, 'value': 0}},
                {'track': 0, 'order': 2, 'seconds': 0.0,
                 'message': {'type': 'control_change', 'channel': 0, 'control': 123, 'value': 0}},
            ],
        }
        self.assertEqual(DamperClock(tl_reset).unsupported, [])

        tl_active = {
            'events': [
                {'track': 0, 'order': 0, 'seconds': 0.5,
                 'message': {'type': 'control_change', 'channel': 0, 'control': 66, 'value': 127}},
            ],
        }
        self.assertEqual(len(DamperClock(tl_active).unsupported), 1)

        tl_infer = {
            'ticks_per_quarter': 480,
            'events': [],
            'diagnostics': [],
            'notes': [
                {'pitch': 48, 'start': 0.0, 'end': 1.0, 'start_tick': 0, 'end_tick': 960, 'channel': 0, 'track': 0},
                # Short final bass note (< 0.06 s) plus an unclosed note that must be ignored
                {'pitch': 43, 'start': 1.5, 'end': 1.52, 'start_tick': 1440, 'end_tick': 1460, 'channel': 0, 'track': 0},
                {'pitch': 60, 'start': 1.6, 'end': None, 'start_tick': 1536, 'end_tick': None, 'channel': 0, 'track': 0},
            ],
        }
        added = infer_pedal(tl_infer)
        self.assertGreater(added, 0)
        cc64 = [e for e in tl_infer['events'] if e['message']['control'] == 64]
        self.assertEqual(cc64[-1]['message']['value'], 0)
        self.assertTrue(all(cc64[i]['seconds'] <= cc64[i + 1]['seconds'] for i in range(len(cc64) - 1)))

    def test_pair_feasible_bounds_and_same_pitch_rejected(self):
        """Both Instrument and GeometricHandModel reject out-of-range pitches and same-pitch two-finger holds."""
        keyboard = {
            str(p): {
                'center_x': (p - 60) * 0.015,
                'bounds_min': [(p - 60) * 0.015 - 0.007, -0.05, 0.70],
                'bounds_max': [(p - 60) * 0.015 + 0.007, 0.05, 0.72],
            }
            for p in range(21, 109)
        }
        envelopes = {
            h: {str(f): {'low_x': -0.08, 'high_x': 0.08} for f in range(1, 6)}
            for h in ('L', 'R')
        }
        radii = {
            h: {str(f): 0.15 for f in range(1, 6)}
            for h in ('L', 'R')
        }
        inst = Instrument(keyboard, envelopes, radii)
        hm = GeometricHandModel(inst)
        for obj in (inst, hm):
            self.assertFalse(obj.pair_feasible('R', 1, 20, 2, 60))
            self.assertFalse(obj.pair_feasible('R', 1, 60, 2, 109))
            self.assertFalse(obj.pair_feasible('R', 1, 60, 2, 60))
            self.assertFalse(obj.pair_feasible('L', 2, 60, 3, 60))

    def test_build_adaptive_bspline_short_and_single_frame(self):
        """Short durations (0.08 s) and T=1 produce valid monotonic clamped cubic B-spline knots."""
        for times, wx in (
            (np.linspace(0.0, 0.08, 5), np.zeros(5)),
            (np.array([0.0]), np.array([0.0])),
        ):
            knots, K_ctrl, _ = build_adaptive_bspline(times, wx)
            self.assertGreaterEqual(K_ctrl, 4)
            self.assertTrue(np.all(np.diff(knots) >= -1e-12))
            self.assertTrue(np.all(np.diff(knots[3:-3]) > 0.0))
            sp = BSpline(knots, np.ones(K_ctrl, dtype=np.float64), 3)
            self.assertAlmostEqual(float(sp(0.0)), 1.0, places=9)
            self.assertAlmostEqual(float(sp(knots[-1])), 1.0, places=9)

    def test_v2_wrist_path_non_uniform_and_intro_outro_6d(self):
        """V2WristPath interpolates non-uniform grids accurately; _IntroOutroPath.eval_batch returns (N, 6)."""
        ts = np.array([0.0, 0.1, 0.5, 1.5], dtype=np.float64)
        vals = np.column_stack([ts, 2.0 * ts, np.zeros_like(ts), np.zeros_like(ts), np.zeros_like(ts), np.zeros_like(ts)])
        wp = V2WristPath(ts, vals)
        self.assertFalse(wp._uniform)
        q = np.array([0.05, 0.30, 1.00], dtype=np.float64)
        batch = wp.eval_batch(q)
        for idx, t in enumerate(q):
            single = wp(float(t))
            self.assertTrue(np.allclose(single, [t, 2.0 * t, 0.0, 0.0, 0.0, 0.0], atol=1e-12))
            self.assertTrue(np.allclose(batch[idx], single, atol=1e-12))

        io = _IntroOutroPath(wp, wp, t_split=0.5)
        out = io.eval_batch(q)
        self.assertEqual(out.shape, (3, 6))

    def test_awkward_lift_picks_cheaper_total_when_zero_penalty_tie(self):
        """_awkward_lift compares total cost (p_stay + l_cost) rather than locking onto the first zero-penalty lift."""
        h_expensive = _HeldStub(note=1, finger=2, earliest=0.0)
        h_cheap = _HeldStub(note=2, finger=5, earliest=0.0)
        playing = frozenset([(3, 1)])
        dummy = SimpleNamespace(
            shape_penalty={
                ('R', playing | {(1, 2), (2, 5)}): 10.0,
                # Lifting either h_expensive OR h_cheap yields 0 shape penalty
            },
            _lift_time=lambda h, touch, margin: touch,
            _lift_cost=lambda h, t: 5.0 if h.note == 1 else 1.0,
        )
        stay, gone, pen = Planner._awkward_lift(dummy, 'R', [h_expensive, h_cheap], (3,), (1,), touch=1.0)
        self.assertEqual(pen, 0.0)
        self.assertEqual([h.note for h in gone], [2])
        self.assertEqual([h.note for h in stay], [1])

    def test_sideways_empty_notes_and_times_ref(self):
        """sideways handles empty note dicts without NaN and aligns note times against times_ref."""
        T = 120
        frames = {
            'times': np.arange(T, dtype=np.float64) / 60.0,
            'R_values': np.zeros((T, 5, 4), dtype=np.float64),
            'L_values': np.zeros((T, 5, 4), dtype=np.float64),
        }
        empty_res = sideways(frames, {}, rate=60)
        self.assertEqual(empty_res['over_15_deg'], 0.0)
        self.assertEqual(empty_res['at_limit'], 0.0)
        self.assertEqual(empty_res['median_deg'], 0.0)

        # Unshifted slice starting at t=10.0 s with an extreme lateral angle on finger 2 at t=10.5 s
        times_ref = 10.0 + np.arange(T, dtype=np.float64) / 60.0
        frames['R_values'][30, 1, 0] = 25.0  # exceeds LATERAL_BOUNDS[2] - 1.0
        notes = {0: SimpleNamespace(hand='R', digit=2, onset=10.5, release=10.7)}
        res = sideways(frames, notes, rate=60, times_ref=times_ref)
        self.assertEqual(res['over_15_deg'], 1.0)
        self.assertEqual(res['at_limit'], 1.0)
        self.assertAlmostEqual(res['median_deg'], 25.0, places=1)

    def test_eyes_hand_events_clusters_30ms_chords(self):
        """Simultaneous chord notes within 30 ms merge into one event so A->B->A ostinato is detected."""
        kb = {
            str(p): {
                'center_x': (p - 60) * 0.0235,
                'front_y': -0.05,
                'back_y': 0.05,
                'top_z': 0.72,
            }
            for p in range(21, 109)
        }
        rig_stub = SimpleNamespace(data={'keyboard': kb})
        notes = {
            0: SimpleNamespace(hand='R', pitch=60, onset=0.00, release=0.20, velocity=80),
            1: SimpleNamespace(hand='R', pitch=64, onset=0.01, release=0.20, velocity=80),
            2: SimpleNamespace(hand='R', pitch=67, onset=0.02, release=0.20, velocity=80),
            3: SimpleNamespace(hand='R', pitch=72, onset=0.30, release=0.50, velocity=80),
            4: SimpleNamespace(hand='R', pitch=60, onset=0.60, release=0.80, velocity=80),
            5: SimpleNamespace(hand='R', pitch=64, onset=0.61, release=0.80, velocity=80),
        }
        evs = _hand_events(notes, rig_stub)
        self.assertEqual(len(evs['R']), 3)
        # Third chord rebounds to first chord's X within OSTINATO_REBOUND_S -> ostinato flag True
        self.assertTrue(evs['R'][2][-1])

    def test_fidelity_band_levels_short_audio(self):
        """band_levels handles short/empty audio (< FRAME samples) without raising."""
        out = fidelity.band_levels(np.zeros((100, 2), dtype=np.float64))
        self.assertEqual(out.shape, (0, len(fidelity.EDGES) - 1))

    def test_eyes_neck_fallback_4tuple_and_torso_pose_no_neck(self):
        """_neck_world_transforms unpacks 4-tuple _lean() cleanly and Torso.pose() skips neck when absent."""
        # 1. Legacy _neck_world_transforms fallback (stub with 4-tuple _lean, no neck_world/pose_batch)
        torso_stub = SimpleNamespace(
            spine=[{'head': np.array([0.0, -0.35, 0.85])}, {'head': np.array([0.0, -0.35, 1.05])}],
            neck={'head': np.array([0.0, -0.35, 1.25])},
            height=0.40,
            _cap=lambda t: 1.0,
            _lean=lambda t, cap, smooth=True: (0.02, 0.03, 0.04, np.array([0.05, 0.0, 0.0])),
            _sway=lambda t: 0.01,
        )
        mats = _neck_world_transforms(np.array([0.0, 0.5]), torso_stub)
        self.assertEqual(mats.shape, (2, 4, 4))
        self.assertTrue(np.all(np.isfinite(mats)))
        # Slide offset (+0.05 m along X) must propagate into world translation
        self.assertGreater(float(mats[0, 0, 3]), 0.04)

        # 2. Torso.pose() without 'neck' must not overwrite spine[0]'s lean quaternion with neck counter-rotation
        ref_l = np.array([
            [1.0, 0.0, 0.0, -0.16],
            [0.0, 1.0, 0.0, -0.35],
            [0.0, 0.0, 1.0, 1.18],
            [0.0, 0.0, 0.0, 1.0],
        ])
        ref_r = np.array([
            [1.0, 0.0, 0.0, +0.16],
            [0.0, 1.0, 0.0, -0.35],
            [0.0, 0.0, 1.0, 1.18],
            [0.0, 0.0, 0.0, 1.0],
        ])
        t_data = {
            'bone': 'spine_root',
            'pivot': [0.0, -0.35, 0.85],
            'pre': np.eye(4).tolist(),
            'world': np.eye(4).tolist(),
            'reference': {'L': ref_l.tolist(), 'R': ref_r.tolist()},
            'shoulders': {},
        }
        arm_stub = lambda side, ref_m: SimpleNamespace(
            side=side, l1=0.28, l2=0.26, pre_upper_world=ref_m,
        )
        t_no_neck = Torso(t_data, {'L': arm_stub(-1.0, ref_l), 'R': arm_stub(+1.0, ref_r)}, calm_still=True)
        self.assertFalse(t_no_neck.has_neck)
        t_no_neck.set_notes([], 0.0, 2.0, None, [(0.2, 1.8, 80.0, +1.0, 0.28, 0.88)], None)
        q_single, _, _, _ = t_no_neck.pose(0.8)
        q_batch = t_no_neck.pose_batch(np.array([0.8]))[0]
        self.assertIn('spine_root', q_single)
        dot = abs(float(np.dot(q_single['spine_root'], q_batch['spine_root'][0])))
        self.assertGreater(dot, 1.0 - 1e-6)

    def test_lap_contact_no_unbound_hip_and_blender53_strip_props(self):
        """PR #4 follow-up: lap_contact.fit_lap_poses must not reference removed hip_l/hip_r;
        Blender 5.3+ SoundStrip props (duration/left_handle/left_handle_offset) must precede deprecated names."""
        import ast
        from pathlib import Path

        pianist_root = Path(__file__).resolve().parents[1]
        lap_src = (pianist_root / 'performer' / 'lap_contact.py').read_text(encoding='utf-8')
        tree = ast.parse(lap_src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fit_lap_poses')
        loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for removed in ('hip_l', 'hip_r'):
            self.assertFalse(removed in loaded and removed not in stored, f'Unbound {removed} in fit_lap_poses')

        bm_src = (pianist_root / 'performer' / 'blender_main.py').read_text(encoding='utf-8')
        self.assertIn("hasattr(strip, 'duration')", bm_src)

        ba_src = (pianist_root / 'checks' / 'blend_audit.py').read_text(encoding='utf-8')
        self.assertIn("hasattr(s, 'left_handle')", ba_src)
        self.assertIn("hasattr(s, 'left_handle_offset')", ba_src)


if __name__ == '__main__':
    unittest.main()
