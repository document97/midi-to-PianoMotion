"""Consolidated thematic regression tests covering kernels, MIDI/pedal, planner, trajectories,
torso/eyes/Blender compatibility, P0-P2 visual-realism invariants, and 5-pillar motion quality audit."""
import ast
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.interpolate import BSpline

from checks.motion_quality_audit import (
    _compute_elbow_kinematics,
    _find_actual_key_bottom_frame,
    _find_negative_episodes,
    evaluate_verdict,
)
from midi_input.damper import DamperClock, infer_pedal
from performer.eyes import _hand_events, _neck_world_transforms
from performer.livelier_faster_rewrite import biomechanics as bio
from performer.livelier_faster_rewrite import config as cfg
from performer.livelier_faster_rewrite import kernels as K
from performer.livelier_faster_rewrite.expression import _apply_expression_overlay
from performer.livelier_faster_rewrite.intro_outro import V2WristPath, _IntroOutroPath
from performer.livelier_faster_rewrite.note_prep import build_adaptive_bspline, clean_hand_notes
from performer.livelier_faster_rewrite.schedule import _build_hover_tracks, _plan_air_trajectories
from performer.pedal import damper_depth, pedal_union
from performer.pipeline import sideways
from performer.reach_flick import MICRO_MIN_DX, ORCHID4_FREE, QuickReach
from performer.torso import Torso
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
    @staticmethod
    def _make_standard_keys_raw():
        """Build a standard 88-key keys_raw array with exact 23.5 mm white-key pitch (164.5 mm octave)."""
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        white_pcs = {0, 2, 4, 5, 7, 9, 11}
        w_idx = 0
        w_pos = {}
        for p in range(21, 109):
            if p % 12 in white_pcs:
                w_pos[p] = w_idx * 0.0235
                w_idx += 1
        for p in range(21, 109):
            pi = p - 21
            if p in w_pos:
                cx = w_pos[p]
                keys_raw[pi, 0] = cx - 0.0112
                keys_raw[pi, 1] = cx + 0.0112
                keys_raw[pi, 5] = 0.0
            else:
                cx = 0.5 * (w_pos[p - 1] + w_pos[p + 1])
                keys_raw[pi, 0] = cx - 0.0055
                keys_raw[pi, 1] = cx + 0.0055
                keys_raw[pi, 5] = 1.0
            keys_raw[pi, 4] = 0.720
        return keys_raw

    def test_kernel_and_geometry_invariants(self):
        """Hover C1 continuity, Boltzmann tau pass-through, and scale-invariant parallel seg_seg_dist."""
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        keys_raw[:, 4] = 0.720
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        pi = 60 - 21
        zones[2, pi, :] = [-0.010, 0.010, -0.050, 0.070, 0.720, -0.006, 0.006]
        kd128 = np.zeros(128, dtype=np.float64)
        black_front_y = 0.010

        xs = np.linspace(0.025, 0.035, 11)
        dxs = [
            K.eval_idle_hover_contact(
                2, float(cx), -0.020, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
                kd128, keys_raw, zones, black_front_y, 0.0, 0.10, 0.10,
            )[0]
            for cx in xs
        ]
        self.assertAlmostEqual(dxs[0], 0.025 * 0.10, places=12)
        self.assertAlmostEqual(dxs[5], 0.030 * 0.10, places=12)
        self.assertAlmostEqual((dxs[5] - dxs[4]) / (xs[5] - xs[4]), (dxs[6] - dxs[5]) / (xs[6] - xs[5]), delta=0.015)

        dy_a = K.eval_idle_hover_contact(
            2, 0.0, 0.040, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.49, 0.10, 0.10,
        )[1]
        dy_b = K.eval_idle_hover_contact(
            2, 0.0, 0.040, 0.740, 0.0, 60, 1.0, 0.010, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.51, 0.10, 0.10,
        )[1]
        self.assertLess(abs(dy_b - dy_a), 5e-4)

        pts = np.array([[0.0, -0.02, 0.722], [0.0, -0.02, 0.724], [0.0, -0.02, 0.730]], dtype=np.float64)
        zones_p = np.zeros((5, 88, 7), dtype=np.float64)
        zones_p[2, 39, :] = [-0.010, 0.010, -0.050, 0.050, 0.720, -0.006, 0.006]
        dz_small = K.smooth_pad_to_key_gap_n(pts, 3, 2, 39, 0.0, zones_p, 0.010, 0.0005, 1.0)[2]
        dz_large = K.smooth_pad_to_key_gap_n(pts, 3, 2, 39, 0.0, zones_p, 0.010, 0.0050, 1.0)[2]
        self.assertGreater(dz_large, dz_small + 1e-4)

        dist = K.seg_seg_dist(0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.002, 0.0, 0.001, 0.002, 0.0)
        self.assertAlmostEqual(dist, 0.002, places=9)

    def test_midi_pedal_and_fidelity_edge_cases(self):
        """Legato pedal union, zero-span damper, DAW CC resets, infer_pedal EOF, and short-audio fidelity."""
        merged = pedal_union([(0.0, 1.0), (1.0, 2.0)], [])
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(float(merged[0, 1]), 1.0, places=9)
        self.assertAlmostEqual(float(merged[1, 0]), 1.0, places=9)

        times = np.linspace(0.0, 1.0, 101)
        self.assertTrue(np.allclose(damper_depth([(0.5, 0.5)], times), 0.0))

        tl_reset = {
            'events': [
                {'track': 0, 'order': 0, 'seconds': 0.0, 'message': {'type': 'control_change', 'channel': 0, 'control': 121, 'value': 0}},
                {'track': 0, 'order': 1, 'seconds': 0.0, 'message': {'type': 'control_change', 'channel': 0, 'control': 66, 'value': 0}},
                {'track': 0, 'order': 2, 'seconds': 0.0, 'message': {'type': 'control_change', 'channel': 0, 'control': 123, 'value': 0}},
            ],
        }
        self.assertEqual(DamperClock(tl_reset).unsupported, [])

        tl_active = {
            'events': [{'track': 0, 'order': 0, 'seconds': 0.5, 'message': {'type': 'control_change', 'channel': 0, 'control': 66, 'value': 127}}],
        }
        self.assertEqual(len(DamperClock(tl_active).unsupported), 1)

        tl_infer = {
            'ticks_per_quarter': 480, 'events': [], 'diagnostics': [],
            'notes': [
                {'pitch': 48, 'start': 0.0, 'end': 1.0, 'start_tick': 0, 'end_tick': 960, 'channel': 0, 'track': 0},
                {'pitch': 43, 'start': 1.5, 'end': 1.52, 'start_tick': 1440, 'end_tick': 1460, 'channel': 0, 'track': 0},
                {'pitch': 60, 'start': 1.6, 'end': None, 'start_tick': 1536, 'end_tick': None, 'channel': 0, 'track': 0},
            ],
        }
        self.assertGreater(infer_pedal(tl_infer), 0)
        cc64 = [e for e in tl_infer['events'] if e['message']['control'] == 64]
        self.assertEqual(cc64[-1]['message']['value'], 0)
        self.assertTrue(all(cc64[i]['seconds'] <= cc64[i + 1]['seconds'] for i in range(len(cc64) - 1)))

        out = fidelity.band_levels(np.zeros((100, 2), dtype=np.float64))
        self.assertEqual(out.shape, (0, len(fidelity.EDGES) - 1))

    def test_planner_hand_model_and_clean_notes(self):
        """Bounds/same-pitch rejection, _awkward_lift tie-breaking, petite vs adult octave auto-roll, and Pass 2b trim."""
        keyboard = {
            str(p): {
                'center_x': (p - 60) * 0.015,
                'bounds_min': [(p - 60) * 0.015 - 0.007, -0.05, 0.70],
                'bounds_max': [(p - 60) * 0.015 + 0.007, 0.05, 0.72],
            }
            for p in range(21, 109)
        }
        envelopes = {h: {str(f): {'low_x': -0.08, 'high_x': 0.08} for f in range(1, 6)} for h in ('L', 'R')}
        radii = {h: {str(f): 0.15 for f in range(1, 6)} for h in ('L', 'R')}
        inst = Instrument(keyboard, envelopes, radii)
        hm = GeometricHandModel(inst)
        for obj in (inst, hm):
            self.assertFalse(obj.pair_feasible('R', 1, 20, 2, 60))
            self.assertFalse(obj.pair_feasible('R', 1, 60, 2, 109))
            self.assertFalse(obj.pair_feasible('R', 1, 60, 2, 60))
            self.assertFalse(obj.pair_feasible('L', 2, 60, 3, 60))

        h_exp = _HeldStub(note=1, finger=2, earliest=0.0)
        h_chp = _HeldStub(note=2, finger=5, earliest=0.0)
        dummy = SimpleNamespace(
            shape_penalty={('R', frozenset([(3, 1), (1, 2), (2, 5)])): 10.0},
            _lift_time=lambda h, touch, margin: touch,
            _lift_cost=lambda h, t: 5.0 if h.note == 1 else 1.0,
        )
        stay, gone, pen = Planner._awkward_lift(dummy, 'R', [h_exp, h_chp], (3,), (1,), touch=1.0)
        self.assertEqual(pen, 0.0)
        self.assertEqual([h.note for h in gone], [2])
        self.assertEqual([h.note for h in stay], [1])

        keys_raw = self._make_standard_keys_raw()
        mps_petite = np.array([
            [0.0,    0.0616, 0.0826, 0.1027, 0.1192],
            [0.0616, 0.0,    0.0360, 0.0709, 0.0874],
            [0.0826, 0.0360, 0.0,    0.0360, 0.0620],
            [0.1027, 0.0709, 0.0360, 0.0,    0.0474],
            [0.1192, 0.0874, 0.0620, 0.0474, 0.0   ],
        ], dtype=np.float64)
        mps_adult = mps_petite * (0.1429 / 0.1192)

        def _nm(nid, pitch, digit, onset, phys_rel, score_end=None):
            return SimpleNamespace(
                id=nid, pitch=pitch, digit=digit, velocity=80,
                onset=onset, touch=onset - 0.035, release=phys_rel,
                pedal_release=phys_rel, earliest_release=phys_rel,
                score_end=phys_rel if score_end is None else score_end,
            )

        notes_2 = {1: _nm(1, 60, 1, 1.00, 1.12), 2: _nm(2, 72, 5, 1.00, 1.12), 3: _nm(3, 64, 3, 1.17, 1.30)}
        pet_out = clean_hand_notes(notes_2, keys_raw, 'R', max_pair_span=mps_petite)
        c4_p, c5_p = next(r for r in pet_out if r['id'] == 1), next(r for r in pet_out if r['id'] == 2)
        self.assertGreater(c4_p['roll_id'], 0)
        self.assertEqual(c4_p['roll_id'], c5_p['roll_id'])
        self.assertGreater(c5_p['start'], c4_p['start'] + 0.020)
        self.assertLess(c4_p['release'], c5_p['touch'])

        ad_out = clean_hand_notes(notes_2, keys_raw, 'R', max_pair_span=mps_adult)
        c4_a, c5_a = next(r for r in ad_out if r['id'] == 1), next(r for r in ad_out if r['id'] == 2)
        self.assertEqual(c4_a['roll_id'], 0)
        self.assertAlmostEqual(c4_a['start'], c5_a['start'], places=9)

        notes_3 = {10: _nm(10, 74, 1, 2.00, 2.15), 11: _nm(11, 82, 4, 2.00, 2.15), 12: _nm(12, 86, 5, 2.00, 2.15), 13: _nm(13, 74, 1, 2.20, 2.35)}
        self.assertGreater(next(r for r in clean_hand_notes(notes_3, keys_raw, 'R', max_pair_span=mps_petite) if r['id'] == 10)['roll_id'], 0)

        out_a = clean_hand_notes({1: _nm(1, 60, 1, 1.00, 1.03, 1.44), 2: _nm(2, 60, 1, 1.44, 1.47, 1.88)}, keys_raw, 'R', max_pair_span=mps_petite)
        n1, n2 = next(r for r in out_a if r['id'] == 1), next(r for r in out_a if r['id'] == 2)
        self.assertLess(n1['release'], n2['touch'])
        self.assertGreater(n1['release'], 1.20)

        out_b = clean_hand_notes({1: _nm(1, 60, 1, 0.10, 0.14, 1.20), 2: _nm(2, 69, 3, 0.55, 0.85, 0.85), 3: _nm(3, 72, 5, 0.55, 0.85, 0.85)}, keys_raw, 'R', max_pair_span=mps_petite)
        nb1, nb2 = next(r for r in out_b if r['id'] == 1), next(r for r in out_b if r['id'] == 2)
        self.assertLess(nb1['release'], nb2['touch'])
        self.assertGreater(nb1['release'], 0.30)

    def test_trajectory_bspline_and_air_arcs(self):
        """Adaptive B-spline short/T=1 knots, non-uniform V2WristPath, fast vs breath air arcs, and sideways metrics."""
        for times, wx in ((np.linspace(0.0, 0.08, 5), np.zeros(5)), (np.array([0.0]), np.array([0.0]))):
            knots, K_ctrl, _ = build_adaptive_bspline(times, wx)
            self.assertGreaterEqual(K_ctrl, 4)
            self.assertTrue(np.all(np.diff(knots) >= -1e-12))
            self.assertTrue(np.all(np.diff(knots[3:-3]) > 0.0))
            sp = BSpline(knots, np.ones(K_ctrl, dtype=np.float64), 3)
            self.assertAlmostEqual(float(sp(0.0)), 1.0, places=9)
            self.assertAlmostEqual(float(sp(knots[-1])), 1.0, places=9)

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
        self.assertEqual(_IntroOutroPath(wp, wp, t_split=0.5).eval_batch(q).shape, (3, 6))

        T_s = 120
        frames = {'times': np.arange(T_s, dtype=np.float64) / 60.0, 'R_values': np.zeros((T_s, 5, 4)), 'L_values': np.zeros((T_s, 5, 4))}
        self.assertEqual(sideways(frames, {}, rate=60)['median_deg'], 0.0)
        times_ref = 10.0 + np.arange(T_s, dtype=np.float64) / 60.0
        frames['R_values'][30, 1, 0] = 25.0
        res_s = sideways(frames, {0: SimpleNamespace(hand='R', digit=2, onset=10.5, release=10.7)}, rate=60, times_ref=times_ref)
        self.assertEqual(res_s['over_15_deg'], 1.0)
        self.assertAlmostEqual(res_s['median_deg'], 25.0, places=1)

        times_a = np.arange(0, 180, dtype=np.float64) / 60.0
        Ta = len(times_a)
        active = np.zeros(Ta, dtype=bool)
        wx_hint = np.full(Ta, np.nan); kx_min = np.full(Ta, np.nan); kx_max = np.full(Ta, np.nan)
        for t0, t1, x in ((0.10, 0.30, -0.20), (0.48, 0.70, 0.05), (1.35, 1.65, 0.30)):
            m = (times_a >= t0) & (times_a <= t1)
            active[m] = True; wx_hint[m] = x; kx_min[m] = x - 0.02; kx_max[m] = x + 0.02
        ct = dict(
            active_any=active, act_pitches=np.full((Ta, 5), -1, dtype=np.int64), w_flat_arr=np.zeros(Ta),
            wx_hint=wx_hint, wy_need=np.zeros(Ta), wy_base_white=0.0, kx_min_f=kx_min, kx_max_f=kx_max,
            roll_hint=np.zeros(Ta), roll_wx_w=np.zeros(Ta), wz_play_nom=0.76, pit_play_nom=17.5, rol_play_nom=5.5,
        )
        geom = SimpleNamespace(neutral_wrist=np.array([0.0, 0.0, 0.76]), side=1.0, white_top_z=0.72, arm=SimpleNamespace(pre_upper_world=np.eye(4)))
        clusters = [
            dict(touch=0.10, start=0.12, release=0.30, is_roll_tail=False, digits={1}, acc=0.80, w_car=0.0, w_sng=0.4, w_bal=0.6, w_oct=0.0, eff_fast=0.0, fast_gate=0.0, is_chord=True),
            dict(touch=0.48, start=0.50, release=0.70, is_roll_tail=False, digits={5}, acc=0.80, w_car=0.0, w_sng=0.4, w_bal=0.6, w_oct=0.0, eff_fast=0.0, fast_gate=0.0, is_chord=True),
            dict(touch=1.35, start=1.38, release=1.65, is_roll_tail=False, digits={5}, acc=0.80, w_car=0.0, w_sng=0.4, w_bal=0.6, w_oct=0.0, eff_fast=0.0, fast_gate=0.0, is_chord=True),
        ]
        air = _plan_air_trajectories(geom, times_a, 1.0 / 60.0, 60.0, ct, clusters, None, 18.0, None, None, 0.0, {})
        fast_max = float(np.max(air['air_dz'][(times_a > 0.30) & (times_a < 0.48)]))
        breath_max = float(np.max(air['air_dz'][(times_a > 0.70) & (times_a < 1.35)]))
        self.assertLessEqual(fast_max, 0.029)
        self.assertGreater(breath_max, fast_max + 0.010)

    def test_torso_eyes_and_blender_compat(self):
        """30 ms chord clustering, 4-tuple neck fallback, Torso no-neck & extreme-register lean parity, Blender 5.3+ props."""
        kb = {str(p): {'center_x': (p - 60) * 0.0235, 'front_y': -0.05, 'back_y': 0.05, 'top_z': 0.72} for p in range(21, 109)}
        notes = {
            0: SimpleNamespace(hand='R', pitch=60, onset=0.00, release=0.20, velocity=80),
            1: SimpleNamespace(hand='R', pitch=64, onset=0.01, release=0.20, velocity=80),
            2: SimpleNamespace(hand='R', pitch=67, onset=0.02, release=0.20, velocity=80),
            3: SimpleNamespace(hand='R', pitch=72, onset=0.30, release=0.50, velocity=80),
            4: SimpleNamespace(hand='R', pitch=60, onset=0.60, release=0.80, velocity=80),
            5: SimpleNamespace(hand='R', pitch=64, onset=0.61, release=0.80, velocity=80),
        }
        evs = _hand_events(notes, SimpleNamespace(data={'keyboard': kb}))
        self.assertEqual(len(evs['R']), 3)
        self.assertTrue(evs['R'][2][-1])

        torso_stub = SimpleNamespace(
            spine=[{'head': np.array([0.0, -0.35, 0.85])}, {'head': np.array([0.0, -0.35, 1.05])}],
            neck={'head': np.array([0.0, -0.35, 1.25])}, height=0.40,
            _cap=lambda t: 1.0, _lean=lambda t, cap, smooth=True: (0.02, 0.03, 0.04, np.array([0.05, 0.0, 0.0])), _sway=lambda t: 0.01,
        )
        mats = _neck_world_transforms(np.array([0.0, 0.5]), torso_stub)
        self.assertEqual(mats.shape, (2, 4, 4))
        self.assertGreater(float(mats[0, 0, 3]), 0.04)

        ref_l = np.eye(4); ref_l[:3, 3] = [-0.14, -0.32, 1.10]
        ref_r = np.eye(4); ref_r[:3, 3] = [+0.14, -0.32, 1.10]
        t_data = {'bone': 'spine_root', 'pivot': [0.0, -0.32, 0.82], 'pre': np.eye(4).tolist(), 'world': np.eye(4).tolist(),
                  'reference': {'L': ref_l.tolist(), 'R': ref_r.tolist()}, 'shoulders': {}}
        arms = {'L': SimpleNamespace(side=-1.0, l1=0.22, l2=0.20, pre_upper_world=ref_l),
                'R': SimpleNamespace(side=+1.0, l1=0.22, l2=0.20, pre_upper_world=ref_r)}
        t_ext = Torso(t_data, arms, calm_still=True)
        t_mid = Torso(t_data, arms, calm_still=True)
        self.assertFalse(t_ext.has_neck)
        evs_ext, evs_mid = [], []
        for k in range(10):
            on = 0.5 + 0.4 * k
            evs_ext += [(on, on + 0.35, 75.0, -1.0, -0.30, 0.68), (on, on + 0.35, 85.0, +1.0, +0.56, 0.96)]
            evs_mid += [(on, on + 0.35, 75.0, -1.0, -0.30, 0.68), (on, on + 0.35, 85.0, +1.0, +0.38, 0.84)]
        t_ext.set_notes([], 0.5, 5.0, None, evs_ext, None)
        t_mid.set_notes([], 0.5, 5.0, None, evs_mid, None)
        ts_b = np.linspace(0.6, 4.4, 15, dtype=np.float64)
        sq_b, pre_b, _, sl_b, _ = t_ext.pose_batch(ts_b)
        _, pre_mid, _, _, _ = t_mid.pose_batch(ts_b)
        self.assertGreater(float(np.max(pre_b['R'][:, 0, 3])), float(np.max(pre_mid['R'][:, 0, 3])) + 0.012)
        for i in (0, 7, 14):
            sp_p, pre_p, _, sl_p = t_ext.pose(float(ts_b[i]))
            np.testing.assert_allclose(sq_b['spine_root'][i], sp_p['spine_root'], atol=1e-6)
            np.testing.assert_allclose(pre_b['R'][i], pre_p['R'], atol=1e-6)
            np.testing.assert_allclose(sl_b[i], sl_p, atol=1e-7)

        pianist_root = Path(__file__).resolve().parents[1]
        lap_src = (pianist_root / 'performer' / 'lap_contact.py').read_text(encoding='utf-8')
        fn = next(n for n in ast.parse(lap_src).body if isinstance(n, ast.FunctionDef) and n.name == 'fit_lap_poses')
        loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for removed in ('hip_l', 'hip_r'):
            self.assertFalse(removed in loaded and removed not in stored)
        self.assertIn("hasattr(strip, 'duration')", (pianist_root / 'performer' / 'blender_main.py').read_text(encoding='utf-8'))
        ba_src = (pianist_root / 'checks' / 'blend_audit.py').read_text(encoding='utf-8')
        self.assertIn("hasattr(s, 'left_handle')", ba_src)
        self.assertIn("hasattr(s, 'left_handle_offset')", ba_src)

    def test_visual_realism_p0_p1_p2_invariants(self):
        """P0 wrist-flare & idle-MCP elimination, P1 slow caress strike kinematics, and P2 reach/corridor bounds."""
        # P0: Wrist deviation / roll / reach_flick invariants
        self.assertLessEqual(cfg.WRIST_YAW_CAP_ULNAR, 7.5)
        self.assertLessEqual(cfg.WRIST_ULNAR_GUARD_DEG, 14.0)
        self.assertLessEqual(cfg.WRIST_ULNAR_HARD_DEG, 22.0)
        self.assertLessEqual(cfg.PLAY_ROLL_OUTWARD_DEG, 19.5)
        self.assertGreaterEqual(MICRO_MIN_DX, 0.11)
        self.assertEqual(float(ORCHID4_FREE[5][0]), 0.0)

        # P0: Idle MCP cascade & biomechanics guard prevent spider-claw hyperextension
        for d in (2, 3, 4, 5):
            self.assertLessEqual(float(cfg.SHAPE_IDLE_CASCADE[d][1]), -4.5)
            self.assertLessEqual(float(cfg.SHAPE_IDLE_OPEN[d][1]), -4.5)
        res_idl = bio.eval_digit_arch_walls(2, 0.0, 3.0, 28.0, 19.0, 0.0, -6.5, 28.0, 19.0, 0.0, 0.0, 0.0, 1.0, 1.0)
        self.assertGreater(res_idl[10], 0.0)  # rm > 0 at q1=+3.0 deg (above +1.5 deg idle guard)

        # P1: Slow-passage hover suppression & caress wrist sink / PIP curl / zero pre-touch yaw flare
        keys_raw = self._make_standard_keys_raw()
        times = np.arange(0, 180, dtype=np.float64) / 60.0
        T = len(times)
        n_slow = [dict(id=1, pitch=64, digit=3, velocity=72, touch=0.95, start=1.00, release=1.55)]
        n_fast = [dict(id=1, pitch=60, digit=3, velocity=72, touch=0.72, start=0.75, release=0.80),
                  dict(id=2, pitch=64, digit=3, velocity=72, touch=0.96, start=1.00, release=1.10)]
        air_h = dict(leap_mask=np.zeros(T), leap_u=np.zeros(T), leap_dx=np.zeros(T), lap_arc_w=np.zeros(T))
        act_h_s = np.full((T, 5), -1, dtype=np.int64); act_h_s[(times >= 0.95) & (times <= 1.55), 2] = 64
        act_h_f = np.full((T, 5), -1, dtype=np.int64); act_h_f[(times >= 0.72) & (times <= 0.80), 2] = 60; act_h_f[(times >= 0.96) & (times <= 1.10), 2] = 64
        _, _, hh_slow = _build_hover_tracks({0: [], 1: [], 2: n_slow, 3: [], 4: []}, times, act_h_s, keys_raw, air_h, 'R', None, lambda v: 0.5)
        _, _, hh_fast = _build_hover_tracks({0: [], 1: [], 2: n_fast, 3: [], 4: []}, times, act_h_f, keys_raw, air_h, 'R', None, lambda v: 0.5)
        self.assertLess(float(np.max(hh_slow[(times >= 0.70) & (times < 0.94), 2])), 0.006)
        self.assertGreater(float(np.max(hh_fast[(times > 0.82) & (times < 0.96), 2])), float(np.max(hh_slow[(times >= 0.70) & (times < 0.94), 2])))

        n_slow_phrase = [
            dict(id=0, pitch=62, digit=2, velocity=70, touch=0.20, start=0.25, release=0.45),
            dict(id=1, pitch=64, digit=3, velocity=72, touch=0.95, start=1.00, release=1.55),
            dict(id=2, pitch=65, digit=4, velocity=70, touch=2.15, start=2.20, release=2.60),
        ]
        act_p = np.full((T, 5), -1, dtype=np.int64)
        act_m = ((times >= 0.20) & (times <= 0.45)) | ((times >= 0.95) & (times <= 1.55)) | ((times >= 2.15) & (times <= 2.60))
        act_p[(times >= 0.20) & (times <= 0.45), 1] = 62
        act_p[(times >= 0.95) & (times <= 1.55), 2] = 64
        act_p[(times >= 2.15) & (times <= 2.60), 3] = 65
        act_d = np.zeros((T, 5), dtype=np.float64)
        act_d[(times >= 0.25) & (times <= 0.42), 1] = 0.0095
        act_d[(times >= 1.00) & (times <= 1.50), 2] = 0.0095
        act_d[(times >= 2.20) & (times <= 2.55), 3] = 0.0095
        ct = dict(
            act_pitches=act_p, act_bin_p=(act_p >= 21).astype(np.float64), u_a_all=(act_p >= 21).astype(np.float64),
            active_any=act_m, w_flat_arr=np.zeros(T), pit_play_nom=17.5,
            act_depths=act_d,
            act_is_blk=np.zeros((T, 5)), act_is_wht=(act_p >= 21).astype(np.float64),
        )
        air = dict(
            w_pref=np.tile(np.array([0.0, -0.05, 0.76, 0.0, 17.5, 5.5]), (T, 1)),
            wx_fill=np.zeros(T), air_dz=np.zeros(T), air_dp=np.zeros(T), leap_w=np.zeros(T),
            preshape_w=np.zeros((T, 5)), lap_blend=np.zeros(T), lap_arc_w=np.zeros(T), rest_moving=np.zeros(T, dtype=bool),
            leap_boost_x=np.ones(T), leap_boost_z=np.ones(T), leap_boost_p=np.ones(T),
            air_drape=np.zeros(T),
        )
        clusters = [
            dict(
                touch=0.20, start=0.25, release=0.45, is_roll_tail=False, sz=1, digits={2}, pitches={62},
                loud=0.45, is_chord=False, ioi_loc=0.75, acc=0.10, w_car=0.30, w_sng=0.45,
                w_bal=0.0, w_flw=0.0, w_oct=0.0, allow_fast_acc=False, fast_gate=0.0, eff_fast=0.0, dip_keep=1.0,
            ),
            dict(
                touch=0.95, start=1.00, release=1.55, is_roll_tail=False, sz=1, digits={3}, pitches={64},
                loud=0.48, is_chord=False, ioi_loc=0.65, acc=0.10, w_car=0.30, w_sng=0.45,
                w_bal=0.0, w_flw=0.0, w_oct=0.0, allow_fast_acc=False, fast_gate=0.0, eff_fast=0.0, dip_keep=1.0,
            ),
            dict(
                touch=2.15, start=2.20, release=2.60, is_roll_tail=False, sz=1, digits={4}, pitches={65},
                loud=0.45, is_chord=False, ioi_loc=0.75, acc=0.10, w_car=0.30, w_sng=0.45,
                w_bal=0.0, w_flw=0.0, w_oct=0.0, allow_fast_acc=False, fast_gate=0.0, eff_fast=0.0, dip_keep=1.0,
            ),
        ]
        qr = [QuickReach(hand='R', note_id=1, digit=5, tier=1, strength=0.8, onset=1.00, touch=0.95, release=1.15, key_x=0.45, home_x=0.10, out_dx=0.35, extreme=True, chord_size=1)]
        ov = _apply_expression_overlay(
            n_slow_phrase, clusters, times, 1.0 / 60.0, 60.0, 1.0, 'R', ct, air,
            np.zeros((T, 5)), hh_slow, None, None, qr, None, {},
        )
        # Pre-touch yaw_bias must not flare outward before touch
        self.assertLess(float(np.max(np.abs(ov['yaw_bias'][times < 0.95]))), 0.5)
        # Slow lyrical sink lowers wrist Z and cushions pitch during touch->bottom
        k_pre, k_bot = int(round(0.92 * 60)), int(round(1.06 * 60))
        self.assertLess(float(ov['w_pref'][k_bot, 2] - ov['w_pref'][k_pre, 2]), -0.0025)
        self.assertGreater(float(ov['w_pref'][k_bot, 4] - ov['w_pref'][k_pre, 4]), 1.2)
        self.assertGreater(float(ov['q_pref'][k_bot, 2, 2] - ov['q_pref'][int(round(0.84 * 60)), 2, 2]), 2.5)

        # P2: Arm-reach guard, pitch floor, pad clearance, and petite-arm elbow angle bound
        self.assertLess(cfg.ARM_REACH_SOFT_RATIO, cfg.ARM_REACH_HARD_RATIO)
        self.assertLessEqual(cfg.ARM_REACH_HARD_RATIO, 0.968)
        self.assertGreaterEqual(cfg.ARM_REACH_HARD_K, 40000.0)
        self.assertLessEqual(cfg.PLAY_PITCH_FLOOR_DEG, 11.5)
        self.assertGreaterEqual(cfg.PLAY_PAD_CLEARANCE_M, 0.015)
        l1, l2 = 0.2220, 0.1892
        d_cap = 0.978 * (l1 + l2)
        ang_cap = math.degrees(math.acos(max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - d_cap * d_cap) / (2.0 * l1 * l2)))))
        self.assertLess(ang_cap, 158.0)

    def test_motion_quality_audit_and_verdict(self):
        """Key-bottom clamp, forearm/hand penetration detection, elbow snap detection, and PASS/FAIL verdict."""
        times = np.arange(0, 180, dtype=np.float64) / 60.0
        kd_col = np.zeros_like(times)
        kd_col[(times >= 0.96) & (times <= 1.06)] = 0.0092
        kd_col[(times > 1.06) & (times < 1.15)] = 0.0020
        kd_col[(times >= 1.16) & (times <= 1.30)] = 0.0096
        k_hit, stag_ms = _find_actual_key_bottom_frame(kd_col, times, 1.00, t_next_same_pitch=1.175)
        self.assertLess(float(times[k_hit]), 1.10)
        self.assertLess(stag_ms, 50.0)

        dt = 1.0 / 60.0
        fa = np.full(120, 0.05, dtype=np.float64)
        fa[20:30] = -0.056
        ep = _find_negative_episodes(fa, dt, threshold_m=0.0)
        self.assertEqual(ep['frames'], 10)
        self.assertAlmostEqual(ep['worst_mm'], -56.0, places=1)

        T = 60
        t_el = np.arange(T, dtype=np.float64) * dt
        sh = np.zeros((T, 3), dtype=np.float64)
        el = np.tile(np.array([0.0, 0.22, 0.0]), (T, 1))
        w = np.tile(np.array([0.0, 0.22 + 0.19 * np.cos(np.radians(60.0)), 0.19 * np.sin(np.radians(60.0))]), (T, 1))
        w[30] = np.array([0.0, 0.22 + 0.19 * np.cos(np.radians(1.0)), 0.19 * np.sin(np.radians(1.0))])

        class _NpzStub(dict):
            @property
            def files(self):
                return list(self.keys())

        m_npz = _NpzStub(L_wrist=np.column_stack([w, np.zeros((T, 2))]), L_arm_world=np.stack([sh, el], axis=1))
        kin = _compute_elbow_kinematics(m_npz, None, None, t_el, dt, 0.0, 'L')
        self.assertGreaterEqual(kin['frames_ge_177'], 1)
        self.assertGreater(kin['vel_max_deg_s'], 500.0)

        bad_res = dict(
            collisions=dict(forearms=ep, hands=dict(frames=4, worst_mm=-12.4, episodes=[]),
                            arm_ik=dict(L=dict(arm_ok_false_frames=2), R=dict(arm_ok_false_frames=0))),
            hands=dict(L=dict(n_notes=20, elbow=kin, sloppy=dict(wrong_key_pct=1.0, heavy_pen_pct=1.0),
                              sideways_press=dict(solo_long_count=20, solo_skewed_count=4, solo_skewed_pct=20.0, all_long_count=30, all_severe_skew_count=3, all_severe_skew_pct=10.0)),
                       R=dict(n_notes=20, elbow=dict(frames_ge_177=0, vel_max_deg_s=180.0), sloppy=dict(wrong_key_pct=0.0, heavy_pen_pct=0.0))),
        )
        v_bad = evaluate_verdict(bad_res)
        self.assertEqual(v_bad['verdict'], 'FAIL')
        self.assertTrue(any('forearms_gap<0' in b for b in v_bad['breaches']))
        self.assertTrue(any('L_elbow_vel_max>500deg/s' in b for b in v_bad['breaches']))
        self.assertTrue(any('L_solo_skewed_press>8%' in b for b in v_bad['breaches']))
        self.assertTrue(any('L_severe_skewed_press>5%' in b for b in v_bad['breaches']))

        good_res = dict(
            collisions=dict(forearms=dict(frames=0, worst_mm=20.0, episodes=[]), hands=dict(frames=0, worst_mm=15.0, episodes=[]),
                            arm_ik=dict(L=dict(arm_ok_false_frames=0), R=dict(arm_ok_false_frames=0))),
            hands=dict(L=dict(n_notes=20, elbow=dict(frames_ge_177=0, vel_max_deg_s=240.0), sloppy=dict(wrong_key_pct=1.2, heavy_pen_pct=1.0),
                              sideways_press=dict(solo_long_count=20, solo_skewed_count=1, solo_skewed_pct=5.0, all_long_count=30, all_severe_skew_count=1, all_severe_skew_pct=3.3)),
                       R=dict(n_notes=20, elbow=dict(frames_ge_177=0, vel_max_deg_s=210.0), sloppy=dict(wrong_key_pct=0.5, heavy_pen_pct=0.5))),
        )
        self.assertEqual(evaluate_verdict(good_res)['verdict'], 'PASS')


if __name__ == '__main__':
    unittest.main()
