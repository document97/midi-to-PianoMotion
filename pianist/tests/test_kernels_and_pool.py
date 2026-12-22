"""Unit tests for core Numba kernels (`livelier_faster_rewrite/kernels.py`), shared pool (`nb_pool.py`), and schedules."""
import unittest
import warnings

import numpy as np
from numba import njit

from performer import contacts, nb_pool
from performer.livelier_faster_rewrite import kernels, schedule


@njit(cache=True, nogil=True)
def _add_chunk_nb(i0, i1, src, dst, scale):
    for i in range(i0, i1):
        dst[i] = src[i] * scale + 1.0


@njit(cache=True, nogil=True)
def _indexed_chunk_nb(c_idx, i0, i1, src, dst, acc):
    s = 0.0
    for i in range(i0, i1):
        v = src[i] * 2.0
        dst[i] = v
        s += v
    acc[c_idx] = s


class TestKernelsAndPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('error', category=Warning, module='numba')

    def test_palm_rot3_orthonormal(self):
        rng = np.random.default_rng(11)
        for _ in range(30):
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            fwd = rng.normal(size=3)
            fwd -= np.dot(fwd, ax) * ax
            fwd /= np.linalg.norm(fwd)
            R = kernels.palm_rot3(
                float(rng.uniform(-45.0, 45.0)),
                float(rng.uniform(-35.0, 35.0)),
                float(rng.uniform(-35.0, 35.0)),
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                ax, fwd,
                np.ones(3, dtype=np.float64),
            )
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)

    def test_chol_4x4_exact_solve(self):
        rng = np.random.default_rng(22)
        for _ in range(25):
            M = rng.normal(size=(4, 4))
            H = M.T @ M + 0.25 * np.eye(4)
            g = rng.normal(size=4)
            L = np.zeros((4, 4), dtype=np.float64)
            ok = kernels.chol_4x4_factor(H, L)
            self.assertTrue(ok)
            x = np.zeros(4, dtype=np.float64)
            kernels.chol_4x4_solve_vec(L, g, x)
            x_ref = np.linalg.solve(H, g)
            np.testing.assert_allclose(x, x_ref, atol=1e-11)

        # Non-PD matrix returns False cleanly
        H_bad = np.diag([1.0, -0.5, 1.0, 1.0])
        L_bad = np.zeros((4, 4), dtype=np.float64)
        self.assertFalse(kernels.chol_4x4_factor(H_bad, L_bad))

    def test_seg_seg_dist_parity_with_contacts(self):
        rng = np.random.default_rng(33)
        n = 120
        p0 = rng.uniform(-0.2, 0.2, size=(n, 3))
        p1 = p0 + rng.uniform(-0.1, 0.1, size=(n, 3))
        q0 = rng.uniform(-0.2, 0.2, size=(n, 3))
        q1 = q0 + rng.uniform(-0.1, 0.1, size=(n, 3))
        # Include degenerate zero-length, parallel, and touching segments
        p1[0] = p0[0]
        q1[1] = q0[1]
        p1[2] = p0[2] + np.array([0.05, 0.0, 0.0])
        q0[2] = p0[2] + np.array([0.02, 0.01, 0.0])
        q1[2] = q0[2] + np.array([0.05, 0.0, 0.0])
        q0[3] = 0.5 * (p0[3] + p1[3])

        ref = contacts.segment_distances(p0, p1, q0, q1)
        got = np.array([
            kernels.seg_seg_dist(
                p0[i, 0], p0[i, 1], p0[i, 2], p1[i, 0], p1[i, 1], p1[i, 2],
                q0[i, 0], q0[i, 1], q0[i, 2], q1[i, 0], q1[i, 1], q1[i, 2],
            )
            for i in range(n)
        ])
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_boltzmann_pad_contact_bounds(self):
        pts = np.array([[0.0, 0.0, 0.02], [0.004, 0.002, 0.005], [0.008, -0.002, 0.012]], dtype=np.float64)
        cx, cy, cz, zmin = kernels.boltzmann_pad_contact_n(pts, 3, 0.002)
        self.assertAlmostEqual(zmin, 0.005, places=12)
        self.assertGreaterEqual(cz, zmin)
        self.assertLessEqual(cz, 0.02)
        self.assertGreaterEqual(cx, 0.0)
        self.assertLessEqual(cx, 0.008)

    def test_nb_pool_dispatch_and_nesting_deadlock_free(self):
        src = np.linspace(0.0, 10.0, 4096, dtype=np.float64)
        dst = np.empty_like(src)
        nb_pool.dispatch_chunks(_add_chunk_nb, len(src), src, dst, 3.5, min_per_chunk=64)
        np.testing.assert_allclose(dst, src * 3.5 + 1.0, atol=1e-12)

        # Indexed chunk reduction
        dst2 = np.empty_like(src)
        acc = np.zeros(32, dtype=np.float64)
        n_chunks = nb_pool.dispatch_indexed_chunks(_indexed_chunk_nb, len(src), src, dst2, acc, min_per_chunk=128)
        self.assertGreaterEqual(n_chunks, 1)
        np.testing.assert_allclose(dst2, src * 2.0, atol=1e-12)
        self.assertAlmostEqual(float(acc[:n_chunks].sum()), float(dst2.sum()), places=9)

        # Outer pool calling leaf dispatch concurrently must never deadlock
        def outer_job(scale):
            out = np.empty_like(src)
            nb_pool.dispatch_chunks(_add_chunk_nb, len(src), src, out, scale, min_per_chunk=64)
            return out

        outer = nb_pool.get_outer_pool()
        futs = [outer.submit(outer_job, float(k + 1)) for k in range(4)]
        for k, f in enumerate(futs):
            np.testing.assert_allclose(f.result(timeout=10.0), src * float(k + 1) + 1.0, atol=1e-12)

    def test_schedule_bspline_and_key_depths(self):
        times = np.arange(0.0, 4.0, 1.0 / 30.0, dtype=np.float64)
        wx = 0.08 * np.sin(2.0 * np.pi * times / 1.5)
        knots, K, _ = schedule.build_adaptive_bspline(times, wx)
        b_start, b_vals = schedule.eval_bspline_support(knots, K, times - times[0])
        # Cubic B-spline partition of unity on every sample frame
        np.testing.assert_allclose(b_vals.sum(axis=1), 1.0, atol=1e-12)
        # Constant control curve reproduces constant identically
        C = np.full((K, 3), 2.75, dtype=np.float64)
        curve = schedule.eval_bspline_curve(b_start, b_vals, C)
        np.testing.assert_allclose(curve, 2.75, atol=1e-12)

        # Key depth array stays bounded within [0, KEY_TRAVEL]
        cleaned = {
            'R': [dict(pitch=60, touch=0.2, start=0.25, release=0.8, finger=1, velocity=80)],
            'L': [],
        }
        kd = schedule.build_key_depths_128(times, cleaned)
        self.assertEqual(kd.shape, (len(times), 128))
        self.assertGreater(float(kd[:, 60].max()), 0.005)
        self.assertEqual(float(kd[:, 61].max()), 0.0)

    def test_hf_clearance_penetration_smooth_horizontal_gradient(self):
        # Synthetic 10x10 mm grid: left half white key (z=0.750, p=60), right half black key (z=0.762, p=61)
        hf_top = np.full((10, 10), 0.750, dtype=np.float64)
        hf_top[5:, :] = 0.762
        hf_bottom = np.full((10, 10), 0.730, dtype=np.float64)
        hf_pitch = np.full((10, 10), 60, dtype=np.int16)
        hf_pitch[5:, :] = 61
        hf_origin = np.array([0.0, 0.0], dtype=np.float64)
        kd = np.zeros(128, dtype=np.float64)
        # Point straddling cell boundary x=0.005 m at height z=0.756 m (inside black key height, clear of white key)
        pts0 = np.array([[0.0050, 0.0050, 0.756]], dtype=np.float64)
        pts1 = np.array([[0.0052, 0.0050, 0.756]], dtype=np.float64)
        h0, _ = kernels.hf_clearance_penetration_smooth_n(pts0, 1, -1, kd, hf_top, hf_bottom, hf_pitch, hf_origin, 0.770)
        h1, _ = kernels.hf_clearance_penetration_smooth_n(pts1, 1, -1, kd, hf_top, hf_bottom, hf_pitch, hf_origin, 0.770)
        # Smooth bilinear transition must yield a clean positive horizontal gradient into the black key
        self.assertGreater(h1, h0)
        self.assertAlmostEqual((h1 - h0) / 0.0002, 6.0, places=5)
        # Shifted variant must match exact unshifted evaluation
        idx = np.array([0], dtype=np.int64)
        hs, _ = kernels.hf_clearance_penetration_smooth_shift_n(
            pts0, idx, 1, 0.0002, 0.0, 0.0, -1, kd, hf_top, hf_bottom, hf_pitch, hf_origin, 0.770,
        )
        self.assertAlmostEqual(hs, h1, places=12)

    def test_clean_hand_notes_rolls_overspan_chords(self):
        from types import SimpleNamespace
        # Synthetic 88-key table (13.7 mm per semitone -> 12 semitones octave = 164.4 mm)
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = idx * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]

        def make_chord():
            # Left-hand 4-note octave chord: G3(55,d5), Bb3(58,d4), D4(62,d2), G4(67,d1)
            return {
                1: SimpleNamespace(id=1, pitch=55, digit=5, velocity=80, onset=1.0, touch=0.97, release=2.0, pedal_release=2.0, earliest_release=1.03, score_end=2.0),
                2: SimpleNamespace(id=2, pitch=58, digit=4, velocity=80, onset=1.0, touch=0.97, release=2.0, pedal_release=2.0, earliest_release=1.03, score_end=2.0),
                3: SimpleNamespace(id=3, pitch=62, digit=2, velocity=80, onset=1.0, touch=0.97, release=2.0, pedal_release=2.0, earliest_release=1.03, score_end=2.0),
                4: SimpleNamespace(id=4, pitch=67, digit=1, velocity=80, onset=1.0, touch=0.97, release=2.0, pedal_release=2.0, earliest_release=1.03, score_end=2.0),
            }

        # Adult hand (1-5 span 165 mm + 18 mm = 183 mm >= 164.4 mm): stays unrolled
        adult_span = np.full((5, 5), 0.165, dtype=np.float64)
        np.fill_diagonal(adult_span, 0.0)
        res_adult = schedule.clean_hand_notes(make_chord(), keys_raw, 'L', max_pair_span=adult_span)
        self.assertEqual({round(r['start'], 4) for r in res_adult}, {1.0})

        # Small hand (1-5 span 120.8 mm): rolls into feasible sub-grips with zero impossible overlap
        small_span = np.array([
            [0.0, 0.063, 0.084, 0.104, 0.121],
            [0.063, 0.0, 0.052, 0.072, 0.089],
            [0.084, 0.052, 0.0, 0.052, 0.068],
            [0.104, 0.072, 0.052, 0.0, 0.049],
            [0.121, 0.089, 0.068, 0.049, 0.0],
        ], dtype=np.float64)
        res_small = schedule.clean_hand_notes(make_chord(), keys_raw, 'L', max_pair_span=small_span)
        starts = [r['start'] for r in res_small]
        self.assertGreater(max(starts) - min(starts), 0.03)
        by_p = {r['pitch']: r for r in res_small}
        # Bass G3 must release before top G4 touches so 121 mm hand never stretches 164.4 mm simultaneously
        self.assertLess(by_p[55]['release'], by_p[67]['touch'])
        self.assertIsNotNone(by_p[67]['roll_group_keys'])
        self.assertEqual(len(by_p[67]['roll_group_keys']), 4)

        # Rig-calibrated 2-note octave (164.4 mm) and fast 3-note octave chord:
        # adult hand keeps them unrolled; petite 121 mm hand auto-rolls cleanly without impossible overlap
        oct2 = {
            1: SimpleNamespace(id=1, pitch=55, digit=5, velocity=80, onset=1.0, touch=0.97, release=1.4, pedal_release=1.4, earliest_release=1.03, score_end=1.4),
            2: SimpleNamespace(id=2, pitch=67, digit=1, velocity=80, onset=1.0, touch=0.97, release=1.4, pedal_release=1.4, earliest_release=1.03, score_end=1.4),
        }
        res_oct2_adult = schedule.clean_hand_notes(oct2, keys_raw, 'L', max_pair_span=adult_span)
        self.assertEqual({round(r['start'], 4) for r in res_oct2_adult}, {1.0})
        self.assertTrue(all(r['roll_group_keys'] is None for r in res_oct2_adult))

        res_oct2_small = schedule.clean_hand_notes(oct2, keys_raw, 'L', max_pair_span=small_span)
        self.assertGreater(max(r['start'] for r in res_oct2_small) - min(r['start'] for r in res_oct2_small), 0.02)
        by_p2 = {r['pitch']: r for r in res_oct2_small}
        self.assertLess(by_p2[55]['release'], by_p2[67]['touch'])

        oct3 = {
            1: SimpleNamespace(id=1, pitch=87, digit=1, velocity=80, onset=1.0, touch=0.97, release=1.2, pedal_release=1.2, earliest_release=1.03, score_end=1.2),
            2: SimpleNamespace(id=2, pitch=96, digit=4, velocity=80, onset=1.0, touch=0.97, release=1.2, pedal_release=1.2, earliest_release=1.03, score_end=1.2),
            3: SimpleNamespace(id=3, pitch=99, digit=5, velocity=80, onset=1.0, touch=0.97, release=1.2, pedal_release=1.2, earliest_release=1.03, score_end=1.2),
        }
        res_oct3_adult = schedule.clean_hand_notes(oct3, keys_raw, 'R', max_pair_span=adult_span)
        self.assertEqual({round(r['start'], 4) for r in res_oct3_adult}, {1.0})
        res_oct3_small = schedule.clean_hand_notes(oct3, keys_raw, 'R', max_pair_span=small_span)
        self.assertGreater(max(r['start'] for r in res_oct3_small) - min(r['start'] for r in res_oct3_small), 0.02)

        # Impossible 2-note 10th (219.2 mm) still rolls cleanly on a small hand
        tenth2 = {
            1: SimpleNamespace(id=1, pitch=55, digit=5, velocity=80, onset=1.0, touch=0.97, release=1.5, pedal_release=1.5, earliest_release=1.03, score_end=1.5),
            2: SimpleNamespace(id=2, pitch=71, digit=1, velocity=80, onset=1.0, touch=0.97, release=1.5, pedal_release=1.5, earliest_release=1.03, score_end=1.5),
        }
        res_tenth = schedule.clean_hand_notes(tenth2, keys_raw, 'L', max_pair_span=small_span)
        self.assertGreater(max(r['start'] for r in res_tenth) - min(r['start'] for r in res_tenth), 0.03)

    def test_reach_flick_suppresses_sustained_outer_ostinato(self):
        from types import SimpleNamespace
        from performer.reach_flick import detect_quick_reaches

        class _FakeRegions:
            def centre(self, pitch):
                return np.array([(pitch - 60) * 0.0137, 0.0, 0.75], dtype=float)

        solvers = {'L': SimpleNamespace(regions=_FakeRegions()), 'R': SimpleNamespace(regions=_FakeRegions())}
        arm = SimpleNamespace(l1=0.25, l2=0.25)
        rig = SimpleNamespace(
            data={},
            neutral_wrist={'L': np.array([-0.18, 0.0, 0.78]), 'R': np.array([0.18, 0.0, 0.78])},
            arms={'L': arm, 'R': arm},
        )

        # Sustained treble ostinato (pitches 90..99, x = +0.41..+0.53 m) must emit 0 quick-reach flicks
        ost_notes = {}
        for k in range(8):
            t = 1.0 + k * 0.26
            p = 99 if (k % 2 == 0) else 91
            ost_notes[k] = SimpleNamespace(id=k, hand='R', pitch=p, digit=5 if p == 99 else 2, onset=t, touch=t - 0.03, release=t + 0.16)
        ev_ost = detect_quick_reaches(ost_notes, solvers, rig)
        self.assertEqual(len(ev_ost['R']), 0)

        # Isolated quick leap from C4 (pitch=60, x=0.0) out to C7 (pitch=96, x=+0.49 m) and back emits 1 Tier-1 flick
        leap_notes = {
            1: SimpleNamespace(id=1, hand='R', pitch=60, digit=1, onset=1.0, touch=0.97, release=1.20),
            2: SimpleNamespace(id=2, hand='R', pitch=64, digit=3, onset=1.35, touch=1.32, release=1.55),
            3: SimpleNamespace(id=3, hand='R', pitch=96, digit=5, onset=1.80, touch=1.77, release=1.98),
            4: SimpleNamespace(id=4, hand='R', pitch=64, digit=3, onset=2.25, touch=2.22, release=2.50),
        }
        ev_leap = detect_quick_reaches(leap_notes, solvers, rig)
        self.assertEqual(len(ev_leap['R']), 1)
        self.assertEqual(ev_leap['R'][0].tier, 1)
        self.assertEqual(ev_leap['R'][0].note_id, 3)

    def test_clean_hand_notes_pedal_arpeggio_release(self):
        from types import SimpleNamespace
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = idx * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]

        # 4-note broken arpeggio sustained by damper pedal (score_end=2.5, ped_rel=onset+0.05)
        ped_arp = {
            1: SimpleNamespace(id=1, pitch=60, digit=1, velocity=76, onset=0.20, touch=0.17, release=0.35, pedal_release=0.25, earliest_release=0.25, score_end=2.50),
            2: SimpleNamespace(id=2, pitch=64, digit=2, velocity=76, onset=0.40, touch=0.37, release=0.55, pedal_release=0.45, earliest_release=0.45, score_end=2.50),
            3: SimpleNamespace(id=3, pitch=67, digit=3, velocity=76, onset=0.60, touch=0.57, release=0.75, pedal_release=0.65, earliest_release=0.65, score_end=2.50),
            4: SimpleNamespace(id=4, pitch=72, digit=5, velocity=80, onset=0.80, touch=0.77, release=1.20, pedal_release=0.85, earliest_release=0.85, score_end=2.50),
        }
        res_ped = schedule.clean_hand_notes(ped_arp, keys_raw, 'R')
        by_id = {r['id']: r for r in res_ped}
        # Earlier arpeggio notes must NOT stay glued all the way to score_end=2.50 under pedal
        self.assertLess(by_id[1]['release'], 0.70)
        self.assertLess(by_id[2]['release'], 0.90)
        # Final note has no subsequent note so it holds cleanly to score_end
        self.assertAlmostEqual(by_id[4]['release'], 2.50, places=3)

        # Without damper pedal (pedal_release == score_end == 2.50), notes must NOT be cut early
        dry_arp = {
            1: SimpleNamespace(id=1, pitch=60, digit=1, velocity=76, onset=0.20, touch=0.17, release=2.50, pedal_release=2.50, earliest_release=0.25, score_end=2.50),
            2: SimpleNamespace(id=2, pitch=64, digit=2, velocity=76, onset=0.40, touch=0.37, release=2.50, pedal_release=2.50, earliest_release=0.45, score_end=2.50),
        }
        res_dry = schedule.clean_hand_notes(dry_arp, keys_raw, 'R')
        self.assertAlmostEqual(res_dry[0]['release'], 2.50, places=3)

    def test_cartesian_elbow_smooth_monotonic_across_shoulder(self):
        from performer import elbows, elbows_fast
        from performer.arm import closest_elbow_angle
        # Simulate a +280 mm rightward left-hand leap sweeping right across the left shoulder
        grid = np.arange(0.0, 1.5, 0.05, dtype=np.float64)
        n = len(grid)
        l1, l2, side = 0.25, 0.24, -1.0
        S = np.tile(np.array([-0.14, -0.35, 1.00], dtype=np.float64), (n, 1))
        u = np.clip((grid - 0.40) / 0.45, 0.0, 1.0)
        s_q = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        wx = -0.31 + 0.28 * s_q
        wz = 0.76 + 0.025 * np.sin(np.pi * u) ** 2
        W = np.stack([wx, np.full(n, -0.10), wz], axis=1)
        phi_raw = np.array([closest_elbow_angle(S[k], W[k], l1, l2, side) for k in range(n)], dtype=np.float64)
        phi_cart = elbows._cartesian_smooth_target(S, W, phi_raw, l1, l2, side, 0.05, 0.14)
        E_cart, ok = elbows_fast.elbow_pos_batch(S, W, phi_cart, l1, l2, side, allow_parallel=False)
        self.assertTrue(np.all(ok))
        # World-space elbow X must stay monotonic rightward (zero mid-flight backward bulge > 0.5 mm)
        leap_sel = (grid >= 0.40) & (grid <= 0.85)
        ex_leap = E_cart[leap_sel, 0]
        max_back_mm = float(np.max(np.maximum.accumulate(ex_leap) - ex_leap)) * 1000.0
        self.assertLess(max_back_mm, 0.5)

    def test_hover_suppresses_rebound_during_lateral_leap(self):
        # Verify Layer-2 _build_hover_tracks disables old-key rebound hover when leaping >= 32 mm
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        times = np.arange(0.0, 1.2, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        act_p = np.full((T, 5), -1, dtype=np.int64)
        act_p[times <= 0.30, 0] = 51
        act_p[times >= 0.75, 2] = 58
        by_digit = {
            0: [dict(pitch=51, touch=0.0, start=0.02, release=0.30, velocity=78)],
            1: [],
            2: [dict(pitch=58, touch=0.75, start=0.78, release=1.15, velocity=78)],
            3: [],
            4: [],
        }
        gap = (times > 0.30) & (times < 0.75)
        u_arr = np.where(gap, np.clip((times - 0.30) / 0.45, 0.0, 1.0), 0.0)
        air = dict(
            leap_mask=gap.astype(np.float64),
            leap_u=u_arr,
            leap_dx=np.where(gap, 0.135, 0.0),
            lap_arc_w=np.zeros(T, dtype=np.float64),
        )
        hp, hw, _ = schedule._build_hover_tracks(by_digit, times, act_p, keys_raw, air, 'L', None, lambda v: 0.5)
        # Released thumb d1 must have ZERO rebound hover pulling back over key 51 during the leap
        self.assertTrue(np.all(hw[gap, 0] == 0.0))
        # Target finger d3 must stay quiet during early takeoff (u < 0.35) and converge cleanly before landing (u > 0.80)
        self.assertTrue(np.all(hw[gap & (u_arr < 0.35), 2] == 0.0))
        self.assertGreater(float(hw[gap & (u_arr > 0.85), 2].max()), 0.5)

    def test_black_thumb_white_middle_rolled_and_bass_preserved(self):
        from types import SimpleNamespace
        # Exact AMA Frame 693 geometry: Eb3(51,d5,B) + G3(55,d3,W) + Bb3(58,d2,B) + Eb4(63,d1,B)
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = idx * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        small_span = np.array([
            [0.0, 0.063, 0.084, 0.104, 0.121],
            [0.063, 0.0, 0.052, 0.072, 0.089],
            [0.084, 0.052, 0.0, 0.052, 0.068],
            [0.104, 0.072, 0.052, 0.0, 0.049],
            [0.121, 0.089, 0.068, 0.049, 0.0],
        ], dtype=np.float64)
        chord = {
            1: SimpleNamespace(id=1, pitch=51, digit=5, velocity=80, onset=1.0, touch=0.97, release=4.0, pedal_release=1.08, earliest_release=1.05, score_end=4.0),
            2: SimpleNamespace(id=2, pitch=55, digit=3, velocity=80, onset=1.0, touch=0.97, release=4.0, pedal_release=1.08, earliest_release=1.05, score_end=4.0),
            3: SimpleNamespace(id=3, pitch=58, digit=2, velocity=80, onset=1.0, touch=0.97, release=4.0, pedal_release=1.08, earliest_release=1.05, score_end=4.0),
            4: SimpleNamespace(id=4, pitch=63, digit=1, velocity=80, onset=1.0, touch=0.97, release=4.0, pedal_release=1.08, earliest_release=1.05, score_end=4.0),
        }
        res = schedule.clean_hand_notes(chord, keys_raw, 'L', max_pair_span=small_span)
        by_p = {r['pitch']: r for r in res}
        # White middle finger G3 (d3) must release before black thumb Eb4 (d1) touches (prevents Ab3 clipping)
        self.assertLess(by_p[55]['release'], by_p[63]['touch'])
        # Shared black pivot Bb3 (d2) stays held smoothly with Eb4 (d1)
        self.assertGreater(by_p[58]['release'], 3.5)
        # Bass sub-grip must NOT be crushed to ~23 ms by Pass 2 (>= 50 ms grounded hold)
        self.assertGreaterEqual(by_p[51]['release'] - by_p[51]['start'], 0.050)
        self.assertIsNotNone(by_p[63]['roll_base_touch'])
        self.assertIsNotNone(by_p[63]['roll_end_start'])

    def test_rolled_upper_note_hover_suppressed_before_base_touch(self):
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        times = np.arange(0.0, 1.0, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        act_p = np.full((T, 5), -1, dtype=np.int64)
        act_p[times >= 0.664, 0] = 60
        by_digit = {
            0: [dict(pitch=60, touch=0.664, start=0.688, release=0.95, velocity=80,
                     roll_part=1, roll_base_touch=0.575, roll_end_start=0.688)],
            1: [], 2: [], 3: [], 4: [],
        }
        air = dict(
            leap_mask=np.zeros(T, dtype=np.float64),
            leap_u=np.zeros(T, dtype=np.float64),
            leap_dx=np.zeros(T, dtype=np.float64),
            lap_arc_w=np.zeros(T, dtype=np.float64),
        )
        _, hw, _ = schedule._build_hover_tracks(by_digit, times, act_p, keys_raw, air, 'L', None, lambda v: 0.6)
        # Upper rolled thumb C4 must NOT yank the wrist right before bottom sub-grip touches at t=0.575
        self.assertTrue(np.all(hw[times < 0.555, 0] == 0.0))
        self.assertGreater(float(hw[(times > 0.61) & (times < 0.66), 0].max()), 0.5)

    def test_idle_mcp_headroom_over_black_keys(self):
        from performer.livelier_faster_rewrite import biomechanics
        # At q1=-3.5 deg: active digit hits MCP guard (-4.0 deg, rm > 0); idle digit gets smooth headroom (-3.0 deg, rm == 0)
        res_act = biomechanics.eval_digit_arch_walls(2, 0.0, -3.5, 24.0, 16.0, 0.0, -10.0, 24.0, 16.0, 0.0, 1.0, 0.5, 1.0, 1.0)
        res_idl = biomechanics.eval_digit_arch_walls(2, 0.0, -3.5, 24.0, 16.0, 0.0, -10.0, 24.0, 16.0, 0.0, 0.0, 0.5, 1.0, 1.0)
        self.assertGreater(res_act[10], 0.0)
        self.assertEqual(res_idl[10], 0.0)
        # Beyond -3.0 deg (e.g. -1.0 deg) even idle digit hits the smooth C2 anti-cocking guard (eliminates flat/cocked downward poking)
        res_idl_hi = biomechanics.eval_digit_arch_walls(2, 0.0, -1.0, 24.0, 16.0, 0.0, -10.0, 24.0, 16.0, 0.0, 0.0, 0.5, 1.0, 1.0)
        self.assertGreater(res_idl_hi[10], 0.0)

    def test_smooth_pad_gap_early_narrow_channel_funnel(self):
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        bf_y = -0.0095
        # Wide white apron [-0.010, +0.010], centered narrow channel [-0.0005, +0.0005]
        for di in range(5):
            zones[di, 34] = [-0.010, 0.010, -0.048, 0.035, 0.747, -0.0005, 0.0005]
        # Long finger (di=1) well in front of black keys (-28 mm): full wide apron active (dx == 0 at +5 mm)
        dx_out, _, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.005, -0.028, 0.738, 0.738, 1, 34, 0.0095, zones, bf_y)
        self.assertAlmostEqual(dx_out, 0.0, places=9)
        # Long finger right at black_front_y - 3 mm (-12.5 mm): funnel ALREADY 100% centered BEFORE crossing black_front_y
        dx_in, _, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.005, bf_y - 0.003, 0.738, 0.738, 1, 34, 0.0095, zones, bf_y)
        self.assertAlmostEqual(dx_in, 0.0045, places=6)
        # Thumb (di=0) at -14.5 mm stays on wide outer-half white zone (unaffected by early long-finger funnel)
        dx_th, _, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.005, bf_y - 0.005, 0.738, 0.738, 0, 34, 0.0095, zones, bf_y)
        self.assertAlmostEqual(dx_th, 0.0, places=9)
        # Dynamic white-key corridor: when hand is OUT (s_neck_open=0), fitted D/G/A channel gently
        # admits the front +8 mm of the neck (preventing per-note wrist Y back-shove) while capping
        # deep entry at y=+20 mm (dy_out > 0.018); when hand is IN (s_neck_open=1), y=+20 mm has dy == 0.
        _, dy_mid, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.0, bf_y + 0.006, 0.738, 0.738, 1, 34, 0.0095, zones, bf_y, 0.0)
        _, dy_out, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.0, 0.020, 0.738, 0.738, 1, 34, 0.0095, zones, bf_y, 0.0)
        _, dy_in, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.0, 0.020, 0.738, 0.738, 1, 34, 0.0095, zones, bf_y, 1.0)
        self.assertAlmostEqual(dy_mid, 0.0, places=9)
        self.assertGreater(dy_out, 0.018)
        self.assertAlmostEqual(dy_in, 0.0, places=9)
        # Non-fitting tight channel (nw_gap <= 0.8 mm) still strictly caps y_hi at bf_y - 2 mm
        zones[1, 33] = [-0.010, 0.010, -0.048, 0.035, 0.747, -0.0002, 0.0002]
        _, dy_tight, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.0, 0.020, 0.738, 0.738, 1, 33, 0.0095, zones, bf_y, 0.0)
        self.assertGreater(dy_tight, 0.028)
        # Black keys (y_lo > bf_y) are completely unaffected by s_neck_open=0
        zones[1, 35] = [-0.004, 0.004, bf_y + 0.004, 0.060, 0.759, -0.004, 0.004]
        _, dy_blk, _, _, _, _ = kernels.smooth_pad_gap_from_contact(0.0, 0.020, 0.749, 0.749, 1, 35, 0.0095, zones, bf_y, 0.0)
        self.assertAlmostEqual(dy_blk, 0.0, places=9)

    def test_taubman_white_channels_and_y_hierarchy_with_rig(self):
        import os
        rig_path = os.environ.get('PIANOMOTION_TEST_RIG')
        if not rig_path or not os.path.exists(rig_path):
            self.skipTest('PIANOMOTION_TEST_RIG not set')
        from performer.kinematics import Rig
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        rig = Rig(rig_path)
        geom = V2HandGeometry(rig, 'L')
        # True level-hand distal widths must NOT be inflated by PALM_PITCH Z-slicing
        for d in (2, 3, 4, 5):
            self.assertLess(geom.clr_distal_width[d], 0.0115)
            # Tight white key G3 (55) must open cleanly into narrow channel when distal tip fits
            g3_z = geom.key_zones[(d, 55)]
            self.assertGreater(g3_z[3], geom.black_front_y + 0.030)
            # Narrow channel must be tightly centered (width <= 2.5 mm)
            self.assertLessEqual(g3_z[6] - g3_z[5], 0.0026)
        # Thumb stays on front white apron
        self.assertLess(geom.key_zones[(1, 55)][3], geom.black_front_y)

        # Verify Taubman in-and-out Y ordering across pure-white, white-thumb, long-black, pinky-black, thumb-black
        times = np.arange(0.0, 3.0, 1.0 / 60.0, dtype=np.float64)
        cleaned = [
            dict(pitch=55, finger=3, touch=0.10, start=0.12, release=0.40, velocity=72),  # pure white d3
            dict(pitch=60, finger=1, touch=0.60, start=0.62, release=0.90, velocity=72),  # white thumb d1
            dict(pitch=58, finger=3, touch=1.10, start=1.12, release=1.40, velocity=72),  # black long d3
            dict(pitch=51, finger=5, touch=1.60, start=1.62, release=1.90, velocity=72),  # black pinky d5
            dict(pitch=58, finger=1, touch=2.10, start=2.12, release=2.40, velocity=72),  # black thumb d1
            dict(pitch=55, finger=4, touch=2.60, start=2.62, release=2.90, velocity=72),  # wide black-thumb chord
            dict(pitch=63, finger=1, touch=2.60, start=2.62, release=2.90, velocity=72),
        ]
        packed = geom.packed
        args = kernels.unpack_args(packed)
        ct = schedule._build_contact_tracks(
            geom, cleaned, times, 1.0 / 60.0, 60.0, args, packed['keys_raw'],
            float(geom.white_top_z), geom.neutral_wrist, geom.side,
        )
        wy = ct['wy_need']
        y_w3 = float(wy[int(0.25 * 60)])
        y_w1 = float(wy[int(0.75 * 60)])
        y_b3 = float(wy[int(1.25 * 60)])
        y_b5 = float(wy[int(1.75 * 60)])
        y_b1 = float(wy[int(2.25 * 60)])
        y_b1w = float(wy[int(2.75 * 60)])
        # Unified white-key baseline: no per-note wrist Y jump between white d3 and white thumb d1!
        self.assertAlmostEqual(y_w3, y_w1, places=6)
        self.assertLessEqual(y_w3, y_b3)
        self.assertLess(y_b3, y_b5)
        self.assertLess(y_b5, y_b1)
        self.assertLess(y_b1, y_b1w)

    def test_min_snap_1d_exact_c2_handoff(self):
        from performer.livelier_faster_rewrite.driver import _solve_min_snap_1d
        dt = 1.0 / 60.0
        for N in (120, 220):
            g = np.zeros(N, dtype=np.float64)
            w = np.zeros(N, dtype=np.float64)
            g[int(0.24 * N)] = 0.74; w[int(0.24 * N)] = 2.4
            g[int(0.56 * N)] = 0.83; w[int(0.56 * N)] = 2.0
            g[int(0.84 * N)] = 0.80; w[int(0.84 * N)] = 1.5
            b0 = np.array([0.685, 0.685, 0.685])
            # Non-zero velocity & acceleration at landing boundary
            b1 = np.array([0.7830, 0.7815, 0.7796])
            x = _solve_min_snap_1d(N, g, w, b0, b1)
            self.assertLess(float(np.max(np.abs(x[:3] - b0))), 1e-12)
            self.assertLess(float(np.max(np.abs(x[-3:] - b1))), 1e-12)
            jerk = np.abs(np.diff(x, n=3) / (dt ** 3))
            self.assertLess(float(jerk.max()), 30.0)

    def test_pressed_touch_hover_and_zero_vel_keybed_ramp(self):
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        times = np.arange(0.0, 1.0, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        act_p = np.full((T, 5), -1, dtype=np.int64)
        act_p[times >= 0.50, 2] = 60
        by_digit = {
            0: [], 1: [],
            2: [dict(pitch=60, touch=0.50, start=0.56, release=0.85, velocity=68)],
            3: [], 4: [],
        }
        air = dict(
            leap_mask=np.zeros(T, dtype=np.float64),
            leap_u=np.zeros(T, dtype=np.float64),
            leap_dx=np.zeros(T, dtype=np.float64),
            lap_arc_w=np.zeros(T, dtype=np.float64),
        )
        _, _, hh = schedule._build_hover_tracks(by_digit, times, act_p, keys_raw, air, 'R', None, lambda v: 0.45)
        # Slow isolated note stays close to keytop (2-6 mm caress entry) with C2 zero-landing-velocity placement near touch
        pre = (times >= 0.25) & (times < 0.50)
        self.assertGreaterEqual(float(hh[pre, 2].max()), 0.002)
        self.assertLessEqual(float(hh[pre, 2].max()), 0.006)
        self.assertLess(float(hh[np.argmin(np.abs(times - 0.483)), 2]), 0.0025)

    def test_sequential_arpeggio_roll_and_petite_vs_adult_octave(self):
        from types import SimpleNamespace
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = idx * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]

        small_span = np.array([
            [0.0, 0.063, 0.084, 0.104, 0.121],
            [0.063, 0.0, 0.052, 0.072, 0.089],
            [0.084, 0.052, 0.0, 0.052, 0.068],
            [0.104, 0.072, 0.052, 0.0, 0.049],
            [0.121, 0.089, 0.068, 0.049, 0.0],
        ], dtype=np.float64)
        adult_span = small_span * 1.22  # 1-5 span 147.6 mm + 24 mm = 171.6 mm >= 164.4 mm

        def make_sustained_triad_oct():
            # AMA f772 G2(43,d5)-D3(50,d2)-G3(55,d1) sustained 2 s
            return {
                1: SimpleNamespace(id=1, pitch=43, digit=5, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
                2: SimpleNamespace(id=2, pitch=50, digit=2, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
                3: SimpleNamespace(id=3, pitch=55, digit=1, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
            }

        # Adult/scaled hand holds sustained 3-note octave simultaneously (unrolled)
        res_ad = schedule.clean_hand_notes(make_sustained_triad_oct(), keys_raw, 'L', max_pair_span=adult_span)
        self.assertEqual({round(r['start'], 4) for r in res_ad}, {1.0})

        # Petite hand gracefully rolls sustained 3-note octave sequentially bottom-to-top (~36 ms/note)
        res_sm = schedule.clean_hand_notes(make_sustained_triad_oct(), keys_raw, 'L', max_pair_span=small_span)
        by_p = {r['pitch']: r for r in res_sm}
        self.assertLess(by_p[43]['start'], by_p[50]['start'])
        self.assertLess(by_p[50]['start'], by_p[55]['start'])
        self.assertLess(by_p[43]['release'], by_p[55]['touch'])
        self.assertLessEqual(by_p[55]['start'] - by_p[43]['start'], 0.085)

        # 4-note octave (AMA f1020 C3-Eb3-G3-C4) rolls note-by-note sequentially (NOT 3-note block + 118 ms gap)
        chord4 = {
            1: SimpleNamespace(id=1, pitch=48, digit=5, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
            2: SimpleNamespace(id=2, pitch=51, digit=4, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
            3: SimpleNamespace(id=3, pitch=55, digit=2, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
            4: SimpleNamespace(id=4, pitch=60, digit=1, velocity=78, onset=1.0, touch=0.96, release=3.0, pedal_release=1.1, earliest_release=1.05, score_end=3.0),
        }
        res4 = schedule.clean_hand_notes(chord4, keys_raw, 'L', max_pair_span=small_span)
        starts4 = [r['start'] for r in sorted(res4, key=lambda x: x['pitch'])]
        self.assertTrue(all(starts4[k + 1] - starts4[k] >= 0.020 for k in range(3)))
        self.assertTrue(all(starts4[k + 1] - starts4[k] <= 0.045 for k in range(3)))

    def test_min_snap_1d_critically_damped_zero_overshoot(self):
        from performer.livelier_faster_rewrite.driver import _quintic, _solve_min_snap_1d
        N = 220
        u = np.linspace(0.0, 1.0, N)
        g = 0.106 + _quintic((u - 0.18) / 0.70) * (0.220 - 0.106)
        w = 0.35 * (1.0 - _quintic((u - 0.84) / 0.16))
        b0 = np.full(3, 0.106)
        b1 = np.full(3, 0.220)
        x = _solve_min_snap_1d(N, g, w, b0, b1, w2=1.2e3, w3=8.0e3, w4=4.0e3)
        self.assertLess(float(np.max(np.abs(x[:3] - b0))), 1e-12)
        self.assertLess(float(np.max(np.abs(x[-3:] - b1))), 1e-12)
        # Critically-damped dense guide must stay strictly inside [0.106, 0.220] with < 0.5 mm overshoot
        self.assertGreaterEqual(float(x.min()), 0.106 - 5e-4)
        self.assertLessEqual(float(x.max()), 0.220 + 5e-4)

    def test_damped_key_mechanics_and_no_ghost_return(self):
        from performer.livelier_faster_rewrite import bake_fast
        times = np.arange(0.0, 1.2, 1.0 / 60.0, dtype=np.float64)
        cleaned = {
            'R': [
                dict(pitch=60, touch=0.10, start=0.16, release=0.40, finger=3, velocity=100, press_lev=1.00),
                dict(pitch=64, touch=0.10, start=0.16, release=0.40, finger=5, velocity=48, press_lev=0.58),
            ],
            'L': [],
        }
        kd = schedule.build_key_depths_128(times, cleaned)
        # Strong forte d3 sinks visibly deeper into keybed felt than soft weak d5
        self.assertGreater(float(kd[:, 60].max()), float(kd[:, 64].max()) + 0.0007)
        # Both hit keybed smoothly (final downstroke step much slower than peak downstroke speed)
        i_dn = np.where((times >= 0.10) & (times <= 0.17))[0]
        v60 = np.diff(kd[i_dn, 60]) * 60.0
        self.assertLess(float(v60[-1]), 0.45 * float(v60.max()))
        # Viscous return takes ~55-80 ms (95%->5%) and is asymmetric (escapes felt faster than top-rail settle)
        i_ret = np.where((times >= 0.40) & (times <= 0.60))[0]
        seg = kd[i_ret, 60] / float(kd[i_ret[0], 60])
        ts_ms = (times[i_ret] - times[i_ret[0]]) * 1000.0
        t95 = float(np.interp(0.95, seg[::-1], ts_ms[::-1]))
        t50 = float(np.interp(0.50, seg[::-1], ts_ms[::-1]))
        t05 = float(np.interp(0.05, seg[::-1], ts_ms[::-1]))
        self.assertGreaterEqual(t05 - t95, 50.0)
        self.assertLessEqual(t05 - t95, 85.0)
        self.assertLess((t50 - t95) / (t05 - t50), 0.85)
        # Monotonic untouched return prevents ghost downward jump after partially-clamped release
        kd_nom = kd[:, [60]].copy()
        kd_clamped = kd_nom.copy()
        act = np.zeros_like(kd_clamped, dtype=np.bool_)
        act[(times >= 0.10) & (times <= 0.40), 0] = True
        kd_clamped[act] = np.minimum(kd_clamped[act], 0.0045)
        bake_fast._clamp_untouched_key_returns(kd_clamped, kd_nom, act)
        post = times > 0.40
        self.assertLessEqual(float(kd_clamped[post, 0].max()), 0.0045 + 1e-9)
        self.assertTrue(np.all(np.diff(kd_clamped[post, 0]) <= 1e-9))

    def test_reach_v2_interior_pair_honesty_preserves_octaves(self):
        import os
        from pathlib import Path
        from performer.livelier_faster_rewrite.reach_v2 import MAX_INTERVAL, load_or_compute_v2
        rig_path = os.environ.get('PIANOMOTION_TEST_RIG') or os.environ.get('PIANOMOTION_RIG')
        if not rig_path or not Path(rig_path).is_file():
            self.skipTest('PIANOMOTION_TEST_RIG not set')
        table, _, _, _, _ = load_or_compute_v2(rig_path)
        # Left hand (hi=0): d1(C5, pc=0) - d3(E4, iv=-8) minor 6th must NOT be falsely marked feasible on small hand,
        # while d1-d4 minor 6th and d1-d5 full octave (iv=-12) MUST remain feasible (zero octave omissions).
        self.assertFalse(bool(table[0, 0, 2, 0, -8 + MAX_INTERVAL]))
        self.assertTrue(bool(table[0, 0, 3, 0, -8 + MAX_INTERVAL]))
        self.assertTrue(bool(table[0, 0, 4, 0, -12 + MAX_INTERVAL]))
        # Right hand (hi=1): d1(C5, pc=0) - d3(A5, iv=+9) major 6th rejected; d1-d4 major 6th & d1-d5 octave feasible
        self.assertFalse(bool(table[1, 0, 2, 0, 9 + MAX_INTERVAL]))
        self.assertTrue(bool(table[1, 0, 3, 0, 9 + MAX_INTERVAL]))
        self.assertTrue(bool(table[1, 0, 4, 0, 12 + MAX_INTERVAL]))

    def test_eval_idle_hover_contact_single_source(self):
        # Single-source idle hover + release floor kernel shared by spacetime_core and coupled26_eval
        keys_raw = np.zeros((88, 5), dtype=np.float64)
        keys_raw[:, 4] = 0.720  # white key top
        keys_raw[61 - 21, 4] = 0.733  # C#4 black key top
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        # White key C4 (pitch=60, pi=39): wide front [-0.010, +0.010], narrow neck [-0.008, +0.002], y in [-0.06, +0.05]
        pi_w = 60 - 21
        zones[:, pi_w] = [-0.010, 0.010, -0.060, 0.050, 0.720, -0.008, 0.002]
        # Black key C#4 (pitch=61, pi=40): x in [0.006, 0.018], y in [0.000, 0.055]
        pi_b = 61 - 21
        zones[:, pi_b] = [0.006, 0.018, 0.000, 0.055, 0.733, 0.006, 0.018]
        kd128 = np.zeros(128, dtype=np.float64)
        kd128[60] = 0.008  # C4 depressed 8 mm
        black_front_y = 0.000

        # 1. Hovering directly over depressed C4 lowers idle_floor smoothly so pad at 0.718 does not false-penetrate
        dx, dy, dz, pen = kernels.eval_idle_hover_contact(
            2, 0.0, -0.014, 0.718, 0.0, 60, 0.85, 0.006, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.0, 1.0, 1.0,
        )
        self.assertAlmostEqual(dx, 0.0, places=9)
        self.assertAlmostEqual(dy, 0.0, places=9)
        self.assertAlmostEqual(dz, 0.0, places=9)
        self.assertAlmostEqual(pen, 0.0, places=9)

        # 2. Entering black-key neck (cy > black_front_y) shifts white-key hover X target to narrow-channel center (-0.003)
        dx_neck, _, _, _ = kernels.eval_idle_hover_contact(
            2, 0.0, 0.010, 0.728, 0.0, 60, 1.0, 0.008, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 1.0, 1.0, 1.0,
        )
        self.assertAlmostEqual(dx_neck, 0.003, places=6)

        # 3. Release floor lowers idle_floor smoothly toward depressed released key height
        _, _, _, pen_no_rel = kernels.eval_idle_hover_contact(
            2, 0.0, -0.020, 0.720, 0.0, -1, 0.0, 0.010, -1, 0.0,
            kd128, keys_raw, zones, black_front_y, 0.0, 1.0, 1.0,
        )
        _, _, _, pen_rel = kernels.eval_idle_hover_contact(
            2, 0.0, -0.020, 0.720, 0.0, -1, 0.0, 0.010, 60, 1.0,
            kd128, keys_raw, zones, black_front_y, 0.0, 1.0, 1.0,
        )
        self.assertGreater(pen_no_rel, 0.004)
        self.assertAlmostEqual(pen_rel, 0.0, places=9)

    def test_split_module_reexports_backwards_compatible(self):
        from performer.livelier_faster_rewrite import driver, expression, intro_outro, note_prep
        # Verify driver re-exports intro_outro symbols and schedule re-exports note_prep + expression symbols
        for name in ('_quintic', '_solve_min_snap_1d', 'V2WristPath', '_v2_to_v1order',
                     '_build_intro_outro_skeleton', '_splice_intro_outro'):
            self.assertIs(getattr(driver, name), getattr(intro_outro, name))
        for name in ('key_downstroke_profile', 'key_return_profile', 'note_key_travel',
                     'clean_hand_notes', 'build_key_depths_128', '_compute_stillness_weights'):
            self.assertIs(getattr(schedule, name), getattr(note_prep, name))
        for name in ('Q_RELAXED', 'Q_ARCH', 'Q_FLAT', '_make_loudness_fn', '_apply_expression_overlay'):
            self.assertIs(getattr(schedule, name), getattr(expression, name))

    def test_post_release_rebound_hover_c2_ramp_in_no_catapult(self):
        """Post-release rebound hover ramps smoothly from zero at release (no 1-frame MCP catapult)."""
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        times = np.arange(0.0, 1.0, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        act_p = np.full((T, 5), -1, dtype=np.int64)
        act_p[(times >= 0.10) & (times <= 0.40), 2] = 60
        by_digit = {
            0: [], 1: [],
            2: [dict(pitch=60, touch=0.10, start=0.14, release=0.40, velocity=92)],
            3: [], 4: [],
        }
        air = dict(
            leap_mask=np.zeros(T, dtype=np.float64),
            leap_u=np.zeros(T, dtype=np.float64),
            leap_dx=np.zeros(T, dtype=np.float64),
            lap_arc_w=np.zeros(T, dtype=np.float64),
        )
        _, hw, hh = schedule._build_hover_tracks(by_digit, times, act_p, keys_raw, air, 'R', None, lambda v: 0.85)
        k_first = int(np.argmin(np.abs(times - 0.4167)))  # 1 frame (16.7 ms) after release
        k_peak = int(np.argmin(np.abs(times - 0.4667)))   # ~67 ms after release
        self.assertLess(float(hw[k_first, 2]), 0.30)
        self.assertLess(float(hw[k_first, 2]), 0.50 * float(hw[k_peak, 2]))
        self.assertLess(float(hh[k_first, 2]), 0.005)
        self.assertGreater(float(hh[k_peak, 2]), 0.009)

    def test_eyes_zero_phase_rate_limit_and_ostinato_rejection(self):
        from performer import eyes
        dt = 1.0 / 60.0
        # 1. Symmetric zero-phase _rate_limit preserves exact peak centering & strict rate bound
        n = 121
        x = np.zeros(n, dtype=np.float64)
        x[60] = 10.0
        max_r = 20.0
        y = eyes._rate_limit(x, dt, max_r)
        self.assertEqual(int(np.argmax(y)), 60)
        self.assertLess(float(np.max(np.abs(y - y[::-1]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(np.diff(y)))), max_r * dt + 1e-12)
        # 2. Head trails eyes slightly while both anticipate leaps (eyes -> head -> hands)
        self.assertGreater(eyes.LOOKAHEAD_S, 0.35)
        self.assertGreater(eyes.HEAD_YAW_LAG_S, 0.0)
        self.assertLess(eyes.HEAD_YAW_LAG_S, 0.15)
        # 3. Rapid A->B->A ostinato rebound is NOT flagged as a head-whipping leap
        class _FakeNote:
            def __init__(self, pitch, start, release, hand='L'):
                self.pitch = pitch; self.onset = start; self.start = start
                self.release = release; self.hand = hand; self.velocity = 80
        class _FakeRig:
            data = {'keyboard': {
                '48': {'center_x': -0.20, 'front_y': -0.05, 'back_y': 0.10, 'top_z': 0.747},
                '60': {'center_x': +0.02, 'front_y': -0.05, 'back_y': 0.10, 'top_z': 0.747},
            }}
        notes = {
            0: _FakeNote(48, 1.00, 1.15),
            1: _FakeNote(60, 1.20, 1.35),
            2: _FakeNote(48, 1.40, 1.55),
            3: _FakeNote(60, 3.00, 3.20),  # genuine delayed leap after long gap
        }
        evs = eyes._hand_events(notes, _FakeRig())['L']
        self.assertFalse(evs[1][6])  # rapid A->B->A bounce suppressed
        self.assertFalse(evs[2][6])
        self.assertTrue(evs[3][6])   # genuine leap preserved
        # 4. Lyrical broken-chord / arpeggio accompaniment (e.g. Canon ~0.42s IOI) is also suppressed,
        #    and head yaw uses a calmer phrase-level filter than agile eye saccades
        self.assertGreater(eyes.HEAD_YAW_TAU_S, eyes.HEAD_TAU_S)
        self.assertLess(eyes.HEAD_YAW_MAX_DEG_S, eyes.HEAD_MAX_DEG_S)
        arp_rig = type('_ArpRig', (), {'data': {'keyboard': {
            '50': {'center_x': -0.18, 'front_y': -0.05, 'back_y': 0.10, 'top_z': 0.747},
            '57': {'center_x': -0.08, 'front_y': -0.05, 'back_y': 0.10, 'top_z': 0.747},
            '62': {'center_x': +0.01, 'front_y': -0.05, 'back_y': 0.10, 'top_z': 0.747},
        }}})()
        arp_notes = {
            0: _FakeNote(50, 1.00, 1.40),
            1: _FakeNote(57, 1.42, 1.82),
            2: _FakeNote(62, 1.84, 2.24),
            3: _FakeNote(50, 2.26, 2.66),  # 2-step arpeggio return within ARPEGGIO_REBOUND_S
        }
        arp_evs = eyes._hand_events(arp_notes, arp_rig)['L']
        self.assertFalse(arp_evs[1][6])
        self.assertFalse(arp_evs[2][6])
        self.assertFalse(arp_evs[3][6])

    def test_wrist_y_inertia_and_white_hover_band(self):
        from performer.livelier_faster_rewrite import config
        # Non-collapsing Y Charbonnier knee & strong Y inertia prevent per-note forearm Y sawing
        self.assertGreaterEqual(config.W_VKNEE[1], 0.25)
        self.assertGreater(config.W_WD1[1], config.W_WD1[0])
        # White-key hover uses a zero-penalty Y band inside the white apron (no razor-line wrist yank)
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        kd128 = np.zeros(128, dtype=np.float64)
        bf_y = -0.0095
        keys_raw[0, 4] = 0.747
        keys_raw[39] = [-0.011, 0.011, -0.052, 0.080, 0.747, 0.0]
        zones[2, 39] = [-0.010, 0.010, -0.048, 0.035, 0.747, -0.003, 0.003]
        for cy_test in (-0.036, -0.022, -0.008):
            _, dy_h, _, _ = kernels.eval_idle_hover_contact(
                2, 0.0, cy_test, 0.765, 0.0, 60, 0.8, 0.015, -1, 0.0,
                kd128, keys_raw, zones, bf_y, 0.0, 1.0, 1.0,
            )
            self.assertAlmostEqual(dy_h, 0.0, places=9)

    def test_other_hand_key_occupancy_bands(self):
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0137
            keys_raw[idx] = [cx - 0.011, cx + 0.011, -0.10, 0.04, 0.75, 0.0]
        times = np.arange(0.0, 1.0, 1.0 / 60.0, dtype=np.float64)
        notes = [
            dict(pitch=60, touch=0.20, release=0.50),
            dict(pitch=72, touch=0.30, release=0.45),
        ]
        occ = schedule._other_hand_key_occupancy(notes, times, keys_raw)
        self.assertIsNotNone(occ)
        ix = lambda t: int(round(t * 60.0))
        self.assertFalse(bool(occ['active'][ix(0.10)]))
        self.assertTrue(bool(occ['active'][ix(0.25)]))
        self.assertAlmostEqual(float(occ['lo'][ix(0.25)]), 0.0, places=9)
        self.assertAlmostEqual(float(occ['hi'][ix(0.25)]), 0.0, places=9)
        c72 = 12 * 0.0137
        self.assertAlmostEqual(float(occ['lo'][ix(0.35)]), 0.0, places=9)
        self.assertAlmostEqual(float(occ['hi'][ix(0.35)]), c72, places=9)
        self.assertTrue(np.isnan(occ['lo'][ix(0.60)]))
        self.assertFalse(bool(occ['active'][ix(0.60)]))
        self.assertIsNone(schedule._other_hand_key_occupancy([], times, keys_raw))


if __name__ == '__main__':
    unittest.main()
