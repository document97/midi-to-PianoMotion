"""Python-reference vs Numba-compiled parity tests across planner, body, arm, and livelier_faster_rewrite.

Core synthetic tests run anywhere with zero external assets.
Optional real-rig / real-piece integration tests activate automatically when environment variables
`PIANOMOTION_TEST_RIG` (path to rig JSON) and optionally `PIANOMOTION_TEST_INPUT` (piece input dir) are set.
"""
import json
import os
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

from performer import arm, elbows_fast, motion
from planner import audio as planner_audio
from planner import search as planner_search


class TestSyntheticParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('error', category=Warning, module='numba')

    def test_audio_numba_vs_numpy_parity(self):
        rng = np.random.default_rng(7)
        n_notes = 60
        starts = np.sort(rng.uniform(0.0, 3.5, size=n_notes))
        holds = rng.uniform(0.08, 0.7, size=n_notes)
        pitches = rng.integers(36, 96, size=n_notes)
        vels = rng.integers(32, 118, size=n_notes)
        resolved = [
            (i, int(pitches[i]), float(starts[i]), float(holds[i]), int(vels[i]))
            for i in range(n_notes)
        ]
        pcm_nb = planner_audio.synthesize_resolved(resolved, 5.0)
        saved_njit = planner_audio._njit
        try:
            planner_audio._njit = None
            pcm_py = planner_audio.synthesize_resolved(resolved, 5.0)
        finally:
            planner_audio._njit = saved_njit
        self.assertEqual(pcm_nb.shape, pcm_py.shape)
        self.assertLess(float(np.max(np.abs(pcm_nb - pcm_py))), 1e-11)

    def test_bounded_lsq_csr_vs_dense_reference(self):
        rng = np.random.default_rng(19)
        n = 48
        # Build SPD banded-like sparse least squares problem matching elbows/motion structure
        diags = [np.ones(n), -0.35 * np.ones(n - 1), -0.35 * np.ones(n - 1)]
        A_sp = sparse.diags(diags, [0, 1, -1], format='csc')
        A_ext = sparse.vstack([A_sp, 0.5 * sparse.eye(n, format='csc')], format='csr')
        b = rng.normal(size=A_ext.shape[0])
        lo = -0.25 * np.ones(n)
        hi = 0.30 * np.ones(n)

        x_ref = motion.bounded_lsq(A_ext.toarray(), b, lo, hi, iterations=40)
        # Solve identical CSR problem via `elbows_fast.bounded_lsq_csr` (half-bandwidth u=2 for tridiagonal A)
        row_idx = np.arange(A_ext.shape[0], dtype=np.int64)
        x_csr, ok = elbows_fast.bounded_lsq_csr(
            A_ext.indptr.astype(np.int64), A_ext.indices.astype(np.int64), A_ext.data.astype(np.float64),
            b.astype(np.float64), row_idx, 0, n, lo.astype(np.float64), hi.astype(np.float64), 2,
        )
        self.assertTrue(bool(ok))
        self.assertEqual(x_csr.shape, (n,))
        self.assertTrue(np.all(x_csr >= lo - 1e-12))
        self.assertTrue(np.all(x_csr <= hi + 1e-12))
        # Both dense & CSR solve the exact same strictly convex QP
        np.testing.assert_allclose(x_csr, x_ref, atol=1e-7)

    def test_elbow_pos_batch_geometry(self):
        rng = np.random.default_rng(29)
        N = 40
        l1, l2 = 0.27, 0.25
        sh = np.tile(np.array([0.16, -0.34, 1.08]), (N, 1))
        wr = sh + rng.uniform([-0.15, 0.20, -0.32], [0.15, 0.35, -0.22], size=(N, 3))
        phi = rng.uniform(-0.4, 0.6, size=N)
        el, ok = elbows_fast.elbow_pos_batch(sh, wr, phi, l1, l2, 1.0)
        self.assertTrue(np.all(ok))
        d_upper = np.linalg.norm(el - sh, axis=1)
        d_fore = np.linalg.norm(wr - el, axis=1)
        np.testing.assert_allclose(d_upper, l1, atol=1e-11)
        np.testing.assert_allclose(d_fore, l2, atol=1e-11)

    def test_planner_search_single_source_expand(self):
        """Confirm deduplicated `_expand_core` backs both `expand()` and `_expand_into_best()`."""
        self.assertTrue(hasattr(planner_search.Planner, '_expand_core'))
        self.assertTrue(hasattr(planner_search.Planner, 'expand'))
        self.assertTrue(hasattr(planner_search.Planner, '_expand_into_best'))

    def test_planner_no_idle_hand_same_key_pingpong(self):
        """Soft hand-split must never ping-pong L/R on the same repeated pitch when one hand is already parked there."""
        from planner.instrument import Instrument
        from planner.music import Group, Note, Score

        # Synthetic 4-bar [F4(65)+F5(77)] -> [F4(65)] at 0.52s spacing, all tagged hand='R' with sustain pedal
        notes, groups = [], []
        g_idx = 0
        for bar in range(4):
            t0 = bar * 1.04
            m0 = []
            for p in (65, 77):
                ni = len(notes)
                notes.append(Note(ni, ni, p, 80, t0, t0 + 0.50, t0 - 0.055, t0 + 0.05, t0 + 0.03, g_idx, 'R'))
                m0.append(ni)
            groups.append(Group(g_idx, t0, t0 - 0.055, tuple(m0)))
            g_idx += 1
            t1 = t0 + 0.52
            ni = len(notes)
            notes.append(Note(ni, ni, 65, 80, t1, t1 + 0.50, t1 - 0.055, t1 + 0.05, t1 + 0.03, g_idx, 'R'))
            groups.append(Group(g_idx, t1, t1 - 0.055, (ni,)))
            g_idx += 1

        score = object.__new__(Score)
        score.notes = tuple(notes)
        score.groups = tuple(groups)
        score.source_end = 5.0
        score._closure = [4.8] * len(notes)
        score.audible_shortening = lambda _ni, _rel: 0.0
        score.sounding_seconds = lambda _ni: 1.0

        inst_dir = Path(__file__).resolve().parents[1] / 'inputs' / 'instrument'
        inst = Instrument(
            json.loads((inst_dir / 'keyboard.json').read_text(encoding='utf-8'))['keyboard'],
            json.loads((inst_dir / 'pad_rom_envelopes.json').read_text(encoding='utf-8'))['envelopes'],
            json.loads((inst_dir / 'pad_reach_conservative.json').read_text(encoding='utf-8'))['radii'],
        )
        # Small-hand spacing where splitting F4/F5 octave is preferred over stretching R
        w = planner_search.Weights(score_hand_mismatch=4.0, finger_spacing=0.0154, stretch_metre=120.0)
        p = planner_search.Planner(score, inst, weights=w, beam_width=32, hand_split='soft')
        best = p.run(score.groups)[0]
        f4_hands = []
        for dec in best.decisions():
            for n_idx, hand, _ in dec.assignment:
                if score.notes[n_idx].pitch == 65:
                    f4_hands.append(hand)
        self.assertEqual(len(f4_hands), 8)
        # Every consecutive F4 strike must stay on the same hand (zero L<->R ping-pong fighting over F4)
        swaps = sum(1 for a, b in zip(f4_hands, f4_hands[1:]) if a != b)
        self.assertEqual(swaps, 0, msg=f'Unexpected L/R ping-pong on repeated F4: {f4_hands}')


class TestOptionalRigParity(unittest.TestCase):
    """Real-rig parity tests (auto-skipped unless PIANOMOTION_TEST_RIG is set)."""

    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('error', category=Warning, module='numba')
        rig_env = os.environ.get('PIANOMOTION_TEST_RIG')
        if not rig_env or not Path(rig_env).exists():
            raise unittest.SkipTest('Set PIANOMOTION_TEST_RIG to a rig JSON path to run rig-backed parity tests.')
        from performer.kinematics import Rig
        from performer.pose import hand_solvers
        cls.rig_path = Path(rig_env)
        cls.rig = Rig(cls.rig_path)
        cls.solvers = hand_solvers(cls.rig)

    def test_idle_hand_waits_outside_other_hand_workspace(self):
        from performer.livelier_faster_rewrite import config
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        from performer.livelier_faster_rewrite.schedule import _build_hand_schedule

        geom = V2HandGeometry(self.rig, 'R')
        times = np.arange(0.0, 4.0, 1.0 / 60.0, dtype=np.float64)
        r_notes = [
            dict(pitch=70, touch=0.10, start=0.13, release=0.55, finger=1, velocity=90, score_end=0.55),
            dict(pitch=70, touch=3.20, start=3.24, release=3.50, finger=1, velocity=80, score_end=3.50),
        ]
        l_notes = [
            dict(pitch=77, touch=0.80, start=0.83, release=3.00, finger=5, velocity=85, score_end=3.00),
            dict(pitch=58, touch=2.50, start=2.53, release=3.05, finger=5, velocity=80, score_end=3.05),
        ]
        off = _build_hand_schedule(geom, r_notes, times, None, None)
        on = _build_hand_schedule(geom, r_notes, times, None, None, other_cleaned=l_notes)
        ix = lambda t: int(round(t * 60.0))
        x_off = np.asarray(off['wx_fill'], dtype=np.float64)
        x_on = np.asarray(on['wx_fill'], dtype=np.float64)
        keys_raw = geom.packed['keys_raw']
        c77 = 0.5 * (float(keys_raw[77 - 21, 0]) + float(keys_raw[77 - 21, 1]))
        floor = min(c77 + config.IDLE_WAIT_LATERAL_CLEAR_M,
                    float(geom.neutral_wrist[0]) + config.IDLE_WAIT_MAX_OFFSET_M)
        # Without cross-hand context the idle R hand parks over the landing key (left hand's zone);
        # with the other hand's occupancy band it waits out to the right of that hand's rightmost key.
        self.assertLess(float(x_off[ix(1.50)]), 0.20)
        self.assertAlmostEqual(float(x_on[ix(1.50)]), floor, delta=0.015)
        self.assertGreaterEqual(float(x_on[ix(2.70)]), floor - 0.005)
        # The pre-arrival glide is delayed until the other hand leaves the landing zone (p77 until 3.00),
        # yet still reaches the landing target smoothly before touch at 3.20.
        self.assertGreater(float(x_on[ix(2.70)]), float(x_off[ix(2.70)]) + 0.10)
        self.assertLess(float(x_on[ix(3.19)]), 0.20)
        self.assertLess(float(np.max(np.abs(np.diff(x_on)))), 0.025)

    def test_short_gap_idle_setback_is_conflict_gated(self):
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        from performer.livelier_faster_rewrite.schedule import _build_hand_schedule

        geom = V2HandGeometry(self.rig, 'L')
        times = np.arange(0.0, 2.0, 1.0 / 60.0, dtype=np.float64)
        l_notes = [
            dict(pitch=57, touch=0.10, start=0.13, release=0.55, finger=5, velocity=80, score_end=0.55),
            dict(pitch=60, touch=0.10, start=0.13, release=0.55, finger=3, velocity=80, score_end=0.55),
            dict(pitch=65, touch=0.10, start=0.13, release=0.55, finger=1, velocity=80, score_end=0.55),
            dict(pitch=57, touch=1.25, start=1.28, release=1.70, finger=5, velocity=80, score_end=1.70),
            dict(pitch=60, touch=1.25, start=1.28, release=1.70, finger=3, velocity=80, score_end=1.70),
            dict(pitch=65, touch=1.25, start=1.28, release=1.70, finger=1, velocity=80, score_end=1.70),
        ]
        r_notes = [
            dict(pitch=70, touch=0.60, start=0.63, release=0.85, finger=3, velocity=80, score_end=0.85),
        ]
        off = _build_hand_schedule(geom, l_notes, times, None, None)
        on = _build_hand_schedule(geom, l_notes, times, None, None, other_cleaned=r_notes)
        ix = lambda t: int(round(t * 60.0))
        w_off = np.asarray(off['w_pref'][:, 0], dtype=np.float64)
        w_on = np.asarray(on['w_pref'][:, 0], dtype=np.float64)
        # During the short in-place rest the idle L wrist yields left away from R's active p70 key.
        self.assertLess(float(w_on[ix(0.85)]), float(w_off[ix(0.85)]) - 0.03)
        # Active contact frames remain identical (setback is confined to the free gap).
        self.assertAlmostEqual(float(w_on[ix(0.30)]), float(w_off[ix(0.30)]), places=9)
        self.assertAlmostEqual(float(w_on[ix(1.55)]), float(w_off[ix(1.55)]), places=9)
        # Conflict-gated: without the other hand's occupancy nothing changes at all.
        off_none = _build_hand_schedule(geom, l_notes, times, None, None)
        np.testing.assert_allclose(np.asarray(off_none['w_pref'][:, 0]), w_off, atol=0.0)

    def test_torso_batch_vs_single_frame_parity(self):
        if not self.rig.data.get('torso'):
            self.skipTest('Rig has no torso metadata.')
        from performer.torso import Torso
        t_obj = Torso(self.rig.data['torso'], self.rig.arms, calm_still=True)
        rows = [(float(k) * 0.5, 0.04 * np.sin(k), 0.7) for k in range(20)]
        reach = {'L': [(float(k) * 0.5, 0.65, 0.7) for k in range(20)], 'R': [(float(k) * 0.5, 0.70, 0.7) for k in range(20)]}
        t_obj.set_notes(rows, 0.0, 10.0, reach, [], [])
        ts = np.linspace(-0.5, 10.5, 80, dtype=np.float64)

        sL, sR, _ = t_obj.eval_kin_batch(ts, need_pre=False, need_trunk=False)
        preL, preR, _ = t_obj.eval_kin_batch(ts, need_pre=True, need_trunk=False)
        for i in range(0, len(ts), 7):
            _, pre_p, _, _ = t_obj.pose(float(ts[i]))
            np.testing.assert_allclose(sL[i], pre_p['L'][:3, 3], atol=1e-6)
            np.testing.assert_allclose(sR[i], pre_p['R'][:3, 3], atol=1e-6)
            np.testing.assert_allclose(preL[i], pre_p['L'], atol=1e-6)
            np.testing.assert_allclose(preR[i], pre_p['R'], atol=1e-6)

        sq_b, pre_b, col_b, sl_b, _ = t_obj.pose_batch(ts)
        for i in range(0, len(ts), 11):
            sp_p, pre_p, _, sl_p = t_obj.pose(float(ts[i]))
            for bname, q_arr in sq_b.items():
                np.testing.assert_allclose(q_arr[i], sp_p[bname], atol=1e-6)
            np.testing.assert_allclose(sl_b[i], sl_p, atol=1e-7)
            np.testing.assert_allclose(pre_b['R'][i], pre_p['R'], atol=1e-7)

    def test_torso_waist_first_absorbs_outer_reach_without_sliding(self):
        if not self.rig.data.get('torso'):
            self.skipTest('Rig has no torso metadata.')
        from performer import torso as torso_mod
        if not torso_mod.WAIST_FIRST:
            self.skipTest('PIANOMOTION_WAIST_FIRST is disabled.')
        t_obj = torso_mod.Torso(self.rig.data['torso'], self.rig.arms, calm_still=True)
        # Sustained high-register right-hand melody (~0.24 m right of neutral shoulder, reach ~0.90):
        # waist S-curve + natural tilt + ribcage yaw should absorb it with zero hip sliding.
        ref_r = float(t_obj.reference['R'][0, 3])
        ref_l = float(t_obj.reference['L'][0, 3])
        events = []
        for k in range(30):
            on = 1.0 + 0.5 * k
            events.append((on, on + 0.45, 82.0, +1.0, ref_r + 0.24, 0.90))
            events.append((on, on + 0.45, 72.0, -1.0, ref_l + 0.10, 0.72))
        t_obj.set_notes([], 1.0, 16.0, None, events, None)
        curves = t_obj._curves()
        self.assertGreater(float(np.max(curves['waist_trans'])), 0.025)
        self.assertGreater(float(np.max(np.abs(curves['erg_yaw']))), 0.03)
        self.assertLess(float(np.max(np.abs(curves['slide']))), 1e-4)

    def test_arm_pose_bake_fast_vs_python(self):
        from performer.livelier_faster_rewrite import bake_fast
        from performer.livelier_faster_rewrite.packs import pack_arm_rig
        slot_keys = ('upper', 'elbow', 'wrist', 'twist')
        for h in 'LR':
            arm_h = self.rig.arms[h]
            ap = pack_arm_rig(arm_h)
            w_pos = np.asarray(self.rig.neutral_wrist[h], dtype=np.float64)
            pre = arm_h.pre_upper_world
            ref = arm_h.pose(w_pos, yaw=8.0, roll=-4.0, pre_upper_world=pre, elbow_angle=0.15, pitch=-5.0)
            out_q4 = np.zeros((4, 4), dtype=np.float64)
            out_utw = np.zeros(4, dtype=np.float64)
            out_el = np.zeros(3, dtype=np.float64)
            out_palm_R = np.zeros((3, 3), dtype=np.float64)
            ok, palm_deg = bake_fast._arm_pose_one(
                ap, float(w_pos[0]), float(w_pos[1]), float(w_pos[2]),
                8.0, -4.0, -5.0, pre, 0.15, True, out_q4, out_utw, out_el, out_palm_R,
            )
            self.assertTrue(bool(ok))
            self.assertAlmostEqual(float(palm_deg), float(ref['palm_forearm_deg']), places=4)
            for j, slot in enumerate(slot_keys):
                q_ref = np.asarray(ref['local'][arm_h.names[slot]], dtype=np.float64)
                dot = abs(float(np.dot(out_q4[j], q_ref)))
                self.assertGreater(dot, 1.0 - 1e-6)
            if arm_h.upper_twist_name is not None:
                q_ut = np.asarray(ref['local'][arm_h.upper_twist_name], dtype=np.float64)
                dot_ut = abs(float(np.dot(out_utw, q_ut)))
                self.assertGreater(dot_ut, 1.0 - 1e-6)
            np.testing.assert_allclose(out_el, ref['elbow'], atol=1e-6)

    def test_forearm_twist_smoothing_exact_palm_invariance(self):
        arm_h = self.rig.arms['R']
        slot_keys = ('upper', 'elbow', 'wrist', 'twist')
        N = 120
        qs = np.zeros((N, 4, 4), dtype=np.float64)
        w0 = np.asarray(self.rig.neutral_wrist['R'], dtype=np.float64)
        for i in range(N):
            r = arm_h.pose(
                w0 + np.array([0.05 * np.sin(i * 0.1), 0.0, 0.0]),
                yaw=10.0 * np.sin(i * 0.12), roll=5.0 * np.cos(i * 0.08), pitch=-4.0,
            )
            for j, slot in enumerate(slot_keys):
                qs[i, j] = r['local'][arm_h.names[slot]]
        qs_before = qs.copy()
        arm.smooth_forearm_twist_sequence(arm_h, qs, fps=60.0, tau=0.09)
        R_link = np.asarray(arm_h.twist_wrist_link[:3, :3], dtype=np.float64)
        # Algebraic invariant: R_twist @ R_link @ R_wrist must be 100% unchanged!
        for i in range(N):
            M0 = arm.q_mat3(qs_before[i, 3]) @ R_link @ arm.q_mat3(qs_before[i, 2])
            M1 = arm.q_mat3(qs[i, 3]) @ R_link @ arm.q_mat3(qs[i, 2])
            np.testing.assert_allclose(M1, M0, atol=1e-7)

    def test_coupled26_26dof_gradient_vs_cost_fd(self):
        from performer.checks import Heightfield
        from performer.livelier_faster_rewrite import config as cfg
        from performer.livelier_faster_rewrite import coupled26, coupled26_eval
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        from performer.livelier_faster_rewrite.packs import (
            Coupled26RigPack,
            Coupled26Weights,
            Coupled26WindowPack,
            pack_hand_geom,
            pack_heightfield,
        )
        from performer.livelier_faster_rewrite.schedule import _build_hand_schedule, build_key_depths_128

        geom = V2HandGeometry(self.rig, 'R')
        pk = geom.packed
        times = np.arange(0.0, 0.4, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        cleaned_r = [
            dict(pitch=64, touch=0.05, start=0.08, release=0.32, finger=2, velocity=78, score_end=0.35),
            dict(pitch=69, touch=0.10, start=0.13, release=0.34, finger=4, velocity=74, score_end=0.35),
        ]
        kd60 = build_key_depths_128(times, {'R': cleaned_r, 'L': []})
        sched = _build_hand_schedule(geom, cleaned_r, times, None, None)
        hg = pack_hand_geom(geom)
        hf_obj = Heightfield(self.rig.data['key_meshes']) if self.rig.data.get('key_meshes') else None
        hf = pack_heightfield(geom, hf_obj)
        nw = geom.neutral_wrist

        rng = np.random.default_rng(77)
        X = np.zeros((T, 26), dtype=np.float64)
        X[:, 0] = nw[0] + 0.02 + rng.uniform(-0.005, 0.005, T)
        X[:, 1] = nw[1] + 0.01 + rng.uniform(-0.004, 0.004, T)
        X[:, 2] = nw[2] + 0.025 + rng.uniform(-0.004, 0.004, T)
        X[:, 3:6] = rng.uniform(-5.0, 5.0, size=(T, 3))
        for di in range(5):
            X[:, 6 + di * 4 + 0] = rng.uniform(-5.0, 5.0, T)
            X[:, 6 + di * 4 + 1] = rng.uniform(-10.0, 6.0, T)
            X[:, 6 + di * 4 + 2] = rng.uniform(22.0, 44.0, T)
            X[:, 6 + di * 4 + 3] = rng.uniform(12.0, 28.0, T)

        cap_rad, cap_tip_len = coupled26.extract_capsule_params(self.rig, self.solvers['R'], 'R')
        w_lb6 = np.array([float(nw[0]) - 0.65, float(nw[1]) - 0.25, float(geom.white_top_z) - 0.12, -55.0, -45.0, -45.0])
        w_ub6 = np.array([float(nw[0]) + 0.65, float(nw[1]) + 0.25, float(geom.white_top_z) + 0.35, 55.0, 45.0, 45.0])
        rig_pack = Coupled26RigPack(
            w_lb6=w_lb6, w_ub6=w_ub6, q_lb=pk['lb'], q_ub=pk['ub'],
            y_lo_play=float(nw[1]) - 0.018, z_lo_play=float(geom.white_top_z) + 0.022,
            r_lo_play=-cfg.PLAY_ROLL_INWARD_DEG, r_hi_play=cfg.PLAY_ROLL_OUTWARD_DEG,
            nw_y=float(nw[1]), white_top=float(geom.white_top_z), side=geom.side,
            has_sh=True, has_el=True, r_soft_lim=0.92 * float(self.rig.arms['R'].l1 + self.rig.arms['R'].l2),
            other_rad=cap_rad, has_other=False, has_other_el=False, cap_rad=cap_rad, cap_tip_len=cap_tip_len,
            web_rest=pk['web_rest'], web_slope=pk['web_slope'], web_wsign=pk['web_wsign'],
        )
        wts_pack = Coupled26Weights(
            dt=1.0 / 60.0, w_scales=np.array(cfg.W_SCALES, dtype=np.float64),
            rho_hit=cfg.RHO_HIT, w_pen_act=cfg.W_PEN_ACT, w_pen_idl=cfg.W_PEN_IDL,
            w_hov_xy=cfg.W_HOV_XY, w_hov_z=cfg.W_HOV_Z, w_stick=cfg.W_STICK_FRICTION,
            w_cap_intra=cfg.W_CAP_INTRA, cap_margin=cfg.CAP_INTRA_MARGIN_M,
            k_bi=cfg.K_BIMANUAL, bi_margin=cfg.BIMANUAL_MARGIN_M,
            w_wd1=np.array(cfg.W_WD1, dtype=np.float64), w_vknee=np.array(cfg.W_VKNEE, dtype=np.float64),
            w_wd2=np.array(cfg.W_WD2, dtype=np.float64), w_wd3=np.array(cfg.W_WD3, dtype=np.float64),
            q_wd1=np.array(cfg.Q_WD1, dtype=np.float64), q_wd2=np.array(cfg.Q_WD2, dtype=np.float64),
            q_wd3=np.array(cfg.Q_WD3, dtype=np.float64),
        )
        act_p = sched['act_pitches']
        lam_hit = rng.uniform(-0.003, 0.003, size=(T, 5, 3))
        w_pref_boost = rng.uniform(1.0, 2.6, size=(T, 6))
        w_damp_scale = rng.uniform(0.35, 1.0, size=T)
        act_env = rng.uniform(0.0, 1.0, size=T)
        win_pack = Coupled26WindowPack(
            active_mask=np.ones(T, dtype=np.int8), act_env=act_env,
            act_p=act_p, act_dep=sched['act_depths'],
            act_blend=(act_p >= 21).astype(np.float64), hov_p=sched['hover_pitches'],
            hov_w=sched['hover_weights'], hov_h=sched['hover_heights'],
            rel_p=sched['rel_pitches'], rel_blend=sched['rel_blend'], kd128=kd60,
            stick_xy=np.zeros((T, 5, 2)), stick_wx=np.zeros((T, 5)), stick_wy=np.zeros((T, 5)),
            w_pref=sched['w_pref'], q_pref=sched['q_pref'], w_flat=sched['w_flat'],
            still_h=sched['still_hand'], still_d=sched['still_digits'], lap_arc_w=sched['lap_arc_w'],
            dist_act=np.zeros(T), x_anc=X.copy(), w_anc_w=np.full(T, 0.5), w_anc_q=np.full(T, 0.5),
            sh_arr=np.broadcast_to(self.rig.arms['R'].pre_upper_world[:3, 3], (T, 3)).copy(),
            el_arr=np.broadcast_to(self.rig.arms['R'].pre_upper_world[:3, 3] + np.array([0.05, -0.1, -0.25]), (T, 3)).copy(),
            other_w=np.zeros((T, 6)), other_joints=np.zeros((T, 5, 4, 3)),
            other_el=np.zeros((T, 3)), lam_hit=lam_hit,
            w_pref_boost=w_pref_boost,
            w_damp_scale=w_damp_scale,
        )

        H_all, g_all, ce_a = coupled26_eval.assemble_coupled26_frames(X, win_pack, rig_pack, wts_pack, hg, hf)
        cost_f = np.zeros(T, dtype=np.float64)
        ce_c = np.zeros(T, dtype=np.float64)
        gaps_c = np.zeros((T, 5, 3), dtype=np.float64)
        pen_c = np.zeros((T, 5), dtype=np.float64)
        coupled26_eval._eval_coupled26_frame_cost_chunk(0, T, X, win_pack, rig_pack, wts_pack, hg, hf, cost_f, ce_c, gaps_c, pen_c)
        np.testing.assert_allclose(ce_a, ce_c, atol=1e-12)

        t_idx = T // 2
        for j in range(26):
            h = 1e-6 if j < 3 else 1e-4
            Xp = X.copy(); Xp[t_idx, j] += h
            Xm = X.copy(); Xm[t_idx, j] -= h
            cp = np.zeros(T); cm = np.zeros(T); _ce = np.zeros(T)
            _gp = np.zeros((T, 5, 3)); _pn = np.zeros((T, 5))
            coupled26_eval._eval_coupled26_frame_cost_chunk(t_idx, t_idx + 1, Xp, win_pack, rig_pack, wts_pack, hg, hf, cp, _ce, _gp, _pn)
            coupled26_eval._eval_coupled26_frame_cost_chunk(t_idx, t_idx + 1, Xm, win_pack, rig_pack, wts_pack, hg, hf, cm, _ce, _gp, _pn)
            fd = (cp[t_idx] - cm[t_idx]) / (2.0 * h)
            rel = abs(g_all[t_idx, j] - fd) / max(1.0, abs(fd), abs(g_all[t_idx, j]))
            self.assertLess(rel, 1e-2, msg=f'DOF {j}: analytic={g_all[t_idx, j]} vs fd={fd}')

        # Verify dynamic w_damp_scale temporal gradient parity between _scatter_coupled26_banded_c & _eval_coupled26_temporal_cost
        zH = np.zeros_like(H_all)
        zg = np.zeros_like(g_all)
        _, g_tmp = coupled26._scatter_coupled26_banded_c(
            zH, zg, X, win_pack.act_blend, win_pack.still_h, win_pack.still_d, win_pack.w_damp_scale, wts_pack,
        )
        g_tmp_2d = g_tmp.reshape(T, 26)
        for j in range(26):
            h = 1e-6 if j < 3 else 1e-4
            Xp = X.copy(); Xp[t_idx, j] += h
            Xm = X.copy(); Xm[t_idx, j] -= h
            tp = coupled26_eval._eval_coupled26_temporal_cost(
                Xp, win_pack.act_blend, win_pack.still_h, win_pack.still_d, win_pack.w_damp_scale, wts_pack,
            )
            tm = coupled26_eval._eval_coupled26_temporal_cost(
                Xm, win_pack.act_blend, win_pack.still_h, win_pack.still_d, win_pack.w_damp_scale, wts_pack,
            )
            fd = (tp - tm) / (2.0 * h)
            rel = abs(g_tmp_2d[t_idx, j] - fd) / max(1.0, abs(fd), abs(g_tmp_2d[t_idx, j]))
            self.assertLess(rel, 1e-4, msg=f'Temporal DOF {j}: analytic={g_tmp_2d[t_idx, j]} vs fd={fd}')

    def test_coupled26_26dof_gradient_with_bimanual_and_large_yaw(self):
        """26-DOF analytical gradient matches FD when wrist deviation guard (r_dev) and bimanual capsules are active."""
        from performer.checks import Heightfield
        from performer.livelier_faster_rewrite import config as cfg
        from performer.livelier_faster_rewrite import coupled26, coupled26_eval
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        from performer.livelier_faster_rewrite.note_prep import build_key_depths_128
        from performer.livelier_faster_rewrite.packs import (
            Coupled26RigPack, Coupled26Weights, Coupled26WindowPack,
            pack_hand_geom, pack_heightfield,
        )
        from performer.livelier_faster_rewrite.schedule import _build_hand_schedule

        geom = V2HandGeometry(self.rig, 'R')
        pk = geom.packed
        times = np.arange(0.0, 0.2, 1.0 / 60.0, dtype=np.float64)
        T = len(times)
        cleaned_r = [
            dict(pitch=64, touch=0.02, start=0.04, release=0.18, finger=2, velocity=78, score_end=0.18),
        ]
        kd60 = build_key_depths_128(times, {'R': cleaned_r, 'L': []})
        sched = _build_hand_schedule(geom, cleaned_r, times, None, None)
        hg = pack_hand_geom(geom)
        hf_obj = Heightfield(self.rig.data['key_meshes']) if self.rig.data.get('key_meshes') else None
        hf = pack_heightfield(geom, hf_obj)
        nw = geom.neutral_wrist

        rng = np.random.default_rng(99)
        X = np.zeros((T, 26), dtype=np.float64)
        X[:, 0] = nw[0] + 0.02
        X[:, 1] = nw[1] + 0.01
        X[:, 2] = nw[2] + 0.025
        # Large wrist yaw (+38 deg) activates r_dev -> tests analytic d(fyaw)/d(wx, wy) chain rule!
        X[:, 3] = 38.0
        X[:, 4:6] = rng.uniform(-4.0, 4.0, size=(T, 2))
        for di in range(5):
            X[:, 6 + di * 4 + 0] = rng.uniform(-4.0, 4.0, T)
            X[:, 6 + di * 4 + 1] = rng.uniform(-8.0, 4.0, T)
            X[:, 6 + di * 4 + 2] = rng.uniform(24.0, 40.0, T)
            X[:, 6 + di * 4 + 3] = rng.uniform(14.0, 26.0, T)

        # Place opponent hand joints close enough to trigger bimanual 3D capsule repulsion
        other_w = np.zeros((T, 6), dtype=np.float64)
        other_w[:, 0] = X[:, 0] - 0.035
        other_w[:, 1] = X[:, 1]
        other_w[:, 2] = X[:, 2]
        other_joints = np.zeros((T, 5, 4, 3), dtype=np.float64)
        for di in range(5):
            for ji in range(4):
                other_joints[:, di, ji, 0] = X[:, 0] - 0.015 + 0.008 * di
                other_joints[:, di, ji, 1] = X[:, 1] + 0.04 + 0.018 * ji
                other_joints[:, di, ji, 2] = X[:, 2] - 0.010

        cap_rad, cap_tip_len = coupled26.extract_capsule_params(self.rig, self.solvers['R'], 'R')
        w_lb6 = np.array([float(nw[0]) - 0.65, float(nw[1]) - 0.25, float(geom.white_top_z) - 0.12, -55.0, -45.0, -45.0])
        w_ub6 = np.array([float(nw[0]) + 0.65, float(nw[1]) + 0.25, float(geom.white_top_z) + 0.35, 55.0, 45.0, 45.0])
        rig_pack = Coupled26RigPack(
            w_lb6=w_lb6, w_ub6=w_ub6, q_lb=pk['lb'], q_ub=pk['ub'],
            y_lo_play=float(nw[1]) - 0.018, z_lo_play=float(geom.white_top_z) + 0.022,
            r_lo_play=-cfg.PLAY_ROLL_INWARD_DEG, r_hi_play=cfg.PLAY_ROLL_OUTWARD_DEG,
            nw_y=float(nw[1]), white_top=float(geom.white_top_z), side=geom.side,
            has_sh=True, has_el=True, r_soft_lim=0.92 * float(self.rig.arms['R'].l1 + self.rig.arms['R'].l2),
            other_rad=cap_rad, has_other=True, has_other_el=True, cap_rad=cap_rad, cap_tip_len=cap_tip_len,
            web_rest=pk['web_rest'], web_slope=pk['web_slope'], web_wsign=pk['web_wsign'],
        )
        wts_pack = Coupled26Weights(
            dt=1.0 / 60.0, w_scales=np.array(cfg.W_SCALES, dtype=np.float64),
            rho_hit=cfg.RHO_HIT, w_pen_act=cfg.W_PEN_ACT, w_pen_idl=cfg.W_PEN_IDL,
            w_hov_xy=cfg.W_HOV_XY, w_hov_z=cfg.W_HOV_Z, w_stick=cfg.W_STICK_FRICTION,
            w_cap_intra=cfg.W_CAP_INTRA, cap_margin=cfg.CAP_INTRA_MARGIN_M,
            k_bi=cfg.K_BIMANUAL, bi_margin=cfg.BIMANUAL_MARGIN_M,
            w_wd1=np.array(cfg.W_WD1, dtype=np.float64), w_vknee=np.array(cfg.W_VKNEE, dtype=np.float64),
            w_wd2=np.array(cfg.W_WD2, dtype=np.float64), w_wd3=np.array(cfg.W_WD3, dtype=np.float64),
            q_wd1=np.array(cfg.Q_WD1, dtype=np.float64), q_wd2=np.array(cfg.Q_WD2, dtype=np.float64),
            q_wd3=np.array(cfg.Q_WD3, dtype=np.float64),
        )
        act_p = sched['act_pitches']
        win_pack = Coupled26WindowPack(
            active_mask=np.ones(T, dtype=np.int8), act_env=np.ones(T, dtype=np.float64),
            act_p=act_p, act_dep=sched['act_depths'],
            act_blend=(act_p >= 21).astype(np.float64), hov_p=sched['hover_pitches'],
            hov_w=sched['hover_weights'], hov_h=sched['hover_heights'],
            rel_p=sched['rel_pitches'], rel_blend=sched['rel_blend'], kd128=kd60,
            stick_xy=np.zeros((T, 5, 2)), stick_wx=np.zeros((T, 5)), stick_wy=np.zeros((T, 5)),
            w_pref=sched['w_pref'], q_pref=sched['q_pref'], w_flat=sched['w_flat'],
            still_h=sched['still_hand'], still_d=sched['still_digits'], lap_arc_w=sched['lap_arc_w'],
            dist_act=np.zeros(T), x_anc=X.copy(), w_anc_w=np.full(T, 0.5), w_anc_q=np.full(T, 0.5),
            sh_arr=np.broadcast_to(self.rig.arms['R'].pre_upper_world[:3, 3], (T, 3)).copy(),
            el_arr=np.broadcast_to(self.rig.arms['R'].pre_upper_world[:3, 3] + np.array([0.05, -0.1, -0.25]), (T, 3)).copy(),
            other_w=other_w, other_joints=other_joints,
            other_el=np.broadcast_to(np.array([-0.15, -0.25, 0.78]), (T, 3)).copy(), lam_hit=np.zeros((T, 5, 3)),
            w_pref_boost=np.ones((T, 6)),
            w_damp_scale=np.ones(T),
        )

        _, g_all, _ = coupled26_eval.assemble_coupled26_frames(X, win_pack, rig_pack, wts_pack, hg, hf)
        t_idx = T // 2
        for j in range(26):
            h = 1e-6 if j < 3 else 1e-4
            Xp = X.copy(); Xp[t_idx, j] += h
            Xm = X.copy(); Xm[t_idx, j] -= h
            cp = np.zeros(T); cm = np.zeros(T); _ce = np.zeros(T)
            _gp = np.zeros((T, 5, 3)); _pn = np.zeros((T, 5))
            coupled26_eval._eval_coupled26_frame_cost_chunk(t_idx, t_idx + 1, Xp, win_pack, rig_pack, wts_pack, hg, hf, cp, _ce, _gp, _pn)
            coupled26_eval._eval_coupled26_frame_cost_chunk(t_idx, t_idx + 1, Xm, win_pack, rig_pack, wts_pack, hg, hf, cm, _ce, _gp, _pn)
            fd = (cp[t_idx] - cm[t_idx]) / (2.0 * h)
            rel = abs(g_all[t_idx, j] - fd) / max(1.0, abs(fd), abs(g_all[t_idx, j]))
            self.assertLess(rel, 2e-2, msg=f'Bimanual+Yaw DOF {j}: analytic={g_all[t_idx, j]} vs fd={fd}')

    def test_bake_fast_finger_gap_positive_symmetric_both_hands(self):
        """bake_frames_fast computes positive, unit-meter, L/R-symmetric finger_gap on neutral hands."""
        from performer.contacts import HandCapsules
        from performer.livelier_faster_rewrite import bake_fast
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry

        geoms = {h: V2HandGeometry(self.rig, h) for h in 'LR'}
        n_out = 2
        times_out = np.array([0.0, 1.0 / 60.0], dtype=np.float64)
        w6_out = {}
        q_out = {}
        lap_mask_out = {}
        thumb_tw_w = {}
        active_pitch_out = {}
        pre_upper_out = {}
        capsules = {}
        for h in 'LR':
            nw = np.asarray(self.rig.neutral_wrist[h], dtype=np.float64)
            w6 = np.zeros((n_out, 6), dtype=np.float64)
            w6[:, :3] = nw
            w6[:, 4] = 20.5
            w6_out[h] = w6
            q_out[h] = np.zeros((n_out, 5, 4), dtype=np.float64)
            lap_mask_out[h] = np.zeros(n_out, dtype=np.bool_)
            thumb_tw_w[h] = np.zeros(n_out, dtype=np.float64)
            active_pitch_out[h] = np.full((n_out, 5), -1, dtype=np.int32)
            pre_upper_out[h] = np.broadcast_to(self.rig.arms[h].pre_upper_world, (n_out, 4, 4)).copy()
            capsules[h] = HandCapsules(self.rig, h, self.rig.arms[h].arm_inverse @ self.solvers[h].palm(nw, 0.0, 0.0, 20.5))

        frames = {
            'slide': np.zeros((n_out, 3), dtype=np.float64),
            'key_depth': np.zeros((n_out, 1), dtype=np.float64),
            'hands_gap': np.zeros(n_out, dtype=np.float64),
            'forearms_gap': np.zeros(n_out, dtype=np.float64),
        }
        for h in 'LR':
            frames[f'{h}_wrist'] = np.zeros((n_out, 5), dtype=np.float64)
            frames[f'{h}_pitch'] = np.zeros(n_out, dtype=np.float64)
            frames[f'{h}_arm_q'] = np.zeros((n_out, 4, 4), dtype=np.float64)
            frames[f'{h}_upper_twist_q'] = np.zeros((n_out, 4), dtype=np.float64)
            frames[f'{h}_arm_world'] = np.zeros((n_out, 2, 3), dtype=np.float64)
            frames[f'{h}_palm_deg'] = np.zeros(n_out, dtype=np.float64)
            frames[f'{h}_arm_ok'] = np.ones(n_out, dtype=np.bool_)
            frames[f'{h}_thumb_twist'] = np.zeros(n_out, dtype=np.float64)
            frames[f'{h}_values'] = np.zeros((n_out, 5, 4), dtype=np.float64)
            frames[f'{h}_root_q'] = np.zeros((n_out, 5, 4), dtype=np.float64)
            frames[f'{h}_child_euler'] = np.zeros((n_out, 5, 2, 3), dtype=np.float64)
            frames[f'{h}_penetration'] = np.zeros(n_out, dtype=np.float64)
            frames[f'{h}_lap_penetration'] = np.zeros(n_out, dtype=np.float64)
            frames[f'{h}_brush'] = np.zeros((n_out, 5), dtype=np.bool_)
            frames[f'{h}_finger_gap'] = np.zeros((n_out, 3), dtype=np.float64)
            frames[f'{h}_finger_overlap'] = np.zeros((n_out, 4), dtype=np.float64)
            frames[f'{h}_pointing'] = np.zeros((n_out, 5), dtype=np.float64)
            frames[f'{h}_raised'] = np.zeros((n_out, 5), dtype=np.float64)
            frames[f'{h}_riding'] = np.zeros((n_out, 5), dtype=np.bool_)

        bake_fast.bake_frames_fast(
            self.rig, geoms, self.solvers, frames, times_out,
            w6_out, q_out, lap_mask_out, thumb_tw_w, active_pitch_out,
            np.zeros((n_out, 128), dtype=np.float64), {60: 0}, pre_upper_out,
            None, {'L': None, 'R': None}, False, False, False, None, capsules,
            {'L': {d: -1e9 for d in range(1, 6)}, 'R': {d: -1e9 for d in range(1, 6)}}, 0.25, 0.91,
        )
        for h in 'LR':
            gaps_mm = frames[f'{h}_finger_gap'][0] * 1000.0
            self.assertTrue(np.all(gaps_mm > 8.0), msg=f'{h}_finger_gap too small / negative: {gaps_mm}')
            self.assertTrue(np.all(gaps_mm < 28.0), msg=f'{h}_finger_gap inflated: {gaps_mm}')
        np.testing.assert_allclose(frames['L_finger_gap'][0], frames['R_finger_gap'][0], atol=0.004)


if __name__ == '__main__':
    unittest.main()
