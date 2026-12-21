"""Unit tests for upstream MusicalIntent analysis, touch-regime separation, and Torso/Eyes integration."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from performer.musical_intent import analyze_musical_intent


def _make_note(nid, hand, onset, dur, pitch, velocity, finger=3, score_end=None):
    return dict(
        id=nid, hand=hand, onset=onset, touch=max(0.0, onset - 0.035),
        release=onset + dur, score_end=(onset + dur if score_end is None else score_end),
        pitch=pitch, velocity=velocity, finger=finger,
    )


class TestMusicalIntent(unittest.TestCase):
    def test_temperament_classification(self):
        # Restrained calm piece (slow soft single notes)
        calm_notes = [
            _make_note(i, 'R' if i % 2 else 'L', 0.5 + i * 0.65, 0.55, 60 + (i % 7), 48 + (i % 10))
            for i in range(40)
        ]
        mi_calm = analyze_musical_intent(calm_notes)
        self.assertEqual(mi_calm.temperament, 'restrained')

        # Virtuoso energetic piece (fast punchy 16th-note runs + accents)
        fast_notes = [
            _make_note(i, 'R' if i % 2 else 'L', 0.5 + i * 0.11, 0.09, 60 + (i % 12), 78 + (18 if i % 4 == 0 else 0))
            for i in range(80)
        ]
        mi_fast = analyze_musical_intent(fast_notes)
        self.assertEqual(mi_fast.temperament, 'virtuoso_energetic')
        # Fast piece must keep eyes wide open (minimal soft_lid)
        self.assertLess(float(mi_fast.soft_lid.max()), 0.06)

    def test_light_vs_heavy_touch_separation(self):
        notes = []
        nid = 0
        # Soft LH accompaniment (vel 42) vs loud accented RH chords (vel 92)
        for bar in range(6):
            t0 = 1.0 + bar * 2.0
            for b in range(4):
                notes.append(_make_note(nid, 'L', t0 + b * 0.5, 0.42, 48 + (b % 3) * 4, 42))
                nid += 1
            for p in (72, 76, 79):
                notes.append(_make_note(nid, 'R', t0, 0.75, p, 92, score_end=t0 + 1.2))
                nid += 1
        mi = analyze_musical_intent(notes)
        acc_L = np.mean([c['accent_salience'] for c in mi.hand_clusters['L']])
        acc_R = np.mean([c['accent_salience'] for c in mi.hand_clusters['R']])
        car_L = np.mean([c['w_caress'] for c in mi.hand_clusters['L']])
        bal_R = np.mean([c['w_ballistic'] for c in mi.hand_clusters['R']])
        self.assertGreater(acc_R, acc_L + 0.45)
        self.assertGreater(car_L, 0.65)
        self.assertGreater(bal_R, 0.40)

    def test_slow_blink_leap_safety(self):
        # Place a huge 2-octave RH leap right at t=5.0s; ensure no slow-blink overlaps [4.65, 5.20]
        notes = []
        nid = 0
        for i in range(6):
            notes.append(_make_note(nid, 'R', 0.5 + i * 0.65, 0.50, 60 + i, 74))
            nid += 1
        # Leap from pitch 65 -> pitch 89 (> 30 cm) at t=5.0
        notes.append(_make_note(nid, 'R', 5.0, 0.60, 89, 86))
        nid += 1
        for i in range(6):
            notes.append(_make_note(nid, 'R', 5.7 + i * 0.65, 0.50, 88 - i, 72))
            nid += 1
        mi = analyze_musical_intent(notes)
        for ev in mi.slow_blink_events:
            t_mid = ev['start'] + 0.5 * (ev['close_s'] + ev['hold_s'] + ev['open_s'])
            self.assertFalse(4.65 <= t_mid <= 5.20, msg=f'Slow blink overlapped major leap at t={t_mid:.2f}s')

    def test_torso_batch_parity_with_musical_intent(self):
        rig_path = os.environ.get('PIANOMOTION_TEST_RIG')
        if not rig_path or not Path(rig_path).is_file():
            self.skipTest('PIANOMOTION_TEST_RIG not set')
        from performer.kinematics import Rig
        from performer.torso import Torso

        rig = Rig(Path(rig_path))
        notes = []
        nid = 0
        for k in range(20):
            t = 0.5 + k * 0.45
            notes.append(_make_note(nid, 'L', t, 0.38, 48 + (k % 5) * 2, 46 + (k % 3) * 4))
            nid += 1
            notes.append(_make_note(nid, 'R', t, 0.40, 72 + (k % 6) * 2, 78 + (14 if k % 4 == 0 else 0)))
            nid += 1
        mi = analyze_musical_intent(notes)
        torso = Torso(rig.data['torso'], rig.arms, calm_still=False)
        rows = [(n['onset'], 0.04 * (1 if n['hand'] == 'R' else -1), 0.7) for n in notes]
        reach = {h: [(n['onset'], 0.65, 0.7) for n in notes if n['hand'] == h] for h in 'LR'}
        events = [(n['onset'], n['release'], n['velocity'], -1.0 if n['hand'] == 'L' else 1.0,
                   0.15 if n['hand'] == 'R' else -0.15, 0.65) for n in notes]
        torso.set_notes(rows, 0.5, 9.5, reach, events, musical_intent=mi)

        ts = np.linspace(0.5, 9.0, 25)
        sq_b, pre_b, col_b, sl_b, nk_b = torso.pose_batch(ts)
        for i, t in enumerate(ts):
            sq_s, pre_s, col_s, sl_s = torso.pose(float(t))
            nk_s = torso.neck_world(float(t))
            np.testing.assert_allclose(sl_b[i], sl_s, atol=1e-6)
            np.testing.assert_allclose(nk_b[i], nk_s, atol=1e-5)
            for h in 'LR':
                np.testing.assert_allclose(pre_b[h][i], pre_s[h], atol=1e-5)
                if h in col_s:
                    dot = abs(float(np.dot(col_b[h][i], col_s[h])))
                    self.assertGreater(dot, 0.999999)

    def test_climax_vs_quiet_touch_dynamics_contrast(self):
        rig_path = os.environ.get('PIANOMOTION_TEST_RIG')
        if not rig_path or not Path(rig_path).is_file():
            self.skipTest('PIANOMOTION_TEST_RIG not set')
        from performer.livelier_faster_rewrite.biomechanics import eval_wrist_playing_corridor
        from performer.livelier_faster_rewrite.geometry import V2HandGeometry
        from performer.livelier_faster_rewrite.schedule import _build_hand_schedule
        from performer.kinematics import Rig

        rig = Rig(Path(rig_path))
        geom = V2HandGeometry(rig, 'R')
        # Construct two identical chord-strike phrases: quiet (vel=42) followed by loud climax (vel=108)
        notes = []
        nid = 1
        # Quiet phrase (0.5..4.5 s)
        for k in range(8):
            t = 0.5 + k * 0.45
            notes.append(_make_note(nid, 'R', t, 0.16, 64, 42, finger=2))
            nid += 1
            notes.append(_make_note(nid, 'R', t, 0.16, 67, 42, finger=4))
            nid += 1
        # Climax phrase (6.0..10.0 s) with strong dense chords
        for k in range(12):
            t = 6.0 + k * 0.28
            for f, p in ((1, 60), (2, 64), (3, 67), (5, 72)):
                notes.append(_make_note(nid, 'R', t, 0.12, p, 108, finger=f))
                nid += 1
        mi = analyze_musical_intent(notes)
        cleaned = [
            dict(
                id=n['id'], hand=n['hand'], finger=n['finger'], pitch=n['pitch'],
                velocity=n['velocity'], touch=n['touch'], start=n['onset'],
                release=n['release'], score_end=n['score_end'],
            )
            for n in notes
        ]
        times = np.arange(0.0, 10.5, 1.0 / 60.0, dtype=np.float64)
        sched = _build_hand_schedule(geom, cleaned, times, None, None, musical_intent=mi)
        wz = sched['w_pref'][:, 2]
        q_mask = (times >= 1.0) & (times <= 4.2)
        c_mask = (times >= 6.4) & (times <= 9.6)
        q_span = float(np.max(wz[q_mask]) - np.min(wz[q_mask]))
        c_span = float(np.max(wz[c_mask]) - np.min(wz[c_mask]))
        self.assertGreater(c_span, q_span * 1.5)

        # Air corridor headroom must exceed active playing ceiling by >= 10 cm for climax lifts
        w_lb6 = np.array([-1.0, -0.5, 0.5, -60.0, -45.0, -45.0])
        w_ub6 = np.array([1.0, 0.5, 1.2, 60.0, 45.0, 45.0])
        b_play = eval_wrist_playing_corridor(0.0, 1.0, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        b_air = eval_wrist_playing_corridor(0.0, 0.0, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        self.assertGreaterEqual(b_air[3] - b_play[3], 0.10)

        # Rollback switch PIANOMOTION_CLIMAX_DYNAMICS=0 reduces climax lift excursion cleanly
        prev_env = os.environ.get('PIANOMOTION_CLIMAX_DYNAMICS')
        try:
            os.environ['PIANOMOTION_CLIMAX_DYNAMICS'] = '0'
            sched_off = _build_hand_schedule(geom, cleaned, times, None, None, musical_intent=mi)
            c_span_off = float(np.max(sched_off['w_pref'][c_mask, 2]) - np.min(sched_off['w_pref'][c_mask, 2]))
            self.assertGreater(c_span, c_span_off)
        finally:
            if prev_env is None:
                os.environ.pop('PIANOMOTION_CLIMAX_DYNAMICS', None)
            else:
                os.environ['PIANOMOTION_CLIMAX_DYNAMICS'] = prev_env

    def test_wrist_spring_damper_and_sculpted_arch_floor(self):
        from performer.livelier_faster_rewrite.config import (
            PLAY_PITCH_FLOOR_DEG,
            PLAY_PITCH_NOMINAL_DEG,
            POSTURE_PIP_LO,
            SHAPE_CARESS,
            SHAPE_IDLE_OPEN,
            WRIST_PITCH_OMEGA_N,
            WRIST_PITCH_ZETA,
            WRIST_ROLL_OMEGA_N,
            WRIST_ROLL_ZETA,
            WRIST_YAW_OMEGA_N,
            WRIST_YAW_ZETA,
        )
        from performer.livelier_faster_rewrite.expression import _spring_damper_1d

        # Sculpted arch floor (prevents fp64 flat-plank collapse while keeping lyrical contrast)
        self.assertGreaterEqual(PLAY_PITCH_NOMINAL_DEG, 15.5)
        self.assertGreaterEqual(PLAY_PITCH_FLOOR_DEG, 7.5)
        self.assertTrue(all(v >= 14.0 for v in POSTURE_PIP_LO))
        for d in (2, 3, 4, 5):
            self.assertGreaterEqual(float(SHAPE_CARESS[d][2]), 19.0)
            self.assertLessEqual(float(SHAPE_IDLE_OPEN[d][1]), 0.0)
            self.assertGreaterEqual(float(SHAPE_IDLE_OPEN[d][2]), 20.0)

        # Causal 2nd-order spring-damper: DC gain = 1, causal lag, stable at both 30 Hz and 60 Hz
        for hz in (30.0, 60.0):
            dt = 1.0 / hz
            n = int(round(2.0 * hz))
            u = np.zeros(n, dtype=np.float64)
            k0 = int(round(0.2 * hz))
            u[k0:] = 10.0
            for wn, zeta in (
                (WRIST_PITCH_OMEGA_N, WRIST_PITCH_ZETA),
                (WRIST_ROLL_OMEGA_N, WRIST_ROLL_ZETA),
                (WRIST_YAW_OMEGA_N, WRIST_YAW_ZETA),
            ):
                y = _spring_damper_1d(u, dt, wn, zeta, x_clip=25.0)
                self.assertEqual(y.shape, (n,))
                self.assertTrue(np.all(np.isfinite(y)))
                self.assertAlmostEqual(float(y[k0 - 1]), 0.0, places=6)
                self.assertGreater(float(y[k0 + 2]), 0.0)
                self.assertLess(float(y[k0 + 1]), 10.0)
                self.assertAlmostEqual(float(y[-1]), 10.0, delta=0.15)


if __name__ == '__main__':
    unittest.main()
