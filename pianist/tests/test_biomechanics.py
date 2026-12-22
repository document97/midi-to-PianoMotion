"""Finite-difference gradient verification for single-source hand biomechanics (`livelier_faster_rewrite/biomechanics.py`).

Run after editing any hand-shape preset in `livelier_faster_rewrite/config.py` or formula in `livelier_faster_rewrite/biomechanics.py`
to guarantee 1-to-1 consistency between analytical Gauss-Newton derivatives and scalar line-search costs.
"""
import unittest
import warnings

import numpy as np

from performer.livelier_faster_rewrite import biomechanics as bio
from performer.livelier_faster_rewrite import config as cfg


class TestBiomechanicsGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('error', category=Warning, module='numba')

    def test_config_invariants(self):
        """Anatomical corridor bounds and stiffness tables remain well-ordered and finite."""
        for di in range(4):
            self.assertLess(cfg.POSTURE_PIP_LO[di], cfg.POSTURE_PIP_HI[di])
            self.assertLess(cfg.POSTURE_DIP_LO[di], cfg.POSTURE_DIP_HI[di])
        for pa in range(4):
            self.assertLess(cfg.WEB_MIN_SPREAD_DEG[pa], cfg.WEB_MAX_SPREAD_DEG[pa])
            self.assertGreaterEqual(cfg.WEB_PREF_SPREAD_DEG[pa], cfg.WEB_MIN_SPREAD_DEG[pa])
            self.assertLessEqual(cfg.WEB_PREF_SPREAD_DEG[pa], cfg.WEB_MAX_SPREAD_DEG[pa])
            self.assertGreater(cfg.JT_MCP_MAX_DIFF_DEG[pa], 0.0)
        self.assertGreater(cfg.C2_HINGE_DELTA_DEG, 0.0)
        self.assertLess(cfg.PLAY_PITCH_FLOOR_DEG, cfg.PLAY_PITCH_CEIL_DEG)

    def test_smooth_hinge_fd(self):
        eps = 1e-6
        for delta in (0.5, 1.5, 2.5, 5.0):
            for x in (-2.0, -0.1, 0.0, 0.25 * delta, 0.85 * delta, delta, 1.8 * delta, 5.0 * delta):
                v, dv = bio.smooth_hinge(x, delta)
                vp, _ = bio.smooth_hinge(x + eps, delta)
                vm, _ = bio.smooth_hinge(x - eps, delta)
                fd = (vp - vm) / (2.0 * eps)
                tol = max(1e-7, eps / delta)
                self.assertAlmostEqual(dv, fd, delta=tol, msg=f'x={x}, delta={delta}')
                self.assertGreaterEqual(v, 0.0)

    def test_eval_digit_arch_walls_fd(self):
        eps = 1e-6
        rng = np.random.default_rng(123)

        def eval_cg(di, q, qp, dep, act_u, wf, asc, wsc):
            ra0, w0, ra1, w1, ra2, w2, ra3, w3, rl, drl, rm, drm, rp, drp, rd, drd = bio.eval_digit_arch_walls(
                di, q[0], q[1], q[2], q[3], qp[0], qp[1], qp[2], qp[3], dep, act_u, wf, asc, wsc,
            )
            cost = 0.5 * (ra0 * ra0 + ra1 * ra1 + ra2 * ra2 + ra3 * ra3 + rl * rl + rm * rm + rp * rp + rd * rd)
            grad = np.array([ra0 * w0 + rl * drl, ra1 * w1 + rm * drm, ra2 * w2 + rp * drp, ra3 * w3 + rd * drd])
            return cost, grad

        for di in range(5):
            for _ in range(15):
                q = rng.uniform([-24.0, -28.0, -5.0, -8.0], [24.0, 28.0, 88.0, 68.0])
                qp = rng.uniform([-6.0, -6.0, 12.0, 6.0], [6.0, 6.0, 48.0, 32.0])
                dep = float(rng.uniform(0.0, cfg.KEY_TRAVEL))
                act_u = float(rng.choice([0.0, 0.35, 1.0]))
                wf = float(rng.uniform(0.0, 1.0))
                asc = float(rng.uniform(0.25, 1.0))
                wsc = float(rng.uniform(0.0, 1.0))
                _, g0 = eval_cg(di, q, qp, dep, act_u, wf, asc, wsc)
                for j in range(4):
                    qp_ = q.copy()
                    qp_[j] += eps
                    qm_ = q.copy()
                    qm_[j] -= eps
                    cp, _ = eval_cg(di, qp_, qp, dep, act_u, wf, asc, wsc)
                    cm, _ = eval_cg(di, qm_, qp, dep, act_u, wf, asc, wsc)
                    fd = (cp - cm) / (2.0 * eps)
                    self.assertAlmostEqual(g0[j], fd, delta=1e-4 * max(1.0, abs(fd)), msg=f'di={di} j={j}')

    def test_eval_pip_dip_synergy_fd(self):
        eps = 1e-6
        for di in range(5):
            for q2 in (-5.0, 18.0, 52.0):
                for q3 in (-2.0, 14.0, 42.0):
                    for act_u in (0.0, 0.5, 1.0):
                        r, j2, j3 = bio.eval_pip_dip_synergy(di, q2, q3, act_u, 0.85)
                        rp2 = bio.eval_pip_dip_synergy(di, q2 + eps, q3, act_u, 0.85)[0]
                        rm2 = bio.eval_pip_dip_synergy(di, q2 - eps, q3, act_u, 0.85)[0]
                        rp3 = bio.eval_pip_dip_synergy(di, q2, q3 + eps, act_u, 0.85)[0]
                        rm3 = bio.eval_pip_dip_synergy(di, q2, q3 - eps, act_u, 0.85)[0]
                        self.assertAlmostEqual(j2, (rp2 - rm2) / (2.0 * eps), delta=1e-7)
                        self.assertAlmostEqual(j3, (rp3 - rm3) / (2.0 * eps), delta=1e-7)
                        if di == 0:
                            self.assertEqual(r, 0.0)

    def test_eval_collateral_ligament_fd(self):
        eps = 1e-6
        for di in range(1, 5):
            for q0 in (-24.0, -12.0, 0.0, 12.0, 24.0):
                for q1 in (-55.0, -32.0, -18.0, -4.0, 12.0):
                    for wf in (0.0, 0.45):
                        _, jc0, jc1 = bio.eval_collateral_ligament(di, q0, q1, -18.0, 18.0, wf, 1.0)
                        rp0 = bio.eval_collateral_ligament(di, q0 + eps, q1, -18.0, 18.0, wf, 1.0)[0]
                        rm0 = bio.eval_collateral_ligament(di, q0 - eps, q1, -18.0, 18.0, wf, 1.0)[0]
                        rp1 = bio.eval_collateral_ligament(di, q0, q1 + eps, -18.0, 18.0, wf, 1.0)[0]
                        rm1 = bio.eval_collateral_ligament(di, q0, q1 - eps, -18.0, 18.0, wf, 1.0)[0]
                        self.assertAlmostEqual(jc0, (rp0 - rm0) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jc0)))
                        self.assertAlmostEqual(jc1, (rp1 - rm1) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jc1)))

    def test_eval_web_spread_pair_fd(self):
        eps = 1e-6
        for pa in range(4):
            for qa0 in (-20.0, -4.0, 0.0, 16.0):
                for qb0 in (-20.0, 3.0, 18.0):
                    _, jaw, jbw, _, jal, jbl = bio.eval_web_spread_pair(pa, qa0, qb0, 6.0, 0.9, 1.0, -1.0, 0.25, 1.0)
                    rwp_a, _, _, rlp_a, _, _ = bio.eval_web_spread_pair(pa, qa0 + eps, qb0, 6.0, 0.9, 1.0, -1.0, 0.25, 1.0)
                    rwm_a, _, _, rlm_a, _, _ = bio.eval_web_spread_pair(pa, qa0 - eps, qb0, 6.0, 0.9, 1.0, -1.0, 0.25, 1.0)
                    rwp_b, _, _, rlp_b, _, _ = bio.eval_web_spread_pair(pa, qa0, qb0 + eps, 6.0, 0.9, 1.0, -1.0, 0.25, 1.0)
                    rwm_b, _, _, rlm_b, _, _ = bio.eval_web_spread_pair(pa, qa0, qb0 - eps, 6.0, 0.9, 1.0, -1.0, 0.25, 1.0)
                    self.assertAlmostEqual(jaw, (rwp_a - rwm_a) / (2.0 * eps), delta=1e-6)
                    self.assertAlmostEqual(jbw, (rwp_b - rwm_b) / (2.0 * eps), delta=1e-6)
                    self.assertAlmostEqual(jal, (rlp_a - rlm_a) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jal)))
                    self.assertAlmostEqual(jbl, (rlp_b - rlm_b) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jbl)))

    def test_eval_web_fan_equalization_fd(self):
        eps = 1e-6
        rng = np.random.default_rng(42)

        def eval_cg(qs, acts, wf, s_anat, sl):
            (r12, j12_2, j12_3, j12_4,
             r23, j23_3, j23_4, j23_5,
             r13, j13_2, j13_3, j13_4, j13_5) = bio.eval_web_fan_equalization(
                qs[0], qs[1], qs[2], qs[3],
                -4.0, -3.1, 4.1, sl, sl, sl, 1.0, 1.0, 1.0, 1.0,
                acts[0], acts[1], acts[2], wf, s_anat,
            )
            cost = 0.5 * (r12 * r12 + r23 * r23 + r13 * r13)
            grad = np.array([
                j12_2 * r12 + j13_2 * r13,
                j12_3 * r12 + j23_3 * r23 + j13_3 * r13,
                j12_4 * r12 + j23_4 * r23 + j13_4 * r13,
                j23_5 * r23 + j13_5 * r13,
            ])
            return cost, grad

        for sl in (-1.0, 1.0):
            for acts in ((0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 0.0)):
                for wf in (0.0, 0.5, 1.0):
                    qs = rng.uniform(-22.0, 22.0, size=4)
                    _, g0 = eval_cg(qs, acts, wf, 0.9, sl)
                    for k in range(4):
                        qp = qs.copy(); qp[k] += eps
                        qm = qs.copy(); qm[k] -= eps
                        cp, _ = eval_cg(qp, acts, wf, 0.9, sl)
                        cm, _ = eval_cg(qm, acts, wf, 0.9, sl)
                        fd = (cp - cm) / (2.0 * eps)
                        self.assertAlmostEqual(g0[k], fd, delta=1e-4 * max(1.0, abs(fd)))

    def test_eval_wrist_dev_guard_fd(self):
        eps = 1e-6
        for side in (-1.0, 1.0):
            for fyaw in (-48.0, -15.0, 0.0, 22.0, 55.0):
                for yaw in (-38.0, -10.0, 0.0, 15.0, 35.0):
                    r0, j0 = bio.eval_wrist_dev_guard(yaw, fyaw, side, 1.0)
                    rp, _ = bio.eval_wrist_dev_guard(yaw + eps, fyaw, side, 1.0)
                    rm, _ = bio.eval_wrist_dev_guard(yaw - eps, fyaw, side, 1.0)
                    fd = (rp - rm) / (2.0 * eps)
                    self.assertAlmostEqual(j0, fd, delta=1e-5 * max(1.0, abs(j0)))
                    self.assertGreaterEqual(r0, 0.0)

    def test_eval_wrist_corridor_wall_fd(self):
        eps = 1e-6
        for j, ws, lo, hi, vals in (
            (1, 0.035, -0.10, 0.02, (-0.11, -0.101, -0.05, 0.021, 0.03)),
            (2, 0.030, 0.72, 0.78, (0.71, 0.719, 0.75, 0.781, 0.79)),
            (4, 10.0, 11.0, 21.0, (8.0, 10.5, 16.0, 21.5, 25.0)),
            (5, 8.0, -16.0, 0.0, (-19.0, -16.5, -8.0, 0.5, 4.0)),
        ):
            for v in vals:
                r0, j0 = bio.eval_wrist_corridor_wall(j, v, lo, hi, ws)
                rp, _ = bio.eval_wrist_corridor_wall(j, v + eps, lo, hi, ws)
                rm, _ = bio.eval_wrist_corridor_wall(j, v - eps, lo, hi, ws)
                fd = (rp - rm) / (2.0 * eps)
                self.assertAlmostEqual(j0, fd, delta=1e-4 * max(1.0, abs(j0)), msg=f'j={j} v={v}')
                self.assertGreaterEqual(r0, 0.0)

    def test_eval_jt_cohesion_pair_fd(self):
        eps = 1e-6
        for pa in range(4):
            for qa1, qb1 in ((-22.0, 16.0), (0.0, 4.0), (19.0, -17.0)):
                qa2, qb2 = 44.0, 18.0
                for act_a, act_b in ((0.0, 0.0), (1.0, 0.0), (0.6, 0.9)):
                    _, wm, _, jlb, _, wp = bio.eval_jt_cohesion_pair(pa, qa1, qb1, qa2, qb2, act_a, act_b, 0.2, 1.0)
                    rmp_b, _, rlp_b, _, _, _ = bio.eval_jt_cohesion_pair(pa, qa1, qb1 + eps, qa2, qb2, act_a, act_b, 0.2, 1.0)
                    rmm_b, _, rlm_b, _, _, _ = bio.eval_jt_cohesion_pair(pa, qa1, qb1 - eps, qa2, qb2, act_a, act_b, 0.2, 1.0)
                    rmp_a, _, rlp_a, _, _, _ = bio.eval_jt_cohesion_pair(pa, qa1 + eps, qb1, qa2, qb2, act_a, act_b, 0.2, 1.0)
                    rmm_a, _, rlm_a, _, _, _ = bio.eval_jt_cohesion_pair(pa, qa1 - eps, qb1, qa2, qb2, act_a, act_b, 0.2, 1.0)
                    _, _, _, _, rpp_b, _ = bio.eval_jt_cohesion_pair(pa, qa1, qb1, qa2, qb2 + eps, act_a, act_b, 0.2, 1.0)
                    _, _, _, _, rpm_b, _ = bio.eval_jt_cohesion_pair(pa, qa1, qb1, qa2, qb2 - eps, act_a, act_b, 0.2, 1.0)
                    self.assertAlmostEqual(wm, (rmp_b - rmm_b) / (2.0 * eps), delta=1e-6)
                    self.assertAlmostEqual(-wm, (rmp_a - rmm_a) / (2.0 * eps), delta=1e-6)
                    self.assertAlmostEqual(jlb, (rlp_b - rlm_b) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jlb)))
                    self.assertAlmostEqual(-jlb, (rlp_a - rlm_a) / (2.0 * eps), delta=1e-5 * max(1.0, abs(jlb)))
                    self.assertAlmostEqual(wp, (rpp_b - rpm_b) / (2.0 * eps), delta=1e-6)

    def test_eval_wrist_playing_corridor(self):
        w_lb6 = np.array([-1.0, -0.5, 0.5, -60.0, -45.0, -45.0])
        w_ub6 = np.array([1.0, 0.5, 1.2, 60.0, 45.0, 45.0])
        b_play = bio.eval_wrist_playing_corridor(0.0, 1.0, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        b_half = bio.eval_wrist_playing_corridor(0.0, 0.5, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        b_air = bio.eval_wrist_playing_corridor(0.0, 0.0, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        b_flat = bio.eval_wrist_playing_corridor(0.0, 1.0, 1.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        b_lap = bio.eval_wrist_playing_corridor(1.0, 0.0, 0.0, -0.10, 0.72, -15.0, 15.0, -0.05, 0.70, w_lb6, w_ub6)
        self.assertLess(b_play[0], b_play[1])
        self.assertLess(b_play[2], b_play[3])
        self.assertLess(b_play[4], b_play[5])
        self.assertLess(b_play[6], b_play[7])
        # Continuous act_env smoothly interpolates Z ceiling & pitch floor between active playing and free air
        self.assertAlmostEqual(b_half[3], 0.5 * (b_play[3] + b_air[3]), places=12)
        self.assertAlmostEqual(b_half[4], 0.5 * (b_play[4] + b_air[4]), places=12)
        self.assertLess(b_air[4], b_half[4])
        self.assertLess(b_half[4], b_play[4])
        # Wide-span flatness relaxes z floor downward and widens y ceiling forward
        self.assertLess(b_flat[2], b_play[2])
        self.assertGreater(b_flat[1], b_play[1])
        # Full lap blend falls back cleanly to hard bounds
        self.assertAlmostEqual(b_lap[0], w_lb6[1], places=12)
        self.assertAlmostEqual(b_lap[2], w_lb6[2], places=12)
        self.assertAlmostEqual(b_lap[6], w_lb6[5], places=12)
        self.assertAlmostEqual(b_lap[7], w_ub6[5], places=12)

    def test_curvature_and_digit_keybed_compliance_ordering(self):
        """Weak outer fingers (d4/d5) and flattened grips yield more at keybed than strong arched pillars (d2/d3)."""
        dep = cfg.KEY_TRAVEL
        # Evaluate target shift indirectly by querying PIP residual at q2 == qp2 (residual = w2 * comp_pip)
        def pip_target_shift(di, qp2, wf):
            ra2, w2 = bio.eval_digit_arch_walls(di, 0.0, -18.0, qp2, 0.68 * qp2, 0.0, -18.0, qp2, 0.68 * qp2, dep, 1.0, wf, 1.0, 1.0)[4:6]
            return ra2 / w2  # equals (q2 - t2) == comp_pip * dep_n

        s_d3_arch = pip_target_shift(2, 25.0, 0.0)
        s_d5_arch = pip_target_shift(4, 25.0, 0.0)
        s_d3_flat = pip_target_shift(2, 18.0, 0.6)
        s_d5_flat = pip_target_shift(4, 18.0, 0.6)
        self.assertGreater(s_d5_arch, s_d3_arch * 2.0)
        self.assertGreater(s_d3_flat, s_d3_arch * 1.4)
        self.assertGreater(s_d5_flat, s_d5_arch * 1.3)

    def test_hand_shape_archetype_range_and_active_pip_independence(self):
        """Hand archetypes span distinct lyrical-to-dome PIP curvature and JT releases PIP when active."""
        self.assertGreaterEqual(float(cfg.SHAPE_VAULTED[3][2] - cfg.SHAPE_CARESS[3][2]), 14.0)
        self.assertGreaterEqual(float(cfg.SHAPE_IDLE_VAULTED[3][2] - cfg.SHAPE_IDLE_OPEN[3][2]), 9.0)
        self.assertGreaterEqual(cfg.PLAY_PITCH_FLOOR_DEG, 7.5)
        self.assertLessEqual(cfg.PLAY_PITCH_FLOOR_DEG, 10.5)
        _, _, _, _, _, wp_idl = bio.eval_jt_cohesion_pair(2, -10.0, -10.0, 28.0, 30.0, 0.0, 0.0, 0.0, 1.0)
        _, _, _, _, _, wp_act = bio.eval_jt_cohesion_pair(2, -10.0, -10.0, 28.0, 30.0, 1.0, 0.0, 0.0, 1.0)
        self.assertLess(wp_act, 0.35 * wp_idl)

    def test_chord_decoupling_grad_parity_and_no_solo_wf_bleed(self):
        """SOLO-vs-CHORD decoupling preserves exact FD derivatives and blocks Gaussian wf_t bleed into solo notes."""
        eps = 1e-6
        # 1. Zero lateral bleed when chord_t == 0.0 even if wf_t == 1.0 (adjacent wide-chord Gaussian tail)
        r_solo_0 = bio.eval_digit_arch_walls(4, 15.0, -12.0, 30.0, 20.0, 0.0, -12.0, 30.0, 20.0, 0.005, 1.0, 0.0, 1.0, 1.0, 0.0)
        r_solo_1 = bio.eval_digit_arch_walls(4, 15.0, -12.0, 30.0, 20.0, 0.0, -12.0, 30.0, 20.0, 0.005, 1.0, 1.0, 1.0, 1.0, 0.0)
        self.assertAlmostEqual(r_solo_0[1], r_solo_1[1], places=12)   # w0 unchanged on solo
        self.assertAlmostEqual(r_solo_0[8], r_solo_1[8], places=12)   # rl lateral wall unchanged on solo
        w_solo_0 = bio.eval_web_spread_pair(3, 0.0, 26.0, 8.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0)
        w_solo_1 = bio.eval_web_spread_pair(3, 0.0, 26.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
        self.assertAlmostEqual(w_solo_0[0], w_solo_1[0], places=12)   # rw unchanged on solo long web
        self.assertAlmostEqual(w_solo_0[3], w_solo_1[3], places=12)   # r_lim unchanged on solo long web
        # Chord regime relaxes both lateral wall and web spread limit relative to solo
        r_chd = bio.eval_digit_arch_walls(4, 15.0, -12.0, 30.0, 20.0, 0.0, -12.0, 30.0, 20.0, 0.005, 1.0, 0.8, 1.0, 1.0, 1.0)
        w_chd = bio.eval_web_spread_pair(3, 0.0, 26.0, 8.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0)
        self.assertLess(r_chd[8], r_solo_0[8])
        self.assertLess(w_chd[0], w_solo_0[0])
        self.assertLess(w_chd[3], w_solo_0[3])

        # 2. Exact FD parity across chord_t in {0.0, 0.5, 1.0}
        for chord_t in (0.0, 0.5, 1.0):
            for side in (-1.0, 1.0):
                for yaw in (-26.0, -12.0, 0.0, 13.0, 24.0):
                    r0, j0 = bio.eval_wrist_dev_guard(yaw, 2.0, side, 1.0, chord_t)
                    rp, _ = bio.eval_wrist_dev_guard(yaw + eps, 2.0, side, 1.0, chord_t)
                    rm, _ = bio.eval_wrist_dev_guard(yaw - eps, 2.0, side, 1.0, chord_t)
                    self.assertAlmostEqual(j0, (rp - rm) / (2.0 * eps), delta=1e-4 * max(1.0, abs(j0)))
            _, jla = bio.eval_digit_arch_walls(4, 16.0, -10.0, 30.0, 20.0, 0.0, -10.0, 30.0, 20.0, 0.005, 1.0, 0.6, 1.0, 1.0, chord_t)[8:10]
            rlp = bio.eval_digit_arch_walls(4, 16.0 + eps, -10.0, 30.0, 20.0, 0.0, -10.0, 30.0, 20.0, 0.005, 1.0, 0.6, 1.0, 1.0, chord_t)[8]
            rlm = bio.eval_digit_arch_walls(4, 16.0 - eps, -10.0, 30.0, 20.0, 0.0, -10.0, 30.0, 20.0, 0.005, 1.0, 0.6, 1.0, 1.0, chord_t)[8]
            self.assertAlmostEqual(jla, (rlp - rlm) / (2.0 * eps), delta=1e-4 * max(1.0, abs(jla)))
            _, jaw, jbw, _, jal, jbl = bio.eval_web_spread_pair(3, -3.0, 28.0, 8.0, 1.0, 1.0, 1.0, 0.6, 1.0, chord_t)
            rwp, _, _, rlp_w, _, _ = bio.eval_web_spread_pair(3, -3.0, 28.0 + eps, 8.0, 1.0, 1.0, 1.0, 0.6, 1.0, chord_t)
            rwm, _, _, rlm_w, _, _ = bio.eval_web_spread_pair(3, -3.0, 28.0 - eps, 8.0, 1.0, 1.0, 1.0, 0.6, 1.0, chord_t)
            self.assertAlmostEqual(jbw, (rwp - rwm) / (2.0 * eps), delta=1e-4 * max(1.0, abs(jbw)))
            self.assertAlmostEqual(jbl, (rlp_w - rlm_w) / (2.0 * eps), delta=1e-4 * max(1.0, abs(jbl)))

    def test_elbow_vel_guard_threshold_and_banded_fd_parity(self):
        """C2 elbow-angle-rate guard has zero cost below threshold and exact banded analytical vs FD gradient parity."""
        from performer.livelier_faster_rewrite import coupled26, coupled26_eval

        dt = 1.0 / 60.0
        r_soft = cfg.ARM_REACH_SOFT_RATIO * 0.42
        sh = np.tile(np.array([[0.14, -0.30, 0.85]], dtype=np.float64), (5, 1))

        # Calm motion well below ELBOW_VEL_GUARD_DEG_S -> strictly zero cost & gradient
        X_calm = np.zeros((5, 26), dtype=np.float64)
        X_calm[:, 0] = np.linspace(0.24, 0.25, 5)
        X_calm[:, 1] = -0.08
        X_calm[:, 2] = 0.78
        self.assertEqual(coupled26_eval._eval_elbow_vel_guard_cost(X_calm, sh, r_soft, dt), 0.0)
        ab_c = np.zeros((5 * 26, 79), dtype=np.float64)
        g_c = np.zeros(5 * 26, dtype=np.float64)
        coupled26._add_elbow_vel_guard_banded(ab_c, g_c, X_calm, sh, r_soft, dt)
        self.assertEqual(float(np.max(np.abs(g_c))), 0.0)

        # Ballistic leap exceeding ELBOW_VEL_GUARD_DEG_S -> positive cost and exact 1-to-1 gradient vs FD
        X_fast = np.zeros((5, 26), dtype=np.float64)
        X_fast[:, 0] = np.linspace(0.26, 0.44, 5)
        X_fast[:, 1] = np.array([-0.09, -0.085, -0.078, -0.074, -0.072])
        X_fast[:, 2] = np.array([0.80, 0.79, 0.78, 0.775, 0.77])
        c0 = coupled26_eval._eval_elbow_vel_guard_cost(X_fast, sh, r_soft, dt)
        self.assertGreater(c0, 0.0)
        ab = np.zeros((5 * 26, 79), dtype=np.float64)
        g = np.zeros(5 * 26, dtype=np.float64)
        coupled26._add_elbow_vel_guard_banded(ab, g, X_fast, sh, r_soft, dt)
        eps = 1e-7
        for t in range(5):
            for j in range(3):
                Xp = X_fast.copy(); Xp[t, j] += eps
                Xm = X_fast.copy(); Xm[t, j] -= eps
                fd = (
                    coupled26_eval._eval_elbow_vel_guard_cost(Xp, sh, r_soft, dt)
                    - coupled26_eval._eval_elbow_vel_guard_cost(Xm, sh, r_soft, dt)
                ) / (2.0 * eps)
                an = g[t * 26 + j]
                self.assertAlmostEqual(an, fd, delta=1e-5 * max(1.0, abs(an)), msg=f't={t} j={j}')
                self.assertGreaterEqual(ab[t * 26 + j, 0], 0.0)

    def test_note_prep_long_finger_span_and_thumb_vs_pinky_roll_pivot(self):
        """Over-span rolled octaves hold thumb bases longer than long-finger bases, and over-span long pairs release."""
        from types import SimpleNamespace
        from performer.livelier_faster_rewrite.note_prep import clean_hand_notes

        def _mk(nid, pitch, digit, onset, release, velocity=80):
            return SimpleNamespace(
                id=nid, pitch=pitch, digit=digit, onset=onset, touch=onset - 0.04,
                release=release, pedal_release=release, earliest_release=release,
                score_end=release, velocity=velocity,
            )

        # Synthetic uniform 88-key table (13.6 mm/semitone) & petite 118 mm anatomical span matrix
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        for idx in range(88):
            cx = (idx - 39) * 0.0136
            keys_raw[idx] = [cx - 0.010, cx + 0.010, -0.05, 0.08, 0.70, 0.0]
        mps = np.array([
            [0.000, 0.061, 0.082, 0.102, 0.118],
            [0.061, 0.000, 0.050, 0.070, 0.086],
            [0.082, 0.050, 0.000, 0.050, 0.066],
            [0.102, 0.070, 0.050, 0.000, 0.046],
            [0.118, 0.086, 0.066, 0.046, 0.000],
        ], dtype=np.float64)

        # G=2 over-span octave with thumb base (R: d1 -> d5) vs pinky base (L: d5 -> d1)
        rh_oct = {
            1: _mk(1, 72, 1, 1.0, 1.5),
            2: _mk(2, 84, 5, 1.0, 1.5),
        }
        lh_oct = {
            1: _mk(1, 48, 5, 1.0, 1.5),
            2: _mk(2, 60, 1, 1.0, 1.5),
        }
        c_rh = clean_hand_notes(rh_oct, keys_raw, 'R', max_pair_span=mps)
        c_lh = clean_hand_notes(lh_oct, keys_raw, 'L', max_pair_span=mps)
        hold_thumb_base = c_rh[0]['release'] - c_rh[0]['start']
        hold_pinky_base = c_lh[0]['release'] - c_lh[0]['start']
        self.assertGreater(hold_thumb_base, hold_pinky_base + 0.004)
        self.assertGreaterEqual(hold_thumb_base, 0.025)
        self.assertLessEqual(hold_pinky_base, 0.021)

        # Staggered 3-note over-span chord (d1 -> d2 -> d5 where d2-d5 = 95 mm > 86 mm span): d2 releases cleanly
        chord3 = {
            1: _mk(1, 80, 1, 2.0, 2.7),
            2: _mk(2, 84, 2, 2.0, 2.7),
            3: _mk(3, 91, 5, 2.0, 2.7),
        }
        c3 = clean_hand_notes(chord3, keys_raw, 'R', max_pair_span=mps)
        n_d2 = next(n for n in c3 if n['finger'] == 2)
        n_d5 = next(n for n in c3 if n['finger'] == 5)
        self.assertLess(n_d2['release'], n_d5['start'] + 0.03)


if __name__ == '__main__':
    unittest.main()
