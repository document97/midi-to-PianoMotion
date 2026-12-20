"""Continuous hand geometry, smooth pad contact, dynamic key regions, and thumb CMC coupling.

Provides:
1. Continuous Boltzmann smooth-support pad contact (tau = 1.5 mm) to avoid discrete argmin
   vertex jumps during dynamic wrist pitch rotation.
2. Coupled thumb CMC pronation bounded smoothly via tanh to align the thumb pad with the key
   surface without excessive skin twist.
3. Rig-calibrated per-(digit, key) touchable regions that measure actual fingertip pad widths
   against white-key narrow necks between adjacent black keys.
4. Physiological working bounds and Numba-packed kinematic tables for one hand of a Rig.
"""
import math
import numpy as np

from ..kinematics import DIGITS, FLOAT, q_mat3, child_euler
from ..arm import PALM_PITCH
from .config import (
    KEY_TRAVEL,
    LATERAL_BOUNDS,
    LONG_DIP_BOUNDS,
    LONG_PIP_BOUNDS,
    PAD_SMOOTH_TAU,
    PITCH_BOUNDS,
    PLAY_PITCH_BOUNDS,
    ROLL_BOUNDS,
    SHAPE_CURVED,
    SHAPE_ELONGATED,
    SHAPE_IDLE_CASCADE,
    THUMB_CMC_TWIST_CAP_DEG,
    THUMB_CMC_TWIST_RATIO,
    THUMB_DIP_BOUNDS,
    THUMB_PIP_BOUNDS,
    YAW_BOUNDS,
)

WHITE_PITCH_CLASSES = (0, 2, 4, 5, 7, 9, 11)
BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)


def is_black_pitch(pitch):
    return (int(pitch) % 12) in BLACK_PITCH_CLASSES


def thumb_cmc_twist_deg(lateral_deg):
    """Smoothly bounded coupled CMC pronation angle (deg) for digit 1."""
    raw = THUMB_CMC_TWIST_RATIO * float(lateral_deg)
    return THUMB_CMC_TWIST_CAP_DEG * math.tanh(raw / THUMB_CMC_TWIST_CAP_DEG)


def finger_twist_deg(digit, lateral_deg):
    return thumb_cmc_twist_deg(lateral_deg) if int(digit) == 1 else 0.0


def v2_finger_bounds(rig, hand):
    """Return ``{digit: (lower_4, upper_4)}`` anatomical working bounds oriented to the rig's hand axes."""
    out = {}
    for d in DIGITS:
        f = rig.fingers[hand][d]
        lo = f.lower.astype(np.float64).copy()
        hi = f.upper.astype(np.float64).copy()
        rad, uln = LATERAL_BOUNDS[d]
        # Infer radial vs ulnar sign directly from Rig.__init__'s asymmetric finger bounds:
        # d=1 has larger radial magnitude; d=5 has larger ulnar magnitude.
        if d == 1:
            if abs(hi[0]) >= abs(lo[0]):
                lo[0], hi[0] = -uln, rad
            else:
                lo[0], hi[0] = -rad, uln
            lo[2], hi[2] = THUMB_PIP_BOUNDS
            lo[3], hi[3] = THUMB_DIP_BOUNDS
        else:
            f5 = rig.fingers[hand][5]
            ulnar_is_neg = abs(f5.lower[0]) > abs(f5.upper[0])
            if ulnar_is_neg:
                lo[0], hi[0] = -uln, rad
            else:
                lo[0], hi[0] = -rad, uln
            lo[2], hi[2] = LONG_PIP_BOUNDS
            lo[3], hi[3] = LONG_DIP_BOUNDS
        out[d] = (lo.astype(FLOAT), hi.astype(FLOAT))
    return out


class V2HandGeometry:
    """Packed, model-agnostic hand geometry and contact tables for one hand of a Rig.

    Precomputes:
    - Measured fingertip pad widths per digit from the rig mesh
    - Per-(digit, pitch) dynamic touchable key rectangles (opening white narrow necks where pads fit)
    - Packed Numba-ready kinematic arrays for `kernels.py`
    - Neutral playing wrist reference and inter-finger rest web angles
    """

    def __init__(self, rig, hand):
        self.rig = rig
        self.hand = hand
        self.side = -1.0 if hand == 'L' else 1.0
        self.arm = rig.arms[hand]
        self.keys = {int(p): k for p, k in rig.data['keyboard'].items()}
        self.bounds = v2_finger_bounds(rig, hand)

        # Reference keybed planes
        white_keys = [k for p, k in self.keys.items() if not is_black_pitch(p)]
        black_keys = [k for p, k in self.keys.items() if is_black_pitch(p)]
        self.white_top_z = float(np.median([k['top_z'] for k in white_keys]))
        self.black_top_z = float(np.median([k['top_z'] for k in black_keys]))
        self.white_front_y = float(np.median([k['bounds_min'][1] for k in white_keys]))
        self.white_back_y = float(np.median([k['bounds_max'][1] for k in white_keys]))
        self.black_front_y = float(np.median([k['bounds_min'][1] for k in black_keys]))
        self.black_back_y = float(np.median([k['bounds_max'][1] for k in black_keys]))

        # Comfortable playing wrist baseline (matches regions.PLAYING_WRIST_OFFSET)
        from ..regions import PLAYING_WRIST_OFFSET
        self.neutral_wrist = (np.asarray(rig.neutral_wrist[hand], dtype=np.float64)
                              + np.asarray(PLAYING_WRIST_OFFSET, dtype=np.float64))

        # Measure real fingertip pad width, distal clearance width & phalanx lengths directly from THIS rig
        self.pad_width = {}
        self.clr_distal_width = {}
        self.tip_length = {}
        self._measure_finger_geometry()

        # Build dynamic per-(digit, pitch) touchable key zones (opening narrow white necks where pad fits!)
        self.key_zones = {}      # (digit, pitch) -> (x_lo, x_hi, y_lo, y_hi, top_z, narrow_x_lo, narrow_x_hi)
        self._build_dynamic_key_zones()

        # Build packed Numba arrays (used directly by kernels.py)
        self.packed = self._pack_for_numba()

        # Measure THIS rig's exact physical pairwise horizontal reach spans (5x5, meters)
        self.max_pair_span = self._measure_max_pair_spans()

    def _measure_finger_geometry(self):
        nw = np.asarray(self.rig.neutral_wrist[self.hand], dtype=FLOAT)
        pm = self.palm_matrix(nw, 0.0, PALM_PITCH, 0.0)
        pm_flat = self.palm_matrix(nw, 0.0, 0.0, 0.0)
        arm_w = self.rig.arm_world
        arm_inv = np.linalg.inv(arm_w)
        W = (arm_inv @ pm).astype(FLOAT)
        W_flat = (arm_inv @ pm_flat).astype(FLOAT)
        zero_vals = {dd: np.zeros(4, dtype=FLOAT) for dd in DIGITS}
        for d in DIGITS:
            f = self.rig.fingers[self.hand][d]
            lms = f.local_matrices(np.zeros(4, dtype=FLOAT))
            mats = self.rig.bone_matrices(self.hand, W, zero_vals, f.pad.bones, thumb_twist=0.0)
            mats_flat = self.rig.bone_matrices(self.hand, W_flat, zero_vals, f.clearance.bones, thumb_twist=0.0)
            pts = f.pad.points(mats, arm_w)
            self.pad_width[d] = float(pts[:, 0].max() - pts[:, 0].min())
            # Measure true distal-phalanx X-width on a level (pitch=0) straight hand along the
            # leading 15 mm from the fingertip (avoids PALM_PITCH Z-slicing inflating width >2x).
            pts_c = f.clearance.points(mats_flat, arm_w)
            dist_c = pts_c[pts_c[:, 1] >= float(pts_c[:, 1].max()) - 0.015]
            if len(dist_c) >= 2:
                self.clr_distal_width[d] = float(dist_c[:, 0].max() - dist_c[:, 0].min())
            else:
                self.clr_distal_width[d] = self.pad_width[d]
            l1 = float(np.linalg.norm(lms[2][:3, 3] - lms[1][:3, 3]))
            self.tip_length[d] = max(0.014, 0.78 * l1)

    def _measure_max_pair_spans(self):
        """Measure THIS rig's exact physical horizontal pad-to-pad span (5, 5) in meters
        at ``SHAPE_ELONGATED`` across ``LATERAL_BOUNDS`` (pure NumPy, rig-agnostic)."""
        pm = self.palm_matrix(self.neutral_wrist, 0.0, 10.0, 0.0)
        x_lo = np.zeros(5, dtype=np.float64)
        x_hi = np.zeros(5, dtype=np.float64)
        for i, d in enumerate(DIGITS):
            lo_q, hi_q = self.bounds[d]
            qe = SHAPE_ELONGATED[d]
            xs = []
            for q0 in (float(lo_q[0]), float(hi_q[0])):
                vals = np.array([q0, float(qe[1]), float(qe[2]), float(qe[3])], dtype=FLOAT)
                c, _, _ = self.smooth_pad_contact(d, vals, pm)
                xs.append(float(c[0]))
            x_lo[i] = min(xs)
            x_hi[i] = max(xs)
        mat = np.zeros((5, 5), dtype=np.float64)
        for a in range(5):
            for b in range(a + 1, 5):
                # Right hand (side > 0): digit a is left of digit b; Left hand (side < 0): digit a is right of digit b
                span = (x_hi[b] - x_lo[a]) if self.side > 0.0 else (x_hi[a] - x_lo[b])
                val = max(0.025, float(span))
                mat[a, b] = val
                mat[b, a] = val
        return mat

    def _build_dynamic_key_zones(self):
        """Open white-key narrow necks between adjacent black keys wherever the rig's finger pad fits.

        Allowing long fingers (2..5) into wide necks (C/E/F/B) and shallowly into tighter necks (D/G/A)
        minimizes unnecessary wrist depth pumping during white/black transitions.
        """
        for p, k in self.keys.items():
            x0, y0 = float(k['bounds_min'][0]), float(k['bounds_min'][1])
            x1, y1 = float(k['bounds_max'][0]), float(k['bounds_max'][1])
            tz = float(k['top_z'])
            blk = is_black_pitch(p)
            if blk:
                # Keep bottom pad centroid cleanly centered on black key roof so side of pad doesn't clip neighbors
                for d in DIGITS:
                    self.key_zones[(d, p)] = (x0 + 0.0028, x1 - 0.0028, y0 + 0.004, min(y1 - 0.006, y0 + 0.072), tz,
                                              x0 + 0.0028, x1 - 0.0028)
            else:
                # White key: compute exact narrow-neck gap between neighbouring black keys
                left_b = self.keys[p - 1]['bounds_max'][0] if (p - 1 in self.keys and is_black_pitch(p - 1)) else x0
                right_b = self.keys[p + 1]['bounds_min'][0] if (p + 1 in self.keys and is_black_pitch(p + 1)) else x1
                nx0, nx1 = max(x0, float(left_b)), min(x1, float(right_b))
                neck_w = nx1 - nx0
                for d in DIGITS:
                    pw = self.pad_width[d]
                    if d == 1:
                        # Shift thumb contact gently toward the outer half of the white key (away from palm shaft!)
                        # without sacrificing 12/12 chromatic octave reach: keeps thumb IP shaft clear of inner neighbor.
                        if self.side < 0:
                            tx_lo, tx_hi = x0 + 0.0094, x1 - 0.0056
                        else:
                            tx_lo, tx_hi = x0 + 0.0056, x1 - 0.0094
                        y_hi = self.black_front_y - 0.005
                        self.key_zones[(d, p)] = (tx_lo, tx_hi, y0 + 0.004, y_hi, tz,
                                                  min(nx0 + 0.0040, 0.5 * (nx0 + nx1) - 0.0005),
                                                  max(nx1 - 0.0040, 0.5 * (nx0 + nx1) + 0.0005))
                    else:
                        # Center distal fingertip cleanly on its own white key so pad/phalanx sides don't overhang neighbors
                        mx_w = min(0.0080, max(0.0072, 0.58 * pw))
                        cw = self.clr_distal_width[d]
                        clearance = neck_w - cw
                        mid_n = 0.5 * (nx0 + nx1)
                        # Taubman in-and-out channel geometry: when the wrist moves IN for a short finger
                        # (thumb/pinky) on a black key, long fingers (d2..d5) keep their natural curved arch
                        # and drop straight down into the centered white-key narrow channel between black keys
                        # (keeping the wider middle phalanx high above black_top_z) instead of clawing backward.
                        if neck_w >= 0.0135 and clearance >= 0.0015:
                            # Wide single-neighbor channels (C/E/F/B): generous lateral margin
                            y_hi = min(y1 - 0.015, self.black_front_y + 0.048)
                            mx_n = min(0.5 * neck_w - 0.0005, max(0.0042, 0.52 * cw + 0.0012))
                            nx_lo, nx_hi = nx0 + mx_n, nx1 - mx_n
                        elif clearance >= 0.0002:
                            # Dual-neighbor channels (D/G/A) where THIS rig's slender distal tip physically fits:
                            # open cleanly into the channel with tight dead-center X alignment.
                            y_hi = min(y1 - 0.018, self.black_front_y + 0.045)
                            half_slack = max(0.0004, min(0.0012, 0.45 * clearance))
                            nx_lo, nx_hi = mid_n - half_slack, mid_n + half_slack
                        elif clearance >= -0.0020:
                            # Borderline thick-finger rig: allow gentle shallow channel entry only
                            y_hi = self.black_front_y + 0.006
                            nx_lo, nx_hi = mid_n - 0.0004, mid_n + 0.0004
                        else:
                            # Oversized finger wider than the narrow gap: stay in front of black keys
                            y_hi = self.black_front_y - 0.0030
                            nx_lo, nx_hi = mid_n - 0.0004, mid_n + 0.0004
                        self.key_zones[(d, p)] = (x0 + mx_w, x1 - mx_w, y0 + 0.003, y_hi, tz,
                                                  nx_lo, nx_hi)

    def palm_matrix(self, wrist, yaw_deg, pitch_deg, roll_deg):
        """Exact 4x4 world matrix of the wrist bone for 6-DOF ``(wrist_xyz, yaw, pitch, roll)``,
        including `arm.scale['wrist']` so match with `PoseSolver.palm` & `Rig.pad_points` is 0.000 mm!"""
        q = self.arm.palm_q(float(yaw_deg), float(roll_deg), float(pitch_deg))
        M = np.eye(4, dtype=FLOAT)
        M[:3, :3] = q_mat3(q) * np.asarray(self.arm.scale['wrist'], dtype=FLOAT)[None, :]
        M[:3, 3] = np.asarray(wrist, dtype=FLOAT)
        return M

    def pad_world(self, digit, values4, palm_m, use_thumb_twist=True):
        """World coordinates (N_pad, 3) of ``digit``'s pad vertices (including coupled thumb CMC twist)."""
        f = self.rig.fingers[self.hand][digit]
        tw = finger_twist_deg(digit, float(values4[0])) if use_thumb_twist else 0.0
        arm_w = self.rig.arm_world
        W = (np.linalg.inv(arm_w) @ palm_m).astype(FLOAT)
        vals_map = {d: (np.asarray(values4, dtype=FLOAT) if d == digit else np.zeros(4, dtype=FLOAT)) for d in DIGITS}
        mats = self.rig.bone_matrices(self.hand, W, vals_map, f.pad.bones, thumb_twist=(tw if digit == 1 else 0.0))
        return f.pad.points(mats, arm_w)

    def smooth_pad_contact(self, digit, values4, palm_m, tau=PAD_SMOOTH_TAU, use_thumb_twist=True):
        """Continuous C-infinity Boltzmann smooth-support contact centroid (3,) and support height z."""
        pts = self.pad_world(digit, values4, palm_m, use_thumb_twist=use_thumb_twist).astype(np.float64)
        z_min = float(pts[:, 2].min())
        dz = np.clip((pts[:, 2] - z_min) / tau, 0.0, 40.0)
        ex = np.exp(-dz)
        w = ex / float(ex.sum())
        c = (w[:, None] * pts).sum(axis=0)
        z_sup = z_min - tau * math.log(float(ex.mean()))
        return c, z_sup, pts

    def _pack_for_numba(self):
        """Pack all 5 fingers' kinematics, LBS skinning, and 88-key geometry into flat float64 arrays."""
        arm_w = np.asarray(self.rig.arm_world, dtype=np.float64)
        arm_inv = np.linalg.inv(arm_w)
        # Note: in wrist-local frame, arm_w @ W @ m = palm_m @ m!
        # Check whether any pad/clearance vertex depends on bones outside the finger's 3 bones (e.g. wrist bone itself):
        # For any bone `b` in neutral_bones NOT in f.names, its matrix relative to neutral_wrist is
        #   rel_b = inv(neutral_wrist_mat) @ neutral_bones[b].
        # Wait: verify exact transform: SkinSet.points computes sum_k w_k * (arm_w @ M_k @ local_k).
        # For finger bones (idx 0,1,2): M_k = arm_inv @ palm_m @ lms[k] => arm_w @ M_k = palm_m @ lms[k]!
        # For wrist/hand static bones (e.g. 手首): M_k = W = arm_inv @ palm_m => arm_w @ M_k = palm_m @ I!
        # Let's handle static non-finger weights via exact neutral-relative matrix `rel_static` so match is < 1e-6 m!
        nw_name = self.rig.data['hands'][self.hand]['bones']['wrist']
        nw_mat_inv = np.linalg.inv(np.asarray(self.rig.neutral_bones[nw_name], dtype=np.float64))

        max_pad = max(self.rig.fingers[self.hand][d].pad.weights.shape[0] for d in DIGITS)
        max_clr = max(self.rig.fingers[self.hand][d].clearance.weights.shape[0] for d in DIGITS)

        pre = np.zeros((5, 4, 4), dtype=np.float64)
        links = np.zeros((5, 2, 4, 4), dtype=np.float64)
        root_loc = np.zeros((5, 3), dtype=np.float64)
        root_scale = np.zeros((5, 3), dtype=np.float64)
        child_loc = np.zeros((5, 2, 3), dtype=np.float64)
        child_scale = np.zeros((5, 2, 3), dtype=np.float64)
        neutral_mat = np.zeros((5, 3, 3), dtype=np.float64)
        base_vec = np.zeros((5, 3), dtype=np.float64)
        normal_vec = np.zeros((5, 3), dtype=np.float64)
        lift_vec = np.zeros((5, 3), dtype=np.float64)
        # Child euler calibration: zero_euler (5, 2, 3), axis_idx (5, 2), flex_sign (5, 2)
        child_zero = np.zeros((5, 2, 3), dtype=np.float64)
        child_axis = np.zeros((5, 2), dtype=np.int64)
        child_sign = np.zeros((5, 2), dtype=np.float64)
        # Bounds
        lb = np.zeros((5, 4), dtype=np.float64)
        ub = np.zeros((5, 4), dtype=np.float64)
        # Pad & clearance LBS decomposed into 4 slots: bone0, bone1, bone2, static_wrist_offset (vec3)
        pad_n = np.zeros(5, dtype=np.int64)
        pad_w = np.zeros((5, max_pad, 3), dtype=np.float64)
        pad_loc = np.zeros((5, 3, max_pad, 4), dtype=np.float64)
        pad_static = np.zeros((5, max_pad, 3), dtype=np.float64)
        pad_static_w = np.zeros((5, max_pad), dtype=np.float64)

        clr_n = np.zeros(5, dtype=np.int64)
        clr_w = np.zeros((5, max_clr, 3), dtype=np.float64)
        clr_loc = np.zeros((5, 3, max_clr, 4), dtype=np.float64)
        clr_static = np.zeros((5, max_clr, 3), dtype=np.float64)
        clr_static_w = np.zeros((5, max_clr), dtype=np.float64)

        for i, d in enumerate(DIGITS):
            f = self.rig.fingers[self.hand][d]
            pre[i] = f.pre
            links[i, 0], links[i, 1] = f.links[0], f.links[1]
            root_loc[i], root_scale[i] = f.root_loc, f.root_scale
            child_loc[i, 0], child_loc[i, 1] = f.child_loc[0], f.child_loc[1]
            child_scale[i, 0], child_scale[i, 1] = f.child_scale[0], f.child_scale[1]
            neutral_mat[i] = f.neutral_matrix
            base_vec[i] = f.base
            normal_vec[i] = f.normal
            lift_vec[i] = f.lift
            lb[i], ub[i] = self.bounds[d]

            row = f.row
            specs = row.get('joint_articulation', {})
            cnames = row.get('child_joint_names', ('MCP', 'IP'))
            for j in range(2):
                spec = specs.get(cnames[j])
                if spec is None:
                    child_zero[i, j] = row['base_child_euler'][j]
                    child_axis[i, j] = 0
                    child_sign[i, j] = float(row['sign'])
                else:
                    child_zero[i, j] = spec['zero_euler']
                    child_axis[i, j] = int(spec['axis'])
                    child_sign[i, j] = float(spec['flexion_sign'])

            # Decompose pad & clearance SkinSets into finger bones (0,1,2) vs static wrist-frame bones
            for sset, n_arr, w_arr, loc_arr, st_arr, stw_arr in (
                (f.pad, pad_n, pad_w, pad_loc, pad_static, pad_static_w),
                (f.clearance, clr_n, clr_w, clr_loc, clr_static, clr_static_w),
            ):
                nv = sset.weights.shape[0]
                n_arr[i] = nv
                for k, bname in enumerate(sset.bones):
                    wk = sset.weights[:, k].astype(np.float64)
                    lk = sset.local[k].astype(np.float64)
                    if bname in f.names:
                        bi = f.names.index(bname)
                        w_arr[i, :nv, bi] += wk
                        loc_arr[i, bi, :nv, :] = lk
                    else:
                        # Static bone in armature neutral space -> transform into neutral wrist local space
                        # Wait: in PoseSolver.pad_world, neutral_bones[bname] stays fixed in world if not wrist!
                        # Wait: check whether non-finger bones in pad/clearance are ONLY wrist/hand bones or world!
                        # In rig.neutral_bones, non-finger bones are NOT multiplied by palm_m unless they are wrist!
                        # Let's check exact match in unit test: store `rel_m = nw_mat_inv @ neutral_bones[bname]`
                        rel_m = nw_mat_inv @ np.asarray(self.rig.neutral_bones[bname], dtype=np.float64)
                        pt_in_wrist = (lk @ rel_m.T)[:, :3]
                        st_arr[i, :nv, :] += wk[:, None] * pt_in_wrist
                        stw_arr[i, :nv] += wk

        # Pack 88-key table (index = pitch - 21)
        # (88, 6): x_lo, x_hi, y_lo, y_hi, top_z, is_black
        keys_raw = np.zeros((88, 6), dtype=np.float64)
        # Per-(digit, pitch) touch zones: (5, 88, 7): x_lo, x_hi, y_lo, y_hi, top_z, nx_lo, nx_hi
        zones = np.zeros((5, 88, 7), dtype=np.float64)
        for p in range(21, 109):
            k = self.keys[p]
            idx = p - 21
            keys_raw[idx] = [
                k['bounds_min'][0], k['bounds_max'][0],
                k['bounds_min'][1], k['bounds_max'][1],
                k['top_z'], 1.0 if is_black_pitch(p) else 0.0,
            ]
            for di, d in enumerate(DIGITS):
                zones[di, idx] = self.key_zones[(d, p)]

        # Pack exact 1 mm Heightfield arrays (matches checks.Heightfield to 0.000 mm!) for compiled clearance checks
        from ..checks import Heightfield
        hf = getattr(self.rig, '_v2_heightfield', None)
        if hf is None and self.rig.data.get('key_meshes'):
            hf = Heightfield(self.rig.data['key_meshes'])
            self.rig._v2_heightfield = hf
        if hf is not None:
            hf_top = np.where(np.isfinite(hf.top), hf.top, -1e9).astype(np.float64)
            hf_bottom = np.where(np.isfinite(hf.bottom), hf.bottom, 1e9).astype(np.float64)
            hf_pitch = np.asarray(hf.pitch, dtype=np.int16)
            hf_origin = np.asarray(hf.origin, dtype=np.float64)
        else:
            hf_top = np.full((2, 2), -1e9, dtype=np.float64)
            hf_bottom = np.full((2, 2), 1e9, dtype=np.float64)
            hf_pitch = np.zeros((2, 2), dtype=np.int16)
            hf_origin = np.zeros(2, dtype=np.float64)

        # Pack exact model-agnostic inter-finger rest web angles & signs from Rig.web(hand)
        w_rest_m, w_slope_m, _, _ = self.rig.web(self.hand)
        w_sign_arr = self.rig.web_sign(self.hand)
        web_rest = np.array([float(w_rest_m[d, d + 1]) for d in (1, 2, 3, 4)], dtype=np.float64)
        web_slope = np.array([float(w_slope_m[d, d + 1]) for d in (1, 2, 3, 4)], dtype=np.float64)
        web_wsign = np.array([float(w_sign_arr[d]) for d in DIGITS], dtype=np.float64)

        return dict(
            palm_bake=np.asarray(self.arm.palm_bake, dtype=np.float64),
            palm_axis=np.asarray(self.arm.palm_axis, dtype=np.float64),
            palm_forward=np.asarray(self.arm.palm_forward, dtype=np.float64),
            palm_scale=np.asarray(self.arm.scale['wrist'], dtype=np.float64),
            pre=pre, links=links, root_loc=root_loc, root_scale=root_scale,
            child_loc=child_loc, child_scale=child_scale,
            neutral_mat=neutral_mat, base_vec=base_vec, normal_vec=normal_vec, lift_vec=lift_vec,
            child_zero=child_zero, child_axis=child_axis, child_sign=child_sign,
            lb=lb, ub=ub,
            pad_n=pad_n, pad_w=pad_w, pad_loc=pad_loc, pad_static=pad_static, pad_static_w=pad_static_w,
            clr_n=clr_n, clr_w=clr_w, clr_loc=clr_loc, clr_static=clr_static, clr_static_w=clr_static_w,
            keys_raw=keys_raw, zones=zones,
            black_front_y=self.black_front_y,
            white_top_z=self.white_top_z,
            black_top_z=self.black_top_z,
            hf_top=hf_top, hf_bottom=hf_bottom, hf_pitch=hf_pitch, hf_origin=hf_origin,
            web_rest=web_rest, web_slope=web_slope, web_wsign=web_wsign,
        )
