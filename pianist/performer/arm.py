"""The avatar's arms: singularity-free analytic shoulder-elbow-wrist IK with dual swing-twist distribution.

Distributes upper-arm axial rotation across ``upper`` (腕) + ``upper_twist`` (腕捩 -> 腕捩1/2/3 on MMD rigs)
and forearm pronation/supination across ``twist`` (手捩 -> 手捩1/2/3) + ``wrist`` (手首), eliminating shoulder
socket candy-wrapper pinching and wrist cuff twisting while keeping exact 0.000 mm world wrist placement.

Kept apart from kinematics.py: the hand's feasibility (the planner's pair table, whose cache key digests
kinematics.py, pose.py and reach_table.py) never depends on the arm, so arm posture can change freely.
"""
import math

import numpy as np

from .kinematics import FLOAT, basis, loc_rot_scale, mat3_q, q_axis, q_mat3, q_mul

# deg the playing palm is tilted up from the calibrated (bake) hand, about the axis across the hand: the back of the hand
# rises cleanly from the wrist to a proud knuckle bridge (pose.ARCHED curves the proximal phalanges down from the MCPs)
PALM_PITCH = 20.5
# On the lap the hand lies flat: the playing pitch would arch the knuckles 15 deg off the thigh. The pitch eases
# from this to PALM_PITCH across the intro lift, so the hand turns onto the keys as it comes up.
LAP_PITCH = -8.
# Intro wrist-droop staging angles (deg)
HANG_PITCH = -33.
FLAT_PITCH = 0.
TILT_PITCH = 30.
FALL_PITCH = 4.
TOP_DROOP = -22.
EDGE_DROOP = -18.
# Outro closing wrist-droop angle (deg)
OUTRO_DROOP = -10.

ELBOW_OUT = .040                # elbow rest: comfortably outside the shoulder without chicken-winging
ELBOW_FOLLOW = .13              # local near-elbow virtual-pivot compliance (~13% sympathetic float, never rigidly pinned at 0)
ELBOW_SWING_ZONE_RATIO = .65    # forearm-length (l2) fraction swept locally by forearm arc before macro follow rises
ELBOW_FOLLOW_MACRO_EXCESS = .18 # smooth C1 excess lateral follow slope beyond the local forearm swing zone
# The elbow rests AGAINST the ribs, never inside them: the torso's side surface (hip joints + this shell) is a
# wall the elbow may not cross.
BODY_SHELL = .030               # m the body's surface lies outside the hip joints (measured on the mesh: 30-40 mm)
ELBOW_BODY = 20000.             # weight of the wall in the elbow's cost (its other terms are ~1-8 per m^2)

# Dual swing-twist distribution shares (keeps shoulder socket & wrist cuff completely free of candy-wrapper pinch)
UPPER_TWIST_SHARE = .72         # fraction of upper-arm Y-axis twist routed to 腕捩 (auto-drives 腕捩1/2/3)
FOREARM_TWIST_SHARE = .68       # fraction of forearm pronation/supination routed to 手捩 (auto-drives 手捩1/2/3)
FOREARM_TWIST_LIMIT_DEG = 82.   # smooth tanh pronation/supination limit (deg)


def swing_twist_y(q):
    """Exact swing-twist decomposition of unit quaternion ``q`` (w, x, y, z) about bone local +Y axis.

    Returns ``(q_swing, theta_rad)`` such that ``q_mul(q_swing, q_axis((0, 1, 0), deg(theta_rad))) == ±q``,
    with ``theta_rad`` in ``[-pi, pi]`` and ``q_swing`` carrying zero local +Y axial twist.
    """
    q = np.asarray(q, dtype=FLOAT)
    qn = float(np.linalg.norm(q))
    if qn > 1e-12:
        q = q / qn
    w, y = float(q[0]), float(q[2])
    n = math.hypot(w, y)
    if n <= 1e-8:
        return q.astype(FLOAT), 0.
    tw_w, tw_y = w / n, y / n
    if tw_w < 0.:
        tw_w, tw_y = -tw_w, -tw_y
    theta = 2. * math.atan2(tw_y, tw_w)
    qt_conj = np.array([tw_w, 0., -tw_y, 0.], dtype=FLOAT)
    q_swing = q_mul(q, qt_conj).astype(FLOAT)
    return q_swing, theta


def _rot4(q):
    m = np.eye(4, dtype=FLOAT)
    m[:3, :3] = q_mat3(q)
    return m


def elbow_circle(shoulder, wrist, l1, l2, side):
    """The elbow's circle for a wrist the arm can reach: (center, radius, t, q), the elbow at angle a (rad) is
    center + radius * (t * cos(a) + q * sin(a)); angle 0 hangs the elbow down (t is the down direction projected
    across the shoulder-wrist line), q = u x t. Raises ValueError when the wrist is outside the unstretched arm."""
    s, w = np.asarray(shoulder, FLOAT), np.asarray(wrist, FLOAT)
    d = w - s
    distance = float(np.linalg.norm(d))
    if not (abs(l1 - l2) + .0001 < distance < l1 + l2 - .0001):
        raise ValueError(f'Arm target outside unstretched reach: {distance:.6f}')
    u = d / distance
    a = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance)
    radius = math.sqrt(max(0., l1 * l1 - a * a))
    center = s + a * u
    downward = np.array([0., 0., -1.], dtype=FLOAT)
    t = downward - u * np.dot(downward, u)
    if np.linalg.norm(t) < .01:
        t = np.array([side, 0., 0.], dtype=FLOAT) - u * side * u[0]
    t /= np.linalg.norm(t)
    return center, radius, t, np.cross(u, t)


def closest_elbow(shoulder, wrist, l1, l2, side, reference=None, angle=None, wall=None):
    """Natural relaxed pianist elbow placement on the elbow circle.

    ``angle`` (rad on elbow_circle, the swing curve's convention): the elbow placed there instead of optimized
    to the preferred rest. ``wall``: x the elbow may not cross (the torso's side surface).
    """
    center, radius, t, q = elbow_circle(shoulder, wrist, l1, l2, side)
    s, w = np.asarray(shoulder, FLOAT), np.asarray(wrist, FLOAT)
    if angle is not None:
        return center + radius * (t * math.cos(angle) + q * math.sin(angle))
    # Relaxed pianist posture: for local/medium motion within the forearm swing zone (<= 0.65*l2),
    # forearm+hand sweep horizontally around a virtual pivot slightly proximal to the elbow
    # (~13% sympathetic elbow compliance); macro outer-register shifts add gentle C1 follow.
    rest_x = s[0] + side * ELBOW_OUT
    dx_w = float(w[0] - rest_x)
    adx = abs(dx_w)
    extra = max(0.0, adx - ELBOW_SWING_ZONE_RATIO * float(l2))
    eff_dx = math.copysign(ELBOW_FOLLOW * adx + ELBOW_FOLLOW_MACRO_EXCESS * (extra * extra) / (extra + 0.25 * float(l2)), dx_w) if adx > 1e-12 else 0.0
    preferred = np.array([rest_x + eff_dx, s[1] + .055, w[2] - .032], dtype=FLOAT)

    def cost(theta):
        point = center + radius * (t * math.cos(theta) + q * math.sin(theta))
        error = point - preferred
        # Gentle anti-chicken-wing ceiling starting 15 mm above wrist (no cliff at neutral playing height!)
        value = 4.5 * error[0] ** 2 + error[1] ** 2 + 6.8 * error[2] ** 2
        value += 24. * max(0., point[2] - w[2] - .015) ** 2
        if wall is not None:
            value += ELBOW_BODY * max(0., side * (wall - point[0])) ** 2
        if reference is not None:
            value += .4 * float(np.sum((point - np.asarray(reference)) ** 2))
        return value, point

    grid = np.linspace(-math.pi, math.pi, 81, dtype=FLOAT)
    candidates = center + radius * (np.cos(grid)[:, None] * t + np.sin(grid)[:, None] * q)
    errors = candidates - preferred
    costs = (errors * errors) @ np.array([4.5, 1., 6.8], dtype=FLOAT) + 24. * np.maximum(0., candidates[:, 2] - w[2] - .015) ** 2
    if wall is not None:
        costs += ELBOW_BODY * np.maximum(0., side * (wall - candidates[:, 0])) ** 2
    if reference is not None:
        costs += .4 * np.sum((candidates - np.asarray(reference)) ** 2, axis=1)
    theta = grid[int(np.argmin(costs))]
    step = math.pi / 40.
    for _ in range(12):
        theta = min([theta - step, theta, theta + step], key=lambda a: cost(a)[0])
        step *= .5
    return cost(theta)[1]


def closest_elbow_angle(shoulder, wrist, l1, l2, side):
    """The angle on the elbow's circle of the preferred rest placement (elbows.py pulls the swing curve toward it)."""
    elbow = closest_elbow(shoulder, wrist, l1, l2, side)
    center, radius, t, q = elbow_circle(shoulder, wrist, l1, l2, side)
    e = np.asarray(elbow, FLOAT) - center
    return math.atan2(float(e @ q), float(e @ t))


# The standard seat's shoulder relative to a hand's neutral wrist over the keys, in arm lengths (upper arm + forearm)
STANDARD_SHOULDER = np.array([-.006, -.766, .427])


def standard_shoulder(arm, neutral_wrist):
    """World position of the standard seat's shoulder for the hand whose neutral wrist is ``neutral_wrist``."""
    offset = STANDARD_SHOULDER * (arm.l1 + arm.l2)
    offset[0] *= arm.side                  # toward the hand's own side: left hand -x, right hand +x
    return (np.asarray(neutral_wrist, FLOAT) + offset).astype(FLOAT)


class Arm:
    def __init__(self, data, arm_world):
        self.data = data
        self.arm_world = arm_world
        self.arm_inverse = np.linalg.inv(arm_world)
        self.pre_upper_world = np.array(data['pre_upper_world'], dtype=FLOAT)
        self.l1, self.l2, self.side = data['l1'], data['l2'], data['sign']
        self.rest_upper_q = np.array(data['rest_upper_q'], dtype=FLOAT)
        self.rest_elbow_q = np.array(data['rest_elbow_q'], dtype=FLOAT)
        self.rest_upper_basis = np.array(data['rest_upper_basis'], dtype=FLOAT)
        self.rest_elbow_basis = np.array(data['rest_elbow_basis'], dtype=FLOAT)
        self.polarity = data['hinge_polarity']
        names = data['bones']
        self.names = names
        self.scale = {k: np.array(data['scales'][names[k]], dtype=FLOAT) for k in ('upper', 'elbow', 'wrist')}
        self.upper_elbow_link = np.array(data['upper_elbow_link'], dtype=FLOAT)
        self.elbow_twist_link = np.array(data['elbow_twist_link'], dtype=FLOAT)
        self.twist_wrist_link = np.array(data['twist_wrist_link'], dtype=FLOAT)
        self.twist_wrist_inv = np.linalg.inv(self.twist_wrist_link).astype(FLOAT)
        # Optional upper-arm twist bone (腕捩): present on MMD/Genshin/VRM rigs, gracefully skipped when absent
        self.upper_twist_name = names.get('upper_twist')
        if self.upper_twist_name and 'upper_utwist_link' in data and 'utwist_elbow_link' in data:
            self.upper_utwist_link = np.array(data['upper_utwist_link'], dtype=FLOAT)
            self.utwist_elbow_link = np.array(data['utwist_elbow_link'], dtype=FLOAT)
            self._v_elbow_rest = np.asarray((self.upper_utwist_link @ self.utwist_elbow_link)[:3, 3], dtype=FLOAT)
        else:
            self.upper_twist_name = None
            self.upper_utwist_link = None
            self.utwist_elbow_link = None
            self._v_elbow_rest = None
        self.palm_forward = np.array(data['palm_forward'], dtype=FLOAT)
        across = np.cross(self.palm_forward, (0., 0., 1.))
        self.palm_axis = across / np.linalg.norm(across)
        self.palm_bake = np.array(data['palm'], dtype=FLOAT)
        self.palm = q_mul(q_axis(self.palm_axis, PALM_PITCH), self.palm_bake).astype(FLOAT)
        self.wall = None                    # x the elbow may not cross (set from the rig's hips)

    def set_body_wall(self, center_x, half):
        """Keep the elbow outside the torso: ``center_x`` is the body's midline at the elbow's height and
        ``half`` its side surface's distance from it (see BODY_SHELL)."""
        self.wall = float(center_x + self.side * half)

    def palm_q(self, yaw, roll, pitch=None):
        palm = self.palm if pitch is None else q_mul(q_axis(self.palm_axis, pitch), self.palm_bake)
        return q_mul(q_axis((0, 0, 1), yaw), q_mul(q_axis(self.palm_forward, roll), palm))

    def pose(self, wrist, yaw=0., roll=0., pre_upper_world=None, elbow_angle=None, pitch=None):
        """World wrist matrix, armature-space wrist matrix and the bones' local quaternions.

        Uses a singularity-free pole-frame hinge axis (derived from ``elbow_circle`` rather than
        ``cross(upper_dir, forearm_dir)``) so the upper arm never flips 180 deg near full extension, and
        splits axial twist cleanly onto ``upper_twist`` (腕捩) and ``twist`` (手捩) when present.
        """
        pre_upper = self.pre_upper_world if pre_upper_world is None else pre_upper_world
        shoulder = pre_upper[:3, 3]
        wrist = np.asarray(wrist, FLOAT)
        center, radius, t_vec, q_vec = elbow_circle(shoulder, wrist, self.l1, self.l2, self.side)
        if elbow_angle is not None:
            r_hat = t_vec * math.cos(float(elbow_angle)) + q_vec * math.sin(float(elbow_angle))
            elbow = center + radius * r_hat
        else:
            elbow = closest_elbow(shoulder, wrist, self.l1, self.l2, self.side, wall=self.wall)
            e_off = elbow - center
            theta = math.atan2(float(e_off @ q_vec), float(e_off @ t_vec))
            r_hat = t_vec * math.cos(theta) + q_vec * math.sin(theta)

        u_vec = wrist - shoulder
        u_vec = u_vec / np.linalg.norm(u_vec)
        upper_dir = (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
        forearm_dir = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        # Exact identity: normalize(upper_dir x forearm_dir) == r_hat x u_vec for all 0 < bend < 180 deg,
        # and remains unit-length and continuous even when the arm approaches 180 deg extension.
        hinge = np.cross(r_hat, u_vec)
        hinge = (hinge / max(float(np.linalg.norm(hinge)), 1e-12)) * self.polarity

        upper_q = q_mul(mat3_q(basis(hinge, upper_dir) @ self.rest_upper_basis.T), self.rest_upper_q)
        elbow_q = q_mul(mat3_q(basis(hinge, forearm_dir) @ self.rest_elbow_basis.T), self.rest_elbow_q)
        upper = loc_rot_scale(shoulder, upper_q, self.scale['upper'])
        forearm = loc_rot_scale(elbow, elbow_q, self.scale['elbow'])

        # 1. Upper-arm swing-twist split: route 72% of axial Y-twist onto 腕捩 (auto-drives 腕捩1/2/3)
        q_upper_full = mat3_q(np.linalg.inv(pre_upper) @ upper)
        if self.upper_twist_name is not None:
            q_u_swing, theta_u = swing_twist_y(q_upper_full)
            local_upper = q_mul(q_u_swing, q_axis((0., 1., 0.), math.degrees((1. - UPPER_TWIST_SHARE) * theta_u))).astype(FLOAT)
            local_utwist = q_axis((0., 1., 0.), math.degrees(UPPER_TWIST_SHARE * theta_u)).astype(FLOAT)
            # Absorb any sub-millimetre colinearity offset between 腕, 腕捩, and ひじ so elbow & wrist stay 0.000 mm exact:
            # we need R(local_upper * q_corr) @ v_eff == R(q_upper_full) @ v_rest == R(local_upper) @ R(local_utwist) @ v_rest
            v_eff = (self.upper_utwist_link @ _rot4(local_utwist) @ self.utwist_elbow_link)[:3, 3]
            v_tgt = q_mat3(local_utwist) @ self._v_elbow_rest
            a_v = v_eff / max(float(np.linalg.norm(v_eff)), 1e-12)
            b_v = v_tgt / max(float(np.linalg.norm(v_tgt)), 1e-12)
            cr = np.cross(a_v, b_v)
            cn = float(np.linalg.norm(cr))
            if cn > 1e-9:
                ang_corr = math.degrees(math.atan2(cn, float(a_v @ b_v)))
                local_upper = q_mul(local_upper, q_axis(cr / cn, ang_corr)).astype(FLOAT)
            upper_m = pre_upper @ _rot4(local_upper)
            utwist_m = upper_m @ self.upper_utwist_link @ _rot4(local_utwist)
            local_elbow = mat3_q(np.linalg.inv(utwist_m @ self.utwist_elbow_link) @ forearm)
        else:
            local_upper = q_upper_full
            local_utwist = None
            local_elbow = mat3_q(np.linalg.inv(upper @ self.upper_elbow_link) @ forearm)

        # 2. Forearm pronation/supination swing-twist split: route 80% of actual forearm-to-palm axial twist
        #    onto 手捩 (auto-drives 手捩1/2/3), leaving 手首 with clean flexion/extension & radial/ulnar deviation.
        palm_q = self.palm_q(yaw, roll, pitch)
        palm = loc_rot_scale(wrist, palm_q, self.scale['wrist'])
        palm_axis = q_mat3(palm_q) @ np.array([0., 1., 0.], dtype=FLOAT)
        palm_deg = 180. - math.degrees(math.acos(np.clip(float(palm_axis @ forearm_dir), -1., 1.)))

        m_fore_rel = np.linalg.inv(forearm @ self.elbow_twist_link) @ palm @ self.twist_wrist_inv
        _, theta_f = swing_twist_y(mat3_q(m_fore_rel))
        lim = math.radians(FOREARM_TWIST_LIMIT_DEG)
        phi_f = lim * math.tanh((FOREARM_TWIST_SHARE * theta_f) / max(lim, 1e-6))
        twist_q = q_axis((0., 1., 0.), math.degrees(phi_f)).astype(FLOAT)
        wrist_pre = forearm @ self.elbow_twist_link @ _rot4(twist_q) @ self.twist_wrist_link
        local_wrist = mat3_q(np.linalg.inv(wrist_pre) @ palm)

        local = {self.names['upper']: local_upper,
                 self.names['elbow']: local_elbow,
                 self.names['wrist']: local_wrist,
                 self.names['twist']: twist_q}
        if self.upper_twist_name is not None:
            local[self.upper_twist_name] = local_utwist
        return dict(world=palm, armature=self.arm_inverse @ palm, local=local, elbow=elbow, shoulder=shoulder,
                    forearm=forearm, palm_forearm_deg=palm_deg)


def smooth_forearm_twist_sequence(arm, arm_q, fps=60.0, tau=0.065):
    """Temporally unwrap & low-pass filter forearm `twist` (手捩) while transferring the tiny residual
    algebraically into `wrist` (手首) so world palm & fingertip positions stay 0.000 mm identical!

    Eliminates high-frequency forearm-sleeve twitching (pitch/yaw/elbow cross-coupling & ±180° snaps).
    `arm_q`: (T, 4, 4) array with columns [upper, elbow, wrist, twist], modified in-place and returned.
    """
    T = len(arm_q)
    if T < 4:
        return arm_q
    t_off = arm.twist_wrist_link[:3, 3]
    if abs(float(t_off[0])) > 1e-4 or abs(float(t_off[2])) > 1e-4:
        return arm_q
    # Extract signed Y-twist angle from each frame's `twist` quaternion
    q_tw = np.asarray(arm_q[:, 3], dtype=np.float64)
    sign_w = np.where(q_tw[:, 0] < 0.0, -1.0, 1.0)
    phi_raw = 2.0 * np.arctan2(sign_w * q_tw[:, 2], sign_w * q_tw[:, 0])
    phi_unwrapped = np.unwrap(phi_raw)

    # Zero-phase Gaussian low-pass filter (tau ~ 65 ms kills >3 Hz forearm sleeve jitter!)
    sigma = max(0.5, float(tau) * float(fps))
    rad = int(math.ceil(3.0 * sigma))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sigma) ** 2)
    ker /= ker.sum()
    phi_smooth = np.convolve(np.pad(phi_unwrapped, rad, mode='edge'), ker, mode='valid')
    lim = math.radians(FOREARM_TWIST_LIMIT_DEG)
    phi_smooth = lim * np.tanh(phi_smooth / max(lim, 1e-6))

    R_link = np.ascontiguousarray(arm.twist_wrist_link[:3, :3], dtype=np.float64)
    R_link_inv = np.ascontiguousarray(np.linalg.inv(R_link), dtype=np.float64)
    try:
        from .livelier_faster_rewrite.bake_fast import _smooth_forearm_twist_nb
        _smooth_forearm_twist_nb(
            arm_q,
            np.ascontiguousarray(phi_raw, dtype=np.float64),
            np.ascontiguousarray(phi_smooth, dtype=np.float64),
            R_link,
            R_link_inv,
        )
        return arm_q
    except Exception:
        pass
    for i in range(T):
        dphi = float(phi_raw[i] - phi_smooth[i])
        if abs(dphi) < 1e-7:
            continue
        c, s = math.cos(dphi), math.sin(dphi)
        R_dy = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        R_w_old = np.asarray(q_mat3(arm_q[i, 2]), dtype=np.float64)
        R_w_new = R_link_inv @ R_dy @ R_link @ R_w_old
        arm_q[i, 3] = q_axis((0.0, 1.0, 0.0), math.degrees(float(phi_smooth[i]))).astype(FLOAT)
        arm_q[i, 2] = mat3_q(R_w_new).astype(FLOAT)
    return arm_q
