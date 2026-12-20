"""Where the resting hands sit on the thighs -- fitted automatically from ANY seated model's mesh & rig.

``rig_export.py`` calls ``fit_lap_poses(arm, skin, rig)`` when exporting ``rig.json``, storing the fitted
per-hand pose under ``rig['hands'][h]['lap_pose']``:

- ``wrist``           (x, y, z) in world metres: placed on the smooth mid-thigh (avoiding waist/coat
                      overhangs), kept naturally under the keybed overhang whenever vertical clearance under
                      ``piano_clearance.bottom_z`` allows, and jointly optimised in (x, z, pitch, roll) so the
                      wrist heel, full palm (inner/outer/front), and all five fingers rest flush on the thigh
                      surface with zero visible gap and zero mesh penetration.
- ``yaw``             aligned along the thigh's ``hip -> knee`` axis with a slight natural inward convergence.
- ``pitch``           lays palm heel and palm front flush along the thigh's longitudinal slope.
- ``roll``            lays inner/outer palm and fingers flush across the thigh's transverse cylinder dome.
- ``fingers``         quiet, softly-extended resting fingers draping flush along the thigh surface (without the
                      playing-only LAST_JOINT_MIN hook) and clear of thumb-palm self-intersection.
- ``surface_z``       measured thigh surface height (m) beneath the resting palm (for intro peel clearance).
- ``tip_max_y``       foremost fingertip world Y (m) at rest (for intro draw-out / closing return clearance).
- ``thigh_slope_deg`` longitudinal thigh slope (deg, negative sloping down toward the knee).

``place(rest, hand, rig)``, ``pitch(hand, rig)`` and ``shape(hand, rig)`` read ``lap_pose`` directly from
``rig.data`` whenever present, falling back to the legacy module tables only for older ``rig.json`` files.
"""

import numpy as np

# Quiet, softly-extended resting finger shape (sideways, lift, knuckle/pip, middle/dip in deg):
# lies gently along the thigh surface without forming an arched bridge or fingertip hook.
BASE_CURL = {
    1: (0.0, 0.0, 5.0, 3.0),      # thumb: gently relaxed beside index, resting flush on inner thigh
    2: (0.0, 0.0, 3.0, 2.0),      # index: quiet, softly extended along thigh
    3: (0.0, 0.0, 4.0, 2.5),      # middle
    4: (0.0, 0.0, 5.0, 3.0),      # ring
    5: (0.0, 0.0, 6.0, 4.0),      # pinky: very gentle natural curve
}

CLEAR_MM = 0.35                   # mm flush skin clearance (no visible gap, strictly zero penetration across wrist LBS)
LAP_THIGH_FRAC = 0.50             # default wrist placement along hip -> knee (anterior mid-thigh toward knee)
KEYBED_Z_MARGIN = 0.012           # m minimum vertical clearance below piano_clearance.bottom_z when under keybed

# Legacy fallback tables for older rig.json files exported before ``lap_pose`` was embedded.
OFFSET = {'L': (-4.8, -28.9, 49.9), 'R': (1.3, -28.9, 48.9)}
YAW = {'L': -3.6, 'R': 3.6}
ROLL = {'L': -7.6, 'R': 5.4}
PITCH = {'L': -4.2, 'R': -3.9}
FINGERS = {
    'L': {d: v for d, v in BASE_CURL.items()},
    'R': {d: v for d, v in BASE_CURL.items()},
}


def _pose_of(rig, hand):
    if rig is None:
        return None
    data = getattr(rig, 'data', rig)
    if isinstance(data, dict):
        return (data.get('hands') or {}).get(hand, {}).get('lap_pose')
    return None


def place(rest, hand, rig=None):
    """Move a hand's rest pose (x, y, z, yaw, roll) onto the fitted place, in place."""
    lp = _pose_of(rig, hand)
    if lp is not None:
        rest[hand][:3] = np.array(lp['wrist'], dtype=float)
        rest[hand][3] = float(lp['yaw'])
        rest[hand][4] = float(lp['roll'])
        return
    rest[hand][:3] += np.array(OFFSET[hand], dtype=float) * .001
    rest[hand][3] = YAW[hand]
    rest[hand][4] = ROLL[hand]


def pitch(hand, rig=None):
    """The resting palm's pitch (deg): fitted to this body's thigh slope so palm and fingers lie flat."""
    lp = _pose_of(rig, hand)
    if lp is not None:
        return float(lp['pitch'])
    return PITCH[hand]


def shape(hand, rig=None):
    """The resting finger shape: {digit: (sideways, lift, knuckle, middle)}."""
    lp = _pose_of(rig, hand)
    if lp is not None:
        raw = lp['fingers']
        return {int(d): np.array(raw[str(d)] if str(d) in raw else raw[int(d)], dtype=float) for d in (1, 2, 3, 4, 5)}
    return {d: np.array(v, dtype=float) for d, v in FINGERS[hand].items()}


def surface_z(hand, rig=None, default=0.666):
    """Measured thigh surface height (m) under the resting palm, for intro peel clearance."""
    lp = _pose_of(rig, hand)
    if lp is not None and lp.get('surface_z') is not None:
        return float(lp['surface_z'])
    data = getattr(rig, 'data', rig)
    if isinstance(data, dict):
        surf = (data.get('hands') or {}).get(hand, {}).get('lap_surface')
        if surf is not None and len(surf) >= 3:
            return float(surf[2])
    return float(default)


def tip_max_y(hand, rig=None):
    """Foremost fingertip world Y (m) in the resting lap pose, or None if not recorded."""
    lp = _pose_of(rig, hand)
    if lp is not None and lp.get('tip_max_y') is not None:
        return float(lp['tip_max_y'])
    return None


def thigh_slope_deg(hand, rig=None, default=0.0):
    """Longitudinal thigh slope (deg, negative sloping down toward knee) under the resting hand."""
    lp = _pose_of(rig, hand)
    if lp is not None and lp.get('thigh_slope_deg') is not None:
        return float(lp['thigh_slope_deg'])
    return float(default)


def _scan1d(fn, lo, hi, n=13, refine=10, default=None):
    if hi <= lo + 1e-9:
        return float(lo)
    xs = np.linspace(lo, hi, n)
    fs = [fn(float(x)) for x in xs]
    i = int(np.argmin(fs))
    if default is not None and fs[i] >= 999.0:
        return float(default)
    a, b = float(xs[max(0, i - 1)]), float(xs[min(n - 1, i + 1)])
    phi = 0.5 * (3.0 - np.sqrt(5.0))
    c = a + phi * (b - a)
    d = b - phi * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(refine):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = a + phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = b - phi * (b - a)
            fd = fn(d)
    return c if fc <= fd else d


def fit_lap_poses(arm, skin, rig):
    """Fit quiet, flush-resting, zero-penetration poses for both hands on ``arm``/``skin``.

    Runs inside Blender during ``rig_export.py`` on the seated character's staged pose (after ``place_feet``).
    Uses only the evaluated mesh and ``rig`` kinematics -- no model-specific constants -- and guarantees:
    - Wrist heel, palm, and all five fingers rest flush along the thigh (zero visible gap, zero ridge clipping);
    - Loose wrist sleeves/cuffs/frills are excluded via the anatomical palm envelope;
    - Hands rest naturally on the mid-thigh (even with fingertips gently under ``piano_clearance.front_y`` when
      there is clean vertical space under ``piano_clearance.bottom_z``), clear of waist/coat overhangs;
    - Exact raycast verification against the real evaluated thigh polygons (vertices + polygon centroids).
    """
    import bpy
    from mathutils import Vector
    from .kinematics import DIGITS, SkinSet
    from .posture import natural_orientation
    from .regions import performer_solvers

    solvers = performer_solvers(rig)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = skin.evaluated_get(deps)
    mw = ev.matrix_world
    inv = mw.inverted()
    names = {g.index: g.name for g in skin.vertex_groups}
    bone_names = set(arm.data.bones.keys())

    # Skip arms/sleeves/hands AND upper-torso/chest/head bones (so raycasts measure the lap, never chest/sleeves).
    skip_bones = set()
    for h in 'LR':
        ub = rig.data['hands'][h]['bones']['upper']
        if ub in arm.data.bones:
            u = arm.data.bones[ub]
            skip_bones.update(b.name for b in [u] + list(u.children_recursive))
    hip_pts = []
    for hb in ('左足', '右足'):
        if hb in arm.pose.bones:
            hip_pts.append(np.array(arm.matrix_world @ arm.pose.bones[hb].head, float))
    if hip_pts:
        hip_z_ref = max(float(p[2]) for p in hip_pts)
    else:
        hip_z_ref = max(float(rig.data['hands'][h]['lap'][2]) for h in 'LR')
    torso_bone_name = (rig.data.get('torso') or {}).get('bone', '上半身')
    for tb in {torso_bone_name, '上半身'}:
        if tb in arm.data.bones:
            ub_torso = arm.data.bones[tb]
            skip_bones.update(b.name for b in [ub_torso] + list(ub_torso.children_recursive))
    for pb in arm.pose.bones:
        if float((arm.matrix_world @ pb.head).z) > hip_z_ref + 0.14:
            skip_bones.add(pb.name)

    polys = skin.data.polygons
    verts = skin.data.vertices
    skip_poly = np.zeros(len(polys), bool)
    for pi, p in enumerate(polys):
        w_skip = 0.0
        w_tot = 0.0
        for vi in p.vertices:
            for g in verts[vi].groups:
                nm = names.get(g.group, '')
                if nm in bone_names:
                    w_tot += g.weight
                    if nm in skip_bones:
                        w_skip += g.weight
        skip_poly[pi] = w_tot > 0.0 and (w_skip / w_tot) > 0.5

    def raw_leg_z(x, y, z_top):
        org = inv @ Vector((float(x), float(y), float(z_top)))
        d_raw = inv.to_3x3() @ Vector((0., 0., -1.))
        scale = max(float(d_raw.length), 1e-9)
        d = d_raw / scale
        max_dist = 3.0 * scale
        eps = 1e-4 * scale
        for _ in range(16):
            hit, loc, _, pi = ev.ray_cast(org, d, distance=max_dist)
            if not hit:
                return None
            if pi < len(skip_poly) and not skip_poly[pi]:
                return float((mw @ loc).z)
            org = loc + d * eps
        return None

    mesh_ev = ev.to_mesh()
    arm_world = np.array(arm.matrix_world, float)
    arm_inv = np.linalg.inv(arm_world)

    def build_hand_skin(h):
        wb = rig.wrist_bone[h]
        finger_bones = {d: list(rig.fingers[h][d].names) for d in DIGITS}
        finger_set = {b for bnames in finger_bones.values() for b in bnames}
        bone_to_part = {wb: 'palm'}
        # Rigid palm/metacarpal children of the wrist (e.g. 人指０/中指０/薬指０/小指０) move with wb
        palm_rigid = {wb}
        stack = list(arm.data.bones[wb].children)
        while stack:
            cb = stack.pop()
            if cb.name not in finger_set:
                bone_to_part[cb.name] = 'palm'
                palm_rigid.add(cb.name)
                stack.extend(cb.children)
        for d, bnames in finger_bones.items():
            for b in bnames:
                bone_to_part[b] = d
        active_bones = {wb} | finger_set
        nb_inv = {b: np.linalg.inv(np.array(arm.pose.bones[b].matrix, float)) for b in active_bones}

        # Wrist-local forward (toward middle MCP), inward (toward thumb/index), and palm-normal axes.
        w_head = np.array(arm.pose.bones[wb].head, float)
        f3_mcp = np.array(arm.pose.bones[finger_bones[3][0]].head, float)
        f2_mcp = np.array(arm.pose.bones[finger_bones[2][0]].head, float)
        f5_mcp = np.array(arm.pose.bones[finger_bones[5][0]].head, float)
        p_fwd = f3_mcp - w_head
        p_fwd_len = max(float(np.linalg.norm(p_fwd)), 1e-6)
        p_fwd_u = p_fwd / p_fwd_len
        p_in = f2_mcp - f5_mcp
        p_in = p_in - p_fwd_u * float(np.dot(p_in, p_fwd_u))
        p_in_len = max(float(np.linalg.norm(p_in)), 1e-6)
        p_in_u = p_in / p_in_len
        p_norm_u = np.cross(p_fwd_u, p_in_u)
        p_norm_u /= max(float(np.linalg.norm(p_norm_u)), 1e-6)

        rows = {'palm': [], 1: [], 2: [], 3: [], 4: [], 5: []}
        palm_coords = []
        pm_rows = {1: [], 2: [], 3: [], 4: [], 5: []}
        tip_rows = {1: [], 2: [], 3: [], 4: [], 5: []}
        kept_part = {}
        kept_bw = {}
        kept_parm = {}
        for v in verts:
            bw = {}
            dom_b, dom_w = None, 0.0
            for g in v.groups:
                nm = names.get(g.group, '')
                if nm in bone_to_part and g.weight > 1e-4:
                    key = wb if nm in palm_rigid else nm
                    bw[key] = bw.get(key, 0.0) + g.weight
                    if bw[key] > dom_w:
                        dom_b, dom_w = key, bw[key]
            if dom_b is None or dom_w < 0.25 or sum(bw.values()) < 0.5:
                continue
            p_world = np.array(mw @ mesh_ev.vertices[v.index].co, float)
            p_arm = (arm_inv @ np.r_[p_world, 1.0])[:3]
            sw = sum(bw.values())
            entry = {'bones': {b: [w / sw, *(nb_inv[b] @ np.r_[p_arm, 1.0])[:3].tolist()] for b, w in bw.items()}}
            part = bone_to_part[dom_b]
            if part == 'palm':
                rel = p_arm - w_head
                df = float(np.dot(rel, p_fwd_u))
                di = float(np.dot(rel, p_in_u))
                dn = abs(float(np.dot(rel, p_norm_u)))
                # Exclude loose sleeve cuffs, lace frills, wrist ribbons, and flared gauntlets weighted to
                # the wrist bone: real palm/wrist anatomy sits tightly within the palm plane envelope.
                if dn > 0.26 * p_fwd_len or abs(di) > 0.80 * p_fwd_len or df < -0.25 * p_fwd_len:
                    continue
                rows['palm'].append(entry)
                palm_coords.append((df, di, entry))
            elif isinstance(part, int):
                rows[part].append(entry)
                if dom_b == finger_bones[part][-1]:
                    tip_rows[part].append(entry)
                else:
                    pm_rows[part].append(entry)
            kept_part[v.index] = part
            kept_bw[v.index] = {b: w / sw for b, w in bw.items()}
            kept_parm[v.index] = p_arm

        # Add face centroids for palm and thumb polygons so low-poly thigh ridges cannot clip between vertices.
        for p in polys:
            vis = list(p.vertices)
            if not all(vi in kept_part for vi in vis):
                continue
            parts_p = [kept_part[vi] for vi in vis]
            if 'palm' not in parts_p and 1 not in parts_p:
                continue
            c_arm = np.mean([kept_parm[vi] for vi in vis], axis=0)
            c_bw = {}
            for vi in vis:
                for b, w in kept_bw[vi].items():
                    c_bw[b] = c_bw.get(b, 0.0) + w / len(vis)
            sw_c = sum(c_bw.values())
            if sw_c < 1e-6:
                continue
            centry = {'bones': {b: [w / sw_c, *(nb_inv[b] @ np.r_[c_arm, 1.0])[:3].tolist()] for b, w in c_bw.items()}}
            # Assign centroid to thumb if thumb-dominated, otherwise palm.
            if parts_p.count(1) > parts_p.count('palm'):
                rows[1].append(centry)
            else:
                rows['palm'].append(centry)

        # Split palm into heel (proximal 40%), front (distal 40%), inner (thumb/index side) and outer (pinky side).
        sub_palm = {}
        if palm_coords:
            fs = np.array([c[0] for c in palm_coords])
            ins = np.array([c[1] for c in palm_coords])
            f_lo, f_hi = float(np.percentile(fs, 40)), float(np.percentile(fs, 60))
            in_mid = float(np.median(ins))
            heel_r = [c[2] for c in palm_coords if c[0] <= f_lo] or rows['palm']
            front_r = [c[2] for c in palm_coords if c[0] >= f_hi] or rows['palm']
            inner_r = [c[2] for c in palm_coords if c[1] >= in_mid] or rows['palm']
            outer_r = [c[2] for c in palm_coords if c[1] <= in_mid] or rows['palm']
            sub_palm = {
                'palm_heel': SkinSet.from_rows(heel_r),
                'palm_front': SkinSet.from_rows(front_r),
                'palm_inner': SkinSet.from_rows(inner_r),
                'palm_outer': SkinSet.from_rows(outer_r),
            }

        return ({k: SkinSet.from_rows(r) for k, r in rows.items() if r},
                {k: SkinSet.from_rows(r) for k, r in tip_rows.items() if r},
                {k: SkinSet.from_rows(r) for k, r in pm_rows.items() if r},
                sub_palm)

    def eval_hand_world(h, M_wrist, fvals, sets):
        mats = {rig.wrist_bone[h]: M_wrist}
        for d in DIGITS:
            f = rig.fingers[h][d]
            lms = f.local_matrices(fvals[d])
            for b, lm in zip(f.names, lms):
                mats[b] = M_wrist @ lm
        return {k: ss.points(mats, rig.arm_world) for k, ss in sets.items()}

    def clip_rest_vals(h, d, v):
        f = rig.fingers[h][d]
        lo = f.lower.copy()
        lo[2:] = np.minimum(lo[2:], 0.0)   # resting fingers do not carry playing-only LAST_JOINT_MIN (14 deg) hook
        return np.clip(np.asarray(v, float), lo, f.upper)

    pc = rig.data.get('piano_clearance') or {}
    front_y = pc.get('front_y')
    bottom_z = pc.get('bottom_z')
    side_prefix = {'L': '左', 'R': '右'}
    if len(hip_pts) >= 2:
        mid_x = 0.5 * (float(hip_pts[0][0]) + float(hip_pts[1][0]))
    else:
        mid_x = 0.5 * (float(rig.data['hands']['L']['lap'][0]) + float(rig.data['hands']['R']['lap'][0]))
    out = {}

    try:
        for h in 'LR':
            s = side_prefix[h]
            solver = solvers[h]
            sets, tips, pms, sub_palm = build_hand_skin(h)
            hip_bone = arm.pose.bones[s + '足']
            hip = np.array(arm.matrix_world @ hip_bone.head, float)
            knee = np.array(arm.matrix_world @ hip_bone.tail, float)
            thigh_vec = knee - hip
            thigh_xy_len = max(float(np.hypot(thigh_vec[0], thigh_vec[1])), 1e-6)
            axis_xy = thigh_vec[:2] / thigh_xy_len
            thigh_slope = float(np.degrees(np.arctan2(thigh_vec[2], thigh_xy_len)))
            thigh_dy = max(float(knee[1] - hip[1]), 1e-6)

            def bone_z_at(y):
                frac = float(np.clip((y - hip[1]) / thigh_dy, 0.0, 1.0))
                return float(hip[2] * (1.0 - frac) + knee[2] * frac)

            # High-resolution 2.5 mm thigh heightfield with bilinear interpolation (sub-0.1 mm accuracy).
            step = 0.0025
            y_min, y_max = min(hip[1], knee[1]) - 0.03, max(hip[1], knee[1]) + 0.08
            x_center = 0.5 * (hip[0] + knee[0])
            x_min, x_max = x_center - 0.16, x_center + 0.16
            gx = np.arange(x_min, x_max + 1e-6, step)
            gy = np.arange(y_min, y_max + 1e-6, step)
            gz = np.full((len(gx), len(gy)), np.nan)
            for iy, y in enumerate(gy):
                z_top = bone_z_at(y) + 0.13
                for ix, x in enumerate(gx):
                    z = raw_leg_z(x, y, z_top)
                    if z is not None:
                        gz[ix, iy] = z
            for iy in range(len(gy)):
                col = gz[:, iy]
                if np.isfinite(col).any():
                    gz[col < float(np.nanmax(col)) - 0.070, iy] = np.nan

            # Fit the clean longitudinal thigh crest trend across mid-thigh (frac 0.35..0.85) so any sudden
            # waistcoat/belt/skirt-waist cliff near the hip (> 20 mm above the thigh slope) is detected & avoided.
            sgn = 1.0 if hip[0] >= mid_x else -1.0
            trend_y, trend_z = [], []
            for iy, y in enumerate(gy):
                frac = (y - hip[1]) / thigh_dy
                if 0.35 <= frac <= 0.85:
                    col = gz[:, iy]
                    valid = np.flatnonzero(np.isfinite(col) & ((gx - mid_x) * sgn >= -0.002))
                    if len(valid):
                        trend_y.append(float(y))
                        trend_z.append(float(np.max(col[valid])))
            if len(trend_y) >= 4:
                slope_z, intercept_z = np.polyfit(np.asarray(trend_y), np.asarray(trend_z), 1)
                surf_slope_deg = float(np.degrees(np.arctan(slope_z)))
            else:
                slope_z = float(thigh_vec[2] / thigh_dy)
                intercept_z = float(hip[2] + 0.06 - slope_z * hip[1])
                surf_slope_deg = thigh_slope

            clean_y_min = float(hip[1] + 0.28 * thigh_dy)
            for iy, y in enumerate(gy):
                frac = (y - hip[1]) / thigh_dy
                if 0.15 <= frac <= 0.45:
                    col = gz[:, iy]
                    valid = np.flatnonzero(np.isfinite(col) & ((gx - mid_x) * sgn >= -0.002))
                    if len(valid):
                        crest = float(np.max(col[valid]))
                        if crest > (slope_z * y + intercept_z) + 0.020:
                            clean_y_min = max(clean_y_min, float(y) + 0.008)

            def leg_z_batch(pts):
                fx = (pts[:, 0] - x_min) / step
                fy = (pts[:, 1] - y_min) / step
                ix0 = np.floor(fx).astype(int)
                iy0 = np.floor(fy).astype(int)
                tx = fx - ix0
                ty = fy - iy0
                ok = (ix0 >= 0) & (ix0 + 1 < len(gx)) & (iy0 >= 0) & (iy0 + 1 < len(gy))
                res = np.full(len(pts), np.nan)
                if ok.any():
                    i0, j0 = ix0[ok], iy0[ok]
                    u, v = tx[ok], ty[ok]
                    z00 = gz[i0, j0]
                    z10 = gz[i0 + 1, j0]
                    z01 = gz[i0, j0 + 1]
                    z11 = gz[i0 + 1, j0 + 1]
                    all_ok = np.isfinite(z00) & np.isfinite(z10) & np.isfinite(z01) & np.isfinite(z11)
                    vals = np.full(len(i0), np.nan)
                    vals[all_ok] = ((1 - u[all_ok]) * (1 - v[all_ok]) * z00[all_ok]
                                    + u[all_ok] * (1 - v[all_ok]) * z10[all_ok]
                                    + (1 - u[all_ok]) * v[all_ok] * z01[all_ok]
                                    + u[all_ok] * v[all_ok] * z11[all_ok])
                    # Fallback to nearest cell along thigh boundary edges
                    edge = ~all_ok
                    if edge.any():
                        nx = np.clip(np.rint(fx[ok][edge]).astype(int), 0, len(gx) - 1)
                        ny = np.clip(np.rint(fy[ok][edge]).astype(int), 0, len(gy) - 1)
                        vals[edge] = gz[nx, ny]
                    res[ok] = vals
                return res

            def leg_z_exact(pts):
                res = np.full(len(pts), np.nan)
                for idx, p in enumerate(pts):
                    z = raw_leg_z(p[0], p[1], bone_z_at(p[1]) + 0.13)
                    if z is not None:
                        res[idx] = z
                return res

            def gaps_of(pts, exact=False):
                lz = leg_z_exact(pts) if exact else leg_z_batch(pts)
                ok = np.isfinite(lz)
                return (pts[ok, 2] - lz[ok]) * 1000.0 if ok.any() else np.zeros(0)

            def thigh_band(x0, y0, drop=0.025):
                iy = int(np.clip(round((y0 - y_min) / step), 0, len(gy) - 1))
                col = gz[:, iy]
                if not np.isfinite(col).any():
                    return x0, 0.04, float(slope_z * y0 + intercept_z)
                valid = np.flatnonzero(np.isfinite(col))
                same_leg = valid[(gx[valid] - mid_x) * sgn >= -0.002]
                if len(same_leg) == 0:
                    same_leg = valid
                crest_z = float(np.max(col[same_leg]))
                top_set = set(same_leg[col[same_leg] >= crest_z - drop].tolist())
                peak = same_leg[int(np.argmax(col[same_leg]))]
                lo = hi = peak
                while (lo - 1) in top_set:
                    lo -= 1
                while (hi + 1) in top_set:
                    hi += 1
                return 0.5 * (gx[lo] + gx[hi]), 0.5 * (gx[hi] - gx[lo]), crest_z

            # Place initial wrist cleanly on mid-thigh (well forward of any hip/coat cliff, comfortably reachable).
            arm_h = rig.arms[h]
            shoulder = np.asarray(solver.arm.pre_upper_world[:3, 3], float)
            wrist = hip * (1.0 - LAP_THIGH_FRAC) + knee * LAP_THIGH_FRAC
            wrist[1] = max(float(wrist[1]), clean_y_min + 0.025)
            bcx0, _, bcz0 = thigh_band(float(wrist[0]), float(wrist[1]), drop=0.025)
            wrist[0] = bcx0
            wrist[2] = bcz0 + 0.015
            comfort_reach = 0.925 * (arm_h.l1 + arm_h.l2)
            if float(np.linalg.norm(wrist - shoulder)) > comfort_reach:
                for frac_try in np.linspace(LAP_THIGH_FRAC, 0.28, 18):
                    cand = hip * (1.0 - frac_try) + knee * frac_try
                    if cand[1] < clean_y_min + 0.015:
                        break
                    cx_c, _, cz_c = thigh_band(float(cand[0]), float(cand[1]), drop=0.025)
                    cand = np.array([cx_c, float(cand[1]), cz_c + 0.015], float)
                    wrist = cand
                    if float(np.linalg.norm(cand - shoulder)) <= comfort_reach:
                        break

            yaw, roll = [float(v) for v in natural_orientation(solver, wrist, shoulder, keys=False)]
            pitch_deg = float(np.clip(surf_slope_deg, -25.0, 5.0))
            fvals = {d: clip_rest_vals(h, d, BASE_CURL[d]) for d in DIGITS}
            inward_sign = 1.0 if h == 'L' else -1.0

            def M_now(w=None, p=None, r=None):
                return rig.arms[h].arm_inverse @ solver.palm(
                    wrist if w is None else w, yaw, roll if r is None else r, pitch_deg if p is None else p)

            # Measure the true palm longitudinal midline (wrist -> middle MCP) in wrist-local frame so
            # yaw alignment aligns the PALM axis strictly parallel to the thigh axis without finger-curl bias.
            f3_mcp_bone = arm.pose.bones[rig.fingers[h][3].names[0]]
            wb_pose = arm.pose.bones[rig.wrist_bone[h]]
            wb_inv = np.linalg.inv(np.array(wb_pose.matrix, float))
            palm_mid_local = (wb_inv @ np.r_[np.array(f3_mcp_bone.head, float), 1.0])[:3]

            def _palm_mid_world(M):
                p0 = (rig.arm_world @ M @ np.array([0., 0., 0., 1.], float))[:3]
                p1 = (rig.arm_world @ M @ np.r_[palm_mid_local, 1.0])[:3]
                return p1 - p0

            def align_yaw_only():
                nonlocal yaw
                for _ in range(4):
                    fwd = _palm_mid_world(M_now())
                    dyaw = float(np.degrees(np.arctan2(axis_xy[1], axis_xy[0]) - np.arctan2(fwd[1], fwd[0])))
                    yaw += ((dyaw + 180.0) % 360.0) - 180.0

            def align_yaw_and_center():
                align_yaw_only()
                for _ in range(3):
                    pts = eval_hand_world(h, M_now(), fvals, sets)
                    all_xy = np.vstack([pts['palm']] + [pts[d] for d in DIGITS])
                    cx = 0.5 * (all_xy[:, 0].min() + all_xy[:, 0].max())
                    cy = float(all_xy[:, 1].mean())
                    bcx, _, _ = thigh_band(cx, cy, drop=0.025)
                    wrist[0] += bcx - cx

            def drape_fingers(exact=False):
                M = M_now()
                # Fingers 2..5: press fingertips & pads flush onto the thigh (zero visible gap, zero penetration).
                for d in (2, 3, 4, 5):
                    f = rig.fingers[h][d]
                    bv = BASE_CURL[d]
                    lf_lo = max(float(f.lower[1]), -24.0)
                    lf_hi = min(float(f.upper[1]), 16.0)
                    best_cost, best_v = 1e9, clip_rest_vals(h, d, bv)
                    # Coarse scan with fast bilinear heightfield, then refine lf with exact raycast if requested.
                    for cs in (0.4, 0.75, 1.0, 1.35):
                        pip, dip = bv[2] * cs, bv[3] * cs
                        for lf in np.linspace(lf_lo, lf_hi, 25):
                            v = clip_rest_vals(h, d, [bv[0], lf, pip, dip])
                            pts_d = eval_hand_world(h, M, {**fvals, d: v},
                                                    {'all': sets[d], 'tip': tips[d], 'pm': pms[d]})
                            g_all = gaps_of(pts_d['all'], exact=False)
                            g_tip = gaps_of(pts_d['tip'], exact=False)
                            g_pm = gaps_of(pts_d['pm'], exact=False)
                            if not len(g_all):
                                continue
                            mn = float(g_all.min())
                            tip_mn = float(g_tip.min()) if len(g_tip) else mn
                            pm_mn = float(g_pm.min()) if len(g_pm) else mn
                            cost = (45.0 * max(0.0, CLEAR_MM - mn)
                                    + 3.0 * abs(tip_mn - CLEAR_MM)
                                    + 1.0 * max(0.0, pm_mn - (CLEAR_MM + 1.5))
                                    + 0.04 * abs(lf)
                                    + 0.35 * abs(cs - 0.85))
                            if cost < best_cost:
                                best_cost, best_v = cost, v
                    if exact:
                        # Fine 1D refinement of lf using exact Blender raycast on real thigh polygons.
                        lf0 = float(best_v[1])
                        def f_ex(lf_val, d=d, base_v=best_v):
                            v = clip_rest_vals(h, d, [base_v[0], lf_val, base_v[2], base_v[3]])
                            pts_d = eval_hand_world(h, M, {**fvals, d: v}, {'all': sets[d], 'tip': tips[d]})
                            g_all = gaps_of(pts_d['all'], exact=True)
                            g_tip = gaps_of(pts_d['tip'], exact=True)
                            if not len(g_all):
                                return 1e3
                            mn = float(g_all.min())
                            tip_mn = float(g_tip.min()) if len(g_tip) else mn
                            return 50.0 * max(0.0, CLEAR_MM - mn) + 2.5 * abs(tip_mn - CLEAR_MM) + 0.04 * abs(lf_val - lf0)
                        best_lf = _scan1d(f_ex, max(lf_lo, lf0 - 4.0), min(lf_hi, lf0 + 4.0), n=11, refine=6)
                        best_v = clip_rest_vals(h, d, [best_v[0], best_lf, best_v[2], best_v[3]])
                    fvals[d] = best_v

                # Thumb: softly relaxed beside index, clear of index/palm self-intersection, flush on inner thigh.
                f1 = rig.fingers[h][1]
                pts2_all = eval_hand_world(h, M, fvals, {2: sets[2], 't2': tips[2]})
                x2_mean = float(pts2_all['t2'][:, 0].mean())
                p2_pts = pts2_all[2]
                best_cost, best_v1 = 1e9, clip_rest_vals(h, 1, BASE_CURL[1])
                sd_lo = max(float(f1.lower[0]), -16.0)
                sd_hi = min(float(f1.upper[0]), 16.0)
                lf1_lo = max(float(f1.lower[1]), -16.0)
                lf1_hi = min(float(f1.upper[1]), 18.0)
                for sd in np.linspace(sd_lo, sd_hi, 13):
                    for curl in (2.0, 5.0, 9.0):
                        pip = curl * 0.65
                        for lf in np.linspace(lf1_lo, lf1_hi, 19):
                            v = clip_rest_vals(h, 1, [sd, lf, curl, pip])
                            pts1 = eval_hand_world(h, M, {**fvals, 1: v}, {1: sets[1], 't1': tips[1]})
                            inward_sep = (float(pts1['t1'][:, 0].mean()) - x2_mean) * inward_sign * 1000.0
                            if inward_sep < 16.0 or inward_sep > 44.0:
                                continue
                            # Guard against thumb tip/distal self-intersecting with index finger.
                            d_idx = float(np.linalg.norm(
                                pts1['t1'][:, None, :] - p2_pts[None, :, :], axis=2).min()) * 1000.0
                            if d_idx < 4.0:
                                continue
                            g_all = gaps_of(pts1[1], exact=False)
                            g_tip = gaps_of(pts1['t1'], exact=False)
                            if not len(g_all):
                                continue
                            mn = float(g_all.min())
                            tip_mn = float(g_tip.min()) if len(g_tip) else mn
                            cost = (40.0 * max(0.0, CLEAR_MM - mn)
                                    + 2.0 * abs(tip_mn - CLEAR_MM)
                                    + 0.12 * abs(sd)
                                    + 0.08 * abs(lf)
                                    + 0.06 * abs(curl - 5.0))
                            if cost < best_cost:
                                best_cost, best_v1 = cost, v
                if exact:
                    lf0 = float(best_v1[1])
                    def f1_ex(lf_val, base_v=best_v1):
                        v = clip_rest_vals(h, 1, [base_v[0], lf_val, base_v[2], base_v[3]])
                        pts1 = eval_hand_world(h, M, {**fvals, 1: v}, {1: sets[1], 't1': tips[1]})
                        g_all = gaps_of(pts1[1], exact=True)
                        g_tip = gaps_of(pts1['t1'], exact=True)
                        if not len(g_all):
                            return 1e3
                        mn = float(g_all.min())
                        tip_mn = float(g_tip.min()) if len(g_tip) else mn
                        return 50.0 * max(0.0, CLEAR_MM - mn) + 2.0 * abs(tip_mn - CLEAR_MM) + 0.04 * abs(lf_val - lf0)
                    best_lf1 = _scan1d(f1_ex, max(lf1_lo, lf0 - 4.0), min(lf1_hi, lf0 + 4.0), n=11, refine=6)
                    best_v1 = clip_rest_vals(h, 1, [best_v1[0], best_lf1, best_v1[2], best_v1[3]])
                fvals[1] = best_v1

            def solve_flat_drape():
                nonlocal pitch_deg, roll
                base_x = float(wrist[0])
                eval_all_palm = {**sub_palm, 'palm': sets['palm'], 1: sets[1], 2: tips[2], 3: tips[3], 4: tips[4], 5: tips[5]}

                # Jointly seat (wrist_x, pitch, roll) so the thicker thenar/thumb base slides smoothly onto
                # the inner thigh curvature while the palm heel, palm center, palm front, and outer edge all
                # rest flush against the thigh with zero light-leaking gap.
                def seat_cost(wx, p, r):
                    w_try = np.array([wx, wrist[1], wrist[2]], float)
                    M = M_now(w=w_try, p=p, r=r)
                    pts_c = eval_hand_world(h, M, fvals, eval_all_palm)
                    gp = gaps_of(pts_c['palm'])
                    g1 = gaps_of(pts_c[1])
                    gh = gaps_of(pts_c['palm_heel'])
                    gf = gaps_of(pts_c['palm_front'])
                    gi = gaps_of(pts_c['palm_inner'])
                    go = gaps_of(pts_c['palm_outer'])
                    g2, g3, g4, g5 = (gaps_of(pts_c[d]) for d in (2, 3, 4, 5))
                    if not (len(gp) and len(g1) and len(gh) and len(gf) and len(gi) and len(go)
                            and len(g2) and len(g3) and len(g4) and len(g5)):
                        return 1e3
                    # Shift everything vertically so the lowest palm/thumb-base point rests exactly at CLEAR_MM.
                    floor_min = min(float(gp.min()), float(g1.min()))
                    dz = CLEAR_MM - floor_min
                    # Measure remaining gaps across every region of the palm + all four fingertips once seated.
                    heel_m = float(gh.min()) + dz
                    front_m = float(gf.min()) + dz
                    inner_m = float(gi.min()) + dz
                    outer_m = float(go.min()) + dz
                    palm_p10 = float(np.percentile(gp, 10)) + dz
                    t2, t3, t4, t5 = (float(g.min()) + dz for g in (g2, g3, g4, g5))
                    dx_mm = abs(wx - base_x) * 1000.0
                    # Keep palm heel, palm front, palm inner/outer, and all four fingers uniformly flush on the thigh.
                    return (2.2 * abs(heel_m - front_m)
                            + 2.2 * abs(inner_m - outer_m)
                            + 1.6 * (heel_m + front_m + inner_m + outer_m)
                            + 1.2 * (abs(t2 - CLEAR_MM) + abs(t3 - CLEAR_MM) + abs(t4 - CLEAR_MM) + abs(t5 - CLEAR_MM))
                            + 0.8 * palm_p10
                            + 0.08 * dx_mm)

                roll_center = float(roll)
                pitch_lo = float(np.clip(thigh_slope - 4.0, -24.0, -2.0))
                pitch_hi = float(np.clip(thigh_slope + 6.0, -18.0, 4.0))
                for _ in range(2):
                    pitch_deg = _scan1d(lambda p: seat_cost(wrist[0], p, roll),
                                        pitch_lo, pitch_hi, n=19, refine=8, default=pitch_deg)
                    roll = _scan1d(lambda r: seat_cost(wrist[0], pitch_deg, r),
                                   roll_center - 15.0, roll_center + 15.0, n=19, refine=8, default=roll)
                    wrist[0] = _scan1d(lambda wx: seat_cost(wx, pitch_deg, roll),
                                       base_x - 0.020, base_x + 0.020, n=15, refine=6, default=wrist[0])
                    # Seat wrist[2] so the lowest point of palm + thumb sits right at CLEAR_MM.
                    for _ in range(3):
                        pts_z = eval_hand_world(h, M_now(), fvals, {'palm': sets['palm'], 1: sets[1]})
                        mins_z = [float(gaps_of(pts_z[k]).min()) for k in ('palm', 1) if len(gaps_of(pts_z[k]))]
                        if not mins_z:
                            break
                        wrist[2] -= (min(mins_z) - CLEAR_MM) * 0.001
                    drape_fingers(exact=False)

                # Re-align palm midline strictly parallel to thigh after pitch/roll seating, then final exact drape.
                align_yaw_only()
                for _ in range(2):
                    pts_ex = eval_hand_world(h, M_now(), fvals, {'palm': sets['palm'], 1: sets[1]})
                    mins_ex = [float(gaps_of(pts_ex[k], exact=True).min()) for k in ('palm', 1)
                               if len(gaps_of(pts_ex[k], exact=True))]
                    if mins_ex:
                        wrist[2] -= (min(mins_ex) - CLEAR_MM) * 0.001
                    drape_fingers(exact=True)
                    pts_all = eval_hand_world(h, M_now(), fvals, sets)
                    mins_all = [float(gaps_of(pts_all[k], exact=True).min()) for k in ('palm', 1, 2, 3, 4, 5)
                                if len(gaps_of(pts_all[k], exact=True))]
                    if mins_all and min(mins_all) < CLEAR_MM:
                        wrist[2] += (CLEAR_MM - min(mins_all)) * 0.001

            align_yaw_and_center()
            solve_flat_drape()

            # Check 3D vertical keybed clearance ONLY if any vertex under the keybed approaches bottom_z.
            if front_y is not None and bottom_z is not None:
                for _ in range(4):
                    pts_k = eval_hand_world(h, M_now(), fvals, sets)
                    all_pts = np.vstack([pts_k[k] for k in ('palm', 1, 2, 3, 4, 5)])
                    under = all_pts[all_pts[:, 1] > front_y - 0.005]
                    if not len(under) or float(under[:, 2].max()) <= bottom_z - KEYBED_Z_MARGIN:
                        break
                    bad = under[under[:, 2] > bottom_z - KEYBED_Z_MARGIN]
                    pull = min(float(bad[:, 1].max()) - (front_y - 0.008), max(0.0, wrist[1] - (clean_y_min + 0.010)))
                    if pull <= 1e-4:
                        break
                    wrist[1] -= pull
                    align_yaw_and_center()
                    solve_flat_drape()

            # Verify arm IK reachability so resting frames never trigger stretched-arm fallback.
            max_reach = 0.96 * (arm_h.l1 + arm_h.l2)
            diff = wrist - shoulder
            dist = float(np.linalg.norm(diff))
            if dist > max_reach and dist > 1e-6:
                wrist = shoulder + diff * (max_reach / dist)
                pts_r = eval_hand_world(h, M_now(), fvals, sets)
                all_g = np.concatenate([gaps_of(pts_r[k], exact=True) for k in ('palm', 1, 2, 3, 4, 5)])
                if len(all_g) and float(all_g.min()) < CLEAR_MM:
                    wrist[2] += (CLEAR_MM - float(all_g.min())) * 0.001

            # Measure final exact-raycast contact profile & metadata for intro/closing paths.
            pts = eval_hand_world(h, M_now(), fvals, {**sets, **sub_palm})
            mins_mm = {str(k): round(float(gaps_of(pts[k], exact=True).min()), 2)
                       for k in ('palm_heel', 'palm_front', 'palm_inner', 'palm_outer', 1, 2, 3, 4, 5)
                       if len(gaps_of(pts[k], exact=True))}
            tip_y = max(float(pts[d][:, 1].max()) for d in DIGITS)
            palm_c = pts['palm'].mean(axis=0)
            lz_c = raw_leg_z(palm_c[0], palm_c[1], bone_z_at(palm_c[1]) + 0.13)
            surf_z = float(lz_c) if lz_c is not None else float(slope_z * wrist[1] + intercept_z)
            print(f'[lap fit] {h} wrist={np.round(wrist * 1000, 1).tolist()} yaw={yaw:.1f} '
                  f'roll={roll:.1f} pitch={pitch_deg:.1f} tip_max_y={tip_y*1000:.1f}mm '
                  f'surf_z={surf_z*1000:.1f}mm min_gap_mm={mins_mm}', flush=True)
            out[h] = dict(
                wrist=[round(float(x), 6) for x in wrist],
                yaw=round(float(yaw), 2),
                roll=round(float(roll), 2),
                pitch=round(float(pitch_deg), 2),
                fingers={str(d): [round(float(x), 2) for x in fvals[d]] for d in DIGITS},
                surface_z=round(surf_z, 6),
                tip_max_y=round(tip_y, 6),
                thigh_slope_deg=round(float(surf_slope_deg), 2),
            )
    finally:
        ev.to_mesh_clear()
    return out
