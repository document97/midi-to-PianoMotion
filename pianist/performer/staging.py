"""Below the hands (run inside Blender): the bench under the character, the feet on the floor and the right foot on
the piano's damper pedal.

Everything is fitted to the posed skin and actual piano geometry, not to fixed numbers:
- foot deform vertices are discovered topologically from the ankle bones (through parent/child and same-armature
  constraint chains) and partitioned along each boot's intrinsic longitudinal axis (PC1) into heel and
  metatarsal-ball regions;
- the left boot sits flat on the floor, and the right boot's heel sits on the floor with its metatarsal ball on
  the widest front spoon of the damper pedal, enforcing non-penetration across the pedal blade;
- the bench top is lowered to the lowest point of the seated body (hips, thighs);
- pressing hinges the right leg via two-bone IK so the ankle never detaches from the shin, the heel stays
  anchored on the floor, and the ball follows the damper pedal downward in world space by the adaptive stroke
  depth (grand piano target 20 mm, bounded by floor clearance).
"""
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from thumb_driver import mesh_world

# Grand piano damper pedal travel target (m): Steinway/Yamaha benchmark is 20-25 mm; bounded adaptively by
# physical floor clearance unless explicitly overridden via PIANOMOTION_PEDAL_DEPTH.
PEDAL_DEPTH_TARGET = .020
PEDAL_FLOOR_MARGIN = .006      # m minimum clearance between depressed pedal bottom and floor
PEDAL_DEPTH = float(os.environ.get('PIANOMOTION_PEDAL_DEPTH') or PEDAL_DEPTH_TARGET)
# Scene object names are configuration, not constants: the instrument and room may come from another file.
# If PIANOMOTION_DAMPER is unset and the default object is absent, damper_object() auto-detects the rightmost
# pedal mesh in the piano pedal zone (supporting both 2-pedal and 3-pedal pianos).
PIANO_DAMPER = os.environ.get('PIANOMOTION_DAMPER') or 'piano_part_034'   # the grand's right pedal
FLOOR = os.environ.get('PIANOMOTION_FLOOR') or 'floor'                     # top of the floor; 0 without one
BENCH_SEAT = os.environ.get('PIANOMOTION_BENCH') or 'bench_seat'
BENCH_LEGS = tuple(s.strip() for s in os.environ.get('PIANOMOTION_BENCH_LEGS', '').split(',') if s.strip())
# The seating script drops the leg IK constraints, so the IK target bones drive nothing. The legs are placed here
# by an analytic two-bone solve that writes FK rotations straight onto the thigh/shin/foot bones; the mesh is
# skinned to the matching 足D/ひざD/足首D bones, which follow those rotations through their own constraint chain.
LEGS = {'L': ('左足', '左ひざ', '左足首'), 'R': ('右足', '右ひざ', '右足首')}
FOOT_TARGET = '右足首'          # primary ankle bone for the damper press
ANKLES = {'L': '左足首', 'R': '右足首'}
BALL_ON_PEDAL = .028           # fallback m from pedal front edge if spoon-width detection is degenerate
OLD_STAGING = ('pedal_extender', 'extender_pedal_L', 'extender_pedal_R')   # earlier versions' footrest objects
SIDE = {'L': -1., 'R': 1.}
SEATED_BONES = ('下半身', '左足D', '右足D', '左足', '右足')   # pelvis and thighs: what rests on the bench
HIP_JOINTS = ('左足', '右足')
ANKLE_PITCH_BOUNDS = (-30., 40.)   # physiological cumulative ankle pitch bounds (deg)


def fit_bench(skin):
    """Lower the bench top to the lowest seated-body point over it behind the hip joints (the buttocks carry the
    weight; the thighs in front slope down to the knees and press into the front edge); the legs get shorter.
    Returns the drop (m)."""
    if BENCH_SEAT not in bpy.data.objects:
        return 0.
    seat = bpy.data.objects[BENCH_SEAT]
    coords, _ = mesh_world(skin, need_normals=False)
    seated = {g.index for g in skin.vertex_groups if g.name in SEATED_BONES}
    bones = skin.find_armature().data.bones
    deform = {g.index for g in skin.vertex_groups if g.name in bones and bones[g.name].use_deform}
    body = np.array([bool(v.groups) and max(((g.weight, g.group) for g in v.groups if g.group in deform), default=(0, -1))[1] in seated
                     for v in skin.data.vertices])
    corners = np.array([list(seat.matrix_world @ Vector(c)) for c in seat.bound_box])
    lo, hi = corners.min(0), corners.max(0)
    arm = skin.find_armature()
    hips = max((arm.matrix_world @ arm.pose.bones[n].head).y for n in HIP_JOINTS)
    over = body & (coords[:, 1] < hips) & (coords[:, 0] > lo[0]) & (coords[:, 0] < hi[0]) & (coords[:, 1] > lo[1]) & (coords[:, 1] < hi[1]) & (coords[:, 2] > lo[2])
    drop = max(0., hi[2] - coords[over, 2].min()) if over.any() else 0.
    if drop:
        world = seat.matrix_world.copy()
        world.translation.z -= drop
        seat.matrix_world = world
        legs = ([bpy.data.objects[n] for n in BENCH_LEGS if n in bpy.data.objects and bpy.data.objects[n].type == 'MESH']
                if BENCH_LEGS else
                [o for o in bpy.data.objects if o.name.startswith('bench_leg') and o.type == 'MESH'])
        for leg in legs:
            leg.data = leg.data.copy()
            world = leg.matrix_world
            points = [world @ v.co for v in leg.data.vertices]
            low, high = min(p.z for p in points), max(p.z for p in points)
            if high - low <= drop + 1e-4:
                continue
            for vertex, point in zip(leg.data.vertices, points):
                point.z = low + (point.z - low) * (1 - drop / (high - low))
                vertex.co = world.inverted() @ point
    return drop


def _foot_deform_bones(arm, ankle_name):
    """All deform bone names reachable from ``ankle_name`` via child links and same-armature constraint chains."""
    driven_by = {}
    for pb in arm.pose.bones:
        for c in pb.constraints:
            if getattr(c, 'target', None) is arm and getattr(c, 'subtarget', ''):
                driven_by.setdefault(c.subtarget, set()).add(pb.name)
    seen = {ankle_name}
    stack = [ankle_name]
    while stack:
        name = stack.pop()
        db = arm.data.bones.get(name)
        if db is not None:
            for ch in db.children:
                if ch.name not in seen:
                    seen.add(ch.name)
                    stack.append(ch.name)
        for dep in driven_by.get(name, ()):
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return {b for b in seen if b in arm.data.bones and arm.data.bones[b].use_deform}


def _foot_regions(arm, skin):
    """Per-side fixed vertex index partitions (foot, heel, ball) weighted to topological foot deform bones and
    split along each boot's intrinsic longitudinal axis (PC1).

    Computed once from the foot mesh itself so skirt/coat-tail meshes can never contaminate contacts, and pitching
    a high-heeled boot can never swap its heel block into the forefoot ball region.
    """
    coords, _ = mesh_world(skin, need_normals=False)
    mid_x = 0.5 * (float(_world_head(arm, HIP_JOINTS[0]).x) + float(_world_head(arm, HIP_JOINTS[1]).x))
    out = {}
    for h, sx in SIDE.items():
        ankle_name = ANKLES[h]
        pb = arm.pose.bones[ankle_name]
        foot_bones = _foot_deform_bones(arm, ankle_name)
        foot_gids = {g.index for g in skin.vertex_groups if g.name in foot_bones}
        idx = np.array([v.index for v in skin.data.vertices
                        if sum(g.weight for g in v.groups if g.group in foot_gids) > 0.5], dtype=int)
        if not len(idx):
            ankle = arm.matrix_world @ pb.head
            mask = (((coords[:, 0] - mid_x) * sx > .02) & (np.abs(coords[:, 0] - ankle.x) < .12)
                    & (coords[:, 2] < ankle.z + .05) & (np.abs(coords[:, 1] - ankle.y) < .3))
            idx = np.flatnonzero(mask)
        pts = coords[idx]
        ankle_h = np.array(arm.matrix_world @ pb.head, float)
        ankle_t = np.array(arm.matrix_world @ pb.tail, float)
        # Intrinsic heel-to-toe axis (PC1 of the foot mesh), oriented toward ankle->toe (+Y fallback)
        centered = pts - pts.mean(0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_fwd = vt[0]
        hint = ankle_t - ankle_h
        proj = float(u_fwd @ hint)
        if abs(proj) > 1e-4:
            if proj < 0:
                u_fwd = -u_fwd
        elif u_fwd[1] < 0:
            u_fwd = -u_fwd
        along = (pts - ankle_h) @ u_fwd
        a_min, a_max = float(along.min()), float(along.max())
        length = max(a_max - a_min, 1e-4)
        # Heel counter / heel block (rear 45%) and metatarsal ball pad (62-84%, behind toe cap, ahead of arch)
        heel_idx = idx[along <= a_min + .45 * length]
        ball_idx = idx[(along >= a_min + .62 * length) & (along <= a_min + .84 * length)]
        if not len(heel_idx):
            heel_idx = idx[along <= a_min + .5 * length]
        if not len(ball_idx):
            ball_idx = idx[along >= a_min + .55 * length]
        out[h] = dict(foot=idx, heel=heel_idx, ball=ball_idx)
    return out


def _pedal_geometry(pedal, floor):
    """Measure the damper pedal's world mesh: widest front spoon contact point, back pivot, and adaptive depth."""
    pts = np.array([list(pedal.matrix_world @ v.co) for v in pedal.data.vertices], float)
    lo, hi = pts.min(0), pts.max(0)
    y_front, y_back = float(lo[1]), float(hi[1])
    span_y = max(y_back - y_front, 1e-3)
    # Find the widest spoon-plate cross-section in the front 45% of the pedal blade
    edges = np.linspace(y_front, y_front + .45 * span_y, 10)
    best_w, spoon_y, spoon_x, spoon_top, spoon_bot = -1., y_front + BALL_ON_PEDAL, float((lo[0] + hi[0]) / 2), float(hi[2]), float(lo[2])
    strips = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        sl = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
        if len(sl) < 2:
            continue
        w = float(sl[:, 0].max() - sl[:, 0].min())
        strips.append((w, 0.5 * (y0 + y1), 0.5 * float(sl[:, 0].min() + sl[:, 0].max()),
                       float(sl[:, 2].max()), float(sl[:, 2].min())))
        best_w = max(best_w, w)
    if strips and best_w > 1e-3:
        # Contact on the front spoon nose (~15 mm behind the very front tip): centered laterally on the widest
        # tablet while far enough forward that a pitched boot sole clears the front edge with the heel on the floor.
        wide = [s for s in strips if s[0] >= .95 * best_w]
        spoon_x = float(np.mean([s[2] for s in wide]))
        spoon_y = float(min(y_front + .016, np.mean([s[1] for s in wide])))
        nose = pts[pts[:, 1] <= spoon_y + .010]
        spoon_top = float(nose[:, 2].max()) if len(nose) else float(max(s[3] for s in wide))
        spoon_bot = float(nose[:, 2].min()) if len(nose) else float(min(s[4] for s in wide))
    back_sl = pts[pts[:, 1] >= y_back - .10 * span_y]
    pivot_z = float(0.5 * (back_sl[:, 2].min() + back_sl[:, 2].max())) if len(back_sl) else float(0.5 * (lo[2] + hi[2]))
    pivot = np.array([spoon_x, y_back, pivot_z], float)
    # Per-strip upper surface profile z_top(y) of the actual pedal mesh for exact non-penetration checking
    prof_edges = np.linspace(y_front, y_back, 16)
    prof_y, prof_z = [], []
    for y0, y1 in zip(prof_edges[:-1], prof_edges[1:]):
        sl = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
        if len(sl):
            prof_y.append(0.5 * (y0 + y1))
            prof_z.append(float(sl[:, 2].max()))
    if os.environ.get('PIANOMOTION_PEDAL_DEPTH'):
        depth = float(os.environ['PIANOMOTION_PEDAL_DEPTH'])
    else:
        # Target 20 mm grand piano throw, adaptively capped by physical floor clearance at the front tip
        lever_tip = max(y_back - y_front, .02)
        lever_ball = max(y_back - spoon_y, .02)
        max_tip_drop = max(0., (spoon_bot - float(floor)) - PEDAL_FLOOR_MARGIN)
        max_ball_drop = max_tip_drop * (lever_ball / lever_tip)
        depth = float(min(PEDAL_DEPTH_TARGET, max(.008, max_ball_drop)))
    return dict(
        lo=lo, hi=hi, y_front=y_front, y_back=y_back,
        x=spoon_x, y=spoon_y, top=spoon_top, bottom=spoon_bot,
        pivot=pivot, lever=max(y_back - spoon_y, .02), depth=depth,
        prof_y=np.array(prof_y, float), prof_z=np.array(prof_z, float),
    )


def damper_object(arm=None, skin=None, floor=None):
    """Resolve the piano's damper (sustain, rightmost) pedal mesh object.

    Priority:
    1. Explicit ``PIANOMOTION_DAMPER`` env var or default ``PIANO_DAMPER`` name if present in the scene.
    2. An existing mesh already tagged with the ``["damper"]`` custom property (e.g. during post-audit).
    3. Geometric auto-detection of pedal blades in the piano pedal zone (low front, elongated along Y): groups
       co-planar pedals (1-, 2-, or 3-pedal pianos) and selects the rightmost (+X) pedal.
    """
    explicit = os.environ.get('PIANOMOTION_DAMPER')
    if explicit:
        return bpy.data.objects.get(explicit)
    ob = bpy.data.objects.get(PIANO_DAMPER)
    if ob is not None:
        return ob
    tagged = [o for o in bpy.data.objects if o.type == 'MESH' and 'damper' in o.keys()]
    if tagged:
        return tagged[0]
    if floor is None:
        floor = _bounds(bpy.data.objects[FLOOR])[1][2] if bpy.data.objects.get(FLOOR) else 0.
    skip = {FLOOR, BENCH_SEAT, *BENCH_LEGS}
    if skin is not None:
        skip.add(skin.name)
    hip_y = float(_world_head(arm, '右足').y) if (arm is not None and '右足' in arm.pose.bones) else -1.0
    cands = []
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.hide_render or o.name in skip:
            continue
        if not BENCH_LEGS and o.name.startswith('bench_leg'):
            continue
        if arm is not None and any(m.type == 'ARMATURE' and m.object is arm for m in o.modifiers):
            continue
        lo, hi = _bounds(o)
        w, d, h = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        cx = 0.5 * float(lo[0] + hi[0])
        cy = 0.5 * float(lo[1] + hi[1])
        cz = 0.5 * float(lo[2] + hi[2])
        # Pedal blades: narrow X (1.5-9.5 cm), elongated front-to-back Y (5.5-32 cm, d > 1.3*w), low above floor
        if not (.015 <= w <= .095 and .055 <= d <= .32 and .003 <= h <= .14 and d > 1.3 * w):
            continue
        if lo[2] < floor + .005 or hi[2] > floor + .22:
            continue
        if abs(cx) > .35 or lo[1] < hip_y or hi[1] > .85:
            continue
        cands.append((o, cx, cy, cz))
    if not cands:
        return None
    # Group co-planar pedals (2-pedal or 3-pedal bank sharing Y/Z) and pick the rightmost (+X) damper pedal
    best_group = []
    for ref in cands:
        grp = [c for c in cands if abs(c[2] - ref[2]) <= .06 and abs(c[3] - ref[3]) <= .04]
        if len(grp) > len(best_group) or (len(grp) == len(best_group) and max(c[1] for c in grp) > max((c[1] for c in best_group), default=-1e9)):
            best_group = grp
    chosen = max(best_group, key=lambda c: c[1])
    print(f'damper: auto-detected {chosen[0].name!r} (rightmost of {len(best_group)} pedal(s), x={chosen[1]:.4f} m)', flush=True)
    return chosen[0]


def boot_contacts(arm, skin, regions=None):
    """Per boot: heel lowest contact point and metatarsal-ball contact point (lateral sole center X, lowest Z)."""
    if regions is None:
        regions = _foot_regions(arm, skin)
    coords, _ = mesh_world(skin, need_normals=False)
    out = {}
    for h in SIDE:
        r = regions[h]
        h_pts = coords[r['heel']]
        b_pts = coords[r['ball']]
        f_pts = coords[r['foot']]
        b_zmin = float(b_pts[:, 2].min())
        b_low_idx = int(np.argmin(b_pts[:, 2]))
        # Use the lateral midpoint of the sole patch (bottom 25% / 6 mm of the ball band) so a beveled or
        # contoured sandal/boot sole centers squarely over the pedal instead of aligning its outer edge.
        b_sole = b_pts[b_pts[:, 2] <= b_zmin + max(.006, .25 * float(b_pts[:, 2].max() - b_zmin))]
        ball_x = 0.5 * float(b_sole[:, 0].min() + b_sole[:, 0].max())
        ball = np.array([ball_x, float(b_pts[b_low_idx, 1]), b_zmin], float)
        out[h] = dict(
            heel=h_pts[int(np.argmin(h_pts[:, 2]))],
            ball=ball,
            lo=f_pts.min(0),
            hi=f_pts.max(0),
            _regions=r,
        )
    return out


def _bounds(obj):
    corners = np.array([list(obj.matrix_world @ Vector(c)) for c in obj.bound_box])
    return corners.min(0), corners.max(0)


def _world_head(arm, name):
    return arm.matrix_world @ arm.pose.bones[name].head


def _aim(arm, pb, head, direction):
    """Turn a pose bone about ``head`` so its Y axis (the bone) points along ``direction``; world space."""
    m = arm.matrix_world @ pb.matrix
    cur = (m.to_3x3() @ Vector((0., 1., 0.))).normalized()
    q = cur.rotation_difference(direction.normalized())
    world = Matrix.Translation(head) @ q.to_matrix().to_4x4() @ Matrix.Translation(-head) @ m
    pb.matrix = arm.matrix_world.inverted() @ world
    bpy.context.view_layer.update()


def _solve_leg(arm, h, ankle, pole):
    """Two-bone IK from the hip to ``ankle`` with the knee pushed towards ``pole``; writes FK rotations."""
    thigh_name, shin_name, foot_name = LEGS[h]
    thigh, shin = arm.pose.bones[thigh_name], arm.pose.bones[shin_name]
    H = _world_head(arm, thigh_name)
    L1 = (_world_head(arm, shin_name) - H).length
    L2 = (_world_head(arm, foot_name) - _world_head(arm, shin_name)).length
    v = Vector(ankle) - H
    d = min(max(v.length, abs(L1 - L2) + 1e-4), L1 + L2 - 1e-4)
    axis = v.normalized()
    p = Vector(pole)
    p = p - axis * p.dot(axis)
    if p.length < 1e-6:
        p = Vector((0., 1., 0.))
    p.normalize()
    ca = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d)
    ang = float(np.arccos(min(max(ca, -1.), 1.)))
    K = H + axis * (L1 * float(np.cos(ang))) + p * (L1 * float(np.sin(ang)))
    _aim(arm, thigh, H, K - H)
    K = _world_head(arm, shin_name)
    _aim(arm, shin, K, Vector(ankle) - K)


def _pitch_foot(arm, skin, h, target_dz, regions, cum_deg, iters=10):
    """Turn the boot about its ankle (world X) until ``ball.z - heel.z`` meets ``target_dz`` (m).

    Tracks cumulative pitch ``cum_deg`` across outer iterations inside ``ANKLE_PITCH_BOUNDS`` so high-heeled
    boots can never overshoot, flip past vertical, or drift past physiological ankle ROM.
    """
    foot = arm.pose.bones[LEGS[h][2]]
    lo_deg, hi_deg = ANKLE_PITCH_BOUNDS
    for _ in range(iters):
        c = boot_contacts(arm, skin, regions)[h]
        heel, ball = c['heel'], c['ball']
        err_z = float(target_dz) - float(ball[2] - heel[2])
        if abs(err_z) < 1e-4:
            break
        lever = max(float(ball[1] - heel[1]), .04)
        step_deg = float(np.clip(np.degrees(np.arcsin(np.clip(err_z / lever, -.5, .5))), -12., 12.))
        next_deg = float(np.clip(cum_deg + step_deg, lo_deg, hi_deg))
        delta_deg = next_deg - cum_deg
        if abs(delta_deg) < .05:
            break
        cum_deg = next_deg
        head = _world_head(arm, LEGS[h][2])
        m = arm.matrix_world @ foot.matrix
        world = Matrix.Translation(head) @ Matrix.Rotation(np.radians(delta_deg), 4, 'X') @ Matrix.Translation(-head) @ m
        foot.matrix = arm.matrix_world.inverted() @ world
        bpy.context.view_layer.update()
    return boot_contacts(arm, skin, regions)[h], cum_deg


LEFT_OBSTACLE_MARGIN = .015    # m minimum horizontal clearance between resting left foot and piano/lyre meshes


def _floor_obstacles(arm, skin, floor):
    """World-space bounding boxes (lo, hi) of static scene meshes (piano lyre, pedals, legs, etc.) occupying
    the foot height band above ``floor`` — excluding the character skin, floor, and bench objects."""
    skip = {skin.name, FLOOR, BENCH_SEAT, *BENCH_LEGS}
    out = []
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.hide_render or ob.name in skip:
            continue
        if not BENCH_LEGS and ob.name.startswith('bench_leg'):
            continue
        if any(m.type == 'ARMATURE' and m.object is arm for m in ob.modifiers):
            continue
        cs = np.array([list(ob.matrix_world @ Vector(c)) for c in ob.bound_box], float)
        lo, hi = cs.min(0), cs.max(0)
        # Only obstacles in the foot/shin collision height band above the floor (ignore floor slabs & keybed tops)
        if lo[2] >= floor + .22 or hi[2] <= floor + .005:
            continue
        # Ignore giant room enclosures spanning behind the player (e.g. walls/carpets)
        if (hi[0] - lo[0]) > 2.5 or (hi[1] - lo[1]) > 2.5:
            continue
        out.append((ob.name, lo, hi))
    return out


def _left_obstacle_push(arm, skin, regions_l, obstacles, margin=LEFT_OBSTACLE_MARGIN):
    """Minimal (dx, dy) pullback (m, dx <= 0, dy <= 0) needed to clear every floor-level obstacle by ``margin``."""
    if not obstacles:
        return 0., 0.
    coords, _ = mesh_world(skin, need_normals=False)
    fp = coords[regions_l['foot']]
    f_lo, f_hi = fp.min(0), fp.max(0)
    push_x, push_y = 0., 0.
    for _, lo, hi in obstacles:
        if f_hi[2] <= lo[2] or f_lo[2] >= hi[2]:
            continue
        # Check whether the foot box overlaps this obstacle's XY footprint inflated by ``margin``
        ov_x = min(f_hi[0], hi[0] + margin) - max(f_lo[0], lo[0] - margin)
        ov_y = min(f_hi[1], hi[1] + margin) - max(f_lo[1], lo[1] - margin)
        if ov_x <= 0. or ov_y <= 0.:
            continue
        # Vertices actually overlapping the obstacle's inflated XY footprint in Z
        hit = fp[(fp[:, 0] >= lo[0] - margin) & (fp[:, 0] <= hi[0] + margin)
                 & (fp[:, 1] >= lo[1] - margin) & (fp[:, 1] <= hi[1] + margin)
                 & (fp[:, 2] >= lo[2] - .005) & (fp[:, 2] <= hi[2] + .005)]
        if not len(hit):
            continue
        # Prefer pulling back (-Y) out of the pedal lyre box, or stepping outboard (-X) if the obstacle sits to the right
        need_y = float(hit[:, 1].max()) - (float(lo[1]) - margin)
        need_x = float(hit[:, 0].max()) - (float(lo[0]) - margin)
        if need_x > 0. and need_x < need_y * .6 and need_x <= .08:
            push_x = min(push_x, -need_x)
        elif need_y > 0.:
            push_y = min(push_y, -need_y)
        elif need_x > 0.:
            push_x = min(push_x, -need_x)
    return push_x, push_y


def _pedal_penetration(arm, skin, regions_r, pedal_geo):
    """Worst downward penetration (m, >= 0) of any right-foot vertex overlapping the actual pedal mesh surface."""
    coords, _ = mesh_world(skin, need_normals=False)
    fp = coords[regions_r['foot']]
    lo, hi = pedal_geo['lo'], pedal_geo['hi']
    over = fp[(fp[:, 0] >= lo[0]) & (fp[:, 0] <= hi[0])
              & (fp[:, 1] >= lo[1]) & (fp[:, 1] <= hi[1])]
    if not len(over):
        return 0.
    if len(pedal_geo.get('prof_y', ())):
        surf_z = np.interp(over[:, 1], pedal_geo['prof_y'], pedal_geo['prof_z'])
    else:
        surf_z = np.full(len(over), pedal_geo['top'])
    return float(max(0., float((surf_z - over[:, 2]).max())))


def place_feet(arm, skin):
    """Left boot flat on the floor, right boot's heel on the floor and its metatarsal ball on the damper pedal.

    The seating script removes the leg IK constraints, so this drives the bones directly: a two-bone solve puts
    the ankle where the foot has to be, then each boot's fixed heel/ball contact regions are pitched and lowered
    into flush, non-penetrating contact with the floor and front pedal spoon. Removes earlier versions' footrest.
    Returns the contact geometry and the residual miss in mm.
    """
    for name in OLD_STAGING:
        if bpy.data.objects.get(name) is not None:
            bpy.data.objects.remove(bpy.data.objects[name])
    regions = _foot_regions(arm, skin)
    floor = _bounds(bpy.data.objects[FLOOR])[1][2] if bpy.data.objects.get(FLOOR) else 0.
    obstacles = _floor_obstacles(arm, skin, floor)
    damper = damper_object(arm, skin, floor)
    if damper is None:
        raise KeyError(f'damper pedal not found (PIANO_DAMPER={PIANO_DAMPER!r} and auto-detection found no pedal)')
    pedal_geo = _pedal_geometry(damper, floor)
    pedal_top, pedal_x, pedal_y = pedal_geo['top'], pedal_geo['x'], pedal_geo['y']
    hip_y = float(_world_head(arm, '右足').y)
    left_hip_x = float(_world_head(arm, '左足').x)

    # ankle targets: left foot naturally under left hip; right ankle positioned back from the pedal spoon so the
    # metatarsal ball lands on the front spoon while the heel stays anchored on the floor behind the pedal tip.
    spec = {
        'L': dict(x=left_hip_x - .015, y=hip_y + .424, target_dz=0.),
        'R': dict(x=pedal_x - .015, y=pedal_y - .12, target_dz=pedal_top - floor),
    }
    misses = {}
    target_ball_z = {'L': float(floor), 'R': pedal_top}
    for h in ('L', 'R'):
        sx = SIDE[h]
        t = np.array([spec[h]['x'], spec[h]['y'], floor + .14], float)
        target_dz = spec[h]['target_dz']
        _solve_leg(arm, h, t, np.array([sx * .12, 1., .12]))
        c0 = boot_contacts(arm, skin, regions)[h]
        # Track ankle pitch relative to horizontal flat-sole (0 deg), invariant to pointed-toe bind poses
        cum_deg = float(np.degrees(np.arctan2(c0['ball'][2] - c0['heel'][2], max(c0['ball'][1] - c0['heel'][1], .04))))
        y_pullback = 0.
        for _ in range(8):
            _solve_leg(arm, h, t, np.array([sx * .12, 1., .12]))
            c, cum_deg = _pitch_foot(arm, skin, h, target_dz, regions, cum_deg)
            if h == 'L':
                dz = float(min(c['heel'][2], c['ball'][2])) - floor
                px, py = _left_obstacle_push(arm, skin, regions['L'], obstacles)
                if px < 0. or py < 0.:
                    t[0] += max(px, -.06)
                    t[1] += max(py, -.08)
            else:
                dz_heel = float(c['heel'][2]) - floor
                dz_ball = float(c['ball'][2]) - pedal_top
                dz = min(dz_heel, dz_ball)
                # If the pitched sole behind the ball clips the pedal's front nose, slide back along -Y (up to
                # 15 mm) instead of lifting the heel off the floor so heel stays grounded AND sole clears the tip.
                pen = _pedal_penetration(arm, skin, regions['R'], pedal_geo)
                if pen > .0015 and y_pullback < .015:
                    step_back = min(pen * 1.5, .015 - y_pullback)
                    y_pullback += step_back
            t[2] -= dz
            if h == 'R':                                              # ball over the front spoon (with pullback)
                t[1] += (pedal_y - y_pullback) - float(c['ball'][1])
                t[0] += pedal_x - float(c['ball'][0])
        _solve_leg(arm, h, t, np.array([sx * .12, 1., .12]))
        c, cum_deg = _pitch_foot(arm, skin, h, target_dz, regions, cum_deg)
        heel, ball = c['heel'], c['ball']
        ball_target = np.array([pedal_x, pedal_y - y_pullback, target_ball_z[h]]) if h == 'R' else np.array([ball[0], ball[1], target_ball_z[h]])
        misses[h] = float(max(np.linalg.norm(heel - np.array([heel[0], heel[1], floor])),
                              np.linalg.norm(ball - ball_target)))
    contacts = boot_contacts(arm, skin, regions)
    contacts['floor'], contacts['miss_mm'] = floor, {h: m * 1000 for h, m in misses.items()}
    contacts['pedal_top'] = pedal_top
    pedal_geo['y'] = float(max(pedal_geo['y_front'], min(pedal_geo['y_back'] - .02, contacts['R']['ball'][1])))
    pedal_geo['lever'] = max(pedal_geo['y_back'] - pedal_geo['y'], .02)
    contacts['pedal'] = pedal_geo
    contacts['damper_object'] = damper.name
    contacts['pedal_pen_mm'] = _pedal_penetration(arm, skin, regions['R'], pedal_geo) * 1000
    return contacts


def _pivot_origin(obj, pivot):
    """Move ``obj``'s origin to world ``pivot`` without moving its mesh (own mesh copy)."""
    obj.data = obj.data.copy()
    local = obj.matrix_world.inverted() @ Vector(pivot)
    obj.data.transform(Matrix.Translation(-local))
    obj.matrix_world = obj.matrix_world @ Matrix.Translation(local)


def damper_pose(arm, skin, contacts):
    """Rest and fully pressed quaternions of the right leg (thigh, shin, ankle), hinging cleanly about the
    anchored heel via two-bone IK with zero ankle detachment (all bone locations stay 0).

    Solved on the posed skin so the metatarsal ball drops by ``pedal['depth']`` to track the depressed pedal.
    """
    heel, ball = contacts['R']['heel'], contacts['R']['ball']
    damper_name = contacts.get('damper_object')
    damper = bpy.data.objects.get(damper_name) if damper_name else damper_object(arm, skin, contacts.get('floor', 0.))
    pedal_geo = contacts.get('pedal') or _pedal_geometry(damper, contacts.get('floor', 0.))
    target_depth = float(pedal_geo['depth'])
    leg_names = LEGS['R']
    bones = [arm.pose.bones[n] for n in leg_names]
    for b in bones:
        b.rotation_mode = 'QUATERNION'
        b.location = (0., 0., 0.)
    bpy.context.view_layer.update()
    rest_qs = [b.rotation_quaternion.copy() for b in bones]
    foot = bones[2]
    ankle_rest = np.array(_world_head(arm, leg_names[2]), float)
    foot_world_rest = (arm.matrix_world @ foot.matrix).copy()
    pole = np.array([SIDE['R'] * .12, 1., .12])

    coords, _ = mesh_world(skin, need_normals=False)
    regions_r = contacts['R'].get('_regions')
    pool = regions_r['ball'] if regions_r is not None else np.arange(len(coords))
    near_mask = ((np.abs(coords[pool, 1] - ball[1]) < .020)
                 & (np.abs(coords[pool, 2] - ball[2]) < .030))
    near = pool[near_mask]
    if not len(near):
        near = pool

    def apply_press(angle):
        turn = Matrix.Translation(Vector(heel)) @ Matrix.Rotation(-angle, 4, 'X') @ Matrix.Translation(-Vector(heel))
        ankle_target = np.array(turn @ Vector(ankle_rest), float)
        _solve_leg(arm, 'R', ankle_target, pole)
        # Keep the boot's exact world orientation rotated by -angle about X while pinned at the IK ankle head
        new_head = _world_head(arm, leg_names[2])
        rot_world = turn.to_3x3().to_4x4() @ foot_world_rest.to_3x3().to_4x4()
        target_world = Matrix.Translation(new_head) @ rot_world
        foot.matrix = arm.matrix_world.inverted() @ target_world
        foot.location = (0., 0., 0.)
        bpy.context.view_layer.update()
        return float(ball[2] - mesh_world(skin, need_normals=False, indices=near)[0][:, 2].min())

    angle = float(np.arcsin(np.clip(target_depth / max(float(ball[1] - heel[1]), .04), 0., .5)))
    for _ in range(5):
        got = apply_press(angle)
        if got < 1e-5:
            print('damper: foot does not follow, press skipped', flush=True)
            angle = 0.
            break
        angle = float(min(angle * target_depth / got, np.radians(25.)))
    reached = apply_press(angle)
    pressed_qs = [b.rotation_quaternion.copy() for b in bones]
    for b, q in zip(bones, rest_qs):
        b.rotation_quaternion = q
        b.location = (0., 0., 0.)
    bpy.context.view_layer.update()
    return rest_qs, pressed_qs, angle, reached


def _pedal_quaternions(piano, pedal_geo):
    """Rest and fully depressed local quaternions of the piano damper object, rotating cleanly about its back
    pivot and the WORLD +X axis (invariant to parent transforms and object local axes)."""
    pivot = Vector(pedal_geo['pivot'])
    _pivot_origin(piano, pivot)
    piano.rotation_mode = 'QUATERNION'
    bpy.context.view_layer.update()
    rest_q = piano.rotation_quaternion.copy()
    rest_world = piano.matrix_world.copy()
    target_depth = float(pedal_geo['depth'])
    # Tip points toward -Y from the back pivot, so +angle around world +X pitches the front spoon downward (-Z).
    angle = float(np.arcsin(np.clip(target_depth / max(pedal_geo['lever'], .02), 0., .5)))
    # Refine once on the actual mesh at the spoon contact point
    pts0 = np.array([list(rest_world @ v.co) for v in piano.data.vertices], float)
    near = np.flatnonzero(np.abs(pts0[:, 1] - pedal_geo['y']) < .015)
    if not len(near):
        near = np.arange(len(pts0))
    z0 = float(pts0[near, 2].max())
    for _ in range(3):
        rot_world = Matrix.Translation(pivot) @ Matrix.Rotation(angle, 4, 'X') @ Matrix.Translation(-pivot)
        piano.matrix_world = rot_world @ rest_world
        bpy.context.view_layer.update()
        pts1 = np.array([list(piano.matrix_world @ v.co) for v in piano.data.vertices], float)
        got = z0 - float(pts1[near, 2].max())
        if got < 1e-5:
            break
        angle = float(min(angle * target_depth / got, np.radians(25.)))
    pressed_q = piano.rotation_quaternion.copy()
    # Measure actual achieved drop at the spoon
    pts_end = np.array([list(piano.matrix_world @ v.co) for v in piano.data.vertices], float)
    pedal_drop = z0 - float(pts_end[near, 2].max())
    piano.rotation_quaternion = rest_q
    bpy.context.view_layer.update()
    return rest_q, pressed_q, angle, pedal_drop


def _is_ancestor(arm, ancestor_name, child_name):
    pb = arm.pose.bones.get(child_name)
    while pb is not None:
        if pb.name == ancestor_name:
            return True
        pb = pb.parent
    return False


def _slide_to_local_matrix(arm, bone):
    if bone.parent is None:
        pre = arm.matrix_world @ bone.bone.matrix_local
    else:
        pre = arm.matrix_world @ bone.parent.matrix @ bone.parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
    return np.array(pre.to_3x3().inverted(), float)


def animate_damper(arm, skin, contacts, frames, depth, intervals, fps, write_curve, slide=None, slide_bone=None):
    """Foot (via right leg FK/IK quaternions, zero ankle detachment) and piano pedal (world-space quaternion
    about its back pivot) follow ``depth``; when ``slide_bone`` shifts the hips along the bench, BOTH legs run
    2-bone IK so the left foot stays pinned to the floor and the right foot stays pinned to the damper pedal."""
    depth_1d = np.asarray(depth, float).reshape(-1)
    depth_col = depth_1d[:, None]
    rest_qs, pressed_qs, angle, reached = damper_pose(arm, skin, contacts)

    # Check whether the hip slide bone actually moves the thighs; if so, anchor both feet via 2-bone leg IK!
    slide_arr = None if slide is None else np.asarray(slide, float).reshape(len(frames), 3)
    sb_pb = arm.pose.bones.get(slide_bone) if slide_bone else None
    need_leg_ik = (
        slide_arr is not None
        and sb_pb is not None
        and float(np.abs(slide_arr).max()) > 1e-4
        and any(_is_ancestor(arm, sb_pb.name, LEGS[h][0]) for h in ('L', 'R'))
    )

    if need_leg_ik:
        n = len(frames)
        to_local = _slide_to_local_matrix(arm, sb_pb)
        base_loc = np.array(sb_pb.location, float)
        # Snapshot rest transforms in one view_layer.update(), then solve all keyframes analytically in mathutils.
        sb_pb.location = tuple(base_loc)
        leg_bones = {h: [arm.pose.bones[nm] for nm in LEGS[h]] for h in ('L', 'R')}
        leg_rest_qs = {}
        ankle_rest = {}
        foot_world_rest = {}
        poles = {'L': Vector((SIDE['L'] * .12, 1., .12)), 'R': Vector((SIDE['R'] * .12, 1., .12))}
        for h in ('L', 'R'):
            for b in leg_bones[h]:
                b.rotation_mode = 'QUATERNION'
                b.location = (0., 0., 0.)
        bpy.context.view_layer.update()

        M_aw = arm.matrix_world.copy()
        leg_geo = {}
        for h in ('L', 'R'):
            thigh, shin, foot = leg_bones[h]
            leg_rest_qs[h] = [b.rotation_quaternion.copy() for b in (thigh, shin, foot)]
            H0 = _world_head(arm, LEGS[h][0]).copy()
            K0 = _world_head(arm, LEGS[h][1]).copy()
            A0 = _world_head(arm, LEGS[h][2]).copy()
            ankle_rest[h] = A0.copy()
            foot_world_rest[h] = (M_aw @ foot.matrix).to_3x3().copy()
            if thigh.parent is not None:
                pre_thigh0 = M_aw @ thigh.parent.matrix @ thigh.parent.bone.matrix_local.inverted() @ thigh.bone.matrix_local
            else:
                pre_thigh0 = M_aw @ thigh.bone.matrix_local
            link_ts = thigh.bone.matrix_local.inverted() @ shin.bone.matrix_local
            link_sf = shin.bone.matrix_local.inverted() @ foot.bone.matrix_local
            leg_geo[h] = dict(
                H0=H0, L1=float((K0 - H0).length), L2=float((A0 - K0).length),
                pre_thigh0=pre_thigh0.copy(), link_ts=link_ts.copy(), link_sf=link_sf.copy(),
                q_prev=[q.copy() for q in leg_rest_qs[h]],
            )
        heel_r = Vector(contacts['R']['heel'])

        # Select keyframes wherever slide changes >= 0.25 mm or damper depth changes >= 0.008 (plus endpoints)
        sel = [0]
        last_s, last_d = slide_arr[0], depth_1d[0]
        for i in range(1, n - 1):
            if float(np.linalg.norm(slide_arr[i] - last_s)) >= 2.5e-4 or abs(depth_1d[i] - last_d) >= 0.008:
                sel.append(i)
                last_s, last_d = slide_arr[i], depth_1d[i]
        if sel[-1] != n - 1:
            sel.append(n - 1)
        sel = np.asarray(sel, int)

        def _analytic_leg_kf(h, slide_vec, ankle_tgt, foot_rot_tgt):
            g = leg_geo[h]
            H = g['H0'] + slide_vec
            L1, L2 = g['L1'], g['L2']
            v = ankle_tgt - H
            d = min(max(v.length, abs(L1 - L2) + 1e-4), L1 + L2 - 1e-4)
            axis = v.normalized()
            p = poles[h] - axis * poles[h].dot(axis)
            if p.length < 1e-6:
                p = Vector((0., 1., 0.))
            p.normalize()
            ca = (L1 * L1 + d * d - L2 * L2) / (2. * L1 * d)
            ang = float(np.arccos(min(max(ca, -1.), 1.)))
            K = H + axis * (L1 * float(np.cos(ang))) + p * (L1 * float(np.sin(ang)))

            # 1. Thigh: aim current bone +Y onto (K - H)
            pre_t = Matrix.Translation(slide_vec) @ g['pre_thigh0']
            m_t_cur = pre_t @ g['q_prev'][0].to_matrix().to_4x4()
            cur_y = (m_t_cur.to_3x3() @ Vector((0., 1., 0.))).normalized()
            q_dt = cur_y.rotation_difference((K - H).normalized())
            m_t_w = Matrix.Translation(H) @ q_dt.to_matrix().to_4x4() @ Matrix.Translation(-H) @ m_t_cur
            q_t = (pre_t.to_3x3().inverted() @ m_t_w.to_3x3()).to_quaternion()

            # 2. Shin: aim current bone +Y onto (ankle_tgt - K_actual)
            pre_s = m_t_w @ g['link_ts']
            K_act = pre_s.to_translation()
            m_s_cur = pre_s @ g['q_prev'][1].to_matrix().to_4x4()
            cur_sy = (m_s_cur.to_3x3() @ Vector((0., 1., 0.))).normalized()
            q_ds = cur_sy.rotation_difference((ankle_tgt - K_act).normalized())
            m_s_w = Matrix.Translation(K_act) @ q_ds.to_matrix().to_4x4() @ Matrix.Translation(-K_act) @ m_s_cur
            q_s = (pre_s.to_3x3().inverted() @ m_s_w.to_3x3()).to_quaternion()

            # 3. Foot: lock world orientation onto floor (L) or pitched damper sole (R)
            pre_f = m_s_w @ g['link_sf']
            q_f = (pre_f.to_3x3().inverted() @ foot_rot_tgt).to_quaternion()
            g['q_prev'] = [q_t, q_s, q_f]
            return q_t, q_s, q_f

        solved = {h: np.zeros((len(sel), 3, 4), float) for h in ('L', 'R')}
        for k, idx in enumerate(sel):
            sv = Vector(slide_arr[idx])
            ql = _analytic_leg_kf('L', sv, ankle_rest['L'], foot_world_rest['L'])
            a_r = float(depth_1d[idx]) * float(angle)
            turn = Matrix.Translation(heel_r) @ Matrix.Rotation(-a_r, 4, 'X') @ Matrix.Translation(-heel_r)
            ankle_r = turn @ ankle_rest['R']
            rot_r = turn.to_3x3() @ foot_world_rest['R']
            qr = _analytic_leg_kf('R', sv, ankle_r, rot_r)
            for j in range(3):
                solved['L'][k, j] = (ql[j].w, ql[j].x, ql[j].y, ql[j].z)
                solved['R'][k, j] = (qr[j].w, qr[j].x, qr[j].y, qr[j].z)

        all_idx = np.arange(n, dtype=float)
        sel_f = sel.astype(float)
        for h in ('L', 'R'):
            for j, name in enumerate(LEGS[h]):
                qs = solved[h][:, j].copy()
                for k in range(1, len(qs)):
                    if qs[k] @ qs[k - 1] < 0.:
                        qs[k] = -qs[k]
                interp = np.column_stack([np.interp(all_idx, sel_f, qs[:, c]) for c in range(4)])
                interp /= np.maximum(np.linalg.norm(interp, axis=1, keepdims=True), 1e-12)
                bone = arm.pose.bones[name]
                bone.rotation_mode = 'QUATERNION'
                write_curve(bone, 'rotation_quaternion', frames, interp)
    else:
        for name, q_rest, q_press in zip(LEGS['R'], rest_qs, pressed_qs):
            bone = arm.pose.bones[name]
            bone.rotation_mode = 'QUATERNION'
            q0, q1 = np.array(q_rest), np.array(q_press)
            q1 = q1 if q0 @ q1 >= 0 else -q1
            q = q0 + depth_col * (q1 - q0)
            write_curve(bone, 'rotation_quaternion', frames, q / np.linalg.norm(q, axis=1, keepdims=True))

    damper_name = contacts.get('damper_object')
    piano = bpy.data.objects.get(damper_name) if damper_name else damper_object(arm, skin, contacts.get('floor', 0.))
    piano.animation_data_clear()
    pedal_geo = contacts.get('pedal') or _pedal_geometry(piano, contacts.get('floor', 0.))
    p_rest_q, p_press_q, p_angle, p_drop = _pedal_quaternions(piano, pedal_geo)
    q0, q1 = np.array(p_rest_q), np.array(p_press_q)
    q1 = q1 if q0 @ q1 >= 0 else -q1
    pq = q0 + depth_col * (q1 - q0)
    write_curve(piano, 'rotation_quaternion', frames, pq / np.linalg.norm(pq, axis=1, keepdims=True))
    from thumb_driver import animation_curves
    if piano.animation_data and piano.animation_data.action:
        for curve in list(animation_curves(piano)):
            if curve.data_path == '["damper"]':
                curve.keyframe_points.clear()
    init_down = any(float(begin) <= 1e-6 < float(end) for begin, end in intervals)
    piano['damper'] = 1. if init_down else 0.
    piano.keyframe_insert(data_path='["damper"]', frame=1)
    max_frame = float(frames[-1]) + 1.0 if len(frames) else 1e9
    for begin, end in intervals:
        bf = 1. + float(begin) * fps
        if bf > 1. + 1e-4 and bf <= max_frame:
            piano['damper'] = 1.
            piano.keyframe_insert(data_path='["damper"]', frame=bf)
        if np.isfinite(end):
            ef = 1. + float(end) * fps
            if ef > 1. + 1e-4 and ef <= max_frame:
                piano['damper'] = 0.
                piano.keyframe_insert(data_path='["damper"]', frame=ef)
    for curve in animation_curves(piano):
        if curve.data_path == '["damper"]':
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT'
    return dict(
        press_angle_deg=float(np.degrees(angle)),
        ball_drop_mm=float(reached * 1000),
        pedal_angle_deg=float(np.degrees(p_angle)),
        pedal_drop_mm=float(p_drop * 1000),
        pedal_pen_mm=float(contacts.get('pedal_pen_mm', 0.)),
    )
