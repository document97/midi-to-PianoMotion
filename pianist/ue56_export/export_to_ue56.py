"""Blender 5.3 -> Unreal Engine 5.6 (Interchange) Lossless Exporter for midi-to-PianoMotion.

Reads any baked `performer.blend` (or showcase `.blend`) WITHOUT modifying the source file,
and exports a self-contained, ASCII-safe, centimeter-native UE 5.6 asset package:
  - Character SkeletalMesh + 60 fps baked AnimSequence (FBX, Morph Targets preserved,
    MMD constraints baked out, Armature/wrist scales cleanly resolved, zero 100x root scale).
  - Optional Character Alembic Geometry Cache (.abc) for cloth/hair/Geometry Nodes fidelity.
  - Auto-rigged Single-Skeleton Piano (SK_Piano + AS_Piano: 170+ static body parts bound to
    `piano_root`, 88 keys + animated pedals bound as rigid bones with `delta_location` baked).
  - Static props (bench, etc., automatically stripping COLLIDER_* and hidden helper clutter).
  - Optional animated cameras + synchronized performance WAV audio (trimmed if sliced).
  - Auto-generated `ue56_import.py` (UE 5.6 Editor Python one-click importer & 60 fps Level
    Sequence assembler) + `README_UE56.md` + `manifest.json`.

Usage (from `pianist/`):
  blender -b <scene.blend> --python-exit-code 1 --python ue56_export/export_to_ue56.py -- \
      --output <out_dir> [--mode skeletal|cache|both] [--fps 60] [--start S] [--end E]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bone_names import (  # noqa: E402
    MMD_TO_UE_MORPHS,
    build_bone_name_map,
    build_unique_ascii_map,
    sanitize_ascii,
)
from ue56_script_gen import write_ue56_import_script, write_ue56_readme  # noqa: E402

KEY_RE = re.compile(r'^key_(2[1-9]|[3-9]\d|10[0-8])$')
COLLIDER_RE = re.compile(r'^(COLLIDER_|[0-9A-Z]{3}_)')
NON_ARMATURE_DEFORM_MODS = {
    'NODES', 'CLOTH', 'SOFT_BODY', 'SURFACE_DEFORM', 'MESH_DEFORM',
    'MESH_SEQUENCE_CACHE', 'CORRECTIVE_SMOOTH', 'SHRINKWRAP', 'LATTICE',
}
S100 = Matrix.Scale(100.0, 4)
S100_INV = Matrix.Scale(0.01, 4)
_LINEAR_INTERP_ENUM = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value


# ---------------------------------------------------------------------------
# Fast Blender 5.x Layered Action / FCurve helpers
# ---------------------------------------------------------------------------

def _new_action_bag(owner, name: str, id_type: str = 'OBJECT'):
    act = bpy.data.actions.new(name)
    if owner.animation_data is None:
        owner.animation_data_create()
    owner.animation_data.action = act
    slot = act.slots.new(id_type=id_type, name=name)
    owner.animation_data.action_slot = slot
    layer = act.layers.new('Layer')
    strip = layer.strips.new(type='KEYFRAME')
    bag = strip.channelbag(slot, ensure=True)
    return act, bag


def _write_fcurve_bulk(bag, data_path: str, index: int, frame_nums: np.ndarray, values: np.ndarray):
    n = len(frame_nums)
    fc = bag.fcurves.new(data_path=data_path, index=index)
    fc.keyframe_points.add(n)
    co = np.empty(n * 2, dtype=np.float32)
    co[0::2] = frame_nums.astype(np.float32)
    co[1::2] = values.astype(np.float32)
    fc.keyframe_points.foreach_set('co', co)
    fc.keyframe_points.foreach_set('interpolation', [_LINEAR_INTERP_ENUM] * n)
    return fc


def _continuous_quats(q: np.ndarray) -> np.ndarray:
    """Ensure consecutive quaternions stay in the same hemisphere (w, x, y, z)."""
    q = np.asarray(q, dtype=np.float64).copy()
    if len(q) <= 1:
        return q
    dots = np.einsum('ij,ij->i', q[1:], q[:-1])
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= flips[:, None]
    return q


def _has_action_fcurves(ob) -> bool:
    ad = getattr(ob, 'animation_data', None)
    if not ad or not ad.action:
        return False
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            if bag and len(bag.fcurves) > 0:
                return True
    return False


# ---------------------------------------------------------------------------
# Scene Discovery
# ---------------------------------------------------------------------------

def _is_helper_object(ob) -> bool:
    if KEY_RE.match(ob.name):
        return False
    if ob.hide_render:
        return True
    if COLLIDER_RE.match(ob.name):
        return True
    if ob.name.lower() in {'joints', 'rigidbodies', 'cube'}:
        return True
    return False


def discover_scene_roles(src_scene):
    """Identify main character armature, character meshes, piano hierarchy, props, cameras."""
    # Find primary character armature (most deformed vertices)
    arm_scores = []
    for ob in src_scene.objects:
        if ob.type != 'ARMATURE':
            continue
        deformed_meshes = []
        vcount = 0
        for m in src_scene.objects:
            if m.type != 'MESH' or _is_helper_object(m):
                continue
            if any(mod.type == 'ARMATURE' and mod.object == ob and mod.show_render for mod in m.modifiers):
                deformed_meshes.append(m)
                vcount += len(m.data.vertices)
        if deformed_meshes:
            arm_scores.append((vcount, ob, deformed_meshes))
    arm_scores.sort(key=lambda x: -x[0])
    if not arm_scores:
        raise RuntimeError('No rigged character armature with visible skinned mesh found in scene.')
    _, char_arm, char_meshes = arm_scores[0]

    # Piano keys & body/pedals
    piano_root = bpy.data.objects.get('GrandPiano_Placement')
    piano_keys = []
    piano_animated_parts = []
    piano_static_parts = []
    piano_set = set()

    def _is_under_piano(ob) -> bool:
        cur = ob
        while cur is not None:
            if cur == piano_root or 'piano' in cur.name.lower():
                return True
            cur = cur.parent
        return False

    for ob in src_scene.objects:
        if ob.type != 'MESH' or _is_helper_object(ob):
            continue
        if ob in char_meshes:
            continue
        if KEY_RE.match(ob.name):
            piano_keys.append(ob)
            piano_set.add(ob)
        elif _is_under_piano(ob):
            piano_set.add(ob)
            if _has_action_fcurves(ob):
                piano_animated_parts.append(ob)
            else:
                piano_static_parts.append(ob)

    piano_keys.sort(key=lambda o: int(o.name.split('_')[1]))
    piano_animated_parts.sort(key=lambda o: o.name)
    piano_static_parts.sort(key=lambda o: o.name)

    # Static props (bench, etc.) - skip huge background/wall/floor if user didn't want, keep bench & visible props
    prop_meshes = []
    for ob in src_scene.objects:
        if ob.type != 'MESH' or _is_helper_object(ob):
            continue
        if ob in char_meshes or ob in piano_set:
            continue
        if any(m.type == 'ARMATURE' for m in ob.modifiers):
            continue
        # Exclude simple backdrop wall/floor planes only if named back_wall/floor; keep bench & scene props
        if ob.name.lower() in {'back_wall', 'floor'}:
            continue
        prop_meshes.append(ob)
    prop_meshes.sort(key=lambda o: o.name)

    # Animated cameras (if any)
    cameras = [o for o in src_scene.objects if o.type == 'CAMERA' and _has_action_fcurves(o)]
    cameras.sort(key=lambda o: o.name)

    # Detect non-armature deform modifiers on character meshes
    deform_mods = []
    for m in char_meshes:
        for mod in m.modifiers:
            if mod.type in NON_ARMATURE_DEFORM_MODS and mod.show_render:
                deform_mods.append(f'{m.name}:{mod.name}({mod.type})')

    return {
        'char_arm': char_arm,
        'char_meshes': char_meshes,
        'piano_root': piano_root,
        'piano_keys': piano_keys,
        'piano_animated_parts': piano_animated_parts,
        'piano_static_parts': piano_static_parts,
        'prop_meshes': prop_meshes,
        'cameras': cameras,
        'deform_mods': deform_mods,
    }


# ---------------------------------------------------------------------------
# Material Bridging & PNG Texture Extraction
# ---------------------------------------------------------------------------

def _export_image_as_png(img, tex_dir: Path, tex_cache: dict[int, bpy.types.Image], used_names: set[str]):
    """Save any packed or external Blender image to `tex_dir/<safe>.png` and return a clean Image datablock."""
    if img is None:
        return None
    ptr = img.as_pointer()
    if ptr in tex_cache:
        return tex_cache[ptr]

    stem = Path(img.name).stem
    base = sanitize_ascii(stem, prefix='tex', max_len=42)
    cand = base
    k = 1
    while cand.lower() in used_names:
        cand = f'{base}_{k}'
        k += 1
    used_names.add(cand.lower())
    dst = tex_dir / f'{cand}.png'

    # Ensure pixels are readable (packed or existing on disk)
    has_data = (img.packed_file is not None) or (img.filepath and Path(bpy.path.abspath(img.filepath)).exists())
    if not has_data and img.size[0] == 0:
        tex_cache[ptr] = None
        return None

    # Fast path: if already packed as raw PNG bytes, write directly (100x faster than Blender PNG re-encode)
    if img.packed_file is not None and bytes(img.packed_file.data[:8]) == b'\x89PNG\r\n\x1a\n':
        dst.write_bytes(img.packed_file.data)
        clean_img = bpy.data.images.load(str(dst), check_existing=False)
        clean_img.name = f'{cand}.png'
        tex_cache[ptr] = clean_img
        return clean_img

    dup = img.copy()
    saved_ok = False
    try:
        dup.filepath_raw = str(dst)
        dup.file_format = 'PNG'
        dup.save()
        saved_ok = dst.exists() and dst.stat().st_size > 0
    except Exception as exc:
        print(f'WARNING: failed to save texture {img.name!r} -> {dst.name}: {exc}', flush=True)
    finally:
        bpy.data.images.remove(dup)

    if not saved_ok:
        tex_cache[ptr] = None
        return None
    clean_img = bpy.data.images.load(str(dst), check_existing=False)
    clean_img.name = f'{cand}.png'
    tex_cache[ptr] = clean_img
    return clean_img


def _find_base_color_image(mat):
    """Extract primary diffuse/albedo Image and base RGBA color from Principled BSDF or MMDShaderDev."""
    default_rgba = (0.8, 0.8, 0.8, 1.0)
    if mat is None:
        return None, None, default_rgba, 0.65, 0.0, False
    if not mat.node_tree:
        c = tuple(mat.diffuse_color)
        return None, None, c, getattr(mat, 'roughness', 0.65), getattr(mat, 'metallic', 0.0), False

    nt = mat.node_tree
    # 1. Check standard Principled BSDF first
    for n in nt.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            bc_in = n.inputs.get('Base Color')
            bc_img = None
            if bc_in and bc_in.is_linked:
                bc_img = _trace_image_upstream(bc_in.links[0].from_node)
            rgba = tuple(bc_in.default_value) if bc_in else default_rgba
            r_in = n.inputs.get('Roughness')
            rough = float(r_in.default_value) if (r_in and not r_in.is_linked) else 0.55
            m_in = n.inputs.get('Metallic')
            metal = float(m_in.default_value) if (m_in and not m_in.is_linked) else 0.0
            n_in = n.inputs.get('Normal')
            norm_img = _trace_image_upstream(n_in.links[0].from_node) if (n_in and n_in.is_linked) else None
            a_in = n.inputs.get('Alpha')
            use_alpha = bool(a_in and a_in.is_linked)
            return bc_img, norm_img, rgba, rough, metal, use_alpha

    # 2. Check MMDShaderDev / custom node groups
    mmd_base = None
    fallback_img = None
    use_alpha = False
    rgba = default_rgba
    for n in nt.nodes:
        if n.type == 'GROUP' and n.node_tree and 'mmd' in n.node_tree.name.lower():
            for inp_name in ('Base Tex', 'Base Color', 'Diffuse Color'):
                inp = n.inputs.get(inp_name)
                if inp:
                    if inp.is_linked and mmd_base is None:
                        mmd_base = _trace_image_upstream(inp.links[0].from_node)
                    elif hasattr(inp, 'default_value') and len(inp.default_value) >= 3 and inp_name == 'Diffuse Color':
                        dv = tuple(inp.default_value)
                        rgba = (dv[0], dv[1], dv[2], 1.0)
            a_inp = n.inputs.get('Base Alpha')
            if a_inp and a_inp.is_linked:
                use_alpha = True
        elif n.type == 'TEX_IMAGE' and n.image is not None:
            nm_l = n.name.lower()
            im_l = n.image.name.lower()
            if 'base' in nm_l:
                mmd_base = n.image
            elif fallback_img is None and not any(k in nm_l or k in im_l for k in ('toon', 'sph', 'spa', 'matcap')):
                fallback_img = n.image

    return (mmd_base or fallback_img), None, rgba, 0.65, 0.0, use_alpha


def _trace_image_upstream(node, depth: int = 0):
    if node is None or depth > 6:
        return None
    if node.type == 'TEX_IMAGE' and node.image is not None:
        return node.image
    for inp in node.inputs:
        if inp.is_linked:
            found = _trace_image_upstream(inp.links[0].from_node, depth + 1)
            if found is not None:
                return found
    return None


def bridge_materials_for_ue(
    mesh_objs: list[bpy.types.Object],
    tex_dir: Path,
    tex_cache: dict[int, bpy.types.Image],
    used_tex_names: set[str],
    mat_cache: dict[int, bpy.types.Material],
    used_mat_names: set[str],
    prefix: str = 'M',
) -> dict[str, str]:
    """Replace materials on exported copy meshes with clean UE-safe Principled BSDF materials."""
    mat_map: dict[str, str] = {}
    for ob in mesh_objs:
        me = ob.data
        for slot_idx, orig_mat in enumerate(list(me.materials)):
            if orig_mat is None:
                continue
            ptr = orig_mat.as_pointer()
            if ptr in mat_cache:
                me.materials[slot_idx] = mat_cache[ptr]
                continue

            base = sanitize_ascii(orig_mat.name, prefix=prefix, max_len=40)
            if not base.startswith(f'{prefix}_'):
                base = f'{prefix}_{base}'
            cand = base[:44]
            k = 1
            while cand.lower() in used_mat_names:
                cand = f'{base[:40]}_{k}'
                k += 1
            used_mat_names.add(cand.lower())

            bc_img, norm_img, rgba, rough, metal, use_alpha = _find_base_color_image(orig_mat)
            clean_bc = _export_image_as_png(bc_img, tex_dir, tex_cache, used_tex_names)
            clean_norm = _export_image_as_png(norm_img, tex_dir, tex_cache, used_tex_names)

            new_mat = bpy.data.materials.new(name=cand)
            nt = new_mat.node_tree
            if nt is None:
                new_mat.use_nodes = True
                nt = new_mat.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new('ShaderNodeOutputMaterial')
            out_n.location = (300, 0)
            bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
            bsdf.location = (0, 0)
            bsdf.inputs['Base Color'].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
            bsdf.inputs['Roughness'].default_value = rough
            bsdf.inputs['Metallic'].default_value = metal
            nt.links.new(bsdf.outputs['BSDF'], out_n.inputs['Surface'])

            if clean_bc is not None:
                tex_n = nt.nodes.new('ShaderNodeTexImage')
                tex_n.location = (-320, 120)
                tex_n.image = clean_bc
                nt.links.new(tex_n.outputs['Color'], bsdf.inputs['Base Color'])
                if use_alpha:
                    nt.links.new(tex_n.outputs['Alpha'], bsdf.inputs['Alpha'])
            if clean_norm is not None:
                ntex = nt.nodes.new('ShaderNodeTexImage')
                ntex.location = (-520, -180)
                ntex.image = clean_norm
                try:
                    clean_norm.colorspace_settings.name = 'Non-Color'
                except Exception:
                    pass
                nmap = nt.nodes.new('ShaderNodeNormalMap')
                nmap.location = (-240, -180)
                nt.links.new(ntex.outputs['Color'], nmap.inputs['Color'])
                nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])

            mat_cache[ptr] = new_mat
            mat_map[orig_mat.name] = cand
            me.materials[slot_idx] = new_mat
    return mat_map


# ---------------------------------------------------------------------------
# Character Skeletal Export Builder (Centimeter-Native, Zero-Constraint Bake)
# ---------------------------------------------------------------------------

def _collect_keep_bones(char_arm, char_meshes) -> list[str]:
    """Keep all bones with non-zero skin weights + their full ancestor chain (topologically ordered)."""
    arm_bones = char_arm.data.bones
    used_deform: set[str] = set()
    for ob in char_meshes:
        vg_names = {vg.index: vg.name for vg in ob.vertex_groups}
        active_indices: set[int] = set()
        for v in ob.data.vertices:
            for g in v.groups:
                if g.weight > 1e-6:
                    active_indices.add(g.group)
        for idx in active_indices:
            nm = vg_names.get(idx)
            if nm and nm in arm_bones:
                used_deform.add(nm)

    keep: set[str] = set()
    for nm in used_deform:
        cur = arm_bones[nm]
        while cur is not None:
            keep.add(cur.name)
            cur = cur.parent

    # Topological order (parent always before child)
    ordered: list[str] = []
    visited: set[str] = set()

    def visit(b):
        if b.name in visited or b.name not in keep:
            return
        if b.parent is not None and b.parent.name in keep:
            visit(b.parent)
        visited.add(b.name)
        ordered.append(b.name)

    for b in arm_bones:
        if b.name in keep:
            visit(b)
    return ordered


def _ortho_frame_from_matrix(mat: Matrix) -> tuple[Vector, Matrix, float]:
    """Return `(translation, orthonormal_3x3_right_handed, y_axis_length_scale)` from affine 4x4."""
    pos = mat.to_translation()
    m3 = mat.to_3x3()
    y_col = m3.col[1]
    y_len = float(y_col.length) if y_col.length > 1e-8 else 1.0
    y_hat = y_col.normalized() if y_col.length > 1e-8 else Vector((0.0, 1.0, 0.0))
    z_col = m3.col[2]
    # Gram-Schmidt to guarantee orthonormal right-handed frame with exact bone Y axis
    z_proj = z_col - y_hat * z_col.dot(y_hat)
    if z_proj.length < 1e-8:
        ref = Vector((1.0, 0.0, 0.0)) if abs(y_hat.x) < 0.9 else Vector((0.0, 0.0, 1.0))
        z_proj = ref - y_hat * ref.dot(y_hat)
    z_hat = z_proj.normalized()
    x_hat = y_hat.cross(z_hat).normalized()
    z_hat = x_hat.cross(y_hat).normalized()
    R = Matrix((
        (x_hat.x, y_hat.x, z_hat.x),
        (x_hat.y, y_hat.y, z_hat.y),
        (x_hat.z, y_hat.z, z_hat.z),
    ))
    return pos, R, y_len


def build_clean_character_export(
    src_scene,
    exp_scene,
    char_arm,
    char_meshes,
    sample_src_frames: list[tuple[int, float]],
    target_fps: int,
    export_name: str,
    ascii_bones: bool,
    tex_dir: Path,
    tex_cache: dict,
    used_tex_names: set,
    mat_cache: dict,
    used_mat_names: set,
    truth_sample_indices: list[int],
):
    """Build clean centimeter-native Character Armature + Meshes + 60 fps Action in `exp_scene`."""
    keep_orig = _collect_keep_bones(char_arm, char_meshes)
    bone_map = build_bone_name_map(keep_orig, ascii_bones=ascii_bones)

    # 1. Measure Rest Pose world matrices cleanly
    prev_pose_pos = char_arm.data.pose_position
    char_arm.data.pose_position = 'REST'
    bpy.context.window.scene = src_scene
    src_scene.frame_set(sample_src_frames[0][0], subframe=sample_src_frames[0][1])
    deps = bpy.context.evaluated_depsgraph_get()
    arm_eval_rest = char_arm.evaluated_get(deps)
    M_arm_rest = arm_eval_rest.matrix_world.copy()
    M_arm_rest_inv = M_arm_rest.inverted()

    orig_bone_local: dict[str, Matrix] = {}
    orig_bone_local_inv: dict[str, Matrix] = {}
    orig_bone_len: dict[str, float] = {}
    orig_bone_parent: dict[str, str | None] = {}
    orig_bone_deform: dict[str, bool] = {}
    for nm in keep_orig:
        b = char_arm.data.bones[nm]
        orig_bone_local[nm] = b.matrix_local.copy()
        orig_bone_local_inv[nm] = b.matrix_local.inverted()
        orig_bone_len[nm] = max(float(b.length), 1e-4)
        orig_bone_parent[nm] = b.parent.name if (b.parent and b.parent.name in bone_map) else None
        orig_bone_deform[nm] = bool(b.use_deform)

    mesh_rest_world: dict[str, Matrix] = {}
    for m in char_meshes:
        me_eval = m.evaluated_get(deps)
        mesh_rest_world[m.name] = me_eval.matrix_world.copy()

    char_arm.data.pose_position = prev_pose_pos

    # 2. Construct clean Armature in `exp_scene` at world origin (0,0,0), scale (1,1,1), centimeter units
    # Named 'Armature' so Unreal Engine Interchange collapses the container cleanly to our `root` bone.
    new_arm_data = bpy.data.armatures.new(f'SK_{export_name}_ArmData')
    new_arm_obj = bpy.data.objects.new('Armature', new_arm_data)
    exp_scene.collection.objects.link(new_arm_obj)
    new_arm_obj.matrix_world = Matrix.Identity(4)

    bpy.context.window.scene = exp_scene
    bpy.ops.object.select_all(action='DESELECT')
    new_arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = new_arm_obj
    bpy.ops.object.mode_set(mode='EDIT')

    ebs = new_arm_data.edit_bones
    eb_root = ebs.new('root')
    eb_root.head = Vector((0.0, 0.0, 0.0))
    eb_root.tail = Vector((0.0, 0.0, 20.0))  # 20 cm vertical root bone at origin
    eb_root.use_deform = True

    created_eb: dict[str, bpy.types.EditBone] = {}
    for orig_nm in keep_orig:
        new_nm = bone_map[orig_nm]
        M_cm = S100 @ M_arm_rest @ orig_bone_local[orig_nm]
        head, R_ortho, y_scale = _ortho_frame_from_matrix(M_cm)
        length_cm = max(orig_bone_len[orig_nm] * y_scale, 0.5)
        eb = ebs.new(new_nm)
        eb.head = head
        eb.tail = head + R_ortho @ Vector((0.0, length_cm, 0.0))
        eb.align_roll(R_ortho @ Vector((0.0, 0.0, 1.0)))
        eb.use_deform = True  # all kept bones are needed deform/chain bones
        eb.inherit_scale = 'FULL'
        created_eb[orig_nm] = eb

    for orig_nm in keep_orig:
        par_orig = orig_bone_parent[orig_nm]
        created_eb[orig_nm].parent = created_eb[par_orig] if par_orig else eb_root
        created_eb[orig_nm].use_connect = False

    bpy.ops.object.mode_set(mode='OBJECT')

    # Read back EXACT actual Rest matrices from new armature (algebraic identity guarantees 0.000 mm drift!)
    new_rest: dict[str, Matrix] = {'root': new_arm_data.bones['root'].matrix_local.copy()}
    new_rest_inv: dict[str, Matrix] = {'root': new_rest['root'].inverted()}
    for orig_nm in keep_orig:
        new_nm = bone_map[orig_nm]
        m = new_arm_data.bones[new_nm].matrix_local.copy()
        new_rest[new_nm] = m
        new_rest_inv[new_nm] = m.inverted()

    for pb in new_arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    # 3. Clone Character Meshes into `exp_scene` (transform Basis + all ShapeKeys into world cm!)
    new_char_meshes: list[bpy.types.Object] = []
    morph_maps: dict[str, dict[str, str]] = {}
    orig_to_new_mesh: list[tuple[bpy.types.Object, bpy.types.Object]] = []

    for m_idx, orig_m in enumerate(char_meshes):
        mesh_name = f'SK_{export_name}' if len(char_meshes) == 1 else f'SK_{export_name}_{m_idx:02d}'
        new_me = orig_m.data.copy()
        new_me.name = f'{mesh_name}_Mesh'
        new_ob = bpy.data.objects.new(mesh_name, new_me)
        exp_scene.collection.objects.link(new_ob)
        new_ob.matrix_world = Matrix.Identity(4)
        new_ob.parent = new_arm_obj

        M_cm = S100 @ mesh_rest_world[orig_m.name]
        M_cm_np = np.array(M_cm, dtype=np.float64)
        R_cm_np = M_cm_np[:3, :3]
        t_cm_np = M_cm_np[:3, 3]

        n_v = len(new_me.vertices)
        if new_me.shape_keys and len(new_me.shape_keys.key_blocks) > 0:
            # Transform EVERY ShapeKey block (Basis + morphs) cleanly in numpy
            kb_names = [kb.name for kb in new_me.shape_keys.key_blocks]
            mmap = build_unique_ascii_map(kb_names[1:], prefix='Morph', overrides=MMD_TO_UE_MORPHS)
            morph_maps[orig_m.name] = mmap
            buf = np.empty(n_v * 3, dtype=np.float64)
            for ki, kb in enumerate(new_me.shape_keys.key_blocks):
                kb.data.foreach_get('co', buf)
                pts = buf.reshape(n_v, 3) @ R_cm_np.T + t_cm_np
                kb.data.foreach_set('co', pts.ravel().astype(np.float32))
                if ki > 0:
                    kb.name = mmap[kb.name]
            # Also sync base mesh vertex coords with Basis
            new_me.shape_keys.key_blocks[0].data.foreach_get('co', buf)
            new_me.vertices.foreach_set('co', buf.astype(np.float32))
            new_me.update()
        else:
            new_me.transform(M_cm)
            new_me.update()

        # Copy vertex groups with mapped bone names
        for vg in orig_m.vertex_groups:
            if vg.name not in bone_map:
                continue
            new_vg = new_ob.vertex_groups.new(name=bone_map[vg.name])
            idx = vg.index
            for v in orig_m.data.vertices:
                for g in v.groups:
                    if g.group == idx and g.weight > 1e-6:
                        new_vg.add([v.index], g.weight, 'REPLACE')

        # Single clean Armature modifier (zero GN/Cloth/etc. on skeletal FBX)
        mod = new_ob.modifiers.new(name='Armature', type='ARMATURE')
        mod.object = new_arm_obj
        mod.use_vertex_groups = True

        new_char_meshes.append(new_ob)
        orig_to_new_mesh.append((orig_m, new_ob))

    # Bridge MMD/custom materials to clean Principled BSDF + PNG textures
    char_mat_map = bridge_materials_for_ue(
        new_char_meshes, tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names, prefix='M_Char',
    )

    # 4. Evaluate original scene at 60 fps and solve exact local transforms + ShapeKey curves
    n_frames = len(sample_src_frames)
    n_bones = len(keep_orig)
    loc_arr = np.zeros((n_frames, n_bones, 3), dtype=np.float64)
    rot_arr = np.zeros((n_frames, n_bones, 4), dtype=np.float64)
    scl_arr = np.ones((n_frames, n_bones, 3), dtype=np.float64)

    # Track animated ShapeKeys (any non-zero value across sampled frames)
    sk_tracks: dict[tuple[int, str], np.ndarray] = {}
    for m_idx, (orig_m, new_ob) in enumerate(orig_to_new_mesh):
        if orig_m.data.shape_keys and len(orig_m.data.shape_keys.key_blocks) > 1:
            mmap = morph_maps[orig_m.name]
            for kb in orig_m.data.shape_keys.key_blocks[1:]:
                sk_tracks[(m_idx, kb.name)] = np.zeros(n_frames, dtype=np.float64)

    # Pre-select ground-truth vertex indices on primary character mesh for offline round-trip audit
    primary_orig_m = char_meshes[0]
    n_v0 = len(primary_orig_m.data.vertices)
    # Gather finger-tip vertices (distal phalanx groups) + uniform body sample
    tip_vg_indices = {
        vg.index for vg in primary_orig_m.vertex_groups
        if any(k in vg.name for k in ('指２', '指３', '手首', 'thumb_03', 'index_03', 'middle_03', 'ring_03', 'pinky_03'))
    }
    tip_vids = [
        v.index for v in primary_orig_m.data.vertices
        if any(g.group in tip_vg_indices and g.weight > 0.3 for g in v.groups)
    ]
    if len(tip_vids) > 200:
        tip_vids = tip_vids[::max(1, len(tip_vids) // 200)][:200]
    body_vids = list(range(0, n_v0, max(1, n_v0 // 120)))[:120]
    truth_vids = sorted(set(tip_vids) | set(body_vids))
    truth_char_world = {}  # frame_idx -> (len(truth_vids), 3) in METERS
    truth_morph_vals = {}  # (frame_idx, new_morph_name) -> float
    truth_set = set(truth_sample_indices)

    # Pre-cache parent index lookup for fast topological decomposition
    par_idx = [keep_orig.index(orig_bone_parent[nm]) if orig_bone_parent[nm] else -1 for nm in keep_orig]
    new_names = [bone_map[nm] for nm in keep_orig]
    new_rest_list = [new_rest[nn] for nn in new_names]
    new_rest_inv_list = [new_rest_inv[nn] for nn in new_names]
    root_rest = new_rest['root']

    bpy.context.window.scene = src_scene
    t_bake0 = time.perf_counter()
    for fi, (f_int, f_sub) in enumerate(sample_src_frames):
        src_scene.frame_set(f_int, subframe=f_sub)
        deps = bpy.context.evaluated_depsgraph_get()
        arm_ev = char_arm.evaluated_get(deps)
        M_arm_t = arm_ev.matrix_world
        M_arm_prefix = S100 @ M_arm_t
        M_arm_suffix = M_arm_rest_inv @ S100_INV

        # Compute exact centimeter Pose matrices in new Armature space
        M_npb_list = [None] * n_bones
        for bi, orig_nm in enumerate(keep_orig):
            pb_ev = arm_ev.pose.bones[orig_nm]
            # D_cm(t) = S100 @ M_arm(t) @ M_pb(t) @ inv(M_bone_local) @ inv(M_arm_rest) @ inv(S100)
            D_cm = M_arm_prefix @ pb_ev.matrix @ orig_bone_local_inv[orig_nm] @ M_arm_suffix
            M_npb = D_cm @ new_rest_list[bi]
            M_npb_list[bi] = M_npb
            p_i = par_idx[bi]
            if p_i < 0:
                # Parent is fixed `root` bone (M_npb_root == root_rest) -> inv(M_npb_root) @ root_rest == I
                M_local = new_rest_inv_list[bi] @ M_npb
            else:
                M_local = new_rest_inv_list[bi] @ new_rest_list[p_i] @ M_npb_list[p_i].inverted() @ M_npb
            t_v, q_v, s_v = M_local.decompose()
            loc_arr[fi, bi] = (t_v.x, t_v.y, t_v.z)
            rot_arr[fi, bi] = (q_v.w, q_v.x, q_v.y, q_v.z)
            scl_arr[fi, bi] = (s_v.x, s_v.y, s_v.z)

        # Sample ShapeKey values
        for m_idx, (orig_m, _) in enumerate(orig_to_new_mesh):
            if orig_m.data.shape_keys and len(orig_m.data.shape_keys.key_blocks) > 1:
                m_ev = orig_m.evaluated_get(deps)
                kbs_ev = m_ev.data.shape_keys.key_blocks if m_ev.data.shape_keys else orig_m.data.shape_keys.key_blocks
                for kb in kbs_ev[1:]:
                    arr = sk_tracks.get((m_idx, kb.name))
                    if arr is not None:
                        arr[fi] = float(kb.value)

        # Record ground-truth world coordinates (meters) at sparse verification frames
        if fi in truth_set:
            m_ev = primary_orig_m.evaluated_get(deps)
            me_tmp = m_ev.to_mesh()
            try:
                M_w = np.array(m_ev.matrix_world, dtype=np.float64)
                pts = np.array([me_tmp.vertices[vid].co[:] for vid in truth_vids], dtype=np.float64)
                truth_char_world[fi] = pts @ M_w[:3, :3].T + M_w[:3, 3]
            finally:
                m_ev.to_mesh_clear()
            if primary_orig_m.data.shape_keys and len(primary_orig_m.data.shape_keys.key_blocks) > 1:
                mmap0 = morph_maps[primary_orig_m.name]
                for kb in primary_orig_m.data.shape_keys.key_blocks[1:]:
                    val = float(sk_tracks[(0, kb.name)][fi])
                    if abs(val) > 1e-4:
                        truth_morph_vals[(fi, mmap0[kb.name])] = val

    print(f'  Sampled {n_frames} frames x {n_bones} bones in {time.perf_counter() - t_bake0:.2f}s', flush=True)

    # 5. Bulk-write 0-based 60 fps Action onto clean Armature and ShapeKeys (UE Sequencer starts at frame 0)
    frame_nums = np.arange(0, n_frames, dtype=np.float64)
    char_act, bag = _new_action_bag(new_arm_obj, f'AS_{export_name}', id_type='OBJECT')
    # Root bone stationary identity track (guarantees root bone is keyed across full range)
    for ax in range(3):
        _write_fcurve_bulk(bag, 'pose.bones["root"].location', ax, frame_nums, np.zeros(n_frames))
        _write_fcurve_bulk(bag, 'pose.bones["root"].scale', ax, frame_nums, np.ones(n_frames))
    _write_fcurve_bulk(bag, 'pose.bones["root"].rotation_quaternion', 0, frame_nums, np.ones(n_frames))
    for ax in (1, 2, 3):
        _write_fcurve_bulk(bag, 'pose.bones["root"].rotation_quaternion', ax, frame_nums, np.zeros(n_frames))

    for bi, new_nm in enumerate(new_names):
        prefix = f'pose.bones["{new_nm}"]'
        q_cont = _continuous_quats(rot_arr[:, bi, :])
        for ax in range(3):
            _write_fcurve_bulk(bag, f'{prefix}.location', ax, frame_nums, loc_arr[:, bi, ax])
            _write_fcurve_bulk(bag, f'{prefix}.scale', ax, frame_nums, scl_arr[:, bi, ax])
        for ax in range(4):
            _write_fcurve_bulk(bag, f'{prefix}.rotation_quaternion', ax, frame_nums, q_cont[:, ax])

    # Write non-constant ShapeKey curves onto exported mesh shape_keys
    animated_morphs: list[str] = []
    for m_idx, (orig_m, new_ob) in enumerate(orig_to_new_mesh):
        if not new_ob.data.shape_keys:
            continue
        mmap = morph_maps.get(orig_m.name, {})
        active_kbs = [
            (orig_kb, mmap[orig_kb], arr)
            for (mi, orig_kb), arr in sk_tracks.items()
            if mi == m_idx and orig_kb in mmap and float(np.abs(arr).max()) > 1e-5
        ]
        if active_kbs:
            _, sk_bag = _new_action_bag(new_ob.data.shape_keys, f'AS_{export_name}_Morphs_{m_idx:02d}', id_type='KEY')
            for _, new_kb_name, arr in active_kbs:
                _write_fcurve_bulk(sk_bag, f'key_blocks["{new_kb_name}"].value', 0, frame_nums, arr)
                animated_morphs.append(new_kb_name)

    return {
        'arm_obj': new_arm_obj,
        'mesh_objs': new_char_meshes,
        'action': char_act,
        'bone_map': bone_map,
        'morph_maps': morph_maps,
        'animated_morphs': animated_morphs,
        'mat_map': char_mat_map,
        'truth_vids': truth_vids,
        'truth_char_world': truth_char_world,
        'truth_morph_vals': truth_morph_vals,
    }


# ---------------------------------------------------------------------------
# Piano Single-Skeleton Auto-Rig Builder (Static Body + 88 Keys + Pedals)
# ---------------------------------------------------------------------------

def _mesh_world_rest_matrix(ob, deps) -> Matrix:
    """Compute world rest matrix for a piano object (exact matrix formula stripping `delta_location` on keys)."""
    if KEY_RE.match(ob.name):
        if ob.parent is not None:
            M_par = ob.parent.evaluated_get(deps).matrix_world
            return M_par @ ob.matrix_parent_inverse @ ob.matrix_basis
        return ob.matrix_basis.copy()
    return ob.evaluated_get(deps).matrix_world.copy()


def build_single_skeleton_piano(
    src_scene,
    exp_scene,
    piano_static: list[bpy.types.Object],
    piano_keys: list[bpy.types.Object],
    piano_anim: list[bpy.types.Object],
    sample_src_frames: list[tuple[int, float]],
    export_name: str,
    tex_dir: Path,
    tex_cache: dict,
    used_tex_names: set,
    mat_cache: dict,
    used_mat_names: set,
    truth_sample_indices: list[int],
):
    """Combine all static piano parts + 88 keys + animated pedals into ONE SkeletalMesh `SK_Piano`."""
    if not (piano_static or piano_keys or piano_anim):
        return None

    # 1. Measure Rest Pose world matrices (frame 1 / delta_location=0)
    bpy.context.window.scene = src_scene
    src_scene.frame_set(sample_src_frames[0][0], subframe=sample_src_frames[0][1])
    deps = bpy.context.evaluated_depsgraph_get()

    dynamic_parts: list[tuple[str, bpy.types.Object]] = []
    for ob in piano_keys:
        pitch = int(ob.name.split('_')[1])
        dynamic_parts.append((f'key_{pitch:03d}', ob))
    for idx, ob in enumerate(piano_anim):
        bone_nm = 'pedal_damper' if (len(piano_anim) == 1 or 'damper' in ob.name.lower() or 'damper' in ob.keys()) else f'piano_part_anim_{idx:02d}'
        dynamic_parts.append((bone_nm, ob))

    # Deduplicate bone names just in case
    used_pb = {'piano_root'}
    clean_dynamic: list[tuple[str, bpy.types.Object]] = []
    for bnm, ob in dynamic_parts:
        cand = bnm
        k = 1
        while cand in used_pb:
            cand = f'{bnm}_{k}'
            k += 1
        used_pb.add(cand)
        clean_dynamic.append((cand, ob))
    dynamic_parts = clean_dynamic

    rest_mats: dict[str, Matrix] = {}
    rest_mats_inv: dict[str, Matrix] = {}
    part_centers_cm: dict[str, Vector] = {}
    for bnm, ob in dynamic_parts:
        M_rest = _mesh_world_rest_matrix(ob, deps)
        rest_mats[bnm] = M_rest
        rest_mats_inv[bnm] = M_rest.inverted()
        # Bounding-box center in centimeter world space
        bb = [S100 @ M_rest @ Vector(c) for c in ob.bound_box]
        part_centers_cm[bnm] = sum(bb, Vector((0.0, 0.0, 0.0))) / 8.0

    # 2. Build clean Piano Armature in `exp_scene` (world origin, scale 1, cm units)
    p_arm_data = bpy.data.armatures.new('SK_Piano_ArmData')
    p_arm_obj = bpy.data.objects.new('Armature', p_arm_data)
    exp_scene.collection.objects.link(p_arm_obj)
    p_arm_obj.matrix_world = Matrix.Identity(4)

    bpy.context.window.scene = exp_scene
    bpy.ops.object.select_all(action='DESELECT')
    p_arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = p_arm_obj
    bpy.ops.object.mode_set(mode='EDIT')

    ebs = p_arm_data.edit_bones
    eb_root = ebs.new('piano_root')
    eb_root.head = Vector((0.0, 0.0, 0.0))
    eb_root.tail = Vector((0.0, 0.0, 20.0))
    eb_root.use_deform = True

    for bnm, _ in dynamic_parts:
        c = part_centers_cm[bnm]
        eb = ebs.new(bnm)
        eb.head = c
        eb.tail = c + Vector((0.0, 0.0, 5.0))
        eb.use_deform = True
        eb.parent = eb_root
        eb.use_connect = False

    bpy.ops.object.mode_set(mode='OBJECT')

    p_rest_local = {b.name: b.matrix_local.copy() for b in p_arm_data.bones}
    p_rest_local_inv = {nm: m.inverted() for nm, m in p_rest_local.items()}
    for pb in p_arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    # 3. Duplicate & bake every piano mesh into cm world space, assign 100% rigid bone weight, then join into ONE mesh
    bpy.context.window.scene = src_scene
    deps = bpy.context.evaluated_depsgraph_get()
    temp_copies: list[bpy.types.Object] = []

    def _clone_piano_part(ob, bone_nm: str, M_rest_world: Matrix):
        ev = ob.evaluated_get(deps)
        me_eval = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
        if len(me_eval.vertices) == 0:
            bpy.data.meshes.remove(me_eval)
            return
        M_cm = S100 @ M_rest_world
        me_eval.transform(M_cm)
        me_eval.update()
        cp = bpy.data.objects.new(f'_tmp_piano_{bone_nm}', me_eval)
        exp_scene.collection.objects.link(cp)
        cp.matrix_world = Matrix.Identity(4)
        vg = cp.vertex_groups.new(name=bone_nm)
        vg.add(list(range(len(me_eval.vertices))), 1.0, 'REPLACE')
        temp_copies.append(cp)

    for ob in piano_static:
        _clone_piano_part(ob, 'piano_root', ob.evaluated_get(deps).matrix_world.copy())
    for bnm, ob in dynamic_parts:
        _clone_piano_part(ob, bnm, rest_mats[bnm])

    # Join into single mesh SK_Piano
    bpy.context.window.scene = exp_scene
    bpy.ops.object.select_all(action='DESELECT')
    for cp in temp_copies:
        cp.select_set(True)
    bpy.context.view_layer.objects.active = temp_copies[0]
    bpy.ops.object.join()
    piano_mesh_obj = bpy.context.view_layer.objects.active
    piano_mesh_obj.name = 'SK_Piano'
    piano_mesh_obj.data.name = 'SK_Piano_Mesh'
    piano_mesh_obj.parent = p_arm_obj
    mod = piano_mesh_obj.modifiers.new(name='Armature', type='ARMATURE')
    mod.object = p_arm_obj
    mod.use_vertex_groups = True

    piano_mat_map = bridge_materials_for_ue(
        [piano_mesh_obj], tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names, prefix='M_Piano',
    )

    # 4. Sample all dynamic piano parts (88 keys + pedals) at 60 fps and solve exact bone transforms
    n_frames = len(sample_src_frames)
    n_dyn = len(dynamic_parts)
    loc_arr = np.zeros((n_frames, n_dyn, 3), dtype=np.float64)
    rot_arr = np.zeros((n_frames, n_dyn, 4), dtype=np.float64)
    scl_arr = np.ones((n_frames, n_dyn, 3), dtype=np.float64)

    truth_key_centers = {}  # frame_idx -> (len(dynamic_parts), 3) in METERS
    truth_set = set(truth_sample_indices)

    bpy.context.window.scene = src_scene
    for fi, (f_int, f_sub) in enumerate(sample_src_frames):
        src_scene.frame_set(f_int, subframe=f_sub)
        deps = bpy.context.evaluated_depsgraph_get()
        centers_m = np.zeros((n_dyn, 3), dtype=np.float64) if fi in truth_set else None
        for di, (bnm, ob) in enumerate(dynamic_parts):
            M_ev = ob.evaluated_get(deps).matrix_world
            # Exact rigid transform in cm world space:
            D_cm = S100 @ M_ev @ rest_mats_inv[bnm] @ S100_INV
            # Parent is fixed `piano_root` -> M_local = inv(M_b_rest) @ D_cm @ M_b_rest
            M_local = p_rest_local_inv[bnm] @ D_cm @ p_rest_local[bnm]
            t_v, q_v, s_v = M_local.decompose()
            loc_arr[fi, di] = (t_v.x, t_v.y, t_v.z)
            rot_arr[fi, di] = (q_v.w, q_v.x, q_v.y, q_v.z)
            scl_arr[fi, di] = (s_v.x, s_v.y, s_v.z)
            if centers_m is not None:
                c_m = sum((M_ev @ Vector(c) for c in ob.bound_box), Vector((0.0, 0.0, 0.0))) / 8.0
                centers_m[di] = (c_m.x, c_m.y, c_m.z)
        if centers_m is not None:
            truth_key_centers[fi] = centers_m

    # 5. Bulk-write 0-based 60 fps Piano Action
    frame_nums = np.arange(0, n_frames, dtype=np.float64)
    piano_act, bag = _new_action_bag(p_arm_obj, f'AS_Piano_{export_name}', id_type='OBJECT')
    for ax in range(3):
        _write_fcurve_bulk(bag, 'pose.bones["piano_root"].location', ax, frame_nums, np.zeros(n_frames))
        _write_fcurve_bulk(bag, 'pose.bones["piano_root"].scale', ax, frame_nums, np.ones(n_frames))
    _write_fcurve_bulk(bag, 'pose.bones["piano_root"].rotation_quaternion', 0, frame_nums, np.ones(n_frames))
    for ax in (1, 2, 3):
        _write_fcurve_bulk(bag, 'pose.bones["piano_root"].rotation_quaternion', ax, frame_nums, np.zeros(n_frames))

    for di, (bnm, _) in enumerate(dynamic_parts):
        prefix = f'pose.bones["{bnm}"]'
        q_cont = _continuous_quats(rot_arr[:, di, :])
        for ax in range(3):
            _write_fcurve_bulk(bag, f'{prefix}.location', ax, frame_nums, loc_arr[:, di, ax])
            _write_fcurve_bulk(bag, f'{prefix}.scale', ax, frame_nums, scl_arr[:, di, ax])
        for ax in range(4):
            _write_fcurve_bulk(bag, f'{prefix}.rotation_quaternion', ax, frame_nums, q_cont[:, ax])

    return {
        'arm_obj': p_arm_obj,
        'mesh_obj': piano_mesh_obj,
        'action': piano_act,
        'dynamic_bones': [bnm for bnm, _ in dynamic_parts],
        'dynamic_centers_cm': np.array([part_centers_cm[bnm][:] for bnm, _ in dynamic_parts], dtype=np.float64),
        'mat_map': piano_mat_map,
        'truth_key_centers': truth_key_centers,
    }


# ---------------------------------------------------------------------------
# Props, Cameras, Alembic Cache, and Synchronized WAV Audio
# ---------------------------------------------------------------------------

def build_static_props(
    src_scene,
    exp_scene,
    prop_meshes: list[bpy.types.Object],
    tex_dir: Path,
    tex_cache: dict,
    used_tex_names: set,
    mat_cache: dict,
    used_mat_names: set,
):
    if not prop_meshes:
        return None
    bpy.context.window.scene = src_scene
    deps = bpy.context.evaluated_depsgraph_get()
    copies = []
    for ob in prop_meshes:
        ev = ob.evaluated_get(deps)
        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
        if len(me.vertices) == 0:
            bpy.data.meshes.remove(me)
            continue
        me.transform(S100 @ ev.matrix_world)
        me.update()
        cp = bpy.data.objects.new(sanitize_ascii(ob.name, prefix='SM_Prop'), me)
        exp_scene.collection.objects.link(cp)
        cp.matrix_world = Matrix.Identity(4)
        copies.append(cp)
    if not copies:
        return None
    bridge_materials_for_ue(
        copies, tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names, prefix='M_Prop',
    )
    return copies


def export_cameras_fbx(
    src_scene,
    exp_scene,
    cameras: list[bpy.types.Object],
    sample_src_frames: list[tuple[int, float]],
    out_fbx: Path,
) -> list[str]:
    if not cameras:
        return []
    n_frames = len(sample_src_frames)
    frame_nums = np.arange(0, n_frames, dtype=np.float64)
    new_cams = []
    cam_names = []
    loc_data = np.zeros((len(cameras), n_frames, 3), dtype=np.float64)
    rot_data = np.zeros((len(cameras), n_frames, 4), dtype=np.float64)
    lens_data = np.zeros((len(cameras), n_frames), dtype=np.float64)

    bpy.context.window.scene = src_scene
    for fi, (f_int, f_sub) in enumerate(sample_src_frames):
        src_scene.frame_set(f_int, subframe=f_sub)
        deps = bpy.context.evaluated_depsgraph_get()
        for ci, cam in enumerate(cameras):
            ev = cam.evaluated_get(deps)
            M_cm = S100 @ ev.matrix_world
            t_v, q_v, _ = M_cm.decompose()
            loc_data[ci, fi] = (t_v.x, t_v.y, t_v.z)
            rot_data[ci, fi] = (q_v.w, q_v.x, q_v.y, q_v.z)
            lens_data[ci, fi] = float(ev.data.lens)

    bpy.context.window.scene = exp_scene
    for ci, cam in enumerate(cameras):
        cname = sanitize_ascii(cam.name, prefix=f'CAM_{ci:02d}')
        cd = cam.data.copy()
        cd.name = f'{cname}_Data'
        co = bpy.data.objects.new(cname, cd)
        co.rotation_mode = 'QUATERNION'
        exp_scene.collection.objects.link(co)
        _, bag = _new_action_bag(co, f'AS_{cname}', id_type='OBJECT')
        q_c = _continuous_quats(rot_data[ci])
        for ax in range(3):
            _write_fcurve_bulk(bag, 'location', ax, frame_nums, loc_data[ci, :, ax])
        for ax in range(4):
            _write_fcurve_bulk(bag, 'rotation_quaternion', ax, frame_nums, q_c[:, ax])
        if float(lens_data[ci].max() - lens_data[ci].min()) > 1e-3:
            _, cbag = _new_action_bag(cd, f'AS_{cname}_Lens', id_type='CAMERA')
            _write_fcurve_bulk(cbag, 'lens', 0, frame_nums, lens_data[ci])
        new_cams.append(co)
        cam_names.append(cname)

    out_fbx.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for co in new_cams:
        co.select_set(True)
    bpy.context.view_layer.objects.active = new_cams[0]
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options='FBX_SCALE_ALL',
        use_space_transform=True,
        bake_space_transform=False,
        axis_forward='-Z',
        axis_up='Y',
        object_types={'CAMERA'},
        bake_anim=True,
        bake_anim_use_all_bones=False,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
    )
    return cam_names


def export_audio_wav(src_scene, dst_wav: Path, start_s: float, duration_s: float) -> dict | None:
    """Extract VSE sound strip (packed or disk) and trim cleanly to `[start_s, start_s + duration_s]`."""
    se = src_scene.sequence_editor
    if not se:
        return None
    strips = se.strips if hasattr(se, 'strips') else se.sequences
    snd_strip = next((s for s in strips if s.type == 'SOUND' and s.sound is not None), None)
    if snd_strip is None:
        return None
    snd = snd_strip.sound
    dst_wav.parent.mkdir(parents=True, exist_ok=True)

    raw_wav = dst_wav.parent / '_tmp_source_audio.wav'
    try:
        if snd.packed_file is not None:
            raw_wav.write_bytes(snd.packed_file.data)
        else:
            src_path = Path(bpy.path.abspath(snd.filepath))
            if not src_path.exists():
                print(f'WARNING: audio file not found on disk and not packed: {src_path}', flush=True)
                return None
            shutil.copy2(src_path, raw_wav)

        # Trim with Python stdlib `wave` if slicing, else copy directly
        with wave.open(str(raw_wav), 'rb') as r:
            params = r.getparams()
            sr = params.framerate
            n_ch = params.nchannels
            sw = params.sampwidth
            total_frames = params.nframes
            src_dur = total_frames / float(sr)

            if start_s <= 1e-6 and abs(duration_s - src_dur) < 0.25:
                shutil.copy2(raw_wav, dst_wav)
                out_dur = src_dur
            else:
                i0 = max(0, min(total_frames, int(round(start_s * sr))))
                n_want = max(1, int(round(duration_s * sr)))
                r.setpos(i0)
                pcm = r.readframes(min(n_want, total_frames - i0))
                # Zero-pad tail if audio ends slightly earlier than animation
                have = len(pcm) // (n_ch * sw)
                if have < n_want:
                    pcm += b'\x00' * ((n_want - have) * n_ch * sw)
                with wave.open(str(dst_wav), 'wb') as w:
                    w.setnchannels(n_ch)
                    w.setsampwidth(sw)
                    w.setframerate(sr)
                    w.writeframes(pcm)
                out_dur = n_want / float(sr)
        return {'sample_rate': sr, 'channels': n_ch, 'duration_s': round(out_dur, 4)}
    finally:
        if raw_wav.exists():
            raw_wav.unlink()


def export_character_alembic(
    src_scene,
    char_meshes: list[bpy.types.Object],
    start_s: float,
    end_s: float,
    target_fps: int,
    out_abc: Path,
):
    """Export evaluated character mesh(es) including GN/Cloth/ShapeKeys as cm Maya Y-up Alembic."""
    bpy.context.window.scene = src_scene
    src_fps = src_scene.render.fps / src_scene.render.fps_base
    orig_fps = src_scene.render.fps
    orig_fps_base = src_scene.render.fps_base
    orig_fs = src_scene.frame_start
    orig_fe = src_scene.frame_end

    # When exporting Alembic at target_fps > src_fps (e.g. 60 fps from 30 fps scene), use Blender's
    # time remapping (render.frame_map_old / frame_map_new) so ALL FCurves, Cloth, & GN evaluate at exact 60 Hz!
    orig_map_old = src_scene.render.frame_map_old
    orig_map_new = src_scene.render.frame_map_new
    try:
        src_scene.render.fps = int(target_fps)
        src_scene.render.fps_base = 1.0
        # Map old frame rate -> new frame rate cleanly (e.g. 30 -> 60 doubles frame numbers without modifying FCurves)
        src_scene.render.frame_map_old = int(round(src_fps * 10))
        src_scene.render.frame_map_new = int(round(target_fps * 10))
        f_start = max(1, int(round(1 + start_s * target_fps)))
        f_end = max(f_start, int(round(1 + end_s * target_fps)))

        out_abc.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action='DESELECT')
        for m in char_meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = char_meshes[0]

        bpy.ops.wm.alembic_export(
            filepath=str(out_abc),
            start=f_start,
            end=f_end,
            selected=True,
            flatten=False,
            uvs=True,
            packuv=True,
            normals=True,
            vcolors=True,
            face_sets=True,          # CRITICAL for UE 5.6 to preserve all 32 material slots!
            global_scale=100.0,      # meters -> centimeters (matches UE Maya preset 1:1 with FBX)
            triangulate=False,
            evaluation_mode='RENDER',
            init_scene_frame_range=False,
        )
    finally:
        src_scene.render.fps = orig_fps
        src_scene.render.fps_base = orig_fps_base
        src_scene.render.frame_map_old = orig_map_old
        src_scene.render.frame_map_new = orig_map_new
        src_scene.frame_start = orig_fs
        src_scene.frame_end = orig_fe


# ---------------------------------------------------------------------------
# FBX Export Wrappers (Centimeter-Native, UnitScaleFactor = 1.0)
# ---------------------------------------------------------------------------

def _export_fbx_objects(
    exp_scene,
    objects: list[bpy.types.Object],
    filepath: Path,
    object_types: set[str],
    bake_anim: bool,
    use_mesh_modifiers: bool = False,
):
    bpy.context.window.scene = exp_scene
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]

    bpy.ops.export_scene.fbx(
        filepath=str(filepath),
        use_selection=True,
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options='FBX_SCALE_ALL',   # With unit_scale=0.01 -> UnitScaleFactor=1.0, Lcl Scaling=(1,1,1)!
        use_space_transform=True,
        bake_space_transform=False,
        axis_forward='-Z',                     # Maya Y-up RH cm -> 1:1 aligned with UE 5.6 Interchange & Alembic!
        axis_up='Y',
        object_types=object_types,
        use_mesh_modifiers=use_mesh_modifiers, # MUST be False on skinned meshes to preserve ShapeKeys/Morphs!
        mesh_smooth_type='FACE',               # Prevents UE "No smoothing group" warning
        use_tspace=False,
        add_leaf_bones=False,
        primary_bone_axis='Y',
        secondary_bone_axis='X',
        use_armature_deform_only=False,        # Already pruned to exact minimal deform+chain set!
        armature_nodetype='NULL',
        bake_anim=bake_anim,
        bake_anim_use_all_bones=bake_anim,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,         # ZERO key reduction: preserve exact 60 Hz fingertip contact!
        path_mode='RELATIVE',
        embed_textures=False,
    )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser(description='Export midi-to-PianoMotion .blend to UE 5.6 package')
    ap.add_argument('--output', required=True, help='Output directory (ASCII/English path recommended)')
    ap.add_argument('--name', default=None, help='ASCII asset name prefix (auto-derived from input if omitted)')
    ap.add_argument('--mode', choices=('skeletal', 'cache', 'both'), default='skeletal',
                    help='skeletal=FBX rig+morphs (default); cache=Alembic .abc+FBX piano; both=FBX+Alembic')
    ap.add_argument('--fps', type=int, default=60, help='Target animation FPS (default 60 to preserve 60 Hz solve)')
    ap.add_argument('--start', type=float, default=None, help='Optional slice start in seconds (from frame 1 = 0.0 s)')
    ap.add_argument('--end', type=float, default=None, help='Optional slice end in seconds')
    ap.add_argument('--keep-bone-names', action='store_true', help='Keep original bone names instead of English ASCII')
    ap.add_argument('--no-props', action='store_true', help='Skip bench/static props export')
    ap.add_argument('--no-cameras', action='store_true', help='Skip animated camera export')
    ap.add_argument('--no-audio', action='store_true', help='Skip performance.wav audio extraction')
    ap.add_argument('--no-verify', action='store_true', help='Skip offline FBX/Round-trip self-verification')
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    src_scene = bpy.context.scene
    src_blend = Path(bpy.data.filepath) if bpy.data.filepath else Path('scene.blend')

    if args.name:
        export_name = sanitize_ascii(args.name, prefix='PianoPerf', max_len=36)
    else:
        stem = src_blend.parent.name if src_blend.stem.lower() == 'performer' else src_blend.stem
        export_name = sanitize_ascii(stem, prefix='PianoPerf', max_len=36)

    out_dir = Path(args.output).resolve()
    if not str(out_dir).isascii():
        print(f'WARNING: Output path contains non-ASCII characters: {out_dir}. '
              'Prefer an English/ASCII path before importing into UE 5.6.', flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / 'textures'
    tex_dir.mkdir(parents=True, exist_ok=True)

    src_fps = src_scene.render.fps / src_scene.render.fps_base
    total_dur_s = max(0.0, (src_scene.frame_end - src_scene.frame_start) / src_fps)
    start_s = max(0.0, float(args.start)) if args.start is not None else 0.0
    end_s = min(total_dur_s, float(args.end)) if args.end is not None else total_dur_s
    if end_s <= start_s:
        raise ValueError(f'Invalid time range: start={start_s}s >= end={end_s}s (scene duration={total_dur_s:.2f}s)')

    target_fps = int(args.fps)
    n_frames = max(2, int(round((end_s - start_s) * target_fps)) + 1)
    sample_times = start_s + np.arange(n_frames, dtype=np.float64) / float(target_fps)
    sample_src_frames: list[tuple[int, float]] = []
    for tm in sample_times:
        f_exact = src_scene.frame_start + tm * src_fps
        fi = int(math.floor(f_exact))
        sub = float(f_exact - fi)
        sample_src_frames.append((fi, sub))

    # Pick 8 evenly spaced verification frames (including start, middle, and end)
    truth_sample_indices = sorted(set(np.linspace(0, n_frames - 1, min(8, n_frames), dtype=int).tolist()))

    print(f'=== UE 5.6 Export: {export_name} ===', flush=True)
    print(f'  Source: {src_blend} ({src_fps:.2f} fps, {total_dur_s:.2f}s)', flush=True)
    print(f'  Target: {out_dir} (mode={args.mode}, {target_fps} fps, {n_frames} frames, [{start_s:.2f}s..{end_s:.2f}s])', flush=True)

    roles = discover_scene_roles(src_scene)
    print(f'  Character: arm={roles["char_arm"].name!r}, meshes={[m.name for m in roles["char_meshes"]]}', flush=True)
    print(f'  Piano: keys={len(roles["piano_keys"])}, anim_parts={len(roles["piano_animated_parts"])}, static_parts={len(roles["piano_static_parts"])}', flush=True)
    if roles['deform_mods']:
        print(f'  Non-armature deform modifiers detected: {roles["deform_mods"]}', flush=True)
        if args.mode == 'skeletal':
            print('  TIP: Use --mode both (or --mode cache) if you want UE 5.6 to include Geometry Nodes / Cloth deformation via Alembic (.abc).', flush=True)

    # Create clean centimeter-native temporary export scene (0-based frames matching UE Sequencer)
    exp_scene = bpy.data.scenes.new('UE56_Export_Tmp')
    exp_scene.unit_settings.system = 'METRIC'
    exp_scene.unit_settings.scale_length = 0.01  # 1 Blender unit = 1 cm = 1 UE unit!
    exp_scene.render.fps = target_fps
    exp_scene.render.fps_base = 1.0
    exp_scene.frame_start = 0
    exp_scene.frame_end = n_frames - 1

    tex_cache: dict = {}
    used_tex_names: set[str] = set()
    mat_cache: dict = {}
    used_mat_names: set[str] = set()
    files_manifest: dict[str, str | None] = {
        'character_sk_fbx': None,
        'character_as_fbx': None,
        'character_abc': None,
        'piano_sk_fbx': None,
        'piano_as_fbx': None,
        'props_fbx': None,
        'cameras_fbx': None,
        'audio_wav': None,
        'bone_map_json': None,
    }

    verify_truth: dict = {
        'fps': target_fps,
        'n_frames': n_frames,
        'truth_indices': truth_sample_indices,
    }

    # 1. Character Skeletal FBX
    char_info = None
    if args.mode in ('skeletal', 'both'):
        print('Step 1: Building clean centimeter-native character rig + 60 fps animation...', flush=True)
        char_info = build_clean_character_export(
            src_scene, exp_scene, roles['char_arm'], roles['char_meshes'],
            sample_src_frames, target_fps, export_name, not args.keep_bone_names,
            tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names, truth_sample_indices,
        )
        bone_map_path = out_dir / 'bone_map.json'
        bone_map_path.write_text(json.dumps({
            'ascii_bones': not args.keep_bone_names,
            'orig_to_ue': char_info['bone_map'],
            'ue_to_orig': {v: k for k, v in char_info['bone_map'].items()},
            'morph_maps': char_info['morph_maps'],
            'animated_morphs': char_info['animated_morphs'],
        }, indent=2, ensure_ascii=False), encoding='utf-8')
        files_manifest['bone_map_json'] = 'bone_map.json'

        sk_rel = f'character/SK_{export_name}.fbx'
        as_rel = f'character/AS_{export_name}.fbx'
        char_objs = [char_info['arm_obj']] + char_info['mesh_objs']

        # Export SK (pure rest pose + mesh + morph targets + materials, zero animation)
        saved_act = char_info['arm_obj'].animation_data.action
        saved_slot = char_info['arm_obj'].animation_data.action_slot
        saved_sk_acts = []
        for m in char_info['mesh_objs']:
            if m.data.shape_keys and m.data.shape_keys.animation_data:
                saved_sk_acts.append((m, m.data.shape_keys.animation_data.action, m.data.shape_keys.animation_data.action_slot))
                m.data.shape_keys.animation_data.action = None
            if m.data.shape_keys:
                for kb in m.data.shape_keys.key_blocks[1:]:
                    kb.value = 0.0
        char_info['arm_obj'].animation_data.action = None
        for pb in char_info['arm_obj'].pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.window.scene = exp_scene
        bpy.context.view_layer.update()

        _export_fbx_objects(
            exp_scene, char_objs, out_dir / sk_rel,
            object_types={'ARMATURE', 'MESH'}, bake_anim=False, use_mesh_modifiers=False,
        )
        files_manifest['character_sk_fbx'] = sk_rel

        # Restore actions and export AS (60 fps bone + morph curves).
        # CRITICAL: Blender's FBX exporter only writes true Rest/BindPose when a skinned Mesh is exported
        # alongside the Armature (otherwise it overwrites LimbNode Rest Pose with current-frame pose!).
        # When no morphs are animated, attach a tiny 1-triangle proxy mesh so BindPose is 100% exact
        # while keeping AS_*.fbx small; UE Interchange (`import_only_animations=True`) ignores the mesh.
        char_info['arm_obj'].animation_data.action = saved_act
        char_info['arm_obj'].animation_data.action_slot = saved_slot
        for m, act, sl in saved_sk_acts:
            m.data.shape_keys.animation_data.action = act
            m.data.shape_keys.animation_data.action_slot = sl

        proxy_ob = None
        if char_info['animated_morphs']:
            as_objs = char_objs
        else:
            p_me = bpy.data.meshes.new('_BindPose_Proxy_Mesh')
            p_me.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
            p_me.update()
            proxy_ob = bpy.data.objects.new('_BindPose_Proxy', p_me)
            exp_scene.collection.objects.link(proxy_ob)
            proxy_ob.parent = char_info['arm_obj']
            p_vg = proxy_ob.vertex_groups.new(name='root')
            p_vg.add([0, 1, 2], 1.0, 'REPLACE')
            p_mod = proxy_ob.modifiers.new(name='Armature', type='ARMATURE')
            p_mod.object = char_info['arm_obj']
            p_mod.use_vertex_groups = True
            as_objs = [char_info['arm_obj'], proxy_ob]

        _export_fbx_objects(
            exp_scene, as_objs, out_dir / as_rel,
            object_types={'ARMATURE', 'MESH'}, bake_anim=True, use_mesh_modifiers=False,
        )
        if proxy_ob is not None:
            bpy.data.objects.remove(proxy_ob, do_unlink=True)
        files_manifest['character_as_fbx'] = as_rel

        verify_truth['char_vids'] = char_info['truth_vids']
        verify_truth['char_world'] = {str(k): v.tolist() for k, v in char_info['truth_char_world'].items()}
        verify_truth['morph_vals'] = {f'{k[0]}::{k[1]}': v for k, v in char_info['truth_morph_vals'].items()}

        # Remove character export objects before building piano (keep exp_scene clean)
        for ob in char_objs:
            bpy.data.objects.remove(ob, do_unlink=True)

    # 2. Optional Character Alembic Geometry Cache (.abc)
    if args.mode in ('cache', 'both'):
        print('Step 2: Exporting character Alembic Geometry Cache (.abc)...', flush=True)
        abc_rel = f'character/GC_{export_name}.abc'
        export_character_alembic(src_scene, roles['char_meshes'], start_s, end_s, target_fps, out_dir / abc_rel)
        files_manifest['character_abc'] = abc_rel

    # 3. Single-Skeleton Piano (SK_Piano + AS_Piano)
    piano_info = build_single_skeleton_piano(
        src_scene, exp_scene,
        roles['piano_static_parts'], roles['piano_keys'], roles['piano_animated_parts'],
        sample_src_frames, export_name,
        tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names, truth_sample_indices,
    )
    if piano_info is not None:
        print(f'Step 3: Exporting single-skeleton piano ({len(piano_info["dynamic_bones"])} dynamic key/pedal bones)...', flush=True)
        p_sk_rel = 'piano/SK_Piano.fbx'
        p_as_rel = f'piano/AS_Piano_{export_name}.fbx'
        p_arm = piano_info['arm_obj']
        p_mesh = piano_info['mesh_obj']

        saved_p_act = p_arm.animation_data.action
        saved_p_slot = p_arm.animation_data.action_slot
        p_arm.animation_data.action = None
        for pb in p_arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.window.scene = exp_scene
        bpy.context.view_layer.update()

        _export_fbx_objects(
            exp_scene, [p_arm, p_mesh], out_dir / p_sk_rel,
            object_types={'ARMATURE', 'MESH'}, bake_anim=False, use_mesh_modifiers=False,
        )
        files_manifest['piano_sk_fbx'] = p_sk_rel

        p_arm.animation_data.action = saved_p_act
        p_arm.animation_data.action_slot = saved_p_slot
        # Include p_mesh (small) or 1-tri proxy so Blender FBX exporter writes exact Rest/BindPose!
        pp_me = bpy.data.meshes.new('_Piano_BindPose_Proxy_Mesh')
        pp_me.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
        pp_me.update()
        pp_ob = bpy.data.objects.new('_Piano_BindPose_Proxy', pp_me)
        exp_scene.collection.objects.link(pp_ob)
        pp_ob.parent = p_arm
        pp_vg = pp_ob.vertex_groups.new(name='piano_root')
        pp_vg.add([0, 1, 2], 1.0, 'REPLACE')
        pp_mod = pp_ob.modifiers.new(name='Armature', type='ARMATURE')
        pp_mod.object = p_arm
        pp_mod.use_vertex_groups = True
        _export_fbx_objects(
            exp_scene, [p_arm, pp_ob], out_dir / p_as_rel,
            object_types={'ARMATURE', 'MESH'}, bake_anim=True, use_mesh_modifiers=False,
        )
        bpy.data.objects.remove(pp_ob, do_unlink=True)
        files_manifest['piano_as_fbx'] = p_as_rel

        verify_truth['piano_bones'] = piano_info['dynamic_bones']
        verify_truth['piano_centers_cm'] = piano_info['dynamic_centers_cm'].tolist()
        verify_truth['piano_world'] = {str(k): v.tolist() for k, v in piano_info['truth_key_centers'].items()}

        bpy.data.objects.remove(p_mesh, do_unlink=True)
        bpy.data.objects.remove(p_arm, do_unlink=True)

    # 4. Static Props (bench, etc.)
    if not args.no_props and roles['prop_meshes']:
        print(f'Step 4: Exporting {len(roles["prop_meshes"])} static prop(s)...', flush=True)
        prop_objs = build_static_props(
            src_scene, exp_scene, roles['prop_meshes'],
            tex_dir, tex_cache, used_tex_names, mat_cache, used_mat_names,
        )
        if prop_objs:
            props_rel = 'props/SM_Bench_Props.fbx'
            _export_fbx_objects(
                exp_scene, prop_objs, out_dir / props_rel,
                object_types={'MESH'}, bake_anim=False, use_mesh_modifiers=False,
            )
            files_manifest['props_fbx'] = props_rel
            for ob in prop_objs:
                bpy.data.objects.remove(ob, do_unlink=True)

    # 5. Cameras
    cam_names = []
    if not args.no_cameras and roles['cameras']:
        print(f'Step 5: Exporting {len(roles["cameras"])} animated camera(s)...', flush=True)
        cam_rel = f'cameras/CAM_{export_name}.fbx'
        cam_names = export_cameras_fbx(src_scene, exp_scene, roles['cameras'], sample_src_frames, out_dir / cam_rel)
        files_manifest['cameras_fbx'] = cam_rel

    # 6. Synchronized Audio WAV
    audio_info = None
    if not args.no_audio:
        wav_rel = 'audio/performance.wav'
        audio_info = export_audio_wav(src_scene, out_dir / wav_rel, start_s, (n_frames - 1) / float(target_fps))
        if audio_info:
            files_manifest['audio_wav'] = wav_rel
            print(f'Step 6: Extracted audio {wav_rel} ({audio_info["duration_s"]}s @ {audio_info["sample_rate"]} Hz)', flush=True)

    # 7. Write manifest.json, ue56_import.py, README_UE56.md
    manifest = {
        'schema': 'pianomotion-ue56-export-v1',
        'export_name': export_name,
        'source_blend': str(src_blend.name),
        'mode': args.mode,
        'fps': target_fps,
        'frame_count': n_frames,
        'duration_s': round((n_frames - 1) / float(target_fps), 4),
        'slice_start_s': round(start_s, 4),
        'slice_end_s': round(end_s, 4),
        'unit_system': 'centimeters (UnitScaleFactor=1.0, Maya Y-up RH)',
        'ascii_bones': not args.keep_bone_names,
        'non_armature_deform_modifiers': roles['deform_mods'],
        'character_bone_count': (len(char_info['bone_map']) + 1) if char_info else 0,
        'character_animated_morphs': char_info['animated_morphs'] if char_info else [],
        'piano_dynamic_bone_count': len(piano_info['dynamic_bones']) if piano_info else 0,
        'textures_exported': sorted(p.name for p in tex_dir.glob('*.png')),
        'cameras_exported': cam_names,
        'audio': audio_info,
        'files': files_manifest,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    write_ue56_import_script(out_dir)
    write_ue56_readme(out_dir, manifest)

    # Clean up temporary export scene
    bpy.context.window.scene = src_scene
    bpy.data.scenes.remove(exp_scene)

    print(f'Export finished in {time.perf_counter() - t0:.2f}s -> {out_dir}', flush=True)

    # 8. Optional automatic offline verification (spawns clean --factory-startup Blender!)
    if not args.no_verify:
        truth_path = out_dir / '_verify_truth.json'
        truth_path.write_text(json.dumps(verify_truth), encoding='utf-8')
        try:
            verify_script = HERE / 'verify_ue56_export.py'
            cmd = [
                bpy.app.binary_path, '--background', '--factory-startup', '--python-exit-code', '1',
                '--python', str(verify_script), '--',
                '--export-dir', str(out_dir), '--truth', str(truth_path),
            ]
            print('Step 8: Running offline UE 5.6 self-verification (FBX binary + clean Blender round-trip)...', flush=True)
            res = subprocess.run(cmd, check=True)
            _ = res
        finally:
            if truth_path.exists():
                truth_path.unlink()


if __name__ == '__main__':
    main()
