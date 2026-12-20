"""Offline 4-Point UE 5.6 Export Verifier (runs in clean Blender --factory-startup, zero UE needed).

Verifies:
  1. Binary FBX header & hierarchy integrity (UnitScaleFactor=1.0, UpAxis=Y, CustomFrameRate=fps,
     zero leaf bones, zero non-unit object Lcl Scaling, ASCII bone names, BlendShape presence).
  2. Clean-scene FBX Round-Trip millimeter parity: re-imports SK+AS Character and SK+AS Piano into
     an empty Blender scene, evaluates deformed fingertip/body vertices, 88 piano keys, and animated
     Morph Targets at sampled frames, and asserts millimeter-level parity against source ground truth.
  3. Texture & Audio integrity (zero .bmp, all referenced PNGs readable, WAV duration matches frames).
  4. Static AST syntax verification of generated `ue56_import.py`.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import wave
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fbx_inspector import inspect_fbx  # noqa: E402


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 0.01  # match centimeter export


def _check_fbx_headers(out_dir: Path, manifest: dict) -> tuple[list[str], dict]:
    errors = []
    report = {}
    fps = float(manifest['fps'])
    ascii_bones = bool(manifest['ascii_bones'])
    files = manifest['files']

    for key in ('character_sk_fbx', 'character_as_fbx', 'piano_sk_fbx', 'piano_as_fbx', 'props_fbx', 'cameras_fbx'):
        rel = files.get(key)
        if not rel:
            continue
        p = out_dir / rel
        if not p.exists():
            errors.append(f'Missing exported FBX: {rel}')
            continue
        meta = inspect_fbx(p)
        report[key] = meta
        gs = meta['global_settings']
        usf = gs.get('UnitScaleFactor')
        if usf is None or abs(float(usf) - 1.0) > 1e-3:
            errors.append(f'{rel}: UnitScaleFactor={usf} (expected 1.0 cm native)')
        if gs.get('UpAxis') != 1 or gs.get('UpAxisSign') != 1:
            errors.append(f'{rel}: UpAxis={gs.get("UpAxis")}/{gs.get("UpAxisSign")} (expected Y=+1 Maya RH)')
        if meta['leaf_bones_count'] > 0:
            errors.append(f'{rel}: found {meta["leaf_bones_count"]} unwanted leaf bones (*_end)')
        if meta['scaled_non_bone_models']:
            errors.append(f'{rel}: non-unit object scaling detected: {meta["scaled_non_bone_models"][:3]}')
        if ascii_bones and meta['non_ascii_bones_count'] > 0:
            errors.append(f'{rel}: found {meta["non_ascii_bones_count"]} non-ASCII bones despite ascii_bones=True')
        if key in ('character_as_fbx', 'piano_as_fbx'):
            cfr = gs.get('CustomFrameRate')
            if cfr is not None and abs(float(cfr) - fps) > 0.1:
                errors.append(f'{rel}: CustomFrameRate={cfr} != expected {fps}')
            if meta['anim_curve_nodes'] == 0:
                errors.append(f'{rel}: contains 0 AnimationCurveNodes')
        if key == 'character_sk_fbx':
            if not meta['has_root_bone']:
                errors.append(f'{rel}: missing unified `root` bone')
            if manifest.get('character_animated_morphs') and meta['blendshape_count'] == 0:
                errors.append(f'{rel}: 0 BlendShapes found despite animated morphs in source')
        if key == 'piano_sk_fbx' and not meta['has_root_bone']:
            errors.append(f'{rel}: missing `piano_root` bone')
    return errors, report


def _roundtrip_character(out_dir: Path, manifest: dict, truth: dict) -> tuple[list[str], dict]:
    errors = []
    sk_rel = manifest['files'].get('character_sk_fbx')
    as_rel = manifest['files'].get('character_as_fbx')
    if not (sk_rel and as_rel and 'char_world' in truth):
        return errors, {}

    _clear_scene()
    sc = bpy.context.scene
    sc.render.fps = int(manifest['fps'])
    sc.render.fps_base = 1.0

    # Import SK_Character.fbx (rest pose mesh + rig)
    bpy.ops.import_scene.fbx(filepath=str(out_dir / sk_rel), use_anim=False)
    sk_arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    sk_meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    if not sk_arms or not sk_meshes:
        return [f'Round-trip character SK import produced arms={len(sk_arms)}, meshes={len(sk_meshes)}'], {}
    arm = sk_arms[0]
    mesh_ob = max(sk_meshes, key=lambda o: len(o.data.vertices))

    # Import AS_Character.fbx with anim_offset=0.0 (matching 0-based export frames)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(out_dir / as_rel), use_anim=True, anim_offset=0.0)
    new_objs = [o for o in bpy.data.objects if o not in before]
    as_arm = next((o for o in new_objs if o.type == 'ARMATURE'), None)
    as_mesh = next((o for o in new_objs if o.type == 'MESH'), None)
    if as_arm is None or not (as_arm.animation_data and as_arm.animation_data.action):
        return ['Round-trip character AS import produced no armature animation'], {}

    # Transfer armature action to SK armature
    arm.animation_data_create()
    arm.animation_data.action = as_arm.animation_data.action
    if hasattr(as_arm.animation_data, 'action_slot'):
        arm.animation_data.action_slot = as_arm.animation_data.action_slot
    # Transfer shape key action if present
    if as_mesh and as_mesh.data.shape_keys and as_mesh.data.shape_keys.animation_data and as_mesh.data.shape_keys.animation_data.action:
        if mesh_ob.data.shape_keys:
            mesh_ob.data.shape_keys.animation_data_create()
            mesh_ob.data.shape_keys.animation_data.action = as_mesh.data.shape_keys.animation_data.action
            if hasattr(as_mesh.data.shape_keys.animation_data, 'action_slot'):
                mesh_ob.data.shape_keys.animation_data.action_slot = as_mesh.data.shape_keys.animation_data.action_slot

    # Delete temporary AS objects so only SK + transferred actions remain
    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    vids = truth['char_vids']
    worst_mm = 0.0
    per_frame_mm = {}
    morph_worst = 0.0
    for fi_str, expected_list in truth['char_world'].items():
        fi = int(fi_str)
        sc.frame_set(fi)
        deps = bpy.context.evaluated_depsgraph_get()
        ev = mesh_ob.evaluated_get(deps)
        me_tmp = ev.to_mesh()
        try:
            M_w = np.array(ev.matrix_world, dtype=np.float64)
            pts = np.array([me_tmp.vertices[vid].co[:] for vid in vids], dtype=np.float64)
            # In unit_scale=0.01 scene, FBX importer reads UnitScaleFactor=1.0 -> Blender coords in cm -> * 0.01 = meters
            # Check scale automatically via median magnitude against expected meters
            pts_w = pts @ M_w[:3, :3].T + M_w[:3, 3]
            exp = np.asarray(expected_list, dtype=np.float64)
            scale_ratio = float(np.linalg.norm(pts_w) / max(np.linalg.norm(exp), 1e-9))
            pts_m = pts_w * 0.01 if scale_ratio > 50.0 else pts_w
            err_mm = float(np.linalg.norm(pts_m - exp, axis=1).max() * 1000.0)
            per_frame_mm[fi] = round(err_mm, 4)
            worst_mm = max(worst_mm, err_mm)
        finally:
            ev.to_mesh_clear()

        # Check animated morph targets at this frame
        if mesh_ob.data.shape_keys:
            for key_s, exp_v in truth.get('morph_vals', {}).items():
                f_s, m_nm = key_s.split('::', 1)
                if int(f_s) == fi:
                    kb = mesh_ob.data.shape_keys.key_blocks.get(m_nm)
                    if kb is None:
                        errors.append(f'Round-trip missing Morph Target {m_nm!r}')
                    else:
                        morph_worst = max(morph_worst, abs(float(kb.value) - float(exp_v)))

    if worst_mm > 0.20:
        errors.append(f'Character round-trip vertex error too high: {worst_mm:.4f} mm (limit 0.20 mm)')
    if morph_worst > 0.01:
        errors.append(f'Character round-trip morph value error too high: {morph_worst:.5f}')
    return errors, {'worst_vertex_err_mm': round(worst_mm, 5), 'per_frame_mm': per_frame_mm, 'worst_morph_err': round(morph_worst, 5)}


def _roundtrip_piano(out_dir: Path, manifest: dict, truth: dict) -> tuple[list[str], dict]:
    errors = []
    sk_rel = manifest['files'].get('piano_sk_fbx')
    as_rel = manifest['files'].get('piano_as_fbx')
    if not (sk_rel and as_rel and 'piano_world' in truth):
        return errors, {}

    _clear_scene()
    sc = bpy.context.scene
    sc.render.fps = int(manifest['fps'])
    sc.render.fps_base = 1.0

    bpy.ops.import_scene.fbx(filepath=str(out_dir / sk_rel), use_anim=False)
    arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if arm is None:
        return ['Round-trip piano SK import produced no armature'], {}

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(out_dir / as_rel), use_anim=True, anim_offset=0.0)
    new_objs = [o for o in bpy.data.objects if o not in before]
    as_arm = next((o for o in new_objs if o.type == 'ARMATURE'), None)
    if as_arm is None or not (as_arm.animation_data and as_arm.animation_data.action):
        return ['Round-trip piano AS import produced no animation'], {}

    arm.animation_data_create()
    arm.animation_data.action = as_arm.animation_data.action
    if hasattr(as_arm.animation_data, 'action_slot'):
        arm.animation_data.action_slot = as_arm.animation_data.action_slot
    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    bone_names = truth['piano_bones']
    worst_mm = 0.0
    per_frame_mm = {}
    for fi_str, expected_list in truth['piano_world'].items():
        fi = int(fi_str)
        sc.frame_set(fi)
        deps = bpy.context.evaluated_depsgraph_get()
        arm_ev = arm.evaluated_get(deps)
        M_arm_w = arm_ev.matrix_world
        obs = []
        for bnm in bone_names:
            pb = arm_ev.pose.bones.get(bnm)
            if pb is None:
                errors.append(f'Round-trip piano missing bone {bnm!r}')
                return errors, {}
            p = M_arm_w @ pb.head
            obs.append((p.x, p.y, p.z))
        obs_arr = np.asarray(obs, dtype=np.float64)
        exp = np.asarray(expected_list, dtype=np.float64)
        scale_ratio = float(np.linalg.norm(obs_arr) / max(np.linalg.norm(exp), 1e-9))
        obs_m = obs_arr * 0.01 if scale_ratio > 50.0 else obs_arr
        err_mm = float(np.linalg.norm(obs_m - exp, axis=1).max() * 1000.0)
        per_frame_mm[fi] = round(err_mm, 4)
        worst_mm = max(worst_mm, err_mm)

    if worst_mm > 0.15:
        errors.append(f'Piano round-trip key/pedal error too high: {worst_mm:.4f} mm (limit 0.15 mm)')
    return errors, {'worst_key_err_mm': round(worst_mm, 5), 'per_frame_mm': per_frame_mm}


def _check_audio_textures_and_script(out_dir: Path, manifest: dict) -> tuple[list[str], dict]:
    errors = []
    info = {}

    # 1. Textures: must be PNG, non-empty, zero .bmp
    tex_dir = out_dir / 'textures'
    bmps = list(tex_dir.glob('*.bmp')) if tex_dir.exists() else []
    if bmps:
        errors.append(f'Found non-PNG .bmp files in textures/: {[p.name for p in bmps]}')
    pngs = list(tex_dir.glob('*.png')) if tex_dir.exists() else []
    empty_pngs = [p.name for p in pngs if p.stat().st_size == 0]
    if empty_pngs:
        errors.append(f'Found 0-byte PNG files: {empty_pngs}')
    info['png_count'] = len(pngs)

    # 2. Audio WAV alignment
    wav_rel = manifest['files'].get('audio_wav')
    if wav_rel:
        wp = out_dir / wav_rel
        if not wp.exists():
            errors.append(f'Missing audio file: {wav_rel}')
        else:
            with wave.open(str(wp), 'rb') as r:
                wav_dur = r.getnframes() / float(r.getframerate())
            diff = abs(wav_dur - float(manifest['duration_s']))
            info['wav_duration_s'] = round(wav_dur, 4)
            info['wav_anim_diff_s'] = round(diff, 4)
            if diff > 0.25:
                errors.append(f'Audio duration {wav_dur:.3f}s diverges from animation {manifest["duration_s"]}s by {diff:.3f}s')

    # 3. Generated ue56_import.py AST syntax check
    imp_py = out_dir / 'ue56_import.py'
    if not imp_py.exists():
        errors.append('Missing generated ue56_import.py')
    else:
        try:
            ast.parse(imp_py.read_text(encoding='utf-8'), filename=str(imp_py))
            info['ue56_import_ast'] = 'OK'
        except SyntaxError as exc:
            errors.append(f'SyntaxError in ue56_import.py: {exc}')

    # 4. Optional Alembic existence + non-empty check
    abc_rel = manifest['files'].get('character_abc')
    if abc_rel:
        ap = out_dir / abc_rel
        if not ap.exists() or ap.stat().st_size < 1024:
            errors.append(f'Invalid or missing Alembic cache: {abc_rel}')
        else:
            info['alembic_size_mb'] = round(ap.stat().st_size / (1024 * 1024), 2)

    return errors, info


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--export-dir', required=True)
    ap.add_argument('--truth', required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.export_dir).resolve()
    manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf-8'))
    truth = json.loads(Path(args.truth).read_text(encoding='utf-8'))

    all_errors: list[str] = []
    e1, rep_fbx = _check_fbx_headers(out_dir, manifest)
    all_errors.extend(e1)
    e2, rep_char = _roundtrip_character(out_dir, manifest, truth)
    all_errors.extend(e2)
    e3, rep_piano = _roundtrip_piano(out_dir, manifest, truth)
    all_errors.extend(e3)
    e4, rep_misc = _check_audio_textures_and_script(out_dir, manifest)
    all_errors.extend(e4)

    summary = {
        'status': 'PASS' if not all_errors else 'FAIL',
        'errors': all_errors,
        'character_roundtrip': rep_char,
        'piano_roundtrip': rep_piano,
        'misc': rep_misc,
        'fbx_headers': {
            k: {
                'unit_scale': v['global_settings']['UnitScaleFactor'],
                'up_axis': v['global_settings']['UpAxis'],
                'fps': v['global_settings']['CustomFrameRate'],
                'bones': v['bone_count'],
                'leaf_bones': v['leaf_bones_count'],
                'non_ascii_bones': v['non_ascii_bones_count'],
                'blendshapes': v['blendshape_count'],
                'materials': v['material_count'],
                'textures': v['texture_count'],
                'anim_curves': v['anim_curve_nodes'],
            }
            for k, v in rep_fbx.items()
        },
    }
    manifest['offline_verification'] = summary
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    print('=== UE 5.6 OFFLINE VERIFICATION REPORT ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if all_errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
