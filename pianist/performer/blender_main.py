"""Blender entry of the merged performer: solve (multi-process, outside Blender), write, save, check.

blender -b <scene with character and piano>.blend --python-exit-code 1 \
    --python pianist/performer/blender_main.py -- --inputs inputs/fur_elise --output output/fur_elise_vNN

This is the only Blender process of a run. It prepares the bake's neutral scene,
starts the solve (performer.pipeline) as an ordinary Python process with its own
worker pool and waits for it, puts the feet down and fits the bench (performer.staging),
then writes every curve (arms, torso, fingers, right foot and pedals,
keys) and saves ``<output>/performer.blend``. No rendering. Finally a sample
of frames is evaluated on the real deformed mesh to confirm the written pads
match the solved ones.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lib'))

from recorded_curve_io import replace_linear_curve   # noqa: E402
from thumb_driver import animation_curves, mesh_world   # noqa: E402

from performer.rig_export import neutral_scene       # noqa: E402
from performer.staging import animate_damper, fit_bench, place_feet   # noqa: E402

# the solve runs in an ordinary Python (numpy, scipy), not Blender's: PIANOMOTION_PYTHON, else the first python on PATH
PYTHON = os.environ.get('PIANOMOTION_PYTHON') or shutil.which('python') or shutil.which('python3')
CHECK_SECONDS = 2.          # native check: one frame every this many seconds


def _owner_fcurve_bag(owner):
    """Return `(bag_fcurves, {(data_path, array_index): fcurve})` for `owner`, or `(None, None)`."""
    ad = getattr(owner, 'animation_data', None)
    if not ad or not ad.action:
        return None, None
    action = ad.action
    first_fcurves = None
    fmap = {}
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            if bag:
                if first_fcurves is None:
                    first_fcurves = bag.fcurves
                for c in bag.fcurves:
                    fmap[(c.data_path, c.array_index)] = c
    return first_fcurves, fmap


def write_curve(target, data_path, frames, values, index=None, fcurve_cache=None):
    """Replace the linear curves of ``target.data_path`` with ``values`` (n,) or (n, k)."""
    owner = target.id_data
    values = np.asarray(values, float)
    columns = values.reshape(len(frames), -1)
    path = target.path_from_id(data_path) if target is not owner else data_path
    indices = [index] if index is not None else list(range(columns.shape[1]))

    bag_fc, fmap = (None, None)
    cache_key = owner.as_pointer() if fcurve_cache is not None else None
    if fcurve_cache is not None:
        entry = fcurve_cache.get(cache_key)
        if entry is None:
            bag_fc, fmap = _owner_fcurve_bag(owner)
            if fmap is not None:
                fcurve_cache[cache_key] = (bag_fc, fmap)
        else:
            bag_fc, fmap = entry

    curves = {}
    if fmap is not None:
        for idx in indices:
            c = fmap.get((path, idx))
            if c is None and bag_fc is not None:
                try:
                    c = bag_fc.new(data_path=path, index=idx)
                    fmap[(path, idx)] = c
                except Exception:
                    c = None
            if c is not None:
                curves[idx] = c

    if len(curves) < len(indices):
        if index is None:
            target.keyframe_insert(data_path=data_path, frame=1)
        else:
            target.keyframe_insert(data_path=data_path, index=index, frame=1)
        bag_fc, fmap = _owner_fcurve_bag(owner)
        if fcurve_cache is not None and fmap is not None:
            fcurve_cache[cache_key] = (bag_fc, fmap)
        if fmap is not None:
            curves = {idx: fmap[(path, idx)] for idx in indices}
        else:
            curves = {c.array_index: c for c in animation_curves(owner) if c.data_path == path}

    for k, idx in enumerate(indices):
        replace_linear_curve(curves[idx], frames, columns[:, k])


def continuous_quaternions(q):
    q = np.array(q, dtype=np.float64, copy=True)
    if len(q) <= 1:
        return q
    dots = np.einsum('ij,ij->i', q[1:], q[:-1])
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= flips[:, None]
    return q


def write_animation(arm, skin, rig, motion):
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    frames = 1 + motion['times'] * fps
    # Clear stale FCurves on leg bones, slide bone, head, and eyes so static staging (place_feet) or zero curves
    # are never overwritten by leftover base-file keyframes.
    from probe_driver import remove_curves
    from performer import staging as ST
    clear_bones = set(ST.LEGS['L']) | set(ST.LEGS['R']) | {'両目', '腰'}
    if rig.get('torso') and rig['torso'].get('slide_bone'):
        clear_bones.add(rig['torso']['slide_bone'])
    if rig.get('eyes'):
        for k in ('head', 'L', 'R'):
            if rig['eyes'].get(k):
                clear_bones.add(rig['eyes'][k]['bone'])
    remove_curves(arm, lambda c: any(f'"{b}"' in c.data_path for b in clear_bones))
    fc_cache = {}
    def _wc(target, data_path, fr, vals, index=None):
        write_curve(target, data_path, fr, vals, index=index, fcurve_cache=fc_cache)
    for h in 'LR':
        names = rig['hands'][h]['bones']
        for k, role in enumerate(('upper', 'elbow', 'wrist', 'twist')):
            bone = arm.pose.bones[names[role]]
            bone.rotation_mode = 'QUATERNION'
            _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion[f'{h}_arm_q'][:, k]))
        ut_name = names.get('upper_twist')
        if ut_name and ut_name in arm.pose.bones and f'{h}_upper_twist_q' in motion:
            bone = arm.pose.bones[ut_name]
            bone.rotation_mode = 'QUATERNION'
            _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion[f'{h}_upper_twist_q']))
        for d, finger in rig['hands'][h]['fingers'].items():
            root = arm.pose.bones[finger['names'][0]]
            root.rotation_mode = 'QUATERNION'
            _wc(root, 'rotation_quaternion', frames, continuous_quaternions(motion[f'{h}_root_q'][:, int(d) - 1]))
            for j, name in enumerate(finger['names'][1:]):
                bone = arm.pose.bones[name]
                bone.rotation_mode = 'XYZ'
                _wc(bone, 'rotation_euler', frames, motion[f'{h}_child_euler'][:, int(d) - 1, j])
    if rig.get('torso') and np.any(motion['torso']):
        names = [b['bone'] for b in rig['torso'].get('spine', [])] + ([rig['torso']['neck']['bone']] if 'neck' in rig['torso'] else [])
        if 'spine' in motion and names:
            for k, name in enumerate(names):        # the spine and the neck: lean and turn shared up the back
                bone = arm.pose.bones[name]
                bone.rotation_mode = 'QUATERNION'
                _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion['spine'][:, k]))
        else:
            bone = arm.pose.bones[rig['torso']['bone']]
            bone.rotation_mode = 'QUATERNION'
            _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion['torso']))
        slide_bone = rig['torso'].get('slide_bone')
        if slide_bone and slide_bone not in arm.pose.bones and '腰' in arm.pose.bones:
            slide_bone = '腰'
        if slide_bone and slide_bone in arm.pose.bones and 'slide' in motion and np.any(motion['slide']):
            bone = arm.pose.bones[slide_bone]       # the seat's slide (world offset) as the bone's location
            if bone.parent is None:
                pre = arm.matrix_world @ bone.bone.matrix_local
            else:
                pre = arm.matrix_world @ bone.parent.matrix @ bone.parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
            to_local = np.array(pre.to_3x3().inverted())
            _wc(bone, 'location', frames, np.array(bone.location)[None] + motion['slide'] @ to_local.T)
        for h, s in rig['torso'].get('shoulders', {}).items():
            if f'{h}_collar_q' in motion and np.any(motion[f'{h}_collar_q']):
                bone = arm.pose.bones[s['bone']]
                bone.rotation_mode = 'QUATERNION'
                _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion[f'{h}_collar_q']))
    # Universal head micro-follow, binocular eye gaze, and optional blink shape key
    eyes_cfg = rig.get('eyes') or {}
    if eyes_cfg:
        head_cfg = eyes_cfg.get('head')
        if head_cfg and 'head_q' in motion and head_cfg['bone'] in arm.pose.bones:
            bone = arm.pose.bones[head_cfg['bone']]
            bone.rotation_mode = 'QUATERNION'
            _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion['head_q']))
        for h in ('L', 'R'):
            ec = eyes_cfg.get(h)
            key = f'{h}_eye_q'
            if ec and key in motion and ec['bone'] in arm.pose.bones:
                bone = arm.pose.bones[ec['bone']]
                bone.rotation_mode = 'QUATERNION'
                _wc(bone, 'rotation_quaternion', frames, continuous_quaternions(motion[key]))
        blink_name = eyes_cfg.get('blink_shape_key')
        if (blink_name and 'blink' in motion and skin is not None
                and skin.data.shape_keys is not None and blink_name in skin.data.shape_keys.key_blocks):
            kb = skin.data.shape_keys.key_blocks[blink_name]
            _wc(kb, 'value', frames, motion['blink'])
    # Every key starts from rest with no animation: the scene may carry another performance's key curves
    # (the base file's), and a key this run never plays would replay them on its own.
    key_re = re.compile(r'^key_(2[1-9]|[3-9]\d|10[0-8])$')
    for key in [ob for ob in bpy.data.objects if ob.type == 'MESH' and key_re.match(ob.name)]:
        key.animation_data_clear()
        key.delta_location = (0., 0., 0.)
    for j, pitch in enumerate(motion['key_pitches']):
        key = bpy.data.objects[f'key_{int(pitch)}']
        gain = rig['key_depth_gain'][str(int(pitch))]
        _wc(key, 'delta_location', frames, -motion['key_depth'][:, j] / gain, index=2)
    scene.frame_start = 1
    scene.frame_end = math.ceil(frames[-1])
    return frames


def add_audio(wav):
    """The plan's own audio preview as a packed sound strip from frame 1 (scene audio, no rendering)."""
    scene = bpy.context.scene
    if not scene.sequence_editor:
        scene.sequence_editor_create()
    editor = scene.sequence_editor
    strips = editor.strips if hasattr(editor, 'strips') else editor.sequences
    for s in [s for s in strips if s.type == 'SOUND']:
        strips.remove(s)
    strip = strips.new_sound('performance', str(wav), 1, 1)
    strip.sound.pack()
    # The base scene plays every frame ('NONE'): a viewport slower than the frame rate then falls behind the
    # sound, which seems early. Sync to audio drops frames instead, so keys and sound stay together.
    scene.sync_mode = 'AUDIO_SYNC'
    return strip.duration if hasattr(strip, 'duration') else strip.frame_final_duration


def native_check(skin, rig_path, motion, frames):
    """Evaluate the saved animation on the real mesh at sampled frames; compare pads with the solve."""
    from performer.kinematics import Rig
    from performer.pose import hand_solvers
    rig = Rig(rig_path)
    solvers = hand_solvers(rig)
    scene = bpy.context.scene
    step = max(1, int(round(CHECK_SECONDS * motion['rate'])))
    # Only transform the unique fingertip pad vertices (skip normals & 60k+ non-pad body vertices!)
    all_pad_ids = np.unique(np.concatenate([
        np.asarray(rig.fingers[h][d].pad_ids, dtype=np.int64) for h in 'LR' for d in range(1, 6)
    ]))
    pad_local = {
        (h, d): np.searchsorted(all_pad_ids, np.asarray(rig.fingers[h][d].pad_ids, dtype=np.int64))
        for h in 'LR' for d in range(1, 6)
    }
    worst = 0.
    for i in range(0, len(frames), step):
        frame = frames[i]
        scene.frame_set(int(math.floor(frame)), subframe=float(frame - math.floor(frame)))
        coords, _ = mesh_world(skin, need_normals=False, indices=all_pad_ids)
        for h in 'LR':
            vector = motion[f'{h}_wrist'][i]
            pitch = float(motion[f'{h}_pitch'][i]) if f'{h}_pitch' in motion else None
            # the wrist bone in armature space follows from the wrist vector alone (no arm or torso needed)
            arm_pose = dict(armature=rig.arms[h].arm_inverse @ solvers[h].palm(vector[:3], vector[3], vector[4], pitch))
            values = {d: motion[f'{h}_values'][i, d - 1] for d in range(1, 6)}
            tw = float(motion[f'{h}_thumb_twist'][i]) if f'{h}_thumb_twist' in motion else 0.
            for d in range(1, 6):
                predicted = rig.pad_points(h, d, arm_pose['armature'], values, thumb_twist=tw)
                actual = coords[pad_local[(h, d)]]
                worst = max(worst, float(np.abs(predicted - actual).max()))
    return dict(frames_checked=len(range(0, len(frames), step)), worst_pad_difference_mm=worst * 1000)


def drop_default_cube():
    """The downloaded character/scene sometimes carries Blender's default 2 m Cube; it sits through the piano."""
    cube = bpy.data.objects.get('Cube')
    if cube is not None and cube.type == 'MESH' and max(cube.dimensions) > 1.5:
        bpy.data.objects.remove(cube, do_unlink=True)
        print('DROPPED default Cube', flush=True)


def strip_mmd_helpers():
    """Remove unused MMD physics display junk: joint/rigidbody Empties plus their tiny display meshes.

    Protects every object (and its parent chain) still referenced by active constraints, modifiers, or
    non-helper children so user scene wrappers (e.g. piano/camera roots) and unbaked rigidbody rigs are
    never silently broken.
    """
    pattern = re.compile(r'^[0-9A-Z]{3}_')
    protected = set()

    def protect_chain(ob):
        cur = ob
        while cur is not None and cur not in protected:
            protected.add(cur)
            cur = cur.parent

    # 1. Protect targets of any active pose-bone constraint, object constraint, or modifier
    ext_rig_targets = 0
    for ob in bpy.data.objects:
        if ob.type == 'ARMATURE':
            for pb in ob.pose.bones:
                for c in pb.constraints:
                    if not c.mute and getattr(c, 'target', None) is not None and c.target is not ob:
                        protect_chain(c.target)
                        ext_rig_targets += 1
        for c in ob.constraints:
            if not c.mute and getattr(c, 'target', None) is not None:
                protect_chain(c.target)
        for m in ob.modifiers:
            for attr in ('object', 'target'):
                tgt = getattr(m, attr, None)
                if isinstance(tgt, bpy.types.Object):
                    protect_chain(tgt)

    # 2. Identify candidate MMD helper empties & tiny hidden display meshes
    containers = {'joints', 'rigidbodies'}
    candidates = set()
    for ob in bpy.data.objects:
        if ob.name in containers:
            continue
        if ob.type == 'EMPTY' and pattern.match(ob.name):
            candidates.add(ob)
        elif ob.type == 'MESH' and ob.hide_render and len(ob.data.vertices) <= 50 and pattern.match(ob.name):
            candidates.add(ob)

    # 3. Any non-candidate scene object (meshes, cameras, lights, armatures, etc.) protects its parent chain
    for ob in bpy.data.objects:
        if ob not in candidates and ob.name not in containers:
            protect_chain(ob.parent)

    doomed = [ob for ob in candidates if ob not in protected]
    if ext_rig_targets:
        print(f'WARNING: armature has {ext_rig_targets} active external constraint(s) (e.g. MMD rigidbody track); '
              'keeping referenced empties intact — bake and remove external rigidbody constraints during model adaptation.',
              flush=True)
    for ob in doomed:
        bpy.data.objects.remove(ob, do_unlink=True)
    for name in containers:
        ob = bpy.data.objects.get(name)
        if ob is not None and ob not in protected and not ob.children:
            bpy.data.objects.remove(ob, do_unlink=True)
    print(f'STRIPPED {len(doomed)} MMD helper objects', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--inputs', help='the piece folder (pipeline --inputs); not needed with --skip-solve')
    parser.add_argument('--workers', type=int, help='worker processes (default: every thread of the big cores)')
    parser.add_argument('--start', type=float, default=None, help='optional slice start time in seconds')
    parser.add_argument('--end', type=float, default=None, help='optional slice end time in seconds')
    parser.add_argument('--plan-cache', help='optional cached full-piece plan.json to skip planning')
    parser.add_argument('--torso-cache', help='optional cached full-piece torso_elbows.npz to skip torso/elbows')
    parser.add_argument('--no-checks', action='store_true', help='skip per-frame Heightfield clearance audit')
    parser.add_argument('--no-fidelity', action='store_true', help='skip STFT audio fidelity comparison')
    parser.add_argument('--no-native-check', action='store_true', help='skip Blender deformed-mesh native_check')
    parser.add_argument('--hand-engine', choices=('v1', 'v2'), default='v2')
    parser.add_argument('--hand-split', choices=('auto', 'soft', 'score'), default=None)
    parser.add_argument('--skip-solve', action='store_true', help='write an existing motion.npz')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    started = time.perf_counter()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('PIANOMOTION_CLEAN_MMD', '0').lower() not in ('0', 'off', 'false', 'no'):
        drop_default_cube()
    strip_mmd_helpers()
    cal_path = Path(os.environ.get('PIANOMOTION_HAND_CALIBRATION') or ROOT / 'hand_calibration.json')
    cal = json.loads(cal_path.read_text(encoding='utf-8'))
    arm, skin, _, _, _ = neutral_scene(cal)
    solve_proc = None
    solve_cmd = None
    if not args.skip_solve:
        if not args.inputs:
            parser.error('--inputs is required unless --skip-solve')
        if not PYTHON:
            parser.error('no python on PATH for the solve: set PIANOMOTION_PYTHON to a Python with numpy and scipy')
        inputs_arg = str(Path(args.inputs).resolve()) if Path(args.inputs).exists() else args.inputs
        solve_cmd = ([PYTHON, '-m', 'performer.pipeline', '--inputs', inputs_arg, '--output', str(out),
                      '--hand-engine', args.hand_engine]
                     + (['--workers', str(args.workers)] if args.workers else []))
        if args.start is not None:
            solve_cmd += ['--start', str(args.start)]
        if args.end is not None:
            solve_cmd += ['--end', str(args.end)]
        if args.plan_cache:
            solve_cmd += ['--plan-cache', str(Path(args.plan_cache).resolve())]
        if args.torso_cache:
            solve_cmd += ['--torso-cache', str(Path(args.torso_cache).resolve())]
        if args.hand_split is not None:
            solve_cmd += ['--hand-split', args.hand_split]
        if args.no_checks:
            solve_cmd += ['--no-checks']
        if args.no_fidelity:
            solve_cmd += ['--no-fidelity']
        # Launch solver subprocess before Blender-only place_feet/fit_bench so both overlap cleanly
        solve_proc = subprocess.Popen(solve_cmd, cwd=ROOT)
    contacts = place_feet(arm, skin)        # before the bench: the thighs follow the legs
    bench_drop = fit_bench(skin)
    if solve_proc is not None:
        rc = solve_proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, solve_cmd)
    motion = dict(np.load(out / 'motion.npz'))
    from performer.pipeline import RIG as rig_path
    rig = json.loads(rig_path.read_text(encoding='utf-8'))
    if bpy.data.filepath and rig.get('scene_sha256') and os.environ.get('PIANOMOTION_SKIP_HASH_CHECK', '0').lower() in ('0', 'off', 'false', 'no'):
        import hashlib
        cur_sha = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
        if cur_sha != rig['scene_sha256']:
            print(f'WARNING: scene sha256 ({cur_sha[:12]}) differs from rig ({rig["scene_sha256"][:12]}); '
                  're-export rig if character/piano geometry changed.', flush=True)
    frames = write_animation(arm, skin, rig, motion)
    staging = dict(bench_drop_mm=bench_drop * 1000, feet_miss_mm=contacts['miss_mm'])
    if 'damper' in motion:
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        sb = rig.get('torso', {}).get('slide_bone') if rig.get('torso') else None
        if sb and sb not in arm.pose.bones and '腰' in arm.pose.bones:
            sb = '腰'
        staging.update(animate_damper(arm, skin, contacts, frames, motion['damper'], motion['damper_intervals'],
                                      fps, write_curve, slide=motion.get('slide'), slide_bone=sb))
    audio_frames = add_audio(out / 'preview.wav') if (out / 'preview.wav').exists() else 0
    if audio_frames:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, math.ceil(audio_frames))
    blend = out / 'performer.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=True)
    check = dict(skipped=True) if args.no_native_check else native_check(skin, rig_path, motion, frames)
    report_path = out / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    report['blender'] = dict(blend=str(blend), frames=int(len(frames)), frame_end=bpy.context.scene.frame_end, audio_frames=audio_frames,
                             native_check=check, staging=staging, write_seconds=time.perf_counter() - started)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PERFORMER_SAVED', blend, json.dumps(check), flush=True)


if __name__ == '__main__':
    main()
