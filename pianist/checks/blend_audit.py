"""Read-only: every key's animation in the .blend against the run's motion.npz; the damper pedal (foot, extender pedal,
piano pedal, exact pedal state); stale animation elsewhere; scene playback settings."""
import json
import os
import re
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'lib') not in sys.path:
    sys.path.insert(1, str(ROOT / 'lib'))
from performer import staging as ST


def run_rig(run):
    """The rig this run was solved with: PIANOMOTION_RIG, the cache, or the file beside the run (its report names it)."""
    if os.environ.get('PIANOMOTION_RIG'):
        return Path(os.environ['PIANOMOTION_RIG'])
    report = run / 'report.json'
    name = json.loads(report.read_text(encoding='utf-8')).get('rig', 'rig_unscaled.json') if report.exists() else 'rig.json'
    for candidate in (ROOT / 'performer' / 'rig_cache' / name, run.parent / name):
        if candidate.is_file():
            return candidate
    return ROOT / 'performer' / 'rig_cache' / name


def curves(ob):
    ad = ob.animation_data
    if not ad or not ad.action:
        return []
    slot = getattr(ad, 'action_slot', None)
    out = []
    for layer in ad.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if slot is None or getattr(bag, 'slot', None) == slot:
                    out += list(bag.fcurves)
    return out


def main(argv=None):
    argv = sys.argv if argv is None else argv
    run = Path(argv[argv.index('--') + 1])
    z = np.load(run / 'motion.npz')
    t = z['times']
    P = [int(p) for p in z['key_pitches']]
    with open(run_rig(run), encoding='utf-8') as f:
        rig = json.load(f)
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    frames = 1 + t * fps
    key_re = re.compile(r'^key_(2[1-9]|[3-9]\d|10[0-8])$')
    stale, mismatch = [], []
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or not key_re.match(ob.name):
            continue
        p = int(ob.name[4:])
        fz = [fc for fc in curves(ob) if fc.data_path == 'delta_location' and fc.array_index == 2]
        vals = np.array([fz[0].evaluate(f) for f in frames]) if fz else np.zeros(len(frames))
        if p in P:
            want = -z['key_depth'][:, P.index(p)] / rig['key_depth_gain'][str(p)]
            err = np.abs(vals - want)
            if err.max() > 1e-5:
                mismatch.append((p, float(err.max()), int((err > 1e-5).sum())))
        else:
            moving = np.abs(vals) > 1e-6
            if moving.any():
                stale.append((p, ob.animation_data.action.name, int(moving.sum()),
                              round(float(t[moving][0]), 2), round(float(np.abs(vals).max()) * 1000, 2)))
    print('AUDIT', run.name, 'keys in run', len(P),
          'stale keys (not played, still animated):', len(stale),
          'keys not matching data:', len(mismatch))
    for s in stale:
        print('STALE key', s[0], 'action', s[1], 'frames moving', s[2],
              'first at s', s[3], 'max delta (scene units x1000)', s[4])
    for m in mismatch[:10]:
        print('MISMATCH key', m)

    mine = set()
    for h in 'LR':
        hb = rig['hands'][h]['bones']
        mine |= {hb[r] for r in ('upper', 'elbow', 'wrist', 'twist') if hb.get(r)}
        if hb.get('upper_twist'):
            mine.add(hb['upper_twist'])
        for d, f in rig['hands'][h]['fingers'].items():
            mine |= set(f['names'])
    if rig.get('torso'):
        mine.add(rig['torso']['bone'])
        for b in rig['torso'].get('spine', []):
            mine.add(b['bone'])
        if 'neck' in rig['torso']:
            mine.add(rig['torso']['neck']['bone'])
        if rig['torso'].get('slide_bone'):
            mine.add(rig['torso']['slide_bone'])
        mine.add('腰')
        for s in rig['torso'].get('shoulders', {}).values():
            mine.add(s['bone'])
    if rig.get('eyes'):
        for k in ('head', 'L', 'R'):
            if rig['eyes'].get(k):
                mine.add(rig['eyes'][k]['bone'])

    # The damper pedal: the piano pedal turns in world space (quaternion) with the depth curve, the right leg
    # follows via quaternion curves with zero ankle detachment, and the piano pedal's 'damper' state switches
    # exactly at the source pedal events (what a sound engine reads).
    pedal = []
    if 'damper' in z.files:
        mine.update(ST.LEGS['R'])
        if 'slide' in z.files and float(np.abs(z['slide']).max()) > 1e-4:
            mine.update(ST.LEGS['L'])
        damper_ob = ST.damper_object()
        if damper_ob is None:
            pedal.append(f'missing damper pedal object {ST.PIANO_DAMPER}')
        else:
            q_curves = [fc for fc in curves(damper_ob) if fc.data_path == 'rotation_quaternion']
            if len(q_curves) != 4:
                pedal.append(f'{len(q_curves)} damper quaternion curves (want 4)')
            elif len(z['damper_intervals']):
                vals = np.array([[fc.evaluate(f) for fc in sorted(q_curves, key=lambda c: c.array_index)] for f in frames])
                if float(np.abs(vals - vals[0]).max()) < 1e-4:
                    pedal.append('damper pedal quaternion never moves despite pedal intervals')
            state = [fc for fc in curves(damper_ob) if fc.data_path == '["damper"]']
            events = sorted([(b, 1.) for b, e in z['damper_intervals']]
                            + [(e, 0.) for b, e in z['damper_intervals'] if np.isfinite(e)])
            if not state:
                pedal.append('no damper state on the piano pedal')
            else:
                for sec, value in events:
                    f = 1 + sec * fps
                    if abs(state[0].evaluate(f + .01) - value) > 1e-6 or (f > 1.02 and abs(state[0].evaluate(f - .01) - (1 - value)) > 1e-6):
                        pedal.append(f'damper state wrong at {sec:.3f} s')
                        break
        arm_ob = next((o for o in bpy.data.objects if o.type == 'ARMATURE' and '左手首' in o.pose.bones and '右手首' in o.pose.bones), None)
        if arm_ob is None:
            arm_ob = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
        for bname in ST.LEGS['R']:
            q_b = [fc for fc in curves(arm_ob) if fc.data_path == f'pose.bones["{bname}"].rotation_quaternion'] if arm_ob else []
            if len(q_b) != 4:
                pedal.append(f'{bname}: {len(q_b)} quaternion curves (want 4)')
        loc_foot = [fc for fc in curves(arm_ob) if fc.data_path == f'pose.bones["{ST.FOOT_TARGET}"].location'] if arm_ob else []
        if loc_foot:
            pedal.append(f'{ST.FOOT_TARGET} has {len(loc_foot)} location curves (want 0: no ankle detachment)')
        print('PEDAL intervals', len(z['damper_intervals']), 'problems:', len(pedal))
        for p in pedal:
            print('PEDAL problem', p)

    damper_name = ST.damper_object().name if ST.damper_object() is not None else ST.PIANO_DAMPER
    others = []
    for ob in bpy.data.objects:
        if (ob.type == 'MESH' and key_re.match(ob.name)) or ('damper' in z.files and ob.name == damper_name):
            continue
        fcs = curves(ob)
        if not fcs:
            continue
        paths = {fc.data_path for fc in fcs}
        bones = {fc.data_path.split('"')[1] for fc in fcs if fc.data_path.startswith('pose.bones[')}
        stale_b = sorted(b for b in bones if b not in mine)
        obj_level = sorted(p for p in paths if not p.startswith('pose.bones['))
        if stale_b or obj_level:
            others.append((ob.name, ob.animation_data.action.name, len(stale_b), stale_b[:8], obj_level[:5]))
    print('OTHER animated objects / bones not written by this run:', len(others))
    for o in others:
        print('OTHER', o)

    # Scene settings inherited from the base scene: none of them is trusted (its 'play every frame' made sound seem early).
    scene, problems = bpy.context.scene, []
    if scene.sync_mode != 'AUDIO_SYNC':
        problems.append(f'playback sync {scene.sync_mode} (sound runs ahead of a slow viewport; want AUDIO_SYNC)')
    if scene.frame_end < frames[-1]:
        problems.append(f'scene ends at frame {scene.frame_end}, motion at {frames[-1]:.0f}')
    ed = scene.sequence_editor
    sounds = [s for s in ((ed.strips_all if hasattr(ed, 'strips_all') else ed.sequences_all) if ed else []) if s.type == 'SOUND']
    if len(sounds) != 1:
        problems.append(f'{len(sounds)} sound strips (want the run preview only)')
    for s in sounds:
        s_start = s.left_handle if hasattr(s, 'left_handle') else s.frame_final_start
        s_offset = s.left_handle_offset if hasattr(s, 'left_handle_offset') else s.frame_offset_start
        if s_start != 1 or s_offset != 0:
            problems.append(f'sound starts at frame {s_start} (offset {s_offset}), motion t=0 is frame 1')
        if not s.sound.packed_file:
            problems.append('sound not packed')
        wav = run / 'preview.wav'
        if wav.exists() and s.sound.packed_file and s.sound.packed_file.size != wav.stat().st_size:
            problems.append(f'packed sound ({s.sound.packed_file.size} B) is not this run preview.wav ({wav.stat().st_size} B)')
    print('SCENE fps', fps, 'sync', scene.sync_mode, 'frames', scene.frame_start, scene.frame_end, 'problems:', len(problems))
    for p in problems:
        print('SCENE problem', p)


if __name__ == '__main__':
    main()
