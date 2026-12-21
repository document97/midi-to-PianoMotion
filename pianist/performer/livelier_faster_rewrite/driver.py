"""Coupled 26-DOF spacetime hand & arm pipeline orchestrator (`--hand-engine v2`):
  - Stage 1: Rig-calibrated 6-DOF pair table (`reach_v2`) + parallel fingering search (`plan_parallel`)
             or cached `--plan-cache`, with strict damper-aware audio-visual release clamping.
  - Stage 2: Macro 30 Hz adaptive C2 B-spline + Schur-ALM wrist warm-start (`spacetime_core`)
             + collision-free intro/outro lap-contact handoffs.
  - Stage 3: Calm torso (`torso.py`) + decoupled smooth elbow swing (`elbows.solve(..., decoupled_smooth=True)`)
             or cached `--torso-cache`.
  - Stage 4: 60 Hz full-coupled 26-DOF block-banded spacetime LM (`coupled26.py`) with 3D intra-hand
             and bimanual capsule clearance, Coulomb key-contact static friction, and a second closed-loop
             torso/elbow co-adaptation round.
  - Stage 5: Singularity-free `arm.pose` bake + algebraically exact `smooth_forearm_twist_sequence`
             + gaze/blink (`eyes.py`) + damper intervals + synchronized `preview.wav`.
  - Supports arbitrary `[--start, --end]` time-window slicing with +-3.5 s boundary context.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time
import numpy as np

from midi_input.damper_open_tail import DamperClock
from planner.audio import render
from planner.fidelity import compare
from planner.parallel import plan_parallel
from planner.problem import PIECE_FILES, build, load_raw, plan_notes, register_report
from planner.search import Weights
from planner.validate import validate

from .. import elbows, elbows_fast, elbows_render_fast
from ..anchors import NoteMotion, note_motions
from ..arm import (
    LAP_PITCH,
    PALM_PITCH,
    smooth_forearm_twist_sequence,
)
from ..checks import Heightfield
from ..contacts import HandCapsules
from ..kinematics import DIGITS, FLOAT, Rig
from ..lap_contact import (
    place as lap_place,
    pitch as lap_pitch_of,
    shape as lap_shape,
    thigh_slope_deg as lap_slope_of,
    tip_max_y as lap_tip_y_of,
)
from ..motion import (
    LAP_FINGERS,
    OUTRO_CURL,
    OUTRO_HOLD,
    OUTRO_START_GAP,
    OUTRO_T,
    OUTRO_WAIT,
)
from ..nb_pool import get_outer_pool
from ..pedal import damper_depth, damper_intervals, pedal_union
from ..pose import RELAXED
from ..posture import natural_orientation
from ..reach_flick import detect_quick_reaches, torso_flick_events
from ..regions import performer_solvers
from ..torso import LEAN_GAIN, LEAN_NEAR, Torso, bimanual_span_limit, reach_window

from .geometry import V2HandGeometry
from .reach_v2 import load_or_compute_v2
from .schedule import _build_hand_schedule, build_key_depths_128, clean_hand_notes
from .spacetime_core import solve_hand_spacetime_alm


from .intro_outro import (
    INTRO_LEAVE_LEAD_S,
    V2WristPath,
    _build_intro_outro_skeleton,
    _quintic,
    _solve_min_snap_1d,
    _splice_intro_outro,
    _v2_to_v1order,
)


def _notes_from_cached_rows(rows, timeline=None):
    """Reconstruct `{id: NoteMotion}` directly from cached `plan.json` rows in < 5 ms."""
    d_clock = DamperClock(timeline) if timeline is not None else None
    raw_by_id = {int(n['id']): n for n in timeline['notes']} if timeline is not None else {}
    out = {}
    for idx, r in enumerate(rows):
        rel = float(r.get('key_release', r['physical_release']))
        snd = float(r['physical_release'])
        nm = NoteMotion(
            id=int(r['id']),
            index=int(r.get('index', idx)),
            hand=str(r['hand']),
            digit=int(r['finger']),
            pitch=int(r['pitch']),
            velocity=int(r.get('velocity', 72)),
            touch=float(r['touch']),
            onset=float(r['start']),
            release=rel,
            earliest_release=float(r.get('earliest_equivalent_release', rel)),
            pedal_release=float(r.get('pedal_release', rel)),
            group=int(r.get('group', 0)),
            sound_release=snd,
        )
        end_v = float(r.get('end', rel))
        # Audio-visual honesty invariant: a finger NEVER holds a key visually after its string stops sounding!
        if d_clock is not None and nm.id in raw_by_id and snd < end_v - 1e-9:
            cl = d_clock.damping_time(raw_by_id[nm.id]['channel'], snd)
            snd_end = d_clock.source_end if cl is None else float(cl)
            end_v = min(end_v, max(snd, snd_end))
        nm.score_end = end_v
        out[nm.id] = nm
    return out



def _clip_damper_intervals(intervals, origin_s, end_s):
    """Clip full-piece damper intervals strictly to `[origin_s, end_s]` and shift to start at 0."""
    out = []
    for b, e in np.asarray(intervals, dtype=np.float64).reshape(-1, 2):
        if e <= origin_s + 1e-6 or b >= end_s - 1e-6:
            continue
        b_c = max(float(b), origin_s) - origin_s
        e_c = (min(float(e), end_s) - origin_s) if np.isfinite(e) else (end_s - origin_s)
        if e_c > b_c + 1e-6:
            out.append((b_c, e_c))
    return np.array(out, dtype=np.float64).reshape(-1, 2) if out else np.zeros((0, 2), dtype=np.float64)


def run_v2(args, rig_override=None):
    """Run the coupled 26-DOF spacetime hand pipeline with optional `[--start, --end]` slicing."""
    from ..pipeline import (
        FRAME_RATE,
        INTRO_SECONDS,
        LAP_CONTACT,
        LAP_SLIDE_FADE,
        LAP_SLIDE_FOLLOW,
        LOWEST_KEY,
        REST_OFFSET,
        REST_YAW,
        RIG as DEFAULT_RIG,
        TAIL_SECONDS,
        TORSO_HOLD_STEP,
        _build_intro_pitch,
        _mark,
        _pick_time,
        brushed_keys,
        crossings,
        finger_bodies,
        riding_sideways,
        score_hands,
        sideways,
        smoothness,
    )
    RIG = Path(rig_override) if rig_override is not None else DEFAULT_RIG

    started = time.perf_counter()
    stages = {}
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or 4

    inputs_dir = Path(args.inputs).resolve()
    inputs = {k: str(inputs_dir / f'{k}.json') for k in PIECE_FILES}
    inputs['rig_path'] = str(RIG)
    rig = Rig(RIG)
    solvers = performer_solvers(rig)
    geoms = {h: V2HandGeometry(rig, h) for h in 'LR'}
    sp_l = float(geoms['L'].max_pair_span[0, 4]) * 1000.0
    sp_r = float(geoms['R'].max_pair_span[0, 4]) * 1000.0
    mode_sp = "unrolled 2-note block octaves" if min(sp_l, sp_r) >= 141.0 else "petite-hand graceful auto-roll on over-span 2+/3+/4+ octaves"
    print(f'[rig-span] d5-d1 nominal span L={sp_l:.1f}mm R={sp_r:.1f}mm (octave=164.5mm) -> {mode_sp}', flush=True)

    slice_start = getattr(args, 'start', None)
    slice_end = getattr(args, 'end', None)
    plan_cache_path = getattr(args, 'plan_cache', None)
    torso_cache_path = getattr(args, 'torso_cache', None)
    no_checks = bool(getattr(args, 'no_checks', False))
    no_fidelity = bool(getattr(args, 'no_fidelity', False))

    # Stage 1: Load raw piece + pair table + fingering search (or --plan-cache)
    t0 = time.perf_counter()
    table, _, strain, envelopes, radii = load_or_compute_v2(RIG)
    inputs['envelopes_data'] = envelopes
    inputs['radii_data'] = radii
    raw = load_raw(inputs)
    piece_dur = float(raw['timeline']['duration'])
    first_all = min(float(n['start']) for n in raw['timeline']['notes'])
    _mark('pair_table', t0, stages)

    t0 = time.perf_counter()
    problems = []
    score = None
    if plan_cache_path and Path(plan_cache_path).exists():
        cached = json.loads(Path(plan_cache_path).read_text(encoding='utf-8'))
        rows = cached['notes']
        notes_all = _notes_from_cached_rows(rows, timeline=raw['timeline'])
        print(f'[plan-cache] loaded {len(rows)} notes from {plan_cache_path} in {time.perf_counter() - t0:.2f}s', flush=True)
    else:
        rest_x = {h: float(rig.neutral_wrist[h][0]) for h in 'LR'}
        reach_x = {h: reach_window(s, rig.data.get('torso'), RELAXED) for h, s in solvers.items()}
        bi_span_max = bimanual_span_limit(solvers, rig.data.get('torso'))
        arm_len_min = min(float(solvers[h].arm.l1 + solvers[h].arm.l2) for h in 'LR')
        plan_weights = Weights(
            lift_pedalled=True,
            key_finger_change=1.8,
            shortening=0.55,
            finger_crossing=3.2,
            score_hand_mismatch=4.0,
            omission=10.0,
            **({} if args.finger_spacing is None else dict(finger_spacing=args.finger_spacing)),
            **({} if args.lift_speed is None else dict(lift_speed=args.lift_speed)),
        )
        # If slicing with --end, extend planning horizon by +3.5 s post-roll so boundary fingering stays exact
        plan_end = None if slice_end is None else min(piece_dur, float(slice_end) + 3.5)
        beam_w = max(args.beam, 64)
        planned = plan_parallel(
            build, (inputs, plan_end),
            dict(
                beam_width=beam_w, finger_options=5, outer_voice_bonus=1.5,
                pair_table=table, pair_strain=strain,
                rest_x=rest_x, reach_x=reach_x, bimanual_span_max=bi_span_max, arm_len=arm_len_min,
                hand_split=getattr(args, 'hand_split', 'soft'),
                allow_crossing=not getattr(args, 'no_crossing', False),
                weights=plan_weights,
            ),
            workers=workers,
        )
        planner, score = planned['planner'], planned['planner'].score
        rows = plan_notes(planned['state'], score)
        problems = validate(rows, score, raw['keyboard'], raw['envelopes'], raw['radii'],
                            planner.w.hard_speed, allow_crossing=planner.allow_crossing)
        notes_all = note_motions(rows, score)
        row_end_by_id = {int(r['id']): float(r['end']) for r in rows}
        for nid, nm in notes_all.items():
            nm.sound_release = nm.release
            # Audio-visual honesty invariant: a finger may hold up to written score duration only while
            # the string is actually still sounding (damper pedal down), never past actual audio cutoff.
            snd_end = float(score.sound_end(nm.index, nm.sound_release))
            nm.score_end = min(float(row_end_by_id.get(nid, nm.release)), max(float(nm.sound_release), snd_end))
        print(f'[planning] notes={len(rows)}/{len(score.notes)} problems={len(problems)}', flush=True)
    _mark('planning', t0, stages)

    # Determine exact output window [out_t0, out_t1] vs buffered solve window [solve_t0, solve_t1]
    has_intro = (slice_start is None or float(slice_start) <= 1e-6)
    has_outro = (slice_end is None or float(slice_end) >= piece_dur - 1e-3)
    music_end_all = max([max(float(n.release), float(n.score_end or n.release)) for n in notes_all.values()] + [0.0])

    if has_intro:
        intro = max(0.0, INTRO_SECONDS - first_all)
        out_t0 = -intro
        # Allow negative pre-roll before first_all (e.g. -0.90s when first_all=0.0) so 60Hz banded
        # fingers smoothly poise and anticipate Bar 1 BEFORE t=first_all -> zero seam jump!
        solve_t0 = first_all - 0.90
    else:
        intro = 0.0
        out_t0 = float(slice_start)
        solve_t0 = max(0.0, out_t0 - 3.5)

    if has_outro:
        duration = max(piece_dur + TAIL_SECONDS, music_end_all + 0.12 + OUTRO_T + 0.15)
        out_t1 = duration
        solve_t1 = min(duration, music_end_all + 0.40)
    else:
        out_t1 = float(slice_end)
        duration = out_t1
        solve_t1 = min(piece_dur + 0.5, out_t1 + 3.5)

    # Filter notes overlapping the buffered solve window (preserving held notes crossing solve_t0!)
    notes = {
        nid: nm for nid, nm in notes_all.items()
        if nm.release >= solve_t0 - 0.5 and nm.touch <= solve_t1 + 0.5
    }
    hand_notes = {h: {k: n for k, n in notes.items() if n.hand == h} for h in 'LR'}
    # Keep full-score per-hand intervals so 3-tier idle hand knows true silence duration across slice boundaries!
    all_hand_intervals = {
        h: sorted([(float(n.touch), float(n.release)) for n in notes_all.values() if n.hand == h])
        for h in 'LR'
    }

    # Upstream pure-MIDI MusicalIntent computed ONCE on the full score (slice-invariant!)
    score_pedal_full = pedal_union(damper_intervals(raw['timeline']), [])
    from ..musical_intent import analyze_musical_intent
    musical_intent = analyze_musical_intent(notes_all, pedal_intervals=score_pedal_full)
    print(
        f"[musical-intent] temperament={musical_intent.temperament} "
        f"phrases={musical_intent.summary.get('phrases')} "
        f"slow_blinks={musical_intent.summary.get('slow_blinks')} "
        f"v=[{musical_intent.v_lo:.0f},{musical_intent.v_hi:.0f}]",
        flush=True,
    )

    # Output 60Hz grid & buffered 30Hz/60Hz solve grids
    dt60 = 1.0 / FRAME_RATE
    times_out = np.arange(out_t0, out_t1, dt60, dtype=np.float64)
    n_out = len(times_out)
    # Ensure solve_t0 <= out_t0 (when mid-piece) and solve_t1 >= out_t1 (when mid-piece)
    s_t0 = min(solve_t0, out_t0) if not has_intro else solve_t0
    s_t1 = max(solve_t1, out_t1 + 0.05) if not has_outro else max(solve_t1, music_end_all + 0.35)
    times_solve30 = np.arange(s_t0, s_t1 + 1e-6, 1.0 / 30.0, dtype=np.float64)
    times_solve60 = np.arange(s_t0, s_t1 + 1e-6, dt60, dtype=np.float64)

    # Stage 2: Lap-contact geometry + coarse 30 Hz wrists (for initial torso & elbows)
    t0 = time.perf_counter()
    rest = {}
    for h in 'LR':
        w_lap = np.array(rig.data['hands'][h]['lap'], dtype=float) + REST_OFFSET
        ori = np.array(natural_orientation(solvers[h], w_lap, solvers[h].arm.pre_upper_world[:3, 3], keys=False), dtype=float)
        ori[0] += REST_YAW * (1.0 if h == 'R' else -1.0)
        rest[h] = np.r_[w_lap, ori]
    lap_pitch = {h: LAP_PITCH for h in 'LR'}
    lap_slope_rise = {h: 0.0 for h in 'LR'}
    draw_back_min = {h: 0.0 for h in 'LR'}
    outro_clear_min = {h: 0.0 for h in 'LR'}
    pc_bed = rig.data.get('piano_clearance') or {}
    if not pc_bed:
        pc_path = Path(RIG).with_name('piano_clearance.json')
        if pc_path.exists():
            pc_bed = json.loads(pc_path.read_text(encoding='utf-8'))
    bed_front_y = pc_bed.get('front_y')
    bed_bottom_z = pc_bed.get('bottom_z')
    lap_f_dict = {h: (lap_shape(h, rig) if LAP_CONTACT else {d: LAP_FINGERS[d] for d in DIGITS}) for h in 'LR'}
    lap_f_arr = {h: np.array([lap_f_dict[h][d] for d in DIGITS], dtype=np.float64) for h in 'LR'}
    if LAP_CONTACT:
        for h in 'LR':
            lap_place(rest, h, rig)
            lap_pitch[h] = float(lap_pitch_of(h, rig))
            s_deg = float(lap_slope_of(h, rig, default=0.0))
            lap_slope_rise[h] = max(0.0, -math.tan(math.radians(s_deg)))
            tip_y = lap_tip_y_of(h, rig)
            if tip_y is not None and bed_front_y is not None:
                draw_back_min[h] = max(0.0, float(tip_y) - (float(bed_front_y) - 0.015))
                curled = {}
                for d in DIGITS:
                    lo_r = rig.fingers[h][d].lower.copy()
                    lo_r[2:] = np.minimum(lo_r[2:], 0.0)
                    curled[d] = np.clip(np.asarray(lap_f_dict[h][d], float) + OUTRO_CURL[d], lo_r, rig.fingers[h][d].upper)
                mid_p = 0.5 * lap_pitch[h]
                palm_m = rig.arms[h].arm_inverse @ solvers[h].palm(rest[h][:3], rest[h][3], rest[h][4], mid_p)
                pts_m = np.concatenate([rig.clearance_points(h, d, palm_m, curled) for d in DIGITS])
                curled_tip_y = float(pts_m[:, 1].max())
                outro_clear_min[h] = min(draw_back_min[h], max(0.0, curled_tip_y - (float(bed_front_y) - 0.018)))

    lap_pose6 = {
        h: np.array([rest[h][0], rest[h][1], rest[h][2], rest[h][3], lap_pitch[h], rest[h][4]], dtype=np.float64)
        for h in 'LR'
    }

    # Detect two-tier quick outer reaches ("轻挑") once for coordinated wrist, finger, elbow & torso assist
    quick_reaches = detect_quick_reaches(notes, solvers, rig)
    flick_torso = torso_flick_events(quick_reaches)

    # Clean note schedules & combined 128-key depth arrays (using rig-measured max pairwise spans)
    cleaned = {
        h: clean_hand_notes(hand_notes[h], geoms[h].packed['keys_raw'], h, max_pair_span=geoms[h].max_pair_span)
        for h in 'LR'
    }
    kd128_30 = build_key_depths_128(times_solve30, cleaned)
    kd128_60 = build_key_depths_128(times_solve60, cleaned)
    if (not hasattr(rig, '_v2_heightfield')) and rig.data.get('key_meshes'):
        rig._v2_heightfield = Heightfield(rig.data['key_meshes'])

    # Pass-1 coarse spacetime ALM: R & L run concurrently on the outer pool while their inner
    # 5-digit Phase-A loops share the deadlock-free leaf pool in `performer.nb_pool`.
    def _solve_p1_hand(h):
        return solve_hand_spacetime_alm(
            rig, geoms[h], h, cleaned[h], kd128_30, kd128_60,
            times_solve30, times_solve60,
            lap_pose6=lap_pose6[h], lap_f=lap_f_arr[h],
            other_wrist_30=None,
            all_hand_intervals=all_hand_intervals[h],
            coarse_only=True,
            bed_front_y=bed_front_y, bed_bottom_z=bed_bottom_z, draw_back_min=draw_back_min[h],
            quick_reaches=quick_reaches[h], musical_intent=musical_intent,
            other_cleaned=cleaned['L' if h == 'R' else 'R'],
        )

    _p1_ex = get_outer_pool()
    _f_R = _p1_ex.submit(_solve_p1_hand, 'R')
    _f_L = _p1_ex.submit(_solve_p1_hand, 'L')
    p1_res = {'R': _f_R.result(), 'L': _f_L.result()}

    torso = None  # bound before the skeleton helper reads it; the first (coarse) pass runs unguarded

    # Helper to construct intro/outro skeletons from either coarse wrists or final converged hands
    def _build_skels_from(res_dict, with_outro_grav=False):
        out_skels = {'L': None, 'R': None}
        if not (has_intro or has_outro):
            return out_skels
        ends = {h: max((float(n['release']) for n in cleaned[h]), default=None) for h in 'LR'}
        live = [h for h in 'LR' if ends[h] is not None]
        outro_starts, outro_variants = {}, {}
        if live and has_outro:
            together = len(live) == 2 and abs(ends['L'] - ends['R']) <= OUTRO_WAIT
            if together:
                late = max(live, key=lambda h: ends[h])
                early = 'L' if late == 'R' else 'R'
                outro_starts[late] = ends[late] + 0.09
                outro_starts[early] = max(ends[early] + 0.01, outro_starts[late] - OUTRO_START_GAP)
            else:
                for h in live:
                    outro_starts[h] = ends[h] + 0.04
            for h in live:
                outro_variants[h] = 1.0 if h == 'R' else -1.0
        intro_leave_path = max(1.2 - intro, first_all - INTRO_LEAVE_LEAD_S)
        intro_land_path = first_all
        both_early = (
            bool(hand_notes['L']) and bool(cleaned['L']) and bool(hand_notes['R']) and bool(cleaned['R'])
            and float(cleaned['L'][0]['touch']) <= first_all + 0.05
            and float(cleaned['R'][0]['touch']) <= first_all + 0.05
        )
        for h in 'LR':
            if not hand_notes[h] or not cleaned[h]:
                continue
            own = float(cleaned[h][0]['touch'])
            if own <= first_all + 0.05:
                # Subtle 85 ms organic R-lead asymmetry when both hands rise together (zero robotic twin-mirror)
                lv = intro_leave_path + (0.085 if (both_early and h == 'L') else 0.0)
                ld, quiet = intro_land_path, False
            else:
                lv, ld, quiet = max(-intro + 0.20, own - 2.35), own, True
            i_first = min(max(int(np.searchsorted(times_solve60, own)), 0), len(times_solve60) - 1)
            i_last = min(max(int(np.searchsorted(times_solve60, ends[h])), 0), len(times_solve60) - 1)
            w_s_v1 = _v2_to_v1order(res_dict[h]['W60'][i_first : i_first + 1])[0]
            w_e_v1 = _v2_to_v1order(res_dict[h]['W60'][i_last : i_last + 1])[0]
            q_end_d = ({d: res_dict[h]['Q60'][i_last, d - 1].copy() for d in DIGITS} if with_outro_grav else None)
            shoulder_at = None
            if torso is not None and callable(getattr(torso, 'eval_kin_batch', None)):
                def shoulder_at(_ts, _h=h, _torso=torso):
                    _sL, _sR, _ = _torso.eval_kin_batch(np.asarray(_ts, dtype=np.float64), need_pre=False, need_trunk=False)
                    return np.array(_sL if _h == 'L' else _sR, dtype=np.float64, copy=True)
            out_skels[h] = _build_intro_outro_skeleton(
                h, hand_notes[h], w_s_v1, w_e_v1, rest[h], duration, intro,
                lv, ld, quiet, outro_starts.get(h), outro_variants.get(h, 0.0),
                draw_back_min[h], lap_slope_rise[h], bed_bottom_z, outro_clear_min[h],
                lap_pitch[h], lap_f_dict[h], rig, _build_intro_pitch,
                q_end_dict=q_end_d, bed_front_y=bed_front_y, white_top_z=float(geoms[h].white_top_z),
                times_solve60=times_solve60, w6_solve60=res_dict[h]['W60'], q_solve60=res_dict[h]['Q60'],
                geom=geoms[h], shoulder_at=shoulder_at, t_last=ends[h],
            )
        return out_skels

    skels = _build_skels_from(p1_res, with_outro_grav=False)

    paths_p1 = {}
    for h in 'LR':
        w_tmp, _, _, _ = _splice_intro_outro(
            times_out, times_solve60, p1_res[h]['W60'], p1_res[h]['Q60'],
            skels[h], rest[h], lap_pitch[h], lap_f_arr[h], has_intro, has_outro,
        )
        ta = skels[h]['trip_attrs'] if skels[h] is not None else None
        paths_p1[h] = V2WristPath(times_out, _v2_to_v1order(w_tmp), ta)
    _mark('macro_wrist_and_io', t0, stages)

    # Stage 3: Calm torso + decoupled smooth elbows (or --torso-cache)
    t0 = time.perf_counter()
    torso = None
    elbow_swing = None
    elbow_swing_slopes = None
    elbows_report = {}
    torso_cached = None

    def _build_torso_from_paths(paths_in):
        reference = {h: np.array(m) for h, m in rig.data['torso']['reference'].items()}
        torso_rows, reach_rows, torso_events = [], {'L': [], 'R': []}, []
        for nm in notes.values():
            wv = np.asarray(paths_in[nm.hand](nm.onset)[:3], float)
            delta = wv[0] - reference[nm.hand][0, 3]
            weight = (nm.velocity / 127.0) ** 0.6
            lean = math.copysign(LEAN_GAIN * max(0.0, abs(delta) - LEAN_NEAR), delta)
            arm = rig.arms[nm.hand]
            reach = np.linalg.norm(wv - reference[nm.hand][:3, 3]) / (arm.l1 + arm.l2)
            torso_rows.append((nm.onset, lean, weight))
            reach_rows[nm.hand].append((nm.onset, reach, weight))
            torso_events.append((float(nm.onset), float(nm.release), float(nm.velocity),
                                 -1.0 if nm.hand == 'L' else 1.0, float(wv[0]), float(reach)))
            for t_h in np.arange(nm.onset + TORSO_HOLD_STEP, nm.release, TORSO_HOLD_STEP):
                torso_rows.append((float(t_h), lean, weight))
                reach_rows[nm.hand].append((float(t_h), reach, weight))
        first_n = min((nm.onset for nm in notes.values()), default=0.0)
        last_n = max((nm.release for nm in notes.values()), default=duration)
        calm_still_flag = (os.environ.get('PIANOMOTION_CALM_STILL', '0').strip() == '1')
        t_obj = Torso(rig.data['torso'], rig.arms, calm_still=calm_still_flag)
        t_obj.set_notes(torso_rows, first_n, last_n, reach_rows, torso_events, flick_torso, musical_intent=musical_intent)
        if has_outro:
            _out_start = [getattr(paths_in[h], 'trip_outro', None) for h in 'LR']
            _out_land = [getattr(paths_in[h], 'trip_outro_land', None) for h in 'LR']
            if any(t is not None for t in _out_start) and any(t is not None for t in _out_land):
                t_obj.set_slide_return(max(t for t in _out_start if t is not None),
                                       max(t for t in _out_land if t is not None))
        return t_obj

    trunk_model = None
    if torso_cache_path and Path(torso_cache_path).exists():
        torso_cached = dict(np.load(torso_cache_path))
        print(f'[torso-cache] loaded from {torso_cache_path} in {time.perf_counter() - t0:.2f}s', flush=True)
        for h in 'LR':
            if f'{h}_elbow_t' in torso_cached and f'{h}_elbow_a' in torso_cached:
                if elbow_swing is None:
                    elbow_swing = {}
                elbow_swing[h] = dict(times=torso_cached[f'{h}_elbow_t'], angles=torso_cached[f'{h}_elbow_a'])
        if elbow_swing:
            elbow_swing_slopes = {h: elbows_render_fast.slopes(c['times'], c['angles'][:, None]) for h, c in elbow_swing.items()}
    elif rig.data.get('torso'):
        torso = _build_torso_from_paths(paths_p1)
        trunk_model = elbows.load(RIG)
        if trunk_model is not None:
            # Preview elbows on coarse wrists (skips wrist-ask; full elbows re-solve on converged hands)
            elbow_swing, elbows_report = elbows.solve(
                torso, paths_p1, out_t0, out_t1, rig, trunk_model,
                solvers=None, workers=workers, decoupled_smooth=True,
                quick_reaches=quick_reaches,
            )
            elbow_swing_slopes = {h: elbows_render_fast.slopes(c['times'], c['angles'][:, None]) for h, c in elbow_swing.items()}
    _mark('torso_and_elbows', t0, stages)

    # Stage 4: 60 Hz full-coupled 26-DOF spacetime LM + two-round closed-loop body co-adaptation
    t0 = time.perf_counter()
    from .coupled26 import hand_capsules_60hz

    def _eval_body_30(ref_res):
        sh_30, el_30 = {}, {}
        if torso is not None:
            sL_30, sR_30, _ = torso.eval_kin_batch(times_solve30, need_pre=False, need_trunk=False)
            sh_30['L'], sh_30['R'] = sL_30, sR_30
        else:
            for h in 'LR':
                arm_h = rig.arms[h]
                if torso_cached is not None and f'{h}_sh_t' in torso_cached:
                    t_sh = torso_cached[f'{h}_sh_t']
                    sh_arr = torso_cached[f'{h}_sh']
                    sh_30[h] = np.column_stack([np.interp(times_solve30, t_sh, sh_arr[:, c]) for c in range(3)])
                else:
                    sh_30[h] = np.broadcast_to(arm_h.pre_upper_world[:3, 3], (len(times_solve30), 3)).astype(np.float64).copy()
        for h in 'LR':
            arm_h = rig.arms[h]
            W_ref = ref_res[h]['W30']
            phi_30 = None
            if elbow_swing is not None and h in elbow_swing:
                c = elbow_swing[h]
                phi_30 = elbows_render_fast.eval_many(c['times'], c['angles'][:, None], times_solve30)
            el_arr, _ = elbows_fast.elbow_pos_batch(
                sh_30[h], W_ref[:, :3], phi_30, arm_h.l1, arm_h.l2, arm_h.side, wall=arm_h.wall,
            )
            el_30[h] = el_arr
        return sh_30, el_30

    def _spliced_other_capsules(h_other, res_h, skel_h):
        if has_intro or has_outro:
            w60_o, q60_o, _, _ = _splice_intro_outro(
                times_solve60, times_solve60, res_h['W60'], res_h['Q60'],
                skel_h, rest[h_other], lap_pitch[h_other], lap_f_arr[h_other], has_intro, has_outro,
            )
            w30_o = np.column_stack([np.interp(times_solve30, times_solve60, w60_o[:, c]) for c in range(6)])
        else:
            w60_o = res_h['W60']
            q60_o = res_h['Q60']
            w30_o = res_h['W30']
        j60_o, rad_o = hand_capsules_60hz(rig, solvers[h_other], geoms[h_other], h_other, w60_o, q60_o)
        return w30_o, w60_o, j60_o, rad_o

    shoulders_30, elbows_30 = _eval_body_30(p1_res)
    # Build each hand's 60 Hz timeline schedule ONCE (concurrently on outer pool) and reuse across all 5 coupled26 passes
    def _build_sched60_for(h):
        return _build_hand_schedule(
            geoms[h], cleaned[h], times_solve60, lap_pose6[h], lap_f_arr[h],
            all_hand_intervals=all_hand_intervals[h],
            bed_front_y=bed_front_y, draw_back_min=draw_back_min[h],
            quick_reaches=quick_reaches[h], musical_intent=musical_intent,
            other_cleaned=cleaned['L' if h == 'R' else 'R'],
        )
    _s_ex = get_outer_pool()
    _fs_R = _s_ex.submit(_build_sched60_for, 'R')
    _fs_L = _s_ex.submit(_build_sched60_for, 'L')
    sched60_cache = {'R': _fs_R.result(), 'L': _fs_L.result()}

    def _run_c26_pass(h, warm_res, other_h, other_res, other_skel, n_iters, is_polish):
        ow30, ow60, oj60, orad = _spliced_other_capsules(other_h, other_res, other_skel)
        return solve_hand_spacetime_alm(
            rig, geoms[h], h, cleaned[h], kd128_30, kd128_60,
            times_solve30, times_solve60,
            lap_pose6=lap_pose6[h], lap_f=lap_f_arr[h],
            shoulders_30=shoulders_30[h], elbows_30=elbows_30[h], other_wrist_30=ow30,
            all_hand_intervals=all_hand_intervals[h],
            bed_front_y=bed_front_y, bed_bottom_z=bed_bottom_z, draw_back_min=draw_back_min[h],
            solver=solvers[h], use_coupled26=True,
            other_W60=ow60, other_joints60=oj60, other_rad=orad,
            other_elbows_30=elbows_30[other_h],
            coupled_iters=n_iters, warm_W60=warm_res['W60'], warm_Q60=warm_res['Q60'],
            quick_reaches=quick_reaches[h], musical_intent=musical_intent,
            cached_sched60=sched60_cache[h], is_polish=is_polish,
            other_cleaned=cleaned[other_h],
        )

    p2_res = {}
    # Pass-2a Round 1: warm-started directly from converged Pass-1 30 Hz ALM (skips redundant 30 Hz rerun):
    #   R sees Pass-1 L capsules -> L sees Pass-2a R capsules -> R symmetry polish seeing Pass-2a L capsules!
    p2_res['R'] = _run_c26_pass('R', p1_res['R'], 'L', p1_res['L'], skels['L'], n_iters=14, is_polish=False)
    p2_res['L'] = _run_c26_pass('L', p1_res['L'], 'R', p2_res['R'], skels['R'], n_iters=14, is_polish=False)
    p2_res['R'] = _run_c26_pass('R', p2_res['R'], 'L', p2_res['L'], skels['L'], n_iters=8, is_polish=True)
    _mark('coupled26_solve', t0, stages)

    def _build_paths_from(res_dict, with_outro_grav=False):
        sk_d = _build_skels_from(res_dict, with_outro_grav=with_outro_grav)
        w6_d, q_d, lm_d, tw_d, ce_d, p_d = {}, {}, {}, {}, {}, {}
        for h in 'LR':
            w6_d[h], q_d[h], lm_d[h], tw_d[h] = _splice_intro_outro(
                times_out, times_solve60, res_dict[h]['W60'], res_dict[h]['Q60'],
                sk_d[h], rest[h], lap_pitch[h], lap_f_arr[h], has_intro, has_outro,
            )
            lb_interp = np.interp(times_out, times_solve60, res_dict[h]['lap_blend60'])
            lm_d[h] = lm_d[h] | (lb_interp > 0.95)
            tw_d[h] = tw_d[h] * (1.0 - lb_interp)
            ce_d[h] = np.interp(times_out, times_solve60, res_dict[h]['ce60'])
            ta = sk_d[h]['trip_attrs'] if sk_d[h] is not None else None
            p_d[h] = V2WristPath(times_out, _v2_to_v1order(w6_d[h]), ta)
        return sk_d, w6_d, q_d, lm_d, tw_d, ce_d, p_d

    # Closed-loop body co-adaptation: refresh torso & elbows on converged hands, then run a warm-started
    # 60 Hz 26-DOF body-sync polish followed by final elbow smoothing.
    if rig.data.get('torso') and torso is not None:
        t_cl = time.perf_counter()
        skels_2a, _, _, _, _, _, paths_2a = _build_paths_from(p2_res, with_outro_grav=False)
        torso = _build_torso_from_paths(paths_2a)
        if trunk_model is not None:
            elbow_swing, elbows_report = elbows.solve(
                torso, paths_2a, out_t0, out_t1, rig, trunk_model,
                solvers=None, workers=workers, decoupled_smooth=True,
                quick_reaches=quick_reaches,
            )
            elbow_swing_slopes = {h: elbows_render_fast.slopes(c['times'], c['angles'][:, None]) for h, c in elbow_swing.items()}
        shoulders_30, elbows_30 = _eval_body_30(p2_res)

        p2_res['R'] = _run_c26_pass('R', p2_res['R'], 'L', p2_res['L'], skels_2a['L'], n_iters=8, is_polish=True)
        p2_res['L'] = _run_c26_pass('L', p2_res['L'], 'R', p2_res['R'], skels_2a['R'], n_iters=8, is_polish=True)
        _mark('closed_loop_polish', t_cl, stages)

    # Rebuild final intro/outro skeletons directly from converged hand trajectories
    skels_p2, w6_out, q_out, lap_mask_out, thumb_tw_w, ce_out, paths_final = _build_paths_from(p2_res, with_outro_grav=True)

    if rig.data.get('torso') and torso is not None:
        t_el2 = time.perf_counter()
        torso = _build_torso_from_paths(paths_final)
        if trunk_model is not None:
            elbow_swing, elbows_report = elbows.solve(
                torso, paths_final, out_t0, out_t1, rig, trunk_model,
                solvers=solvers, workers=workers, decoupled_smooth=True,
                quick_reaches=quick_reaches,
            )
            elbow_swing_slopes = {h: elbows_render_fast.slopes(c['times'], c['angles'][:, None]) for h, c in elbow_swing.items()}
        _mark('final_elbows', t_el2, stages)

    # Stage 5: Bake `motion.npz` (singularity-free `arm.pose` + algebraically exact forearm twist smoothing)
    t0 = time.perf_counter()
    pitches_list = sorted({int(n.pitch) for n in notes.values()})
    p_to_col = {p: j for j, p in enumerate(pitches_list)}
    kd128_out = build_key_depths_128(times_out, cleaned)
    key_depth_out = np.zeros((n_out, len(pitches_list)), dtype=FLOAT)
    for p, col in p_to_col.items():
        key_depth_out[:, col] = kd128_out[:, p].astype(FLOAT)

    # Active pitch map on `times_out`
    active_pitch_out = {h: np.full((n_out, 5), -1, dtype=np.int32) for h in 'LR'}
    for h in 'LR':
        for n in cleaned[h]:
            di = n['finger'] - 1
            i0 = int(np.searchsorted(times_out, n['touch'], side='left'))
            i1 = int(np.searchsorted(times_out, n['release'], side='right'))
            active_pitch_out[h][max(0, i0) : min(n_out, i1), di] = n['pitch']

    n_spine = (len(rig.data['torso'].get('spine', [])) + (1 if 'neck' in rig.data['torso'] else 0)) if rig.data.get('torso') else 0
    frames = dict(
        times=times_out.astype(FLOAT),
        key_pitches=np.array(pitches_list, dtype=np.int32),
        key_depth=key_depth_out,
        torso=np.zeros((n_out, 4), dtype=FLOAT),
        spine=np.zeros((n_out, max(n_spine, 1), 4), dtype=FLOAT),
        slide=np.zeros((n_out, 3), dtype=FLOAT),
        hands_gap=np.full(n_out, np.inf, dtype=FLOAT),
        forearms_gap=np.full(n_out, np.inf, dtype=FLOAT),
    )
    for h in 'LR':
        frames[f'{h}_wrist'] = np.zeros((n_out, 5), dtype=FLOAT)
        frames[f'{h}_pitch'] = np.zeros(n_out, dtype=FLOAT)
        frames[f'{h}_values'] = np.zeros((n_out, 5, 4), dtype=FLOAT)
        frames[f'{h}_thumb_twist'] = np.zeros(n_out, dtype=FLOAT)
        frames[f'{h}_root_q'] = np.zeros((n_out, 5, 4), dtype=FLOAT)
        frames[f'{h}_child_euler'] = np.zeros((n_out, 5, 2, 3), dtype=FLOAT)
        frames[f'{h}_arm_q'] = np.zeros((n_out, 4, 4), dtype=FLOAT)
        if rig.arms[h].upper_twist_name is not None:
            frames[f'{h}_upper_twist_q'] = np.zeros((n_out, 4), dtype=FLOAT)
        frames[f'{h}_collar_q'] = np.zeros((n_out, 4), dtype=FLOAT)
        frames[f'{h}_arm_world'] = np.zeros((n_out, 2, 3), dtype=FLOAT)
        frames[f'{h}_palm_deg'] = np.zeros(n_out, dtype=FLOAT)
        frames[f'{h}_arm_ok'] = np.ones(n_out, dtype=bool)
        frames[f'{h}_contact_error'] = ce_out[h].astype(FLOAT)
        frames[f'{h}_penetration'] = np.zeros(n_out, dtype=FLOAT)
        frames[f'{h}_lap_penetration'] = np.zeros(n_out, dtype=FLOAT)
        frames[f'{h}_brush'] = np.zeros((n_out, 88), dtype=FLOAT)
        frames[f'{h}_riding'] = (active_pitch_out[h] >= 0)
        frames[f'{h}_finger_gap'] = np.zeros((n_out, 3), dtype=FLOAT)
        frames[f'{h}_finger_overlap'] = np.zeros((n_out, 4), dtype=FLOAT)
        frames[f'{h}_pointing'] = np.zeros((n_out, 5), dtype=FLOAT)
        frames[f'{h}_raised'] = np.zeros(n_out, dtype=FLOAT)

    # Cache torso pose arrays if running full piece (or read from --torso-cache!)
    pre_upper_out = {'L': np.zeros((n_out, 4, 4), dtype=FLOAT), 'R': np.zeros((n_out, 4, 4), dtype=FLOAT)}
    neck_world_out = None
    if torso is not None:
        spine_names = [b['bone'] for b in rig.data['torso'].get('spine', [])] + (
            [rig.data['torso']['neck']['bone']] if 'neck' in rig.data['torso'] else []
        )
        root_torso_bone = rig.data['torso']['bone']
        sq_b, pre_b, col_b, sl_b, neck_world_out = torso.pose_batch(times_out)
        frames['torso'][:] = sq_b[root_torso_bone]
        for k_sp, bname in enumerate(spine_names):
            frames['spine'][:, k_sp] = sq_b[bname]
        frames['slide'][:] = sl_b
        for h in 'LR':
            if h in col_b:
                frames[f'{h}_collar_q'][:] = col_b[h]
            pre_upper_out[h][:] = pre_b[h]
        # Auto-save reusable torso_elbows.npz for instant future slice iteration!
        te_save = dict(times=times_out, torso=frames['torso'], spine=frames['spine'], slide=frames['slide'])
        for h in 'LR':
            te_save[f'{h}_collar_q'] = frames[f'{h}_collar_q']
            te_save[f'{h}_pre'] = pre_upper_out[h]
            te_save[f'{h}_sh_t'] = times_out
            te_save[f'{h}_sh'] = pre_upper_out[h][:, :3, 3]
            if elbow_swing is not None and h in elbow_swing:
                te_save[f'{h}_elbow_t'] = elbow_swing[h]['times']
                te_save[f'{h}_elbow_a'] = elbow_swing[h]['angles']
        np.savez(out / 'torso_elbows.npz', **te_save)
    elif torso_cached is not None:
        tc_t = torso_cached['times']
        idx_map = np.clip(np.searchsorted(tc_t, times_out), 0, len(tc_t) - 1)
        frames['torso'][:] = torso_cached['torso'][idx_map]
        if torso_cached['spine'].shape[1] == frames['spine'].shape[1]:
            frames['spine'][:] = torso_cached['spine'][idx_map]
        frames['slide'][:] = torso_cached['slide'][idx_map]
        for h in 'LR':
            frames[f'{h}_collar_q'][:] = torso_cached[f'{h}_collar_q'][idx_map]
            pre_upper_out[h][:] = torso_cached[f'{h}_pre'][idx_map]
    else:
        for h in 'LR':
            pre_upper_out[h][:] = rig.arms[h].pre_upper_world

    hf = None if no_checks else (
        getattr(rig, '_v2_heightfield', None)
        or (Heightfield(rig.data['key_meshes']) if rig.data.get('key_meshes') else None)
    )
    capsules = {
        h: HandCapsules(rig, h, rig.arms[h].arm_inverse @ solvers[h].palm(rig.neutral_wrist[h], 0., 0.))
        for h in 'LR'
    }
    lap_ref = {}
    for h in 'LR':
        palm_lap = rig.arms[h].arm_inverse @ solvers[h].palm(rest[h][:3], rest[h][3], rest[h][4], lap_pitch[h])
        lap_ref[h] = {d: float(rig.clearance_points(h, d, palm_lap, lap_f_dict[h])[:, 2].min()) for d in DIGITS}

    from .bake_fast import bake_frames_fast
    bake_frames_fast(
        rig, geoms, solvers, frames, times_out,
        w6_out, q_out, lap_mask_out, thumb_tw_w, active_pitch_out, kd128_out,
        p_to_col, pre_upper_out, elbow_swing, skels_p2,
        has_intro, has_outro, no_checks, hf, capsules, lap_ref, LAP_SLIDE_FADE, LAP_SLIDE_FOLLOW,
    )

    # Exact algebraic forearm-twist unwrapping & low-pass smoothing (0.000mm world palm diff, zero sleeve jitter!)
    for h in 'LR':
        smooth_forearm_twist_sequence(rig.arms[h], frames[f'{h}_arm_q'], fps=FRAME_RATE, tau=0.090)

    # Stage 5.5: Eyes & head follow (when torso object exists; reuses precomputed neck_world_out!)
    eyes_report = None
    if rig.data.get('eyes') and torso is not None:
        from .. import eyes as eyes_mod
        t_eye = time.perf_counter()
        eye_out = eyes_mod.solve(
            frames['times'], frames, notes, paths_final, rig, torso,
            t_neck=neck_world_out, musical_intent=musical_intent,
        )
        if eye_out is not None:
            eyes_report = eye_out.pop('report', None)
            for k, arr in eye_out.items():
                frames[k] = arr
            print(f'[eyes] solved gaze & head follow ({time.perf_counter() - t_eye:.2f}s)', flush=True)

    # Save diagnostics.npz BEFORE brushed_keys/crossings/finger_bodies pop diagnostic arrays from `frames`!
    if not no_checks:
        diagnostics = {k: frames[k] for k in frames if k.endswith(
            ('_finger_gap', '_riding', '_finger_overlap', '_raised', '_pointing', 'hands_gap', 'forearms_gap')
        )}
        np.savez(out / 'diagnostics.npz', times=(times_out - out_t0).astype(FLOAT), **diagnostics)
    brushed = brushed_keys(frames, FRAME_RATE) if not no_checks else {}
    crossed = crossings(frames, FRAME_RATE) if not no_checks else {}
    ride_swing = riding_sideways(frames) if not no_checks else {}
    bodies = finger_bodies(frames, FRAME_RATE) if not no_checks else {}
    _mark('bake_frames', t0, stages)

    # Stage 6: Sliced damper, clock shift to Frame 1, motion.npz, plan.json, report.json, sliced preview.wav
    t0 = time.perf_counter()
    played = {nm.id for nm in notes.values()}
    source = [
        n for n in raw['timeline']['notes']
        if (has_intro or float(n['end']) >= out_t0 - 1e-6) and (has_outro or float(n['start']) <= out_t1 + 1e-6)
    ]
    source_ids = {n['id'] for n in source}
    played_in_slice = played & source_ids
    sounding = {nm.id: (nm.release if nm.sound_release is None else nm.sound_release) for nm in notes.values()}
    final_rows = [
        dict(r, physical_release=sounding[r['id']], key_release=notes[r['id']].release)
        for r in rows if r['id'] in notes
    ]
    shortened = []
    if score is not None:
        shortened = [(r, score.audible_shortening(r['index'], r['physical_release'])) for r in final_rows]
        shortened = [(r, s) for r, s in shortened if s > 1e-9]

    # Overlap FluidSynth preview.wav rendering asynchronously with motion.npz compression & fidelity compare!
    with ThreadPoolExecutor(max_workers=1) as _wav_ex:
        _wav_fut = _wav_ex.submit(
            render,
            raw['timeline'], sorted(notes_all.keys()), out / 'preview.wav',
            cut_releases={r['id']: r['physical_release'] for r, _ in shortened},
            lead=intro if has_intro else 0.0,
            start_s=0.0 if has_intro else out_t0,
            end_s=None if has_outro else out_t1,
        )

        frames['damper'] = damper_depth(score_pedal_full, times_out).astype(FLOAT)
        frames['damper_intervals'] = _clip_damper_intervals(score_pedal_full, out_t0, out_t1)
        frames['times'] = (times_out - out_t0).astype(FLOAT)
        save_fn = np.savez if no_checks else np.savez_compressed
        save_fn(
            out / 'motion.npz',
            fps_source=rig.fps, rate=FRAME_RATE,
            slice_start_s=float(0.0 if has_intro else out_t0),
            slice_end_s=float(out_t1),
            slice_origin_s=float(out_t0),
            **frames,
        )

        fidelity = None
        if not no_fidelity and has_intro and has_outro:
            try:
                fidelity, _ = compare(raw['timeline'], sorted(played), sounding, source_ids=[n['id'] for n in source])
            except FileNotFoundError:
                fidelity = None

        _wav_fut.result()

    report = dict(
        rig=RIG.name,
        hand_engine='coupled_spacetime',
        slice=dict(start_s=None if has_intro else out_t0, end_s=None if has_outro else out_t1, origin_s=out_t0),
        listening=dict(
            source_notes=len(source), played=len(played_in_slice), omitted=max(0, len(source) - len(played_in_slice)),
            omitted_ratio=max(0.0, 1.0 - len(played_in_slice) / max(len(source), 1)),
            registers=register_report(source, played_in_slice),
            audibly_shortened_notes=len(shortened), band_deficit_db=fidelity,
            plan_validation_problems=len(problems), score_hands=score_hands(source, final_rows),
        ),
        motion=dict(
            frames=n_out, rate=FRAME_RATE,
            knots_count={h: int(p2_res[h]['knots_count']) for h in 'LR'},
            brushed_keys=brushed,
            smoothness=smoothness(frames, FRAME_RATE),
            finger_sideways_at_press=sideways(frames, notes, FRAME_RATE, times_ref=times_out) if not no_checks else {},
            finger_crossings=crossed,
            riding_sideways=ride_swing,
            finger_bodies=bodies,
            contact_error_mm={h: dict(
                p50=round(float(np.percentile(frames[f'{h}_contact_error'], 50) * 1000), 2),
                p95=round(float(np.percentile(frames[f'{h}_contact_error'], 95) * 1000), 2),
                p99=round(float(np.percentile(frames[f'{h}_contact_error'], 99) * 1000), 2),
                max=round(float(frames[f'{h}_contact_error'].max() * 1000), 2),
            ) for h in 'LR'},
            penetration_frames_over_1mm={h: int((frames[f'{h}_penetration'] > 0.001).sum()) for h in 'LR'},
            penetration_frames_over_3mm={h: int((frames[f'{h}_penetration'] > 0.003).sum()) for h in 'LR'},
            worst_penetration_mm={h: round(float(frames[f'{h}_penetration'].max() * 1000), 2) for h in 'LR'},
            lap_penetration=dict(
                frames_over_1mm={h: int((frames[f'{h}_lap_penetration'] > 0.001).sum()) for h in 'LR'},
                worst_mm={h: round(float(frames[f'{h}_lap_penetration'].max() * 1000), 2) for h in 'LR'},
            ),
            arm_out_of_reach_frames={h: int((~frames[f'{h}_arm_ok']).sum()) for h in 'LR'},
            palm_vs_forearm_deg={h: dict(
                p50=round(float(np.median(frames[f'{h}_palm_deg'])), 1),
                p5=round(float(np.percentile(frames[f'{h}_palm_deg'], 5)), 1),
                min=round(float(frames[f'{h}_palm_deg'].min()), 1),
                below_135=round(float((frames[f'{h}_palm_deg'] < 135).mean()), 4),
            ) for h in 'LR'},
            elbow_swing=elbows_report,
            reach_flick={h: dict(
                tier1=sum(1 for e in quick_reaches[h] if e.tier == 1),
                tier1_d5=sum(1 for e in quick_reaches[h] if e.tier == 1 and e.digit == 5),
                tier1_d4=sum(1 for e in quick_reaches[h] if e.tier == 1 and e.digit == 4),
                tier1_extreme=sum(1 for e in quick_reaches[h] if e.tier == 1 and e.extreme),
                tier2=sum(1 for e in quick_reaches[h] if e.tier == 2),
                tier2_d5=sum(1 for e in quick_reaches[h] if e.tier == 2 and e.digit == 5),
                tier2_d4=sum(1 for e in quick_reaches[h] if e.tier == 2 and e.digit == 4),
            ) for h in 'LR'},
            eyes=eyes_report,
            musical_intent=musical_intent.summary,
        ),
        seconds=dict(stages, stage6=round(time.perf_counter() - t0, 2), total=round(time.perf_counter() - started, 2)),
        workers=workers,
        music_seconds=out_t1 - out_t0 - intro,
        intro_seconds=intro,
    )
    plan = dict(
        schema='performer-plan', hand_engine='coupled_spacetime',
        notes=final_rows, omitted_ids=sorted(n['id'] for n in source if n['id'] not in played_in_slice),
        validation_problems=problems, anchors=[],
    )
    (out / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
