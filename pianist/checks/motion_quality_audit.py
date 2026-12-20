"""Upgraded quantitative motion quality audit across four pillars:

  1. Sloppy / Wrong-Key Playing ("乱弹率"):
     Evaluated at ground-truth visual keybed-bottom frames synchronized with ``motion.npz['key_depth']``
     so genuine rolled chords are never false-flagged while real off-key hits, mid-air ghost strikes,
     and heavy neighbor-key penetrations are measured accurately.
  2. Composure & Economy ("从容度"):
     Wrist speed distribution, frantic fraction (>0.85 m/s), 1-second wrist-X oscillation thrash
     windows, wrist-X path economy ratio, wrist rotational velocities (yaw/pitch/roll p95), and
     idle-finger restlessness (non-playing MCP/PIP angular velocity p95).
  3. Key-Damping Feel & Curvature-Dependent Per-Finger Strength ("琴键阻尼感与分指曲度发力"):
     Key downstroke felt-landing deceleration ratio, depth dynamic spread, viscous damped key-return
     duration & asymmetry, plus per-digit x curvature (arched vs flattened) PIP keybed compliance
     and forearm-roll / arm-weight support differentiation.
  4. Opening Smoothness ("起手式顺滑度"):
     Pure-intro & handoff wrist jerk ceilings preventing regression of critically-damped openings.

Usage:
    python release/pianist/checks/motion_quality_audit.py <run_dir> [<run_dir2> ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT), str(ROOT / 'lib')]

from performer.kinematics import Rig
from performer.livelier_faster_rewrite.geometry import V2HandGeometry
from performer.livelier_faster_rewrite import kernels

_NOTE_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')


def _p2n(pitch: int) -> str:
    return f'{_NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}'


def _resolve_rig(run_dir: Path) -> Path:
    if os.environ.get('PIANOMOTION_RIG'):
        return Path(os.environ['PIANOMOTION_RIG'])
    rep = run_dir / 'report.json'
    name = json.loads(rep.read_text(encoding='utf-8')).get('rig', 'rig_unscaled.json') if rep.exists() else 'rig.json'
    for cand in (ROOT / 'performer' / 'rig_cache' / name, run_dir.parent / name):
        if cand.is_file():
            return cand
    return ROOT / 'performer' / 'rig_cache' / name


def _smooth_1d(x: np.ndarray, sigma_frames: float) -> np.ndarray:
    if len(x) < 3 or sigma_frames <= 0.1:
        return x.copy()
    r = max(1, int(np.ceil(3.0 * sigma_frames)))
    kx = np.arange(-r, r + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sigma_frames) ** 2)
    ker /= ker.sum()
    return np.convolve(np.pad(x, r, mode='edge'), ker, mode='valid')


def _find_actual_key_bottom_frame(kd_col: np.ndarray, times: np.ndarray, t_plan: float) -> tuple[int, float]:
    """Locate the actual visual keybed-bottom frame for a note near ``t_plan`` (seconds in motion.npz clock).

    Returns ``(k_bottom, stagger_ms)`` where ``stagger_ms`` is the visual delay relative to ``t_plan``
    (near 0 ms for simultaneous notes, ~30-150 ms for ergonomically rolled upper chord notes).
    """
    T = len(times)
    k0 = int(np.clip(np.searchsorted(times, t_plan - 0.025, side='left'), 0, T - 1))
    k1 = int(np.clip(np.searchsorted(times, t_plan + 0.185, side='right'), k0 + 1, T))
    seg = kd_col[k0:k1]
    if len(seg) == 0:
        kp = int(np.clip(np.searchsorted(times, t_plan, side='left') + 1, 0, T - 1))
        return kp, 0.0
    peak = float(np.max(seg))
    if peak < 0.0040:
        kp = int(np.clip(np.searchsorted(times, t_plan, side='left') + 1, 0, T - 1))
        return kp, 0.0
    # Find the FIRST frame reaching >= 88% of local peak depth (keybed arrival, ignoring earlier held note if falling)
    thresh = 0.88 * peak
    # If key was already depressed at k0 (re-articulation), skip until it dips below 0.70*peak first if it does
    start_off = 0
    if seg[0] >= thresh:
        dips = np.where(seg < 0.75 * peak)[0]
        if len(dips) > 0:
            start_off = int(dips[0])
    hits = np.where(seg[start_off:] >= thresh)[0]
    if len(hits) == 0:
        k_hit = k0 + int(np.argmax(seg))
    else:
        k_hit = k0 + start_off + int(hits[0])
    # Step 1 frame into steady keybed bottom if still rising slightly on the very next frame
    if k_hit + 1 < T and kd_col[k_hit + 1] > kd_col[k_hit] + 0.00025:
        k_hit += 1
    stagger_ms = max(0.0, (float(times[k_hit]) - t_plan) * 1000.0)
    return k_hit, stagger_ms


def _audit_key_mechanics(kd: np.ndarray, dt: float, times: np.ndarray, kp_idx: dict, notes: list, intro_s: float) -> dict:
    """Measure grand-piano key downstroke damping, depth spread, viscous return, and audio-visual sync."""
    T, K = kd.shape
    down_ratios = []
    peak_depths_mm = []
    ret_durs_ms = []
    ret_asyms = []

    for col in range(K):
        d = kd[:, col]
        if float(d.max()) < 0.005:
            continue
        # Detect clean downstrokes: rising from <=0.5mm to >=95% local peak within 10 frames
        i = 1
        while i < T - 2:
            if d[i - 1] <= 0.0005 and d[i] > 0.0005:
                j = i
                while j + 1 < T and j - i < 12 and d[j + 1] >= d[j] + 1e-5:
                    j += 1
                peak = float(d[j])
                if peak >= 0.0075 and (j - i) >= 2:
                    vels = np.diff(d[i - 1:j + 1]) / dt
                    v_pk = float(np.max(vels))
                    v_bot = float(vels[-1])
                    if v_pk > 1e-4:
                        down_ratios.append(v_bot / v_pk)
                        peak_depths_mm.append(peak * 1000.0)
                i = j + 1
            else:
                i += 1

        # Detect clean returns: falling from >=7.5mm down to <=0.5mm without interruption
        i = 1
        while i < T - 2:
            if d[i - 1] >= 0.0075 and d[i] < d[i - 1] - 1e-4:
                peak_r = float(d[i - 1])
                j = i
                clean = True
                while j < T and d[j] > 0.0004:
                    if d[j] > d[j - 1] + 1e-4:
                        clean = False
                        break
                    j += 1
                if clean and j < T and (j - (i - 1)) >= 2:
                    seg_r = d[i - 1:j + 1] / peak_r  # 1.0 -> ~0.0
                    # Interpolate exact 90%, 50%, 10% crossing times (immune to onset-bin flat-plateau quantization)
                    ts_r = np.arange(len(seg_r), dtype=np.float64) * dt * 1000.0
                    # seg_r is monotonically decreasing; flip for np.interp
                    t90 = float(np.interp(0.90, seg_r[::-1], ts_r[::-1]))
                    t50 = float(np.interp(0.50, seg_r[::-1], ts_r[::-1]))
                    t10 = float(np.interp(0.10, seg_r[::-1], ts_r[::-1]))
                    dur_ms = max(0.0, t10 - t90)
                    t_hi = max(1e-3, t50 - t90)
                    t_lo = max(1e-3, t10 - t50)
                    if 5.0 <= dur_ms <= 220.0:
                        ret_durs_ms.append(dur_ms)
                        ret_asyms.append(t_hi / t_lo)
                i = j + 1
            else:
                i += 1

    # Audio-visual key lag & light-vs-heavy felt depth separation against exact audio onset t_on
    t80_lags, tpk_lags = [], []
    soft_pk_mm, loud_pk_mm = [], []
    soft_on_mm, loud_on_mm = [], []
    for n in notes:
        p = int(n['pitch'])
        if p not in kp_idx:
            continue
        col = kp_idx[p]
        t_on = float(n['start']) + intro_s
        k_on = int(np.clip(round(t_on / dt), 0, T - 1))
        k0 = max(0, k_on - 6)
        k1 = min(T, k_on + 11)
        seg = kd[k0:k1, col]
        if len(seg) < 3 or seg[0] > 0.0020:
            continue
        pk = float(seg.max())
        if pk < 0.0050:
            continue
        vel = float(n.get('velocity', 72))
        d_on_mm = float(kd[k_on, col]) * 1000.0
        if vel <= 65.0:
            soft_pk_mm.append(pk * 1000.0)
            soft_on_mm.append(d_on_mm)
        elif vel >= 88.0:
            loud_pk_mm.append(pk * 1000.0)
            loud_on_mm.append(d_on_mm)
        ts_seg = (times[k0:k1] - t_on) * 1000.0
        i80 = np.where(seg >= 0.80 * pk)[0]
        if len(i80):
            idx = int(i80[0])
            if idx > 0 and seg[idx] > seg[idx - 1]:
                frac = (0.80 * pk - seg[idx - 1]) / (seg[idx] - seg[idx - 1])
                t80 = ts_seg[idx - 1] + frac * (ts_seg[idx] - ts_seg[idx - 1])
            else:
                t80 = ts_seg[idx]
            t80_lags.append(float(t80))
        tpk_lags.append(float(ts_seg[int(np.argmax(seg))]))

    s_pk = float(np.median(soft_pk_mm)) if soft_pk_mm else 0.0
    l_pk = float(np.median(loud_pk_mm)) if loud_pk_mm else 0.0
    s_on = float(np.median(soft_on_mm)) if soft_on_mm else 0.0
    l_on = float(np.median(loud_on_mm)) if loud_on_mm else 0.0

    return dict(
        n_downstrokes=len(down_ratios),
        down_bottom_v_ratio_med=round(float(np.median(down_ratios)), 3) if down_ratios else 0.0,
        down_depth_p10_mm=round(float(np.percentile(peak_depths_mm, 10)), 2) if peak_depths_mm else 0.0,
        down_depth_p90_mm=round(float(np.percentile(peak_depths_mm, 90)), 2) if peak_depths_mm else 0.0,
        down_depth_spread_mm=round(float(np.percentile(peak_depths_mm, 90) - np.percentile(peak_depths_mm, 10)), 2) if peak_depths_mm else 0.0,
        n_returns=len(ret_durs_ms),
        return_dur_med_ms=round(float(np.median(ret_durs_ms)), 1) if ret_durs_ms else 0.0,
        return_asymmetry_med=round(float(np.median(ret_asyms)), 3) if ret_asyms else 1.0,
        av_escapement80_lag_med_ms=round(float(np.median(t80_lags)), 1) if t80_lags else 0.0,
        av_escapement80_lag_p90_ms=round(float(np.percentile(t80_lags, 90)), 1) if t80_lags else 0.0,
        av_peak_lag_med_ms=round(float(np.median(tpk_lags)), 1) if tpk_lags else 0.0,
        av_peak_lag_p90_ms=round(float(np.percentile(tpk_lags, 90)), 1) if tpk_lags else 0.0,
        soft_peak_mm=round(s_pk, 2),
        loud_peak_mm=round(l_pk, 2),
        loud_minus_soft_mm=round(l_pk - s_pk, 2) if (soft_pk_mm and loud_pk_mm) else 0.0,
        soft_at_onset_mm=round(s_on, 2),
        loud_at_onset_mm=round(l_on, 2),
    )


def audit_run(run_dir: Path, rig_cache: dict | None = None) -> dict:
    run_dir = Path(run_dir)
    m = np.load(run_dir / 'motion.npz', allow_pickle=True)
    pl = json.loads((run_dir / 'plan.json').read_text(encoding='utf-8'))
    rep = json.loads((run_dir / 'report.json').read_text(encoding='utf-8'))
    diag_path = run_dir / 'diagnostics.npz'
    diag = np.load(diag_path, allow_pickle=True) if diag_path.exists() else None

    rig_path = _resolve_rig(run_dir)
    cache_key = (str(rig_path), os.environ.get('PIANOMOTION_CHARACTER_SCALE', ''), os.environ.get('PIANOMOTION_HAND_SCALE', ''))
    if rig_cache is not None and cache_key in rig_cache:
        rig, geoms, args_h = rig_cache[cache_key]
    else:
        rig = Rig(str(rig_path))
        geoms = {h: V2HandGeometry(rig, h) for h in ('L', 'R')}
        args_h = {h: kernels.unpack_args(geoms[h].packed) for h in ('L', 'R')}
        if rig_cache is not None:
            rig_cache[cache_key] = (rig, geoms, args_h)

    times = m['times'].astype(np.float64)
    dt = float(times[1] - times[0]) if len(times) > 1 else (1.0 / 60.0)
    origin_s = float(m['slice_origin_s']) if 'slice_origin_s' in m.files else -float(rep.get('intro_seconds', 5.0))
    intro_s = -origin_s
    kd = m['key_depth'].astype(np.float64)
    kp = [int(p) for p in m['key_pitches']]
    kp_idx = {p: i for i, p in enumerate(kp)}
    T = len(times)
    t_win_lo = origin_s - 0.05
    t_win_hi = origin_s + (float(times[-1]) if T > 0 else 0.0) + 0.05
    pl['notes'] = [
        n for n in pl['notes']
        if float(n.get('physical_release', n.get('end', n['start']))) >= t_win_lo and float(n['start']) <= t_win_hi
    ]

    hands_touch_frames = 0
    if diag is not None and 'hands_gap' in diag.files:
        hands_touch_frames = int((diag['hands_gap'] < 0.0).sum())

    pc_bed = rig.data.get('piano_clearance') or {}
    bed_front_y = float(pc_bed['front_y']) if 'front_y' in pc_bed else None
    bed_bottom_z = float(pc_bed['bottom_z']) if 'bottom_z' in pc_bed else None
    key_mech = _audit_key_mechanics(kd, dt, times, kp_idx, pl['notes'], intro_s)
    hands_out = {}

    for h in ('L', 'R'):
        g = geoms[h]
        a = args_h[h]
        side = -1.0 if h == 'L' else 1.0
        W = m[f'{h}_wrist'].astype(np.float64)
        P = m[f'{h}_pitch'].astype(np.float64)
        Q = m[f'{h}_values'].astype(np.float64)
        ce_mm = m[f'{h}_contact_error'].astype(np.float64) * 1000.0
        pen_mm = m[f'{h}_penetration'].astype(np.float64) * 1000.0
        W6 = np.column_stack([W[:, :4], P, W[:, 4]])

        hnotes = sorted([n for n in pl['notes'] if n['hand'] == h], key=lambda r: (r['start'], r['pitch']))
        if not hnotes:
            hands_out[h] = dict(n_notes=0)
            continue

        k_first = int(np.clip(np.searchsorted(times, hnotes[0]['start'] + intro_s, side='left'), 0, T - 1))
        k_last = int(np.clip(np.searchsorted(times, max(n['physical_release'] for n in hnotes) + intro_s, side='right'), k_first + 1, T))

        # --- Pillar 1: Sloppy / Wrong-Key Playing (synchronized with visual key_depth) ---
        wrong_key = []
        ghost_air = []
        heavy_pen = []
        sloppy_ids = set()
        staggers = []
        # Pillar 3 strike biomechanics strata
        str_pip_yield = {'strong_arched': [], 'weak_arched': [], 'flat_extended': []}
        str_roll_assist = {'d23': [], 'd45': [], 'd1': []}
        str_z_drop = {'strong_arched': [], 'weak_arched': [], 'flat_extended': []}

        act_mask = np.zeros((T, 5), dtype=bool)
        note_cx_series = np.full(T, np.nan, dtype=np.float64)

        for idx_n, n in enumerate(hnotes):
            di = int(n['finger']) - 1
            p = int(n['pitch'])
            t_plan = float(n['start']) + intro_s
            t_touch_plan = float(n.get('touch', n['start'] - 0.035)) + intro_s
            t_rel_plan = float(n.get('key_release', n['physical_release'])) + intro_s

            if p in kp_idx:
                k_st, stag_ms = _find_actual_key_bottom_frame(kd[:, kp_idx[p]], times, t_plan)
            else:
                k_st = int(np.clip(np.searchsorted(times, t_plan, side='left') + 1, 0, T - 1))
                stag_ms = 0.0
            staggers.append(stag_ms)

            # Mark active mask (+-6 frames around actual play span) for idle restlessness calculation
            k_a0 = max(0, int(np.searchsorted(times, min(t_touch_plan, float(times[k_st]) - 0.04), side='left')) - 6)
            k_a1 = min(T, max(k_st + 2, int(np.searchsorted(times, t_rel_plan, side='right'))) + 6)
            act_mask[k_a0:k_a1, di] = True

            kinfo = g.keys[p]
            kx0, kx1 = float(kinfo['bounds_min'][0]), float(kinfo['bounds_max'][0])
            ky0, ky1 = float(kinfo['bounds_min'][1]), float(kinfo['bounds_max'][1])
            kx_mid = 0.5 * (kx0 + kx1)
            if 0 <= k_st < T:
                note_cx_series[k_st] = kx_mid if np.isnan(note_cx_series[k_st]) else 0.5 * (note_cx_series[k_st] + kx_mid)

            R = kernels.palm_rot3(W6[k_st, 3], W6[k_st, 4], W6[k_st, 5], *a[:4])
            m0, m1, m2 = kernels.finger_local_mats(
                di, Q[k_st, di, 0], Q[k_st, di, 1], Q[k_st, di, 2], Q[k_st, di, 3], True, *a[4:17],
            )
            pts = kernels.eval_skin_world(di, m0, m1, m2, R, W6[k_st, :3], *a[17:21])
            cx, cy, cz, _ = kernels.boltzmann_pad_contact(pts, 0.0015)

            dx_out = max(0.0, kx0 - cx, cx - kx1) * 1000.0
            dy_out = max(0.0, ky0 - cy, cy - ky1) * 1000.0
            dep_k = float(kd[k_st, kp_idx[p]]) if p in kp_idx else 0.0095
            key_surf_z = float(kinfo['top_z']) - dep_k
            dz_air = (cz - key_surf_z) * 1000.0
            f30 = k_st // 2 + 1
            rec = (
                f30, round(float(times[k_st]) - intro_s, 2), di + 1, _p2n(p),
                round(dx_out, 1), round(dy_out, 1), round(dz_air, 1),
                round(float(ce_mm[k_st]), 1), round(float(pen_mm[k_st]), 1),
            )
            if dx_out > 2.0 or dy_out > 3.0:
                wrong_key.append(rec)
                sloppy_ids.add(idx_n)
            if dz_air > 4.0:
                ghost_air.append(rec)
                sloppy_ids.add(idx_n)
            if pen_mm[k_st] > 5.0:
                heavy_pen.append(rec)
                sloppy_ids.add(idx_n)

            # Pillar 3: Per-finger curvature-dependent compliance & sustained forearm-roll posture
            k_pre = max(0, k_st - 2)   # ~33 ms touch initiation -> keybed bottom
            k_post = min(T - 1, k_st + 2)
            pip_pre = float(Q[k_pre, di, 2])
            pip_bot = float(Q[k_st, di, 2])
            pip_yield = pip_pre - pip_bot  # positive => elastic PIP extension cushion under keybed force
            dz_drop_mm = (float(W6[k_post, 2]) - float(W6[k_pre, 2])) * 1000.0
            # Sustained outward forearm roll posture at keybed bottom (positive = pinky-side support)
            roll_out_deg = side * float(W6[k_st, 5])
            if di in (1, 2):
                str_roll_assist['d23'].append(roll_out_deg)
                if pip_pre >= 22.0:
                    str_pip_yield['strong_arched'].append(pip_yield)
                    str_z_drop['strong_arched'].append(dz_drop_mm)
                else:
                    str_pip_yield['flat_extended'].append(pip_yield)
                    str_z_drop['flat_extended'].append(dz_drop_mm)
            elif di in (3, 4):
                str_roll_assist['d45'].append(roll_out_deg)
                if pip_pre >= 22.0:
                    str_pip_yield['weak_arched'].append(pip_yield)
                    str_z_drop['weak_arched'].append(dz_drop_mm)
                else:
                    str_pip_yield['flat_extended'].append(pip_yield)
                    str_z_drop['flat_extended'].append(dz_drop_mm)
            else:
                str_roll_assist['d1'].append(roll_out_deg)

        # --- Pillar 2: Composure & Economy ("从容度") ---
        Wp = W6[k_first:k_last]
        v_xyz = np.linalg.norm(np.diff(Wp[:, :3], axis=0) / dt, axis=1)
        v_rot = np.abs(np.diff(Wp[:, 3:], axis=0) / dt)  # (yaw, pitch, roll) deg/s
        j_xyz = np.linalg.norm(np.diff(Wp[:, :3], n=3, axis=0) / (dt ** 3), axis=1) if len(Wp) > 4 else np.zeros(1)

        win60 = max(2, int(round(1.0 / dt)))
        step30 = max(1, win60 // 2)
        thrash_windows = []
        y_saw_windows = 0
        z_pump_windows = 0
        xz_loop_windows = 0
        xy_loop_windows = 0
        max_y_osc_mm = 0.0
        max_z_osc_mm = 0.0
        n_win_tot = 0
        for s in range(0, max(0, len(Wp) - win60), step30):
            n_win_tot += 1
            seg3 = Wp[s:s + win60, :3] * 1000.0
            dc3 = np.diff(seg3, axis=0)
            path_x = float(np.sum(np.abs(dc3[:, 0])))
            net_x = abs(float(seg3[-1, 0] - seg3[0, 0]))
            osc_x = path_x - net_x
            osc_y = float(np.sum(np.abs(dc3[:, 1]))) - abs(float(seg3[-1, 1] - seg3[0, 1]))
            osc_z = float(np.sum(np.abs(dc3[:, 2]))) - abs(float(seg3[-1, 2] - seg3[0, 2]))
            if osc_y > max_y_osc_mm:
                max_y_osc_mm = osc_y
            if osc_z > max_z_osc_mm:
                max_z_osc_mm = osc_z
            if osc_y > 80.0:
                y_saw_windows += 1
            if osc_z > 80.0:
                z_pump_windows += 1
            c3 = seg3 - seg3.mean(axis=0, keepdims=True)
            cm3 = 0.5 * (c3[:-1] + c3[1:])
            area_xz = abs(float(0.5 * np.sum(cm3[:, 0] * dc3[:, 2] - cm3[:, 2] * dc3[:, 0])))
            area_xy = abs(float(0.5 * np.sum(cm3[:, 0] * dc3[:, 1] - cm3[:, 1] * dc3[:, 0])))
            if area_xz > 600.0:
                xz_loop_windows += 1
            if area_xy > 600.0:
                xy_loop_windows += 1
            if osc_x > 180.0:
                thrash_windows.append((
                    (k_first + s) // 2 + 1,
                    round(float(times[k_first + s]) - intro_s, 1),
                    round(path_x, 0),
                    round(osc_x, 0),
                ))

        # Wrist X economy ratio vs 0.35s smoothed active-note centroid X path
        valid_cx = np.where(np.isfinite(note_cx_series[k_first:k_last]))[0]
        if len(valid_cx) >= 2:
            cx_interp = np.interp(np.arange(len(Wp)), valid_cx, note_cx_series[k_first:k_last][valid_cx])
            cx_sm = _smooth_1d(cx_interp, 0.35 / dt)
            min_path = max(0.05, float(np.sum(np.abs(np.diff(cx_sm)))))
            act_path = float(np.sum(np.abs(np.diff(Wp[:, 0]))))
            econ_ratio = act_path / min_path
        else:
            econ_ratio = 1.0

        dq = np.abs(np.diff(Q, axis=0) / dt)
        idle_m = ~act_mask[1:]
        idle_m[:k_first] = False
        idle_m[k_last:] = False
        idle_mcp_p95 = float(np.percentile(dq[:, :, 1][idle_m], 95)) if np.any(idle_m) else 0.0
        idle_pip_p95 = float(np.percentile(dq[:, :, 2][idle_m], 95)) if np.any(idle_m) else 0.0

        # --- Pillar 4: Opening Smoothness ("起手式顺滑度") ---
        w_spd_all = np.linalg.norm(np.diff(W6[:, :3], axis=0) / dt, axis=1)
        w_jrk_all = np.linalg.norm(np.diff(W6[:, :3], n=3, axis=0) / (dt ** 3), axis=1)
        q_jrk_all = np.max(np.abs(np.diff(Q, n=3, axis=0) / (dt ** 3)), axis=(1, 2))
        moving_pre = np.where(w_spd_all[:max(1, k_first)] > 0.005)[0]
        k_leave = int(moving_pre[0]) if len(moving_pre) > 0 else 0
        k_pure_end = max(k_leave + 1, k_first - int(round(0.15 / dt)))
        k_ho0 = max(0, k_first - int(round(0.25 / dt)))
        k_ho1 = min(len(w_jrk_all), k_first + int(round(0.10 / dt)))
        pure_intro_wj = float(w_jrk_all[k_leave:min(len(w_jrk_all), k_pure_end)].max()) if k_pure_end > k_leave else 0.0
        handoff_wj = float(w_jrk_all[k_ho0:k_ho1].max()) if k_ho1 > k_ho0 else 0.0
        pure_intro_qj = float(q_jrk_all[k_leave:min(len(q_jrk_all), k_pure_end)].max()) if k_pure_end > k_leave else 0.0

        # Intro 3D finger clearance check vs piano keybed box & sloped thigh/lap surface
        intro_kb_frames = 0
        intro_kb_max_mm = 0.0
        intro_th_frames = 0
        intro_th_max_mm = 0.0
        intro_land_pen_mm = float(pen_mm[max(0, k_first - 4):min(T, k_first + 10)].max()) if k_first < T else 0.0
        # Reference lap rest Z/Y per digit at frame 0 (full finger clr skin: dorsal knuckles + palmar pads)
        clr_pack = (g.packed['clr_n'], g.packed['clr_w'], g.packed['clr_loc'], g.packed['clr_static'])
        R_rest = kernels.palm_rot3(W6[0, 3], W6[0, 4], W6[0, 5], *a[:4])
        rest_d_z = np.zeros(5, dtype=np.float64)
        rest_d_y = np.zeros(5, dtype=np.float64)
        for di_r in range(5):
            m0r, m1r, m2r = kernels.finger_local_mats(di_r, Q[0, di_r, 0], Q[0, di_r, 1], Q[0, di_r, 2], Q[0, di_r, 3], True, *a[4:17])
            ptsr = kernels.eval_skin_world(di_r, m0r, m1r, m2r, R_rest, W6[0, :3], *clr_pack)
            rest_d_z[di_r] = float(ptsr[:, 2].min())
            rest_d_y[di_r] = float(ptsr[:, 1].mean())
        from performer.lap_contact import thigh_slope_deg as _lap_slope_deg
        th_slope = max(0.0, -np.tan(np.radians(float(_lap_slope_deg(h, rig, default=12.0)))))
        t_first_touch = min(float(hnotes[0].get('touch', hnotes[0]['start'] - 0.055)), float(hnotes[0]['start']) - 0.055) + intro_s
        k_intro_lim = max(0, min(T, int(np.searchsorted(times, t_first_touch, side='left'))))
        white_top_h = float(g.white_top_z)
        for ki in range(k_leave, k_intro_lim):
            Ri = kernels.palm_rot3(W6[ki, 3], W6[ki, 4], W6[ki, 5], *a[:4])
            kb_p = 0.0
            th_p = 0.0
            for di_r in range(5):
                m0i, m1i, m2i = kernels.finger_local_mats(di_r, Q[ki, di_r, 0], Q[ki, di_r, 1], Q[ki, di_r, 2], Q[ki, di_r, 3], True, *a[4:17])
                ptsi = kernels.eval_skin_world(di_r, m0i, m1i, m2i, Ri, W6[ki, :3], *clr_pack)
                if bed_front_y is not None and bed_bottom_z is not None:
                    in_y = ptsi[:, 1] - bed_front_y
                    blw_t = white_top_h - ptsi[:, 2]
                    abv_b = ptsi[:, 2] - bed_bottom_z
                    msk = (in_y > 0.0) & (blw_t > 0.0) & (abv_b > 0.0)
                    if np.any(msk):
                        pd = float(np.minimum(np.minimum(in_y[msk], blw_t[msk]), abv_b[msk]).max()) * 1000.0
                        if pd > kb_p:
                            kb_p = pd
                # Sloped thigh plane check when hand moves backward over thigh (y < rest_d_y)
                dy_back = np.maximum(0.0, rest_d_y[di_r] - ptsi[:, 1])
                # Thigh surface rises along -Y by th_slope; add conservative curvature rise
                th_surf_z = rest_d_z[di_r] + dy_back * max(th_slope, 0.22)
                tp = float((th_surf_z - ptsi[:, 2]).max()) * 1000.0
                if tp > th_p and float(W6[ki, 1]) < float(W6[0, 1]) - 0.004:
                    th_p = tp
            if kb_p > 1.0:
                intro_kb_frames += 1
                if kb_p > intro_kb_max_mm:
                    intro_kb_max_mm = kb_p
            if th_p > 1.5:
                intro_th_frames += 1
                if th_p > intro_th_max_mm:
                    intro_th_max_mm = th_p

        n_tot = len(hnotes)
        mean_sa = float(np.mean(str_pip_yield['strong_arched'])) if str_pip_yield['strong_arched'] else 0.0
        mean_wa = float(np.mean(str_pip_yield['weak_arched'])) if str_pip_yield['weak_arched'] else 0.0
        mean_fl = float(np.mean(str_pip_yield['flat_extended'])) if str_pip_yield['flat_extended'] else 0.0
        roll_d1 = float(np.mean(str_roll_assist['d1'])) if str_roll_assist['d1'] else 0.0
        roll_d23 = float(np.mean(str_roll_assist['d23'])) if str_roll_assist['d23'] else 0.0
        roll_d45 = float(np.mean(str_roll_assist['d45'])) if str_roll_assist['d45'] else 0.0
        dz_sa = float(np.mean(str_z_drop['strong_arched'])) if str_z_drop['strong_arched'] else 0.0
        dz_wa = float(np.mean(str_z_drop['weak_arched'])) if str_z_drop['weak_arched'] else 0.0
        dz_fl = float(np.mean(str_z_drop['flat_extended'])) if str_z_drop['flat_extended'] else 0.0

        top_sloppy = sorted(
            wrong_key + [r for r in heavy_pen if r not in wrong_key],
            key=lambda x: (x[4] + x[5] + 0.5 * x[8]),
            reverse=True,
        )[:6]

        hands_out[h] = dict(
            n_notes=n_tot,
            sloppy=dict(
                wrong_key_count=len(wrong_key),
                wrong_key_pct=round(100.0 * len(wrong_key) / n_tot, 2),
                ghost_air_count=len(ghost_air),
                ghost_air_pct=round(100.0 * len(ghost_air) / n_tot, 2),
                heavy_pen_count=len(heavy_pen),
                heavy_pen_pct=round(100.0 * len(heavy_pen) / n_tot, 2),
                any_sloppy_pct=round(100.0 * len(sloppy_ids) / n_tot, 2),
                ce_p95_mm=round(float(np.percentile(ce_mm, 95)), 2),
                ce_p99_mm=round(float(np.percentile(ce_mm, 99)), 2),
                ce_max_mm=round(float(ce_mm.max()), 2),
                pen_over_3mm_frames=int((pen_mm > 3.0).sum()),
                pen_max_mm=round(float(pen_mm.max()), 2),
                roll_stagger_p95_ms=round(float(np.percentile(staggers, 95)), 1),
                rolled_notes_pct=round(100.0 * float(np.mean(np.array(staggers) > 25.0)), 1),
                top_offenders=top_sloppy,
            ),
            composure=dict(
                wrist_spd_p50=round(float(np.percentile(v_xyz, 50)), 3),
                wrist_spd_p95=round(float(np.percentile(v_xyz, 95)), 3),
                wrist_spd_p99=round(float(np.percentile(v_xyz, 99)), 3),
                frantic_pct=round(100.0 * float(np.mean(v_xyz > 0.85)), 2),
                thrash_1s_windows=len(thrash_windows),
                thrash_rate_pct=round(100.0 * len(thrash_windows) / max(1, n_win_tot), 1),
                thrash_max_osc_mm=round(max((x[3] for x in thrash_windows), default=0.0), 0),
                y_saw_windows=y_saw_windows,
                z_pump_windows=z_pump_windows,
                xz_loop_windows=xz_loop_windows,
                xy_loop_windows=xy_loop_windows,
                max_y_osc_mm=round(max_y_osc_mm, 0),
                max_z_osc_mm=round(max_z_osc_mm, 0),
                wrist_economy_ratio=round(econ_ratio, 2),
                yaw_vel_p95=round(float(np.percentile(v_rot[:, 0], 95)), 1),
                pitch_vel_p95=round(float(np.percentile(v_rot[:, 1], 95)), 1),
                roll_vel_p95=round(float(np.percentile(v_rot[:, 2], 95)), 1),
                wrist_jerk_p95=round(float(np.percentile(j_xyz, 95)), 1),
                idle_mcp_vel_p95=round(idle_mcp_p95, 1),
                idle_pip_vel_p95=round(idle_pip_p95, 1),
                top_thrash=sorted(thrash_windows, key=lambda x: x[3], reverse=True)[:4],
            ),
            strength_curvature=dict(
                pip_yield_strong_arched_deg=round(mean_sa, 2),
                pip_yield_weak_arched_deg=round(mean_wa, 2),
                pip_yield_flat_extended_deg=round(mean_fl, 2),
                yield_weak_minus_strong_deg=round(mean_wa - mean_sa, 2),
                yield_flat_minus_strong_deg=round(mean_fl - mean_sa, 2),
                roll_posture_d1_deg=round(roll_d1, 2),
                roll_assist_d23_deg=round(roll_d23, 2),
                roll_assist_d45_deg=round(roll_d45, 2),
                roll_assist_sep_deg=round(roll_d45 - roll_d23, 2),
                roll_outer_minus_thumb_deg=round(roll_d45 - roll_d1, 2),
                z_drop_strong_arched_mm=round(dz_sa, 2),
                z_drop_weak_arched_mm=round(dz_wa, 2),
                z_drop_flat_extended_mm=round(dz_fl, 2),
                counts=dict(
                    strong_arched=len(str_pip_yield['strong_arched']),
                    weak_arched=len(str_pip_yield['weak_arched']),
                    flat_extended=len(str_pip_yield['flat_extended']),
                ),
            ),
            opening=dict(
                pure_intro_w_jerk_max=round(pure_intro_wj, 1),
                handoff_w_jerk_max=round(handoff_wj, 1),
                pure_intro_q_jerk_max=round(pure_intro_qj, 0),
                intro_keybed_clip_frames=intro_kb_frames,
                intro_keybed_clip_max_mm=round(intro_kb_max_mm, 1),
                intro_thigh_clip_frames=intro_th_frames,
                intro_thigh_clip_max_mm=round(intro_th_max_mm, 1),
                intro_land_pen_max_mm=round(intro_land_pen_mm, 1),
            ),
        )

    return dict(
        run=run_dir.name,
        omitted=int(rep['listening']['omitted']),
        source_notes=int(rep['listening']['source_notes']),
        hands_touch_frames=hands_touch_frames,
        key_mechanics=key_mech,
        hands=hands_out,
    )


def print_report(res: dict) -> None:
    km = res['key_mechanics']
    print(f"\n================================================================================")
    print(f"MOTION QUALITY AUDIT: {res['run']}  (omitted={res['omitted']}/{res['source_notes']} | hands_touch={res['hands_touch_frames']} fr)")
    print(f"  [KEY DAMPING] down_v_bot/v_pk={km['down_bottom_v_ratio_med']:.3f} | depth p10..p90={km['down_depth_p10_mm']:.2f}..{km['down_depth_p90_mm']:.2f} mm (spread={km['down_depth_spread_mm']:.2f} mm) | loud-soft={km['loud_minus_soft_mm']:+.2f} mm ({km['soft_peak_mm']:.2f} vs {km['loud_peak_mm']:.2f})")
    print(f"                return_dur_med={km['return_dur_med_ms']:.1f} ms | return_asym={km['return_asymmetry_med']:.3f} | AV lag (+=LATE): 80%={km['av_escapement80_lag_med_ms']:+.1f} (p90 {km['av_escapement80_lag_p90_ms']:+.1f}) ms | peak={km['av_peak_lag_med_ms']:+.1f} (p90 {km['av_peak_lag_p90_ms']:+.1f}) ms")
    for h in ('L', 'R'):
        hd = res['hands'][h]
        if hd['n_notes'] == 0:
            continue
        sl = hd['sloppy']
        cp = hd['composure']
        sc = hd['strength_curvature']
        op = hd['opening']
        print(f"\n  [{h}] n={hd['n_notes']}")
        print(f"    1. SLOPPY ('乱弹'): wrong_key={sl['wrong_key_count']} ({sl['wrong_key_pct']:.2f}%) | ghost_air={sl['ghost_air_count']} ({sl['ghost_air_pct']:.2f}%) | heavy_pen(>5mm)={sl['heavy_pen_count']} ({sl['heavy_pen_pct']:.2f}%) | ANY={sl['any_sloppy_pct']:.2f}%")
        print(f"       ce p95/p99/max={sl['ce_p95_mm']}/{sl['ce_p99_mm']}/{sl['ce_max_mm']} mm | pen>3mm={sl['pen_over_3mm_frames']} fr (max={sl['pen_max_mm']} mm) | rolled={sl['rolled_notes_pct']}% (p95_stag={sl['roll_stagger_p95_ms']} ms)")
        if sl['top_offenders']:
            print(f"       top offenders (f30,t,d,p,dx,dy,dz,ce,pen): {sl['top_offenders'][:5]}")
        print(f"    2. COMPOSURE ('从容度'): wrist_spd p50/p95/p99={cp['wrist_spd_p50']}/{cp['wrist_spd_p95']}/{cp['wrist_spd_p99']} m/s | frantic(>0.85)={cp['frantic_pct']:.2f}% | thrash_1s={cp['thrash_1s_windows']} ({cp['thrash_rate_pct']}%, max={cp['thrash_max_osc_mm']:.0f} mm) | econ_ratio={cp['wrist_economy_ratio']}")
        print(f"       loops & osc: y_saw={cp['y_saw_windows']} (max {cp['max_y_osc_mm']:.0f}mm) | z_pump={cp['z_pump_windows']} (max {cp['max_z_osc_mm']:.0f}mm) | xz_loops={cp['xz_loop_windows']} | xy_loops={cp['xy_loop_windows']}")
        print(f"       rot_vel p95 (yaw/pit/rol)={cp['yaw_vel_p95']}/{cp['pitch_vel_p95']}/{cp['roll_vel_p95']} deg/s | idle_vel p95 (mcp/pip)={cp['idle_mcp_vel_p95']}/{cp['idle_pip_vel_p95']} deg/s | w_jerk_p95={cp['wrist_jerk_p95']} m/s3")
        print(f"    3. STRENGTH x CURVATURE: pip_yield strong_arch={sc['pip_yield_strong_arched_deg']:+.2f} deg | weak_arch={sc['pip_yield_weak_arched_deg']:+.2f} deg (sep={sc['yield_weak_minus_strong_deg']:+.2f}) | flat={sc['pip_yield_flat_extended_deg']:+.2f} deg (sep={sc['yield_flat_minus_strong_deg']:+.2f})")
        print(f"       roll_posture d1/d23/d45={sc['roll_posture_d1_deg']:+.2f}/{sc['roll_assist_d23_deg']:+.2f}/{sc['roll_assist_d45_deg']:+.2f} deg (d45-d23={sc['roll_assist_sep_deg']:+.2f}, d45-d1={sc['roll_outer_minus_thumb_deg']:+.2f}) | z_drop sa/wa/fl={sc['z_drop_strong_arched_mm']:+.2f}/{sc['z_drop_weak_arched_mm']:+.2f}/{sc['z_drop_flat_extended_mm']:+.2f} mm")
        print(f"    4. OPENING: pure_intro w_jerk={op['pure_intro_w_jerk_max']} m/s3 | handoff={op['handoff_w_jerk_max']} m/s3 | q_jerk={op['pure_intro_q_jerk_max']:.0f} | thigh_clip={op['intro_thigh_clip_frames']} fr ({op['intro_thigh_clip_max_mm']}mm) | keybed_clip={op['intro_keybed_clip_frames']} fr ({op['intro_keybed_clip_max_mm']}mm) | land_pen={op['intro_land_pen_max_mm']}mm")


def main():
    ap = argparse.ArgumentParser(description='Upgraded 4-pillar quantitative piano motion quality audit.')
    ap.add_argument('runs', nargs='+', help='One or more solved run directories containing motion.npz, plan.json, report.json')
    ap.add_argument('--json', dest='json_out', default=None, help='Optional path to dump structured JSON results')
    args = ap.parse_args()

    rig_cache = {}
    results = []
    for r in args.runs:
        res = audit_run(Path(r), rig_cache=rig_cache)
        results.append(res)
        print_report(res)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
