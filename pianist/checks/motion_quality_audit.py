"""Comprehensive 5-pillar quantitative visual & physical piano motion quality audit:

  0. Hard Collisions & Body Integrity (Top of Report — Un-Gameable Hard Gates):
     Forearm-to-forearm penetration, hand-to-hand penetration, intra-hand finger overlap,
     arm IK failures & 180-deg elbow hyperextension, lap/thigh/keybed penetration, and
     elbow-swing blocked/stretch counts.
  1. Elbow Flexion Angle & Angular Velocity ("小臂和大臂夹角及变化率"):
     Upper-arm-to-forearm angle distribution, near-singularity frame counts (>=165/168/177 deg),
     |d(elbow_ang)/dt| (p50/p95/p99/max, %>180 deg/s, %>250 deg/s), |d2/dt2| p99, and top 5 peaks.
  2. Sloppy / Wrong-Key Playing ("乱弹率"):
     Evaluated at ground-truth visual keybed-bottom frames synchronized with ``motion.npz['key_depth']``.
  3. Composure & Wrist Dynamics ("从容度"):
     Wrist speed, frantic %, 1s thrash, economy ratio, y_saw/z_pump/xz_loops/xy_loops, rot_vel, idle_vel.
  4. Key Mechanics, Strength x Curvature & Opening Smoothness.
  5. Sideways-Skewed Pre-Press & Strike ("偏手后再按键"):
     Active long-finger lateral splay (|q0| at pre-touch & press), neighbor lateral V-gap,
     3D XZ side-poke & rolled-edge stab, bidirectional wrist radial/ulnar kink (exact 3D palm
     vs forearm axis), wrist X lag, pre-touch skew confirmation, and top offender frames.

Ends with an honest VERDICT: PASS / FAIL banner (exits with code 1 under ``--strict`` on FAIL).

Usage:
    python release/pianist/checks/motion_quality_audit.py <run_dir> [<run_dir2> ...] [--strict] [--json out.json]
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


def _find_actual_key_bottom_frame(
    kd_col: np.ndarray,
    times: np.ndarray,
    t_plan: float,
    t_next_same_pitch: float | None = None,
) -> tuple[int, float]:
    """Locate the actual visual keybed-bottom frame for a note near ``t_plan`` (seconds in motion.npz clock).

    When ``t_next_same_pitch`` is given, the upper search bound is clamped to
    ``min(t_plan + 0.185, t_next_same_pitch - 0.025)`` so rapid same-key re-articulations
    never drift onto a subsequent strike of the same pitch.

    Returns ``(k_bottom, stagger_ms)`` where ``stagger_ms`` is the visual delay relative to ``t_plan``
    (near 0 ms for simultaneous notes, ~30-150 ms for ergonomically rolled upper chord notes).
    """
    T = len(times)
    hi_t = t_plan + 0.185
    if t_next_same_pitch is not None and np.isfinite(t_next_same_pitch):
        hi_t = min(hi_t, max(t_plan + 0.025, float(t_next_same_pitch) - 0.025))
    k0 = int(np.clip(np.searchsorted(times, t_plan - 0.025, side='left'), 0, T - 1))
    k1 = int(np.clip(np.searchsorted(times, hi_t, side='right'), k0 + 1, T))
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


def _find_negative_episodes(
    gap_m: np.ndarray | None,
    dt: float,
    threshold_m: float = 0.0,
    top_n: int = 5,
) -> dict:
    """Summarize contiguous frames where ``gap_m < threshold_m`` (distances in metres, output in mm)."""
    if gap_m is None or len(gap_m) == 0:
        return dict(frames=0, worst_mm=0.0, episodes=[])
    arr = np.asarray(gap_m, dtype=np.float64)
    mask = np.isfinite(arr) & (arr < threshold_m)
    n_bad = int(mask.sum())
    worst_mm = round(float(np.min(arr[mask])) * 1000.0, 2) if n_bad > 0 else round(float(np.nanmin(arr)) * 1000.0, 2)
    episodes = []
    if n_bad > 0:
        idx = np.flatnonzero(mask)
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for run in np.split(idx, splits):
            k0, k1 = int(run[0]), int(run[-1])
            dur_ms = round((k1 - k0 + 1) * dt * 1000.0, 1)
            w_mm = round(float(np.min(arr[k0:k1 + 1])) * 1000.0, 2)
            episodes.append((k0 // 2 + 1, k1 // 2 + 1, dur_ms, w_mm))
        episodes.sort(key=lambda e: e[3])
    return dict(frames=n_bad, worst_mm=worst_mm, episodes=episodes[:top_n])


def _compute_elbow_kinematics(
    m,
    rig,
    te,
    times: np.ndarray,
    dt: float,
    intro_s: float,
    h: str,
) -> dict:
    """Compute exact upper-arm-to-forearm angle (deg) and angular velocity |d(elbow_ang)/dt| (deg/s)."""
    T = len(times)
    w = m[f'{h}_wrist'][:, :3].astype(np.float64)
    aw_key = f'{h}_arm_world'
    if aw_key in m.files and m[aw_key].shape[0] == T and m[aw_key].shape[1] >= 2:
        aw = m[aw_key].astype(np.float64)
        sh = aw[:, 0]
        el = aw[:, 1]
        u = sh - el
        f = w - el
        un = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        fn = np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        cos_a = np.clip(np.sum((u / un) * (f / fn), axis=1), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
    else:
        arm = rig.arms[h]
        l1, l2 = float(arm.l1), float(arm.l2)
        if te is not None and f'{h}_sh' in te.files:
            t_sh = te[f'{h}_sh_t'].astype(np.float64) if f'{h}_sh_t' in te.files else te['times'].astype(np.float64)
            sh_raw = te[f'{h}_sh'].astype(np.float64)
            sh = np.column_stack([np.interp(times, t_sh, sh_raw[:, c]) for c in range(3)])
        else:
            sh = np.broadcast_to(arm.pre_upper_world[:3, 3], (T, 3)).astype(np.float64)
        d = np.linalg.norm(w - sh, axis=1)
        cos_a = np.clip((l1 * l1 + l2 * l2 - d * d) / max(2.0 * l1 * l2, 1e-9), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))

    vel = np.abs(np.diff(ang) / dt) if T > 1 else np.zeros(1, dtype=np.float64)
    acc = np.abs(np.diff(ang, n=2) / (dt * dt)) if T > 2 else np.zeros(1, dtype=np.float64)

    min_sep = max(1, int(round(0.25 / dt)))
    top_peaks = []
    if len(vel) > 0:
        order = np.argsort(vel)[::-1]
        picked: list[int] = []
        for idx in order:
            k = int(idx)
            if all(abs(k - p) >= min_sep for p in picked):
                picked.append(k)
                f30 = k // 2 + 1
                t_mus = round(float(times[k]) - intro_s, 2)
                ang_k = round(float(max(ang[k], ang[min(k + 1, T - 1)])), 1)
                top_peaks.append((f30, t_mus, ang_k, round(float(vel[k]), 1)))
                if len(top_peaks) >= 5:
                    break

    k_max_ang = int(np.argmax(ang)) if T > 0 else 0
    return dict(
        ang_min_deg=round(float(np.min(ang)), 1) if T > 0 else 0.0,
        ang_p50_deg=round(float(np.median(ang)), 1) if T > 0 else 0.0,
        ang_p95_deg=round(float(np.percentile(ang, 95)), 1) if T > 0 else 0.0,
        ang_max_deg=round(float(np.max(ang)), 1) if T > 0 else 0.0,
        frames_ge_165=int((ang >= 165.0).sum()),
        frames_ge_168=int((ang >= 168.0).sum()),
        frames_ge_177=int((ang >= 177.0).sum()),
        worst_ang_f30=k_max_ang // 2 + 1,
        vel_p50_deg_s=round(float(np.median(vel)), 1),
        vel_p95_deg_s=round(float(np.percentile(vel, 95)), 1),
        vel_p99_deg_s=round(float(np.percentile(vel, 99)), 1),
        vel_max_deg_s=round(float(np.max(vel)), 1),
        pct_over_180_deg_s=round(100.0 * float(np.mean(vel > 180.0)), 2),
        pct_over_250_deg_s=round(100.0 * float(np.mean(vel > 250.0)), 2),
        acc_p99_deg_s2=round(float(np.percentile(acc, 99)), 0),
        top_peaks=top_peaks,
    )


def evaluate_verdict(res: dict) -> dict:
    """Evaluate honest PASS / FAIL verdict against non-negotiable physical & visual hard gates."""
    breaches: list[str] = []
    col = res.get('collisions', {})
    fa = col.get('forearms', {})
    if fa.get('frames', 0) > 0:
        breaches.append(f"forearms_gap<0: {fa['frames']} fr (worst {fa['worst_mm']:.1f} mm)")
    ha = col.get('hands', {})
    if ha.get('frames', 0) > 0 and ha.get('worst_mm', 0.0) < -3.0:
        breaches.append(f"hands_gap<-3mm: {ha['frames']} fr (worst {ha['worst_mm']:.1f} mm)")

    for h in ('L', 'R'):
        ik = col.get('arm_ik', {}).get(h, {})
        if ik.get('arm_ok_false_frames', 0) > 0:
            breaches.append(f"{h}_arm_ok=False: {ik['arm_ok_false_frames']} fr")
        hd = res.get('hands', {}).get(h, {})
        el = hd.get('elbow', {})
        if el.get('frames_ge_177', 0) > 0:
            breaches.append(f"{h}_elbow_ang>=177deg: {el['frames_ge_177']} fr (max {el['ang_max_deg']} deg @ f30={el['worst_ang_f30']})")
        if el.get('vel_max_deg_s', 0.0) > 500.0:
            breaches.append(f"{h}_elbow_vel_max>500deg/s: {el['vel_max_deg_s']:.1f} deg/s")
        if hd.get('n_notes', 0) >= 10:
            sl = hd.get('sloppy', {})
            if sl.get('wrong_key_pct', 0.0) > 3.0:
                breaches.append(f"{h}_wrong_key>3%: {sl['wrong_key_pct']:.2f}%")
            if sl.get('heavy_pen_pct', 0.0) > 5.0:
                breaches.append(f"{h}_heavy_pen>5%: {sl['heavy_pen_pct']:.2f}%")
        sw = hd.get('sideways_press', {})
        if sw.get('solo_long_count', 0) >= 10 and sw.get('solo_skewed_pct', 0.0) > 8.0:
            breaches.append(f"{h}_solo_skewed_press>8%: {sw['solo_skewed_pct']:.1f}% ({sw.get('solo_skewed_count', 0)}/{sw['solo_long_count']})")
        if sw.get('all_long_count', 0) >= 10 and sw.get('all_severe_skew_pct', 0.0) > 5.0:
            breaches.append(f"{h}_severe_skewed_press>5%: {sw['all_severe_skew_pct']:.1f}% ({sw.get('all_severe_skew_count', 0)}/{sw['all_long_count']})")

    return dict(
        verdict='PASS' if not breaches else 'FAIL',
        breaches=breaches,
    )


def _audit_composure(
    W6: np.ndarray,
    Q: np.ndarray,
    act_mask: np.ndarray,
    note_cx_series: np.ndarray,
    wdev_all: np.ndarray,
    valid_fa_all: np.ndarray,
    k_first: int,
    k_last: int,
    dt: float,
    times: np.ndarray,
    intro_s: float,
    side: float,
    play_roll_outward_deg: float,
    play_pitch_floor_deg: float,
) -> dict:
    """Pillar 2: Wrist economy, oscillation/loop rates, idle finger calm, and bidirectional wrist deviation."""
    Wp = W6[k_first:k_last]
    v_xyz = np.linalg.norm(np.diff(Wp[:, :3], axis=0) / dt, axis=1)
    v_rot = np.abs(np.diff(Wp[:, 3:], axis=0) / dt)  # (yaw, pitch, roll) deg/s
    j_xyz = np.linalg.norm(np.diff(Wp[:, :3], n=3, axis=0) / (dt ** 3), axis=1) if len(Wp) > 4 else np.zeros(1)

    win60 = max(2, int(round(1.0 / dt)))
    step30 = max(1, win60 // 2)
    thrash_windows = []
    y_saw_windows = z_pump_windows = xz_loop_windows = xy_loop_windows = 0
    max_y_osc_mm = max_z_osc_mm = 0.0
    n_win_tot = 0
    for s in range(0, max(0, len(Wp) - win60), step30):
        n_win_tot += 1
        seg3 = Wp[s:s + win60, :3] * 1000.0
        dc3 = np.diff(seg3, axis=0)
        path_x = float(np.sum(np.abs(dc3[:, 0])))
        osc_x = path_x - abs(float(seg3[-1, 0] - seg3[0, 0]))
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
    dq_mcp_play = dq[k_first:max(k_first + 1, min(len(dq), k_last)), 1:, 1]
    mcp_vel_p99 = float(np.percentile(dq_mcp_play, 99)) if dq_mcp_play.size else 0.0
    mcp_vel_max = float(np.max(dq_mcp_play)) if dq_mcp_play.size else 0.0
    idle_long_m = ~act_mask[k_first:k_last, 1:]
    q_mcp_long = Q[k_first:k_last, 1:, 1]
    idle_mcp_over_2deg_pct = 100.0 * float(np.mean(q_mcp_long[idle_long_m] > 2.0)) if np.any(idle_long_m) else 0.0
    valid_fa = valid_fa_all[k_first:k_last]
    if np.any(valid_fa):
        udev_p = wdev_all[k_first:k_last][valid_fa]
        ulnar_dev_p95 = float(np.percentile(udev_p, 95))
        ulnar_dev_max = float(np.max(udev_p))
        radial_dev_p95 = float(np.percentile(-udev_p, 95))
        radial_dev_max = float(np.max(-udev_p))
    else:
        ulnar_dev_p95 = ulnar_dev_max = radial_dev_p95 = radial_dev_max = 0.0
    act_any_play = np.any(act_mask[k_first:k_last], axis=1)
    roll_wall_pct = 100.0 * float(np.mean((side * Wp[:, 5]) >= (play_roll_outward_deg - 0.3))) if len(Wp) else 0.0
    pit_floor_pct = 100.0 * float(np.mean(Wp[act_any_play, 4] <= (play_pitch_floor_deg + 0.3))) if np.any(act_any_play) else 0.0

    return dict(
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
        ulnar_dev_p95_deg=round(ulnar_dev_p95, 2),
        ulnar_dev_max_deg=round(ulnar_dev_max, 2),
        radial_dev_p95_deg=round(radial_dev_p95, 2),
        radial_dev_max_deg=round(radial_dev_max, 2),
        roll_wall_pct=round(roll_wall_pct, 2),
        pit_floor_pct=round(pit_floor_pct, 2),
        mcp_vel_p99=round(mcp_vel_p99, 1),
        mcp_vel_max=round(mcp_vel_max, 1),
        idle_mcp_over_2deg_pct=round(idle_mcp_over_2deg_pct, 2),
        top_thrash=sorted(thrash_windows, key=lambda x: x[3], reverse=True)[:4],
    )


def _audit_opening(
    W6: np.ndarray,
    Q: np.ndarray,
    pen_mm: np.ndarray,
    hnotes: list[dict],
    h: str,
    rig,
    g,
    a,
    times: np.ndarray,
    dt: float,
    k_first: int,
    intro_s: float,
    bed_front_y: float | None,
    bed_bottom_z: float | None,
) -> dict:
    """Pillar 4: Opening arc smoothness, handoff jerk, and 3D thigh/keybed clearance."""
    from performer.livelier_faster_rewrite import kernels
    from performer.lap_contact import thigh_slope_deg as _lap_slope_deg

    T = len(times)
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

    intro_kb_frames = intro_th_frames = 0
    intro_kb_max_mm = intro_th_max_mm = 0.0
    intro_land_pen_mm = float(pen_mm[max(0, k_first - 4):min(T, k_first + 10)].max()) if k_first < T else 0.0
    clr_pack = (g.packed['clr_n'], g.packed['clr_w'], g.packed['clr_loc'], g.packed['clr_static'])
    R_rest = kernels.palm_rot3(W6[0, 3], W6[0, 4], W6[0, 5], *a[:4])
    rest_d_z = np.zeros(5, dtype=np.float64)
    rest_d_y = np.zeros(5, dtype=np.float64)
    for di_r in range(5):
        m0r, m1r, m2r = kernels.finger_local_mats(di_r, Q[0, di_r, 0], Q[0, di_r, 1], Q[0, di_r, 2], Q[0, di_r, 3], True, *a[4:17])
        ptsr = kernels.eval_skin_world(di_r, m0r, m1r, m2r, R_rest, W6[0, :3], *clr_pack)
        rest_d_z[di_r] = float(ptsr[:, 2].min())
        rest_d_y[di_r] = float(ptsr[:, 1].mean())
    th_slope = max(0.0, -np.tan(np.radians(float(_lap_slope_deg(h, rig, default=12.0)))))
    t_first_touch = min(float(hnotes[0].get('touch', hnotes[0]['start'] - 0.055)), float(hnotes[0]['start']) - 0.055) + intro_s
    k_intro_lim = max(0, min(T, int(np.searchsorted(times, t_first_touch, side='left'))))
    white_top_h = float(g.white_top_z)
    for ki in range(k_leave, k_intro_lim):
        Ri = kernels.palm_rot3(W6[ki, 3], W6[ki, 4], W6[ki, 5], *a[:4])
        kb_p = th_p = 0.0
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
            dy_back = np.maximum(0.0, rest_d_y[di_r] - ptsi[:, 1])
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

    return dict(
        pure_intro_w_jerk_max=round(pure_intro_wj, 1),
        handoff_w_jerk_max=round(handoff_wj, 1),
        pure_intro_q_jerk_max=round(pure_intro_qj, 0),
        intro_keybed_clip_frames=intro_kb_frames,
        intro_keybed_clip_max_mm=round(intro_kb_max_mm, 1),
        intro_thigh_clip_frames=intro_th_frames,
        intro_thigh_clip_max_mm=round(intro_th_max_mm, 1),
        intro_land_pen_max_mm=round(intro_land_pen_mm, 1),
    )


def _summarize_sideways_press(
    sw_solo_rows: list,
    sw_all_long_rows: list,
    sw_offenders: list,
    sw_all_wdev_gt15: int,
    sw_solo_d1_kink: int,
    sw_solo_d1_n: int,
) -> dict:
    """Pillar 5: Aggregate solo and all-note sideways-skewed press metrics and ranked offenders."""
    sw_solo_arr = np.array(sw_solo_rows, dtype=np.float64) if sw_solo_rows else np.zeros((0, 16), dtype=np.float64)
    sw_all_arr = np.array(sw_all_long_rows, dtype=np.float64) if sw_all_long_rows else np.zeros((0, 16), dtype=np.float64)
    n_solo_l = len(sw_solo_arr)
    n_all_l = len(sw_all_arr)
    if n_solo_l > 0:
        solo_skew_m = sw_solo_arr[:, 13] > 0.5
        solo_skew_cnt = int(solo_skew_m.sum())
        solo_pre_skew_pct = round(100.0 * float(np.mean(sw_solo_arr[solo_skew_m, 15] > 0.5)), 1) if solo_skew_cnt > 0 else 0.0
        solo_q0_p95 = round(float(np.percentile(sw_solo_arr[:, 0], 95)), 1)
        solo_q0_max = round(float(np.max(sw_solo_arr[:, 0])), 1)
        solo_web_p95 = round(float(np.percentile(sw_solo_arr[:, 2], 95)), 1)
        solo_web_max = round(float(np.max(sw_solo_arr[:, 2])), 1)
        solo_xz_p95 = round(float(np.percentile(sw_solo_arr[:, 6], 95)), 1)
        solo_lag_p50 = round(float(np.median(sw_solo_arr[:, 7])), 1)
        solo_lag_p90 = round(float(np.percentile(sw_solo_arr[:, 7], 90)), 1)
        solo_splay_pct = round(100.0 * float(np.mean(sw_solo_arr[:, 8] > 0.5)), 1)
        solo_vgap_pct = round(100.0 * float(np.mean(sw_solo_arr[:, 9] > 0.5)), 1)
        solo_roll_stab_pct = round(100.0 * float(np.mean(sw_solo_arr[:, 10] > 0.5)), 1)
        solo_kink_pct = round(100.0 * float(np.mean(sw_solo_arr[:, 11] > 0.5)), 1)
        solo_twist_pct = round(100.0 * float(np.mean(sw_solo_arr[:, 12] > 0.5)), 1)
        solo_skew_pct = round(100.0 * solo_skew_cnt / n_solo_l, 1)
    else:
        solo_skew_cnt = 0
        solo_pre_skew_pct = solo_q0_p95 = solo_q0_max = solo_web_p95 = solo_web_max = 0.0
        solo_xz_p95 = solo_lag_p50 = solo_lag_p90 = 0.0
        solo_splay_pct = solo_vgap_pct = solo_roll_stab_pct = solo_kink_pct = solo_twist_pct = solo_skew_pct = 0.0

    if n_all_l > 0:
        all_sev_m = sw_all_arr[:, 14] > 0.5
        all_sev_cnt = int(all_sev_m.sum())
        all_sev_pct = round(100.0 * all_sev_cnt / n_all_l, 1)
        all_pre_skew_pct = round(100.0 * float(np.mean(sw_all_arr[all_sev_m, 15] > 0.5)), 1) if all_sev_cnt > 0 else 0.0
        all_q0_gt16_pct = round(100.0 * float(np.mean(sw_all_arr[:, 0] > 16.0)), 1)
        all_web_gt20_pct = round(100.0 * float(np.mean(sw_all_arr[:, 2] > 20.0)), 1)
        all_kink_gt15_pct = round(100.0 * float(np.mean(np.abs(sw_all_arr[:, 4]) > 15.0)), 1)
    else:
        all_sev_cnt = 0
        all_sev_pct = all_pre_skew_pct = all_q0_gt16_pct = all_web_gt20_pct = all_kink_gt15_pct = 0.0

    sw_offenders.sort(key=lambda x: x[0], reverse=True)
    return dict(
        solo_long_count=n_solo_l,
        solo_skewed_count=solo_skew_cnt,
        solo_skewed_pct=solo_skew_pct,
        solo_pre_skewed_pct=solo_pre_skew_pct,
        solo_splay_pct=solo_splay_pct,
        solo_vgap_pct=solo_vgap_pct,
        solo_roll_stab_pct=solo_roll_stab_pct,
        solo_wrist_kink_pct=solo_kink_pct,
        solo_pre_twist_pct=solo_twist_pct,
        solo_q0_p95_deg=solo_q0_p95,
        solo_q0_max_deg=solo_q0_max,
        solo_web_p95_deg=solo_web_p95,
        solo_web_max_deg=solo_web_max,
        solo_xz_poke_p95_deg=solo_xz_p95,
        solo_wrist_lag_p50_mm=solo_lag_p50,
        solo_wrist_lag_p90_mm=solo_lag_p90,
        all_long_count=n_all_l,
        all_severe_skew_count=all_sev_cnt,
        all_severe_skew_pct=all_sev_pct,
        all_severe_pre_skewed_pct=all_pre_skew_pct,
        all_q0_gt16_pct=all_q0_gt16_pct,
        all_web_gt20_pct=all_web_gt20_pct,
        all_wrist_kink_gt15_pct=all_kink_gt15_pct,
        all_notes_wdev_gt15_count=sw_all_wdev_gt15,
        solo_d1_kink_count=sw_solo_d1_kink,
        solo_d1_count=sw_solo_d1_n,
        top_offenders=[r[1:] for r in sw_offenders[:8]],
    )


def audit_run(run_dir: Path, rig_cache: dict | None = None) -> dict:
    run_dir = Path(run_dir)
    m = np.load(run_dir / 'motion.npz', allow_pickle=True)
    pl = json.loads((run_dir / 'plan.json').read_text(encoding='utf-8-sig'))
    rep = json.loads((run_dir / 'report.json').read_text(encoding='utf-8-sig'))
    diag_path = run_dir / 'diagnostics.npz'
    diag = np.load(diag_path, allow_pickle=True) if diag_path.exists() else None
    te_path = run_dir / 'torso_elbows.npz'
    te = np.load(te_path, allow_pickle=True) if te_path.exists() else None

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

    forearms_col = _find_negative_episodes(
        diag['forearms_gap'] if (diag is not None and 'forearms_gap' in diag.files) else None,
        dt, threshold_m=0.0,
    )
    hands_col = _find_negative_episodes(
        diag['hands_gap'] if (diag is not None and 'hands_gap' in diag.files) else None,
        dt, threshold_m=0.0,
    )
    hands_touch_frames = int(hands_col['frames'])
    finger_overlap_col = {}
    arm_ik_col = {}
    lap_pen_col = {}
    elbow_kin = {}
    for h in ('L', 'R'):
        elbow_kin[h] = _compute_elbow_kinematics(m, rig, te, times, dt, intro_s, h)
        fo_frames, fo_worst_mm, fo_worst_f30 = 0, 0.0, 0
        if diag is not None:
            if f'{h}_finger_overlap' in diag.files:
                fo = np.asarray(diag[f'{h}_finger_overlap'], dtype=np.float64)
                if fo.ndim > 1:
                    fo = np.nanmax(fo, axis=tuple(range(1, fo.ndim)))
                fo_mask = np.isfinite(fo) & (fo > 0.0)
                if fo_mask.any():
                    fo_frames = int(fo_mask.sum())
                    k_fo = int(np.argmax(np.where(fo_mask, fo, -1.0)))
                    fo_worst_mm = round(float(fo[k_fo]) * 1000.0, 2)
                    fo_worst_f30 = k_fo // 2 + 1
            elif f'{h}_finger_gap' in diag.files:
                fg = np.asarray(diag[f'{h}_finger_gap'], dtype=np.float64)
                if fg.ndim > 1:
                    fg = np.nanmin(fg, axis=tuple(range(1, fg.ndim)))
                fg_mask = np.isfinite(fg) & (fg < 0.0)
                if fg_mask.any():
                    fo_frames = int(fg_mask.sum())
                    k_fo = int(np.argmin(np.where(fg_mask, fg, 1.0)))
                    fo_worst_mm = round(float(-fg[k_fo]) * 1000.0, 2)
                    fo_worst_f30 = k_fo // 2 + 1
        finger_overlap_col[h] = dict(frames=fo_frames, worst_mm=fo_worst_mm, worst_f30=fo_worst_f30)
        aok_false = int((~np.asarray(m[f'{h}_arm_ok'], dtype=bool)).sum()) if f'{h}_arm_ok' in m.files else 0
        arm_ik_col[h] = dict(
            arm_ok_false_frames=aok_false,
            elbow_ge_168_frames=elbow_kin[h]['frames_ge_168'],
            elbow_ge_177_frames=elbow_kin[h]['frames_ge_177'],
            worst_ang_deg=elbow_kin[h]['ang_max_deg'],
            worst_ang_f30=elbow_kin[h]['worst_ang_f30'],
        )
        if f'{h}_lap_penetration' in m.files:
            lp = np.asarray(m[f'{h}_lap_penetration'], dtype=np.float64)
            lp_mask = np.isfinite(lp) & (lp > 0.001)
            lap_pen_col[h] = dict(
                frames=int(lp_mask.sum()),
                max_mm=round(float(np.max(lp)) * 1000.0, 2) if len(lp) else 0.0,
            )
        else:
            lap_pen_col[h] = dict(frames=0, max_mm=0.0)

    es_raw = (rep.get('motion') or {}).get('elbow_swing') or rep.get('elbow_swing') or {}
    elbow_swing_col = {}
    if isinstance(es_raw, dict):
        for h in ('L', 'R'):
            hd_es = es_raw.get(h, {})
            if isinstance(hd_es, dict):
                elbow_swing_col[h] = dict(
                    blocked=int(hd_es.get('blocked', 0)),
                    stretch=int(hd_es.get('stretch', 0)),
                )

    pc_bed = rig.data.get('piano_clearance') or {}
    bed_front_y = float(pc_bed['front_y']) if 'front_y' in pc_bed else None
    bed_bottom_z = float(pc_bed['bottom_z']) if 'bottom_z' in pc_bed else None
    key_mech = _audit_key_mechanics(kd, dt, times, kp_idx, pl['notes'], intro_s)
    # Pre-index all note onsets per pitch across both hands so rapid same-key re-strikes
    # clamp the key-bottom search window cleanly.
    starts_by_pitch: dict[int, list[float]] = {}
    for rn in pl['notes']:
        starts_by_pitch.setdefault(int(rn['pitch']), []).append(float(rn['start']) + intro_s)
    for plist in starts_by_pitch.values():
        plist.sort()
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
            hands_out[h] = dict(n_notes=0, elbow=elbow_kin[h])
            continue

        k_first = int(np.clip(np.searchsorted(times, hnotes[0]['start'] + intro_s, side='left'), 0, T - 1))
        k_last = int(np.clip(np.searchsorted(times, max(n['physical_release'] for n in hnotes) + intro_s, side='right'), k_first + 1, T))

        # --- Pillar 1: Sloppy / Wrong-Key Playing (synchronized with visual key_depth) ---
        wrong_key = []
        ghost_air = []
        heavy_pen = []
        sloppy_ids = set()
        staggers = []
        # Pillar 3/4 strike biomechanics & slow-touch strata
        str_pip_yield = {'strong_arched': [], 'weak_arched': [], 'flat_extended': []}
        str_roll_assist = {'d23': [], 'd45': [], 'd1': []}
        str_z_drop = {'strong_arched': [], 'weak_arched': [], 'flat_extended': []}
        slow_d_lift, slow_d_pip, slow_d_wz, slow_d_pit = [], [], [], []
        h_starts = [float(rn['start']) for rn in hnotes]

        # Precompute exact 3D palm-vs-forearm bidirectional wrist deviation (+ulnar, -radial),
        # neutral per-digit fingertip X offsets (for wrist lateral lag), and rig web calibration.
        from performer.livelier_faster_rewrite.config import (
            PLAY_PITCH_FLOOR_DEG,
            PLAY_PITCH_NOMINAL_DEG,
            PLAY_ROLL_NOMINAL_DEG,
            PLAY_ROLL_OUTWARD_DEG,
            SHAPE_CURVED,
        )
        m0_mid_ref, _, _ = kernels.finger_local_mats(2, 0.0, 0.0, 0.0, 0.0, True, *a[4:17])
        mcp3_loc = m0_mid_ref[:3, 3].copy()
        R_nom_h = kernels.palm_rot3(0.0, PLAY_PITCH_NOMINAL_DEG, PLAY_ROLL_NOMINAL_DEG * side, *a[:4])
        nom_dx_h = np.zeros(5, dtype=np.float64)
        for di_n in range(5):
            qa_n = SHAPE_CURVED[di_n + 1]
            m0n, m1n, m2n = kernels.finger_local_mats(di_n, qa_n[0], qa_n[1], qa_n[2], qa_n[3], True, *a[4:17])
            ptsn = kernels.eval_skin_world(di_n, m0n, m1n, m2n, R_nom_h, np.zeros(3, dtype=np.float64), *a[17:21])
            nom_dx_h[di_n] = kernels.boltzmann_pad_contact(ptsn, 0.0015)[0]
        w_rest_h = g.packed['web_rest']
        w_slope_h = g.packed['web_slope']
        w_sign_h = g.packed['web_wsign']
        roll_out_all = side * W6[:, 5]
        has_arm_w = (f'{h}_arm_world' in m.files) and (m[f'{h}_arm_world'].shape[0] == T)
        wdev_all = np.zeros(T, dtype=np.float64)
        valid_fa_all = np.zeros(T, dtype=bool)
        if has_arm_w:
            el_all = np.asarray(m[f'{h}_arm_world'], dtype=np.float64)[:, 1, :]
            fx_all = W6[:, 0] - el_all[:, 0]
            fy_all = W6[:, 1] - el_all[:, 1]
            valid_fa_all = fy_all > 0.03
            fyaw_all = np.degrees(np.arctan2(fx_all, np.maximum(fy_all, 1e-4)))
            for kf in range(T):
                if valid_fa_all[kf]:
                    Rf = kernels.palm_rot3(W6[kf, 3], W6[kf, 4], W6[kf, 5], *a[:4])
                    vp = Rf @ mcp3_loc
                    pxy = float(np.degrees(np.arctan2(vp[0], max(vp[1], 1e-4))))
                    wdev_all[kf] = side * (pxy - float(fyaw_all[kf]))

        # Pre-index per-note physical active windows [t_st - 0.025, t_rel + 0.010] to distinguish
        # pure solo single-finger strikes (n_sim == 1) from chords & held-overlap spans (n_sim >= 2).
        h_win_st = np.array([float(rn['start']) + intro_s for rn in hnotes], dtype=np.float64)
        h_win_rel = np.array([float(rn.get('key_release', rn['physical_release'])) + intro_s for rn in hnotes], dtype=np.float64)

        # Pillar 5 ("偏手后再按键") accumulators
        sw_solo_rows = []
        sw_all_long_rows = []
        sw_all_wdev_gt15 = 0
        sw_solo_d1_kink = 0
        sw_solo_d1_n = 0
        sw_offenders = []

        act_mask = np.zeros((T, 5), dtype=bool)
        note_cx_series = np.full(T, np.nan, dtype=np.float64)

        for idx_n, n in enumerate(hnotes):
            di = int(n['finger']) - 1
            p = int(n['pitch'])
            t_plan = float(n['start']) + intro_s
            t_touch_plan = float(n.get('touch', n['start'] - 0.035)) + intro_s
            t_rel_plan = float(n.get('key_release', n['physical_release'])) + intro_s

            if p in kp_idx:
                plist_p = starts_by_pitch.get(p, ())
                nxt_idx = int(np.searchsorted(plist_p, t_plan + 0.015, side='right')) if plist_p else 0
                t_next_sp = plist_p[nxt_idx] if nxt_idx < len(plist_p) else None
                k_st, stag_ms = _find_actual_key_bottom_frame(
                    kd[:, kp_idx[p]], times, t_plan, t_next_same_pitch=t_next_sp,
                )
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

            # --- Pillar 5: Sideways-Skewed Pre-Press & Strike ("偏手后再按键") ---
            t_st_k = float(times[k_st])
            n_sim = int(np.sum((h_win_st - 0.030 <= t_st_k) & (h_win_rel + 0.010 >= t_st_k)))
            is_solo = (n_sim <= 1)
            # True visual key-contact onset frame k_ct (before keybed depression begins)
            k_ct = max(0, k_st - 3)
            if p in kp_idx and k_st > 0:
                kd_p = kd[:, kp_idx[p]]
                k_scan = k_st
                while k_scan > max(0, k_st - 8) and kd_p[k_scan] > 0.0005:
                    k_scan -= 1
                k_ct = min(k_st, k_scan)
            k_pre_sw = max(0, k_ct - 6)

            q0_st = abs(float(Q[k_st, di, 0]))
            q0_ct = abs(float(Q[k_ct, di, 0]))
            wdev_st = float(wdev_all[k_st]) if valid_fa_all[k_st] else 0.0
            wdev_ct = float(wdev_all[k_ct]) if valid_fa_all[k_ct] else 0.0
            wdev_pr = float(wdev_all[k_pre_sw]) if valid_fa_all[k_pre_sw] else wdev_st
            dwdev_pre = abs(wdev_st - wdev_pr)
            roll_st = float(roll_out_all[k_st])
            roll_ct = float(roll_out_all[k_ct])
            p_mcp_w = R @ m0[:3, 3] + W6[k_st, :3]
            dz_mcp = max(float(p_mcp_w[2]) - float(cz), 0.010)
            xz_poke = float(np.degrees(np.arctan2(abs(float(cx) - float(p_mcp_w[0])), dz_mcp)))
            lag_mm = abs(kx_mid - float(nom_dx_h[di]) - float(W6[k_st, 0])) * 1000.0
            if abs(wdev_st) > 15.0:
                sw_all_wdev_gt15 += 1

            if di == 0:
                if is_solo:
                    sw_solo_d1_n += 1
                    if abs(wdev_st) > 15.0:
                        sw_solo_d1_kink += 1
            else:
                webs_n = []
                if di >= 2:
                    pa_w = di - 1
                    webs_n.append(float(w_rest_h[pa_w] + w_slope_h[pa_w] * (w_sign_h[di] * Q[k_st, di, 0] - w_sign_h[di - 1] * Q[k_st, di - 1, 0])))
                if di <= 3:
                    pa_w = di
                    webs_n.append(float(w_rest_h[pa_w] + w_slope_h[pa_w] * (w_sign_h[di + 1] * Q[k_st, di + 1, 0] - w_sign_h[di] * Q[k_st, di, 0])))
                adj_web = max(webs_n) if webs_n else 0.0

                fl_splay = (q0_st > 14.0) or ((q0_st > 11.5) and (xz_poke > 24.0))
                fl_vgap = (adj_web > 16.0)
                fl_roll_stab = (roll_st > 13.5) and (q0_st > 10.0)
                fl_kink = (abs(wdev_st) > 15.0)
                fl_pre_twist = (dwdev_pre > 12.0) and ((abs(wdev_st) > 12.0) or (q0_st > 12.0))
                fl_solo_skew = fl_splay or fl_vgap or fl_roll_stab or fl_kink
                fl_severe = (
                    (q0_st > 18.0) or (adj_web > 20.0)
                    or ((roll_st > 14.5) and (q0_st > 14.0))
                    or (abs(wdev_st) > 17.0)
                )
                pre_skewed = (q0_ct > 10.0) or (abs(wdev_ct) > 12.0) or ((roll_ct > 13.0) and (q0_ct > 8.0))
                sw_row = (
                    q0_st, q0_ct, adj_web, roll_st, wdev_st, dwdev_pre, xz_poke, lag_mm,
                    1.0 if fl_splay else 0.0,
                    1.0 if fl_vgap else 0.0,
                    1.0 if fl_roll_stab else 0.0,
                    1.0 if fl_kink else 0.0,
                    1.0 if fl_pre_twist else 0.0,
                    1.0 if fl_solo_skew else 0.0,
                    1.0 if fl_severe else 0.0,
                    1.0 if pre_skewed else 0.0,
                )
                sw_all_long_rows.append(sw_row)
                if is_solo:
                    sw_solo_rows.append(sw_row)
                if (is_solo and fl_solo_skew) or fl_severe:
                    tags = []
                    if fl_splay:
                        tags.append('SPLAY')
                    if fl_vgap:
                        tags.append('VGAP')
                    if fl_roll_stab:
                        tags.append('ROLL')
                    if fl_kink:
                        tags.append('ULN' if wdev_st > 0 else 'RAD')
                    if fl_pre_twist:
                        tags.append('TWIST')
                    sev_score = (
                        (q0_st / 14.0) + (max(0.0, adj_web - 10.0) / 10.0)
                        + (abs(wdev_st) / 15.0) + (max(0.0, xz_poke - 20.0) / 20.0)
                        + (0.35 if is_solo else 0.0)
                    )
                    sw_offenders.append((
                        sev_score, k_st // 2 + 1, round(t_st_k - intro_s, 2),
                        'SOLO' if is_solo else f'SIM{n_sim}',
                        di + 1, _p2n(p),
                        round(q0_st, 1), round(adj_web, 1), round(roll_st, 1),
                        round(wdev_st, 1), round(xz_poke, 1), round(lag_mm, 0),
                        '+'.join(tags),
                    ))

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

            # Slow-touch kinematics (IOI >= 0.40 s, long fingers)
            if di > 0:
                ioi_p = (h_starts[idx_n] - h_starts[idx_n - 1]) if idx_n > 0 else 9.9
                ioi_n = (h_starts[idx_n + 1] - h_starts[idx_n]) if idx_n + 1 < len(h_starts) else 9.9
                if min(ioi_p, ioi_n) >= 0.40:
                    k_t0 = max(0, int(np.searchsorted(times, t_touch_plan, side='left')) - 2)
                    slow_d_lift.append(float(Q[k_st, di, 1] - Q[k_t0, di, 1]))
                    slow_d_pip.append(float(Q[k_st, di, 2] - Q[k_t0, di, 2]))
                    slow_d_wz.append(float((W6[k_st, 2] - W6[k_t0, 2]) * 1000.0))
                    slow_d_pit.append(float(W6[k_st, 4] - W6[k_t0, 4]))

        composure_out = _audit_composure(
            W6, Q, act_mask, note_cx_series, wdev_all, valid_fa_all,
            k_first, k_last, dt, times, intro_s, side,
            PLAY_ROLL_OUTWARD_DEG, PLAY_PITCH_FLOOR_DEG,
        )
        opening_out = _audit_opening(
            W6, Q, pen_mm, hnotes, h, rig, g, a, times, dt, k_first, intro_s, bed_front_y, bed_bottom_z,
        )
        sideways_out = _summarize_sideways_press(
            sw_solo_rows, sw_all_long_rows, sw_offenders, sw_all_wdev_gt15, sw_solo_d1_kink, sw_solo_d1_n,
        )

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
            elbow=elbow_kin[h],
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
            composure=composure_out,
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
                slow_touch=dict(
                    n_slow=len(slow_d_lift),
                    d_lift_med_deg=round(float(np.median(slow_d_lift)), 2) if slow_d_lift else 0.0,
                    d_pip_med_deg=round(float(np.median(slow_d_pip)), 2) if slow_d_pip else 0.0,
                    d_wz_med_mm=round(float(np.median(slow_d_wz)), 2) if slow_d_wz else 0.0,
                    d_pit_med_deg=round(float(np.median(slow_d_pit)), 2) if slow_d_pit else 0.0,
                ),
            ),
            opening=opening_out,
            sideways_press=sideways_out,
        )

    collisions = dict(
        forearms=forearms_col,
        hands=hands_col,
        finger_overlap=finger_overlap_col,
        arm_ik=arm_ik_col,
        lap_penetration=lap_pen_col,
        elbow_swing=elbow_swing_col,
    )
    res = dict(
        run=run_dir.name,
        omitted=int(rep['listening']['omitted']),
        source_notes=int(rep['listening']['source_notes']),
        hands_touch_frames=hands_touch_frames,
        collisions=collisions,
        key_mechanics=key_mech,
        hands=hands_out,
    )
    res['verdict_info'] = evaluate_verdict(res)
    res['verdict'] = res['verdict_info']['verdict']
    return res


def print_report(res: dict) -> None:
    km = res['key_mechanics']
    col = res['collisions']
    vi = res['verdict_info']
    fa = col['forearms']
    ha = col['hands']
    print(f"\n================================================================================")
    print(f"MOTION QUALITY AUDIT: {res['run']}  (omitted={res['omitted']}/{res['source_notes']} | VERDICT={vi['verdict']})")
    print(f"  [0. HARD COLLISIONS & BODY INTEGRITY]")
    print(f"      forearms_gap<0: {fa['frames']} fr (worst {fa['worst_mm']:.1f} mm) | episodes(f30_s,f30_e,ms,mm)={fa['episodes']}")
    print(f"      hands_gap<0:    {ha['frames']} fr (worst {ha['worst_mm']:.1f} mm) | episodes(f30_s,f30_e,ms,mm)={ha['episodes']}")
    for h in ('L', 'R'):
        fo = col['finger_overlap'][h]
        ik = col['arm_ik'][h]
        lp = col['lap_penetration'][h]
        es = col.get('elbow_swing', {}).get(h, {})
        es_str = f" | elbow_swing blocked={es['blocked']}, stretch={es['stretch']}" if es else ''
        print(f"      [{h}] finger_overlap={fo['frames']} fr (worst {fo['worst_mm']:.1f} mm @ f30={fo['worst_f30']}) | arm_ok=False: {ik['arm_ok_false_frames']} fr | elbow>=168/177: {ik['elbow_ge_168_frames']}/{ik['elbow_ge_177_frames']} fr (max {ik['worst_ang_deg']} deg @ f30={ik['worst_ang_f30']}) | lap_pen={lp['frames']} fr (max {lp['max_mm']:.1f} mm){es_str}")

    for h in ('L', 'R'):
        hd = res['hands'][h]
        el = hd['elbow']
        print(f"\n  [{h}] n={hd['n_notes']}")
        print(f"    1. ELBOW FLEXION & VELOCITY ('小臂和大臂夹角变化率'): ang min/p50/p95/max={el['ang_min_deg']}/{el['ang_p50_deg']}/{el['ang_p95_deg']}/{el['ang_max_deg']} deg (>=165/177: {el['frames_ge_165']}/{el['frames_ge_177']} fr)")
        print(f"       |d(ang)/dt| p50/p95/p99/max={el['vel_p50_deg_s']}/{el['vel_p95_deg_s']}/{el['vel_p99_deg_s']}/{el['vel_max_deg_s']} deg/s | >180: {el['pct_over_180_deg_s']:.2f}% | >250: {el['pct_over_250_deg_s']:.2f}% | |d2/dt2| p99={el['acc_p99_deg_s2']:.0f} deg/s2")
        if el['top_peaks']:
            print(f"       top elbow peaks (f30,t,ang,vel): {el['top_peaks']}")
        if hd['n_notes'] == 0:
            continue
        sl = hd['sloppy']
        cp = hd['composure']
        sc = hd['strength_curvature']
        op = hd['opening']
        print(f"    2. SLOPPY ('乱弹'): wrong_key={sl['wrong_key_count']} ({sl['wrong_key_pct']:.2f}%) | ghost_air={sl['ghost_air_count']} ({sl['ghost_air_pct']:.2f}%) | heavy_pen(>5mm)={sl['heavy_pen_count']} ({sl['heavy_pen_pct']:.2f}%) | ANY={sl['any_sloppy_pct']:.2f}%")
        print(f"       ce p95/p99/max={sl['ce_p95_mm']}/{sl['ce_p99_mm']}/{sl['ce_max_mm']} mm | pen>3mm={sl['pen_over_3mm_frames']} fr (max={sl['pen_max_mm']} mm) | rolled={sl['rolled_notes_pct']}% (p95_stag={sl['roll_stagger_p95_ms']} ms)")
        if sl['top_offenders']:
            print(f"       top offenders (f30,t,d,p,dx,dy,dz,ce,pen): {sl['top_offenders'][:5]}")
        print(f"    3. COMPOSURE ('从容度'): wrist_spd p50/p95/p99={cp['wrist_spd_p50']}/{cp['wrist_spd_p95']}/{cp['wrist_spd_p99']} m/s | frantic(>0.85)={cp['frantic_pct']:.2f}% | thrash_1s={cp['thrash_1s_windows']} ({cp['thrash_rate_pct']}%, max={cp['thrash_max_osc_mm']:.0f} mm) | econ_ratio={cp['wrist_economy_ratio']}")
        print(f"       loops & osc: y_saw={cp['y_saw_windows']} (max {cp['max_y_osc_mm']:.0f}mm) | z_pump={cp['z_pump_windows']} (max {cp['max_z_osc_mm']:.0f}mm) | xz_loops={cp['xz_loop_windows']} | xy_loops={cp['xy_loop_windows']}")
        print(f"       rot_vel p95 (yaw/pit/rol)={cp['yaw_vel_p95']}/{cp['pitch_vel_p95']}/{cp['roll_vel_p95']} deg/s | idle_vel p95 (mcp/pip)={cp['idle_mcp_vel_p95']}/{cp['idle_pip_vel_p95']} deg/s | w_jerk_p95={cp['wrist_jerk_p95']} m/s3")
        print(f"       visual_realism: ulnar_dev p95/max={cp['ulnar_dev_p95_deg']:.1f}/{cp['ulnar_dev_max_deg']:.1f} deg | radial_dev p95/max={cp['radial_dev_p95_deg']:.1f}/{cp['radial_dev_max_deg']:.1f} deg | roll_wall={cp['roll_wall_pct']:.2f}% | pit_floor={cp['pit_floor_pct']:.2f}% | mcp_vel p99/max={cp['mcp_vel_p99']:.0f}/{cp['mcp_vel_max']:.0f} deg/s | idle_mcp>2deg={cp['idle_mcp_over_2deg_pct']:.2f}%")
        st = sc.get('slow_touch', {})
        print(f"    4. STRENGTH x CURVATURE & OPENING: pip_yield strong={sc['pip_yield_strong_arched_deg']:+.2f} | weak={sc['pip_yield_weak_arched_deg']:+.2f} | flat={sc['pip_yield_flat_extended_deg']:+.2f} deg | roll d1/d23/d45={sc['roll_posture_d1_deg']:+.2f}/{sc['roll_assist_d23_deg']:+.2f}/{sc['roll_assist_d45_deg']:+.2f} deg")
        if st.get('n_slow', 0) > 0:
            print(f"       slow_touch (IOI>=0.4s, n={st['n_slow']}): d_lift={st['d_lift_med_deg']:+.2f} deg | d_pip={st['d_pip_med_deg']:+.2f} deg | d_wz={st['d_wz_med_mm']:+.2f} mm | d_pit={st['d_pit_med_deg']:+.2f} deg")
        print(f"       opening: pure_intro w_jerk={op['pure_intro_w_jerk_max']} | handoff={op['handoff_w_jerk_max']} | thigh_clip={op['intro_thigh_clip_frames']} fr ({op['intro_thigh_clip_max_mm']}mm) | keybed_clip={op['intro_keybed_clip_frames']} fr ({op['intro_keybed_clip_max_mm']}mm) | land_pen={op['intro_land_pen_max_mm']}mm")
        sw = hd.get('sideways_press', {})
        if sw:
            print(f"    5. SIDEWAYS-SKEWED PRESS ('偏手后再按键'):")
            print(f"       SOLO (d2..5, n={sw['solo_long_count']}): skewed={sw['solo_skewed_count']} ({sw['solo_skewed_pct']:.1f}%, pre-skewed@touch={sw['solo_pre_skewed_pct']:.1f}%) | splay={sw['solo_splay_pct']:.1f}% | v_gap={sw['solo_vgap_pct']:.1f}% | roll_stab={sw['solo_roll_stab_pct']:.1f}% | wrist_kink={sw['solo_wrist_kink_pct']:.1f}% | pre_twist={sw['solo_pre_twist_pct']:.1f}%")
            print(f"       SOLO geom: |q0| p95/max={sw['solo_q0_p95_deg']:.1f}/{sw['solo_q0_max_deg']:.1f} deg | web_lat p95/max={sw['solo_web_p95_deg']:.1f}/{sw['solo_web_max_deg']:.1f} deg | xz_poke p95={sw['solo_xz_poke_p95_deg']:.1f} deg | wrist_lag p50/p90={sw['solo_wrist_lag_p50_mm']:.1f}/{sw['solo_wrist_lag_p90_mm']:.1f} mm")
            print(f"       ALL (incl. chords/rolled-pins, d2..5 n={sw['all_long_count']}): severe={sw['all_severe_skew_count']} ({sw['all_severe_skew_pct']:.1f}%, pre-skewed={sw['all_severe_pre_skewed_pct']:.1f}%) | |q0|>16={sw['all_q0_gt16_pct']:.1f}% | web>20={sw['all_web_gt20_pct']:.1f}% | |wdev|>15={sw['all_wrist_kink_gt15_pct']:.1f}%")
            if sw.get('top_offenders'):
                print(f"       top skewed (f30,t,mode,d,p,q0,web,roll,wdev,xz,lag,flags): {sw['top_offenders'][:6]}")

    print(f"\n  [KEY MECHANICS] down_v_bot/v_pk={km['down_bottom_v_ratio_med']:.3f} | depth p10..p90={km['down_depth_p10_mm']:.2f}..{km['down_depth_p90_mm']:.2f} mm (spread={km['down_depth_spread_mm']:.2f} mm) | loud-soft={km['loud_minus_soft_mm']:+.2f} mm | return={km['return_dur_med_ms']:.1f} ms | AV lag 80%={km['av_escapement80_lag_med_ms']:+.1f} ms")
    if vi['verdict'] == 'PASS':
        print(f"  >>> VERDICT: PASS (0 hard gate breaches) <<<")
    else:
        print(f"  >>> VERDICT: FAIL ({len(vi['breaches'])} hard gate breaches): <<<")
        for b in vi['breaches']:
            print(f"      - {b}")


def main():
    ap = argparse.ArgumentParser(description='5-pillar quantitative visual & physical piano motion quality audit.')
    ap.add_argument('runs', nargs='+', help='One or more solved run directories containing motion.npz, plan.json, report.json')
    ap.add_argument('--strict', action='store_true', help='Exit with non-zero status code (1) if any run returns FAIL')
    ap.add_argument('--json', dest='json_out', default=None, help='Optional path to dump structured JSON results')
    args = ap.parse_args()

    rig_cache = {}
    results = []
    any_fail = False
    for r in args.runs:
        res = audit_run(Path(r), rig_cache=rig_cache)
        results.append(res)
        print_report(res)
        if res['verdict'] != 'PASS':
            any_fail = True

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.strict and any_fail:
        sys.exit(1)


if __name__ == '__main__':
    main()
