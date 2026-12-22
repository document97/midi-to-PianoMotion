"""Layer-1 note hygiene, grand-piano key damping profiles, B-spline utilities, and stillness weights."""
import math

import numpy as np
from numba import njit
from scipy.interpolate import BSpline

from .config import (
    DIGIT_PRESS_STRENGTH,
    KEY_RETURN_ASYM_EXP,
    KEY_RETURN_VISCOUS_S,
    PEDAL_ARP_MIN_HOLD_L_S,
    PEDAL_ARP_MIN_HOLD_R_S,
    ROLL_CHORD_EDGE_TOL_M,
    ROLL_MIN_STEP_S,
    ROLL_PAIR_EDGE_TOL_M,
    ROLL_STEP_S,
    ROLL_TRIPLE_EDGE_TOL_M,
    ROLL_TRIPLE_FAST_EDGE_TOL_M,
    TOUCH_LEAD_LOUD_S,
    TOUCH_LEAD_SOFT_S,
)
from .geometry import is_black_pitch


def _gauss_1d(arr, dt, tau):
    if len(arr) < 3 or tau <= 1e-6:
        return np.asarray(arr, dtype=np.float64).copy()
    sig = max(0.5, float(tau) / max(float(dt), 1e-6))
    r = max(1, int(math.ceil(3.0 * sig)))
    kx = np.arange(-r, r + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sig) ** 2)
    ker /= ker.sum()
    return np.convolve(np.pad(np.asarray(arr, dtype=np.float64), r, mode='edge'), ker, mode='valid')


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def effective_pair_span(mps, da, db, pa, pb, tol=0.0):
    """Rig-proportional effective lateral span between 0-indexed digits (da, db).

    When a short thumb or outer finger (d4/d5) presses a raised black key paired with a
    white-key finger, diagonal Y-depth offset foreshortens lateral reach proportionally
    to the rig's measured inter-digit span ``mps[da, db]``.
    """
    base = float(mps[da, db])
    ba = is_black_pitch(pa)
    bb = is_black_pitch(pb)
    if (da == 0 and ba and not bb) or (db == 0 and bb and not ba):
        base *= 0.90
    elif (da >= 3 and ba and not bb) or (db >= 3 and bb and not ba):
        base *= 0.94
    return base + float(tol)


@njit(cache=True, nogil=True)
def key_downstroke_profile(u, v_u, lev):
    """Grand-piano mechanical key downstroke response in ``[0, 1]`` with zero-velocity felt landing.

    Strong arched fingers (``lev ~ 1.0``) overcome initial key inertia & escapement briskly,
    while weaker/flattened touches (``lev ~ 0.55``) exhibit greater resistance-damped lag before
    settling smoothly (``f'(1) = 0``) into the wool keybed felt.
    """
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    p_dn = 1.0 + 0.30 * (1.0 - lev) + 0.16 * (1.0 - v_u)
    ue = u ** p_dn
    q_u = ue * ue * ue * (10.0 + ue * (-15.0 + 6.0 * ue))
    s_u = ue * ue * (3.0 - 2.0 * ue)
    crisp = 0.18 * v_u * lev
    if crisp < 0.0:
        crisp = 0.0
    elif crisp > 0.20:
        crisp = 0.20
    return (1.0 - crisp) * q_u + crisp * s_u


@njit(cache=True, nogil=True)
def key_return_profile(u):
    """Asymmetric C2 viscous-damped grand-piano key return in ``[1, 0]``.

    Escapes the keybed felt smoothly (``f'(0)=0``), rises briskly through mid-stroke, then
    decelerates gently into the upper felt rail (``f'(1)=0``) with ``t(95->50) / t(50->5) < 0.78``.
    """
    if u <= 0.0:
        return 1.0
    if u >= 1.0:
        return 0.0
    w = 1.0 - (1.0 - u) ** KEY_RETURN_ASYM_EXP
    return 1.0 - w * w * w * (10.0 + w * (-15.0 + 6.0 * w))


@njit(cache=True, nogil=True)
def note_key_travel(v_u, lev):
    """Physical keybed travel depth (m) combining velocity & digit-curvature felt compression."""
    return 0.0088 + 0.00125 * v_u + 0.00060 * (lev - 0.55)


# ==============================================================================
# Layer 1: Note & Chord Hygiene + 128-Key Depth Tracks
# ==============================================================================
def clean_hand_notes(notes_hand, keys_raw, hand, max_pair_span=None):
    """Enforce velocity-scaled downstroke lead, rig-measured ergonomic chord rolling, proportional
    pedal-sustain air-time (preserving grounded accompaniment holds without 40 ms staccato pecks),
    and collision-free releases so depressed fingertips never drag across keys."""
    side = -1.0 if hand == 'L' else 1.0
    ordered = []
    for n in notes_hand.values():
        vel = float(getattr(n, 'velocity', 72))
        v_u = max(0.0, min(1.0, (vel - 40.0) / 65.0))
        max_lead = TOUCH_LEAD_SOFT_S + v_u * (TOUCH_LEAD_LOUD_S - TOUCH_LEAD_SOFT_S)
        t_on = float(n.onset)
        t_touch = max(float(n.touch), t_on - max_lead)
        if t_touch > t_on - 0.015:
            t_touch = min(float(n.touch), t_on - 0.015)
        ordered.append(dict(
            id=n.id, pitch=int(n.pitch), finger=int(n.digit), velocity=vel,
            start=t_on, touch=t_touch,
            phys_rel=max(t_on + 0.025, float(n.release)),
            ped_rel=max(t_on + 0.025, float(getattr(n, 'pedal_release', n.release))),
            eer=max(t_on + 0.025, float(getattr(n, 'earliest_release', n.release))),
            release=max(t_on + 0.025, float(getattr(n, 'score_end', n.release))),
            roll_id=0, roll_part=0, roll_sz=1, roll_group_keys=None,
            roll_base_touch=None, roll_end_start=None,
        ))
    ordered.sort(key=lambda r: (r['start'], r['pitch']))
    n_ord = len(ordered)

    # Pass 0: Rig-measured ergonomic rolling for physically over-span simultaneous chords
    if max_pair_span is not None and n_ord >= 2:
        mps = np.asarray(max_pair_span, dtype=np.float64)
        next_roll_id = 1
        ci = 0
        while ci < n_ord:
            cj = ci + 1
            while cj < n_ord and ordered[cj]['start'] - ordered[ci]['start'] < 0.020:
                cj += 1
            sz = cj - ci
            if sz >= 2:
                cluster = sorted(ordered[ci:cj], key=lambda r: r['pitch'])
                c_xs = [0.5 * (keys_raw[r['pitch'] - 21, 0] + keys_raw[r['pitch'] - 21, 1]) for r in cluster]
                t_base = float(cluster[0]['start'])
                next_touch = float(ordered[cj]['touch']) if cj < n_ord else (t_base + 0.60)
                avail = max(0.0, next_touch - t_base - 0.080)
                max_dur = max(float(r['release']) - t_base for r in cluster)
                fast_triple = (sz == 3 and (avail < 0.12 or max_dur < 0.22))

                def _pair_ok(ia, ib):
                    da = cluster[ia]['finger'] - 1
                    db = cluster[ib]['finger'] - 1
                    if da == db:
                        return False
                    is_outer = (da == 0 and db == 4) or (da == 4 and db == 0)
                    is_long = (da > 0 and db > 0)
                    non_outer_tol = min(0.0065, 0.14 * float(mps[da, db])) if is_long else 0.012
                    if sz == 2:
                        tol = ROLL_PAIR_EDGE_TOL_M if is_outer else non_outer_tol
                    elif sz == 3:
                        tol = (ROLL_TRIPLE_FAST_EDGE_TOL_M if fast_triple else ROLL_TRIPLE_EDGE_TOL_M) if is_outer else non_outer_tol
                    else:
                        tol = ROLL_CHORD_EDGE_TOL_M
                    pa = cluster[ia]['pitch']
                    pb = cluster[ib]['pitch']
                    return abs(c_xs[ia] - c_xs[ib]) <= effective_pair_span(mps, da, db, pa, pb, tol=tol)

                infeasible = any(not _pair_ok(ia, ib) for ia in range(sz) for ib in range(ia + 1, sz))
                if infeasible:
                    # Concert-pianist chord breaking:
                    # - A full 1-by-1 sweep needs (sz - 1) * ROLL_STEP_S plus ~0.10 s for top-note keybed
                    #   dwell & departure glide; when faster than that, pack consecutive mutually feasible
                    #   notes into maximal sub-grips so the top note lands cleanly without rushing.
                    if sz >= 3 and avail < (sz - 1) * ROLL_STEP_S + 0.100:
                        groups = []
                        cur_g = [0]
                        for k_idx in range(1, sz):
                            if all(_pair_ok(prev_k, k_idx) for prev_k in cur_g):
                                cur_g.append(k_idx)
                            else:
                                groups.append(cur_g)
                                cur_g = [k_idx]
                        groups.append(cur_g)
                    else:
                        groups = [[k] for k in range(sz)]
                    G = len(groups)
                    if G >= 2:
                        rid = next_roll_id
                        next_roll_id += 1
                        grp_keys = tuple((int(r['pitch']), int(r['finger'])) for r in cluster)
                        t_base_touch = float(min(r['touch'] for r in cluster))
                        if G == 2:
                            base_has_thumb = any(cluster[idx_n]['finger'] == 1 for idx_n in groups[0])
                            roll_dt = min(0.062, max(0.042 if (base_has_thumb and avail >= 0.085) else 0.036, avail * 0.52))
                        else:
                            roll_dt = min(ROLL_STEP_S, max(ROLL_MIN_STEP_S, avail / float(max(G - 1, 1))))
                        t_roll_last_start = t_base + (G - 1) * roll_dt
                        touch_lead = min(0.016 if G == 2 else 0.024, (0.32 if G == 2 else 0.55) * roll_dt)
                        for gi, grp in enumerate(groups):
                            for idx_n in grp:
                                nr = cluster[idx_n]
                                nr['roll_id'] = rid
                                nr['roll_part'] = gi
                                nr['roll_sz'] = sz
                                nr['roll_group_keys'] = grp_keys
                                nr['roll_base_touch'] = t_base_touch
                                nr['roll_end_start'] = t_roll_last_start
                                if gi == 0:
                                    continue
                                t_st = t_base + gi * roll_dt
                                nr['start'] = t_st
                                nr['touch'] = t_st - touch_lead
                                if nr['release'] < t_st + 0.048:
                                    nr['release'] = t_st + 0.048
                        glide_gap = min(0.026 if G == 2 else 0.030, max(0.016, 0.55 * roll_dt))
                        for gi in range(G - 1):
                            for ia in groups[gi]:
                                na = cluster[ia]
                                da_n = na['finger'] - 1
                                for gj in range(gi + 1, G):
                                    for ib in groups[gj]:
                                        nb = cluster[ib]
                                        db_n = nb['finger'] - 1
                                        dt_roll_ab = nb['start'] - na['start']
                                        is_long_pair = (da_n > 0 and db_n > 0 and da_n != db_n and dt_roll_ab >= 0.018)
                                        comf_roll_span = (
                                            (0.86 if dt_roll_ab >= 0.045 else 0.90)
                                            * effective_pair_span(mps, da_n, db_n, na['pitch'], nb['pitch'], tol=0.0)
                                            if is_long_pair else 1e9
                                        )
                                        pair_infeas = not _pair_ok(ia, ib)
                                        if pair_infeas or (abs(c_xs[ia] - c_xs[ib]) > comf_roll_span):
                                            # Hard over-span releases before top note touches; soft long-finger
                                            # comfort release releases staggered long-finger pairs cleanly before touch.
                                            if pair_infeas:
                                                # Thumb CMC saddle joint stays grounded smoothly as wrist glides past;
                                                # long-finger bases (e.g. d5) release earlier to avoid pinning the wrist.
                                                if G == 2 and da_n == 0:
                                                    avail_hold = nb['touch'] - na['start'] - 0.010
                                                    min_r_hold = min(0.026, max(0.016, avail_hold))
                                                else:
                                                    avail_hold = nb['touch'] - na['start'] - (0.016 if G == 2 else 0.006)
                                                    min_r_hold = min(0.018 if G == 2 else 0.030, max(0.010, avail_hold))
                                            elif dt_roll_ab < 0.045:
                                                min_r_hold = min(0.036, max(0.026, nb['touch'] - na['start'] - 0.006))
                                            else:
                                                min_r_hold = 0.060
                                            na['release'] = min(
                                                na['release'],
                                                max(na['start'] + min_r_hold, nb['touch'] - glide_gap),
                                            )
            ci = cj
        ordered.sort(key=lambda r: (r['start'], r['pitch']))

    # Pass 1: Cluster metadata & pedal-aware ergonomic release on strained dense/wide chords
    chord_sz = [1] * n_ord
    cluster_id = [0] * n_ord
    cluster_cx = [0.0] * n_ord
    ci = 0
    cid = 0
    while ci < n_ord:
        cj = ci + 1
        while cj < n_ord and ordered[cj]['start'] - ordered[ci]['start'] < 0.020:
            cj += 1
        sz = cj - ci
        c_xs = [
            0.5 * (keys_raw[ordered[ck]['pitch'] - 21, 0] + keys_raw[ordered[ck]['pitch'] - 21, 1])
            for ck in range(ci, cj)
        ]
        cx_c = float(np.mean(c_xs))
        c_span = float(max(c_xs) - min(c_xs)) if sz >= 2 else 0.0
        max_phys = max(ordered[ck]['phys_rel'] for ck in range(ci, cj))
        has_mix_bw = (
            any(is_black_pitch(ordered[ck]['pitch']) for ck in range(ci, cj))
            and any(not is_black_pitch(ordered[ck]['pitch']) for ck in range(ci, cj))
        )
        for ck in range(ci, cj):
            chord_sz[ck] = sz
            cluster_id[ck] = cid
            cluster_cx[ck] = cx_c
            nk = ordered[ck]
            # Curvature-dependent anatomical pressing leverage (shared by key physics & finger tracks)
            flat_n = float(_smoothstep((c_span - 0.095) / 0.055))
            caress_n = float(_smoothstep((58.0 - float(nk['velocity'])) / 22.0))
            arch_n = float(np.clip(1.0 - max(flat_n, 0.55 * caress_n), 0.0, 1.0))
            di_n = max(0, min(4, int(nk['finger']) - 1))
            nk['arch_n'] = arch_n
            nk['press_lev'] = float(np.clip(DIGIT_PRESS_STRENGTH[di_n] * (0.72 + 0.28 * arch_n), 0.45, 1.05))
            if nk['eer'] < nk['release'] - 0.18 and (sz >= 3 or c_span >= 0.130):
                if nk['phys_rel'] < max_phys - 0.10:
                    nk['release'] = min(nk['release'], max(nk['phys_rel'], nk['start'] + 0.18))
                elif (sz >= 4 and c_span >= 0.135) or (sz >= 3 and c_span >= 0.145 and has_mix_bw):
                    nk['release'] = min(nk['release'], max(nk['eer'] + 0.12, nk['start'] + 0.36))
                elif c_span >= 0.155:
                    nk['release'] = min(nk['release'], max(nk['eer'] + 0.12, nk['start'] + 0.55))
        cid += 1
        ci = cj

    # Pass 2: Pairwise non-collision + proportional pedal-sustain duty-cycle release
    min_arp_hold = PEDAL_ARP_MIN_HOLD_L_S if hand == 'L' else PEDAL_ARP_MIN_HOLD_R_S
    for i in range(n_ord):
        ni = ordered[i]
        si, pi, di = ni['start'], ni['pitch'], ni['finger']
        xi = 0.5 * (keys_raw[pi - 21, 0] + keys_raw[pi - 21, 1])
        c_i = cluster_id[i]
        cx_i = cluster_cx[i]
        for j in range(i + 1, n_ord):
            if cluster_id[j] == c_i:
                continue
            nj = ordered[j]
            # Internal sub-grip releases of a rolled chord are already owned by Pass 0; never crush
            # the bass sub-grip down to 25 ms or cut a shared pivot finger!
            if ni['roll_id'] > 0 and ni['roll_id'] == nj['roll_id']:
                continue
            # ordered is sorted by start (not touch); use start with margin so variable downstroke lead never skips conflicts
            if nj['start'] >= ni['release'] + 0.40:
                break
            pj, dj = nj['pitch'], nj['finger']
            xj = 0.5 * (keys_raw[pj - 21, 0] + keys_raw[pj - 21, 1])
            crossed = (side * (pj - pi) * (dj - di) < 0)
            dmin, dmax = min(di, dj), max(di, dj)
            if max_pair_span is not None and dmin != dmax:
                is_outer_p = (dmin == 1 and dmax == 5)
                if is_outer_p:
                    tol_p = ROLL_PAIR_EDGE_TOL_M
                elif dmin > 1:
                    tol_p = min(0.0065, 0.14 * float(max_pair_span[di - 1, dj - 1]))
                else:
                    tol_p = 0.012
                max_span = effective_pair_span(max_pair_span, di - 1, dj - 1, pi, pj, tol=tol_p)
                comf_span = 0.80 * effective_pair_span(max_pair_span, di - 1, dj - 1, pi, pj, tol=0.0)
            elif dmin == 1 and dmax == 5:
                max_span = 0.135
                comf_span = 0.108
            elif dmin == 1 and dmax == 4:
                max_span = 0.102
                comf_span = 0.082
            elif dmin == 1:
                max_span = 0.082
                comf_span = 0.066
            else:
                max_span = 0.026 * (dmax - dmin) + 0.022
                comf_span = 0.80 * max_span
            dx_ij = abs(xj - xi)
            c_leap = abs(cluster_cx[j] - cx_i)
            ioi = nj['start'] - si
            ped_free = (ni['phys_rel'] < nj['start'] - 0.010) or (ni['ped_rel'] < nj['start'] - 0.010)
            ped_silent = (ni['ped_rel'] < nj['start'] - 0.010) and (ni['phys_rel'] < nj['start'] + 0.025)

            # A. Hard physical conflicts (same digit, same pitch, crossed fingers, or over-span)
            phys_gap = 0.0
            if di == dj:
                if dx_ij > 0.035:
                    if ped_free:
                        phys_gap = max(phys_gap, min(0.24, 0.050 + 0.72 * max(c_leap, dx_ij - 0.035)))
                    else:
                        phys_gap = max(phys_gap, min(0.15, 0.035 + 0.50 * (dx_ij - 0.035)))
                else:
                    phys_gap = max(phys_gap, 0.032 if ped_silent else 0.024)

            if pi == pj or crossed:
                phys_gap = max(phys_gap, 0.042)
                if c_leap > 0.035 or dx_ij > 0.055:
                    if ped_free:
                        phys_gap = max(phys_gap, min(0.24, 0.060 + 0.58 * max(c_leap, dx_ij)))
                    else:
                        phys_gap = max(phys_gap, min(0.15, 0.042 + 0.42 * max(c_leap, dx_ij)))

            soft_comf = False
            if dx_ij > max_span:
                if ped_free:
                    phys_gap = max(phys_gap, min(0.24, 0.060 + 0.58 * max(c_leap, dx_ij - max_span)))
                else:
                    phys_gap = max(phys_gap, min(0.15, 0.040 + 0.42 * max(c_leap, dx_ij - max_span)))
            elif dmin != dmax and ioi >= 0.085 and ped_free and (ni['ped_rel'] > ni['phys_rel'] + 0.025 or ioi >= 0.115) and dx_ij > comf_span:
                # Under genuine sustain pedal (or slow sequential release), release earlier sequential note
                # cleanly whenever holding both would exceed comfortable non-splay reach and pin the wrist.
                phys_gap = max(phys_gap, min(0.10, 0.034 + 0.40 * (dx_ij - comf_span)))
                soft_comf = True
            elif dmin > 1 and dmin != dmax and ioi >= 0.050 and dx_ij > 1.12 * comf_span:
                # Sequential wide long-finger transitions (d2..d5 without thumb): crisp legato hand-over
                phys_gap = max(phys_gap, 0.024)
                soft_comf = True

            if phys_gap > 0.0:
                # Cap flight share proportionally on beats >= 0.16 s so holds stay grounded (>= 60 ms)
                if ioi >= 0.16:
                    max_air_phys = min(0.28, 0.62 * ioi)
                    phys_gap = min(phys_gap, max_air_phys)
                    min_hold_p = min(0.085, max(0.055, 0.30 * ioi))
                elif (not soft_comf) and dmin > 1 and 0.018 <= ioi < 0.085 and dx_ij > max_span:
                    min_hold_p = min(0.032, max(0.026, nj['touch'] - si - 0.006))
                elif soft_comf and ioi < 0.100:
                    min_hold_p = min(0.055, max(0.026, nj['touch'] - si - 0.010))
                else:
                    min_hold_p = 0.055 if soft_comf else (0.032 if (phys_gap >= 0.055 and ioi >= 0.11) else 0.025)
                target_rel = max(si + min_hold_p, nj['touch'] - phys_gap)
                # Trim just-in-time before the incoming conflicting note (never collapse pedalled holds
                # all the way back to 30 ms phys_rel, which would create artificial air gaps & z_pump).
                if (not soft_comf) and nj['touch'] > si + 0.020:
                    min_floor_p = 0.026 if (dmin > 1 and 0.018 <= ioi < 0.085 and dx_ij > max_span) else 0.020
                    target_rel = min(target_rel, max(si + min_floor_p, nj['touch'] - (0.006 if min_floor_p > 0.020 else 0.010)))
                ni['release'] = min(ni['release'], target_rel)

            # B. Musical pedal-sustain air-time (proportional duty cycle: grounded holds + generous big-leap flight)
            if ped_free and ioi >= 0.12 and (chord_sz[j] >= 2 or c_leap > 0.045):
                if c_leap <= 0.045:
                    # In-place / compact accompaniment repetition: grounded >= 54% hold + crisp 42..75 ms breath
                    des_gap = min(0.075, max(0.042, 0.28 * ioi))
                    min_hold_m = min(0.125, max(0.065, 0.54 * ioi))
                elif c_leap > 0.120:
                    # Wide cross-register leap (> 120 mm): solid >= 105 ms grounded hold + generous flight window
                    cap_gap = 0.36 if c_leap > 0.20 else 0.30
                    des_gap = min(cap_gap, 0.095 + 0.72 * c_leap, 0.68 * ioi)
                    min_hold_m = min(0.120, max(0.068, 0.24 * ioi))
                else:
                    # Medium lateral leap (45..120 mm): smooth balanced duty cycle
                    des_gap = min(0.26, 0.075 + 0.68 * c_leap, 0.58 * ioi)
                    min_hold_m = min(0.120, max(0.068, 0.34 * ioi))
                ni['release'] = min(ni['release'], max(si + min_hold_m, nj['touch'] - des_gap))
            elif ped_silent and ioi >= 0.045:
                # Sound-identical damper-pedal release on staggered arpeggios & phrase breaths
                if chord_sz[j] >= 2 or c_leap > 0.045 or ioi >= 0.30:
                    cap_s = 0.26 if c_leap > 0.045 else 0.11
                    gap_strike = min(cap_s, (0.075 + 0.56 * c_leap) if c_leap > 0.045 else (0.055 + 0.20 * ioi))
                    if ioi >= 0.14:
                        gap_strike = min(gap_strike, 0.54 * ioi)
                    cand_rel = max(si + max(min_arp_hold, min(0.12, 0.38 * ioi)), ni['ped_rel'], nj['touch'] - gap_strike)
                    ni['release'] = min(ni['release'], cand_rel)
                elif hand == 'L' or c_leap > 0.025:
                    gap_arp = min(0.18, 0.036 + 0.52 * c_leap, 0.48 * ioi)
                    cand_rel = max(si + min_arp_hold, ni['ped_rel'], nj['touch'] - gap_arp)
                    ni['release'] = min(ni['release'], cand_rel)
                elif dx_ij > 0.018 or ioi >= min_arp_hold + 0.03:
                    cand_rel = max(si + min_arp_hold, ni['ped_rel'], nj['start'] + 0.025)
                    ni['release'] = min(ni['release'], cand_rel)

    # Pass 2b: Active-set envelope check for >= 3 simultaneously active notes whose combined
    # X-span exceeds the rig's anatomical hand span; trims the oldest pedalled hold cleanly.
    if max_pair_span is not None and n_ord >= 3:
        mps_2b = np.asarray(max_pair_span, dtype=np.float64)
        xs_ord = [0.5 * (keys_raw[r['pitch'] - 21, 0] + keys_raw[r['pitch'] - 21, 1]) for r in ordered]
        ci_b = 0
        while ci_b < n_ord:
            cj_b = ci_b + 1
            while cj_b < n_ord and cluster_id[cj_b] == cluster_id[ci_b]:
                cj_b += 1
            t_inc_touch = min(ordered[ck]['touch'] for ck in range(ci_b, cj_b))
            prior_act = [k for k in range(ci_b) if ordered[k]['release'] > t_inc_touch + 1e-6]
            if prior_act:
                cur_idxs = list(range(ci_b, cj_b))
                while prior_act and (len(prior_act) + len(cur_idxs)) >= 3:
                    act_all = prior_act + cur_idxs
                    lo_k = min(act_all, key=lambda idx_k: xs_ord[idx_k])
                    hi_k = max(act_all, key=lambda idx_k: xs_ord[idx_k])
                    d_lo = ordered[lo_k]['finger'] - 1
                    d_hi = ordered[hi_k]['finger'] - 1
                    span_tot = abs(xs_ord[hi_k] - xs_ord[lo_k])
                    env_lim = (float(mps_2b[d_lo, d_hi]) + ROLL_CHORD_EDGE_TOL_M) if d_lo != d_hi else 0.0
                    if span_tot <= env_lim:
                        break
                    # Prefer trimming the oldest pedalled prior note (phys_rel < t_inc_touch), else oldest prior
                    ped_prior = [k for k in prior_act if ordered[k]['phys_rel'] < t_inc_touch]
                    victim = ped_prior[0] if ped_prior else prior_act[0]
                    nv = ordered[victim]
                    # Trim just-in-time before incoming touch so the hand stays grounded without artificial air gaps
                    cut_t = t_inc_touch - 0.040
                    nv['release'] = min(nv['release'], max(nv['start'] + 0.025, cut_t))
                    prior_act.remove(victim)
            ci_b = cj_b

    # Pass 3: Synchronize near-simultaneous releases within unrolled chord clusters so one outer
    # finger never lingers 15 ms after its partner and snaps wx_hint sideways right before a leap!
    ci = 0
    while ci < n_ord:
        cj = ci + 1
        while cj < n_ord and cluster_id[cj] == cluster_id[ci]:
            cj += 1
        if cj - ci >= 2:
            unrolled = [ordered[ck] for ck in range(ci, cj) if ordered[ck].get('roll_id', 0) == 0]
            if len(unrolled) >= 2:
                r_min = min(r['release'] for r in unrolled)
                r_max = max(r['release'] for r in unrolled)
                if 0.002 < (r_max - r_min) <= 0.055:
                    for r in unrolled:
                        if r['release'] - r_min <= 0.055 and r['release'] > r_min:
                            r['release'] = max(r['start'] + 0.030, r_min)
        ci = cj
    return ordered


@njit(cache=True, nogil=True)
def _fill_key_depths_128(times, pitches, touches, starts, releases, travels, v_us, levs, rise_s):
    T = times.shape[0]
    kd128 = np.zeros((T, 128), dtype=np.float64)
    n_notes = pitches.shape[0]
    for k in range(n_notes):
        p = pitches[k]
        tt = touches[k]; ts = starts[k]; te = releases[k]
        travel = travels[k]; v_u = v_us[k]; lev = levs[k]
        t_up = te + rise_s
        lo = 0; hi = T
        while lo < hi:
            mid = (lo + hi) >> 1
            if times[mid] < tt:
                lo = mid + 1
            else:
                hi = mid
        i0 = lo
        lo = i0; hi = T
        while lo < hi:
            mid = (lo + hi) >> 1
            if times[mid] <= t_up:
                lo = mid + 1
            else:
                hi = mid
        i1 = lo
        denom_dn = ts - tt if (ts - tt) > 0.015 else 0.015
        inv_dn = 1.0 / denom_dn
        inv_up = 1.0 / rise_s
        for i in range(i0, i1):
            tm = times[i]
            if tm < ts:
                u = (tm - tt) * inv_dn
                dep = travel * key_downstroke_profile(u, v_u, lev)
            elif tm <= te:
                dep = travel
            else:
                u = (tm - te) * inv_up
                dep = travel * key_return_profile(u)
            if dep > kd128[i, p]:
                kd128[i, p] = dep
    return kd128


def build_key_depths_128(times, cleaned_both):
    """Build ``(T, 128)`` combined depressed key depths across BOTH hands with damped grand-piano mechanics."""
    times_a = np.ascontiguousarray(times, dtype=np.float64)
    all_n = list(cleaned_both['L']) + list(cleaned_both['R'])
    if not all_n:
        return np.zeros((len(times_a), 128), dtype=np.float64)
    pitches = np.array([n['pitch'] for n in all_n], dtype=np.int64)
    touches = np.array([n['touch'] for n in all_n], dtype=np.float64)
    starts = np.array([n['start'] for n in all_n], dtype=np.float64)
    releases = np.array([n['release'] for n in all_n], dtype=np.float64)
    vels = np.array([n['velocity'] for n in all_n], dtype=np.float64)
    v_us = np.clip((vels - 40.0) / 80.0, 0.0, 1.0)
    levs = np.array([
        float(n.get('press_lev', DIGIT_PRESS_STRENGTH[max(0, min(4, int(n.get('finger', 3)) - 1))] * 0.90))
        for n in all_n
    ], dtype=np.float64)
    travels = np.array([note_key_travel(float(v_us[k]), float(levs[k])) for k in range(len(all_n))], dtype=np.float64)
    return _fill_key_depths_128(times_a, pitches, touches, starts, releases, travels, v_us, levs, KEY_RETURN_VISCOUS_S)


# ==============================================================================
# Adaptive C2 B-Spline & Stillness Envelopes
# ==============================================================================
def build_adaptive_bspline(times, wx_fill, dt_calm=0.135, dt_fast=0.065):
    """Build C2 non-uniform clamped cubic B-spline with velocity-adaptive knot density."""
    T = len(times)
    t0, t1 = float(times[0]), float(times[-1])
    dur = max(t1 - t0, 1e-3)
    dt = dur / max(T - 1, 1)

    wx_macro = _gauss_1d(wx_fill, dt, 0.16)
    v_macro = np.abs(np.gradient(wx_macro, dt)) if T >= 2 else np.zeros(T, dtype=np.float64)
    w_jump = max(1, int(round(0.22 / dt)))
    idx = np.arange(T)
    jump_span = np.abs(wx_macro[np.minimum(T - 1, idx + w_jump)] - wx_macro[np.maximum(0, idx - w_jump)])

    alpha = _smoothstep(np.maximum((v_macro - 0.12) / 0.38, (jump_span - 0.065) / 0.13))
    rate_t = (1.0 / dt_calm) * (1.0 - alpha) + (1.0 / dt_fast) * alpha
    cum = np.cumsum(rate_t) * dt
    cum -= cum[0]
    n_int = max(4, int(round(cum[-1]))) if T >= 2 else 4
    if cum[-1] <= 1e-12 or T < 2:
        t_inner = np.linspace(0.0, dur, n_int + 1)
    else:
        targets = np.linspace(0.0, cum[-1], n_int + 1)
        t_inner = np.interp(targets, cum, times - t0)
    t_inner[0] = 0.0
    t_inner[-1] = dur
    min_gap = min(0.035, dur / (2.0 * n_int))
    for k in range(1, len(t_inner) - 1):
        lo_k = t_inner[k - 1] + min_gap
        hi_k = dur - (len(t_inner) - 1 - k) * min_gap
        if t_inner[k] < lo_k:
            t_inner[k] = lo_k
        elif t_inner[k] > hi_k:
            t_inner[k] = hi_k
    knots = np.r_[np.zeros(3), t_inner, np.full(3, dur)]
    K = len(knots) - 4
    grev = np.array([(knots[k + 1] + knots[k + 2] + knots[k + 3]) / 3.0 for k in range(K)], dtype=np.float64)
    return knots, K, grev


def eval_bspline_support(knots, K, times_rel):
    """Evaluate cubic B-spline basis in O(T) sparse form: ``(b_start (T,), b_vals (T, 4))``."""
    T = len(times_rel)
    b_start = np.zeros(T, dtype=np.int64)
    b_vals = np.zeros((T, 4), dtype=np.float64)
    t_clamped = np.clip(np.asarray(times_rel, dtype=np.float64), float(knots[3]), float(knots[-4]))
    dm = BSpline.design_matrix(t_clamped, knots, 3).tocsr()
    indptr, indices, data = dm.indptr, dm.indices, dm.data
    for t in range(T):
        p0, p1 = indptr[t], indptr[t + 1]
        if p0 == p1:
            continue
        s0 = int(indices[p0])
        if s0 > K - 4:
            s0 = K - 4
        b_start[t] = s0
        for p in range(p0, p1):
            off = int(indices[p]) - s0
            if 0 <= off < 4:
                b_vals[t, off] = data[p]
    return b_start, b_vals


def eval_bspline_curve(b_start, b_vals, C):
    """Evaluate ``W6 = B @ C`` in O(T) using compact support ``(b_start, b_vals)``."""
    T = len(b_start)
    W = np.zeros((T, C.shape[1]), dtype=np.float64)
    for a in range(4):
        W += b_vals[:, a : a + 1] * C[b_start + a]
    return W


def _build_spline_diff_ops(grev, fps_ref=30.0):
    """Build O(K) compact stencil arrays for continuous-time quadrature-weighted D1 & D2."""
    d_grev = np.maximum(np.diff(grev), 0.030)
    w1_quad = d_grev * fps_ref
    h0 = d_grev[:-1]
    h1 = d_grev[1:]
    hm = 0.5 * (h0 + h1)
    c0 = 1.0 / (h0 * hm)
    c1 = -(1.0 / h0 + 1.0 / h1) / hm
    c2 = 1.0 / (h1 * hm)
    w2_quad = hm * fps_ref
    return d_grev, w1_quad, c0, c1, c2, w2_quad


def _compute_stillness_weights(times, act_pitches, hover_weights, lap_arc_w, rest_moving=None):
    """Compute smooth C2 stillness envelopes ``still_hand (T,)`` & ``still_digits (T, 5)`` in ``[0, 1]``.

    Splits free-air stillness (respects planned leaps/floats) from held-key stillness (locks the
    wrist rock-steady on sustained keys after initial onset cushion without tremor).
    """
    T = len(times)
    if T < 3:
        return np.zeros(T, dtype=np.float64), np.zeros((T, 5), dtype=np.float64)

    def _mask_to_still(ev_mask, t_after, r_after, t_before, r_before):
        t_since = np.full(T, 99.0, dtype=np.float64)
        last_t = -999.0
        for i in range(T):
            if ev_mask[i]:
                last_t = float(times[i])
            if last_t > -500.0:
                t_since[i] = float(times[i]) - last_t
        t_until = np.full(T, 99.0, dtype=np.float64)
        next_t = 999999.0
        for i in range(T - 1, -1, -1):
            if ev_mask[i]:
                next_t = float(times[i])
            if next_t < 500000.0:
                t_until[i] = next_t - float(times[i])
        return _smoothstep((t_since - t_after) / r_after) * _smoothstep((t_until - t_before) / r_before)

    active_any_s = np.any(act_pitches >= 21, axis=1)
    arc_moving = (lap_arc_w > 0.02) & (lap_arc_w < 0.98)
    act_toggle = np.zeros(T, dtype=bool)
    act_toggle[1:] = np.any(act_pitches[1:] != act_pitches[:-1], axis=1)

    ev_h_air = arc_moving | act_toggle | active_any_s
    if rest_moving is not None:
        ev_h_air |= rest_moving
    still_air = _mask_to_still(ev_h_air, 0.22, 0.20, 0.16, 0.16)

    ev_h_hold = arc_moving | act_toggle | (~active_any_s)
    still_hold = _mask_to_still(ev_h_hold, 0.14, 0.14, 0.10, 0.12)
    still_hand = np.maximum(still_air, still_hold)

    still_digits = np.zeros((T, 5), dtype=np.float64)
    for di in range(5):
        ev_d = arc_moving | (hover_weights[:, di] > 0.02)
        ev_d[1:] |= (act_pitches[1:, di] != act_pitches[:-1, di])
        still_digits[:, di] = _mask_to_still(ev_d, 0.12, 0.12, 0.09, 0.10)
    return still_hand, still_digits

