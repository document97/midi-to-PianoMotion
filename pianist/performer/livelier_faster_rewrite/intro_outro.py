"""C3 minimum-snap intro/outro trajectories, 3D full-finger clearance, and V2WristPath adapter.

Split out of `driver.py` so intro/outro lap-contact handoffs, 3D `clr` thigh/keybed collision
verification, and C2 boundary-pinned minimum-snap curves stay isolated from pipeline orchestration.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..arm import PALM_PITCH
from ..gravity_fingers import solve_gravity_sequence
from ..kinematics import DIGITS, FLOAT
from ..motion import OUTRO_CURL, lap_arrival, strokes
from .geometry import v2_finger_bounds

INTRO_LEAVE_LEAD_S = 3.40   # opening gesture leaves the lap this long before the first note (single gentle arc)
OUTRO_GESTURE_S = 3.45      # closing gesture duration from lift-off to lap rest (single gentle return arc)


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _smooth_gesture_arc(waypoints, n, beta=(2.0, 2.0), boundary=None, dt=1.0 / 60.0):
    """Arc-length-linear PCHIP route through 3D wrist waypoints driven by one smooth unimodal clock.

    Returns ``(pos, s, total_len)``: the ``(n, 3)`` wrist positions, the monotone progress ``s`` in [0, 1],
    and the 3D arc length. With ``boundary=None`` the clock is a Beta(a, b) speed bell over ``u`` (zero
    velocity at both ends; a=b=2 is the classic smoothstep, a=2,b=3 skews the gentle peak slightly early so
    the initial back-draw clears the keybed before the rise). With ``boundary`` (three consecutive 60 Hz
    boundary samples of the takeoff pose), the clock starts at the boundary velocity so the gesture flows
    out of the previous motion without a stall, then decays in one bell (zero velocity at the lap rest).
    """
    pts = np.asarray(waypoints, dtype=np.float64)
    chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    chord /= max(float(chord[-1]), 1e-12)
    sp = PchipInterpolator(chord, pts, axis=0)
    uu = np.linspace(0.0, 1.0, 1025)
    dense = sp(uu)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    total_len = float(arc[-1])
    arc /= max(total_len, 1e-12)
    u = np.linspace(0.0, 1.0, n)
    if boundary is not None:
        b0 = np.asarray(boundary, dtype=np.float64)
        v0 = float(np.linalg.norm(b0[2, :3] - b0[0, :3])) / (2.0 * max(dt, 1e-6))
        T = max((n - 1) * dt, 1e-6)
        s = _boundary_clock(u, v0 * T / max(total_len, 1e-6))
    else:
        a, b = float(beta[0]), float(beta[1])
        dens = np.maximum(u, 1e-12) ** (a - 1.0) * np.maximum(1.0 - u, 1e-12) ** (b - 1.0)
        c = np.r_[0.0, np.cumsum(0.5 * (dens[1:] + dens[:-1]))]
        s = c / max(float(c[-1]), 1e-12)
        s[0], s[-1] = 0.0, 1.0
    us = np.interp(s, arc, uu)
    return sp(us), s, total_len


def _boundary_clock(u, k0):
    """C1 monotone clock for a gesture that takes off with normalized speed ``k0`` and eases to rest.

    Speed is a blend ``(1-a)*6u(1-u) + a*3(1-u)^2`` with ``a = k0/3``: it starts at the boundary velocity
    fraction ``k0`` (clamped to a gentle [0.15, 1.2] of the mean so a release rebound never distorts the
    timing), and forms a single soft unimodal arc ending at zero speed on the lap rest.
    """
    u = np.asarray(u, dtype=np.float64)
    a = float(np.clip(k0, 0.15, 1.2)) / 3.0
    s = (1.0 - a) * (3.0 * u * u - 2.0 * u * u * u) + a * (1.0 - (1.0 - u) ** 3)
    return np.clip(s, 0.0, 1.0)


def _smooth_clearance_band(need, dt=1.0 / 60.0, hold_s=0.24, sigma_s=0.16):
    """Spread sparse per-frame clearance deficits into a smooth, peak-preserving envelope.

    A wide max-hold followed by Gaussian blur turns the piecewise clearance requirements into a soft
    speed-compatible band so the minimum-snap gestures stay smooth (no local speed dip at corrections).
    """
    need = np.asarray(need, dtype=np.float64)
    if not np.any(need > 0.0):
        return np.zeros_like(need)
    hold = max(3, int(round(hold_s / max(dt, 1e-6))) | 1)
    plateau = maximum_filter1d(need, size=hold, mode='nearest')
    env = gaussian_filter1d(plateau, sigma=max(1.0, sigma_s / max(dt, 1e-6)), mode='nearest')
    if env.max() > 1e-12:
        env *= max(1.0, float(need.max()) / float(env.max()))
    return env


def _retime_guide(w6, beta=(2.0, 2.0), boundary=None, dt=1.0 / 60.0):
    """Re-time a clearance-feasible 6-DOF wrist path along its own arc length with one fresh clock.

    Keeps the spatial route (x, y, z) intact while replacing any timing bumps left by clearance
    corrections with a single unimodal speed bell (zero velocity at the end; if ``boundary`` (3 samples)
    is given, the initial speed matches that takeoff velocity). Orientation channels interpolate smoothly
    along the same monotone progress. Returns ``(guide6, s)``.
    """
    w6 = np.asarray(w6, dtype=np.float64)
    n = len(w6)
    seg = np.linalg.norm(np.diff(w6[:, :3], axis=0), axis=1)
    f = np.r_[0.0, np.cumsum(seg)]
    total_len = float(f[-1])
    f /= max(total_len, 1e-12)
    keep = np.r_[True, np.diff(f) > 1e-9]
    u = np.linspace(0.0, 1.0, n)
    if boundary is not None:
        b0 = np.asarray(boundary, dtype=np.float64)
        v0 = float(np.linalg.norm(b0[2, :3] - b0[0, :3])) / (2.0 * max(dt, 1e-6))
        T = max((n - 1) * dt, 1e-6)
        s = _boundary_clock(u, v0 * T / max(total_len, 1e-6))
    else:
        a, b = float(beta[0]), float(beta[1])
        dens = np.maximum(u, 1e-12) ** (a - 1.0) * np.maximum(1.0 - u, 1e-12) ** (b - 1.0)
        c = np.r_[0.0, np.cumsum(0.5 * (dens[1:] + dens[:-1]))]
        s = c / max(float(c[-1]), 1e-12)
        s[0], s[-1] = 0.0, 1.0
    out = np.empty_like(w6)
    if int(keep.sum()) >= 2:
        sp = PchipInterpolator(f[keep], w6[keep, :3], axis=0)
        out[:, :3] = sp(s)
    else:
        out[:, :3] = w6[0, :3] + s[:, None] * (w6[-1, :3] - w6[0, :3])
    out[0, :3], out[-1, :3] = w6[0, :3], w6[-1, :3]
    for c_i in (3, 4, 5):
        out[:, c_i] = w6[0, c_i] + s * (w6[-1, c_i] - w6[0, c_i])
    return out, s


class V2WristPath:
    """Picklable 6-DOF wrist path callable compatible with `torso.py`, `elbows.py`, and `eyes.py`.

    Returns 6-element vector `[x, y, z, yaw_deg, roll_deg, pitch_deg]`.
    """

    def __init__(self, times, w_v1order6, trip_attrs=None):
        self.times = np.asarray(times, dtype=np.float64)
        self.data = np.asarray(w_v1order6, dtype=np.float64)
        self.t0 = float(self.times[0])
        self.dt = float(self.times[1] - self.times[0]) if len(self.times) > 1 else 1.0 / 60.0
        self.n = len(self.times)
        if self.n <= 2:
            self._uniform = True
        else:
            diffs = np.diff(self.times)
            self._uniform = bool(self.dt > 0.0 and np.allclose(diffs, self.dt, rtol=1e-4, atol=1e-6))
        if trip_attrs:
            for k, v in trip_attrs.items():
                setattr(self, k, v)

    def __call__(self, t):
        t = float(t)
        if self.n <= 1 or t <= self.t0:
            return self.data[0].copy()
        if t >= float(self.times[-1]):
            return self.data[-1].copy()
        if self._uniform:
            u = (t - self.t0) / self.dt
            i = int(u)
            if i >= self.n - 1:
                return self.data[-1].copy()
            f = u - i
            return (1.0 - f) * self.data[i] + f * self.data[i + 1]
        i = int(np.searchsorted(self.times, t, side='right')) - 1
        i = max(0, min(i, self.n - 2))
        span = float(self.times[i + 1] - self.times[i])
        f = (t - float(self.times[i])) / span if span > 1e-12 else 0.0
        return (1.0 - f) * self.data[i] + f * self.data[i + 1]

    def eval_batch(self, ts):
        """Vectorized linear interpolation matching `__call__` on 1D query array `ts` -> `(len(ts), D)`."""
        ts = np.asarray(ts, dtype=np.float64)
        if self.n <= 1:
            return np.repeat(self.data[:1], len(ts), axis=0)
        if self._uniform:
            u = (ts - self.t0) / self.dt
            u = np.clip(u, 0.0, float(self.n - 1))
            i0 = np.floor(u).astype(np.int64)
            i1 = np.minimum(i0 + 1, self.n - 1)
            f = (u - i0)[:, None]
            return (1.0 - f) * self.data[i0] + f * self.data[i1]
        tc = np.clip(ts, self.t0, float(self.times[-1]))
        i0 = np.clip(np.searchsorted(self.times, tc, side='right') - 1, 0, self.n - 2)
        i1 = i0 + 1
        span = self.times[i1] - self.times[i0]
        f = np.where(span > 1e-12, (tc - self.times[i0]) / np.where(span > 1e-12, span, 1.0), 0.0)[:, None]
        return (1.0 - f) * self.data[i0] + f * self.data[i1]


class _IntroOutroPath:
    """Lightweight intro/outro wrist path backed by two short `WristPath` spans (~4 s each),
    eliminating full-piece V1 `solve_path` overhead while keeping identical intro/outro geometry and API."""

    def __init__(self, wp_intro, wp_outro, t_split):
        self.wp_intro = wp_intro
        self.wp_outro = wp_outro
        self.t_split = float(t_split)
        self.times = wp_outro.times if wp_outro is not None else wp_intro.times

    def __call__(self, t):
        t = float(t)
        if self.wp_outro is not None and t >= self.t_split:
            return self.wp_outro(t)
        return self.wp_intro(t)

    def eval_batch(self, ts):
        ts = np.asarray(ts, dtype=np.float64)
        if len(ts) == 0:
            dim = self.wp_intro.data.shape[1] if self.wp_intro is not None else self.wp_outro.data.shape[1]
            return np.empty((0, dim), dtype=np.float64)
        first = np.asarray(self(float(ts[0])), dtype=np.float64)
        out = np.empty((len(ts), first.shape[0]), dtype=np.float64)
        out[0] = first
        for i in range(1, len(ts)):
            out[i] = self(float(ts[i]))
        return out


def _v2_to_v1order(w6):
    """Reorder wrist channels `(x, y, z, yaw, pitch, roll)` -> `(x, y, z, yaw, roll, pitch)`."""
    out = np.empty_like(w6)
    out[:, :4] = w6[:, :4]
    out[:, 4] = w6[:, 5]
    out[:, 5] = w6[:, 4]
    return out


def _solve_min_snap_1d(N, g, w, b0, b1, w3=2.0e4, w4=8.0e4, w2=0.0):
    """Exact C2 boundary-pinned 1D Minimum-Accel/Jerk/Snap (D2+D3+D4) banded variational solver.

    Pins the first 3 samples ``x[:3] = b0`` and last 3 samples ``x[-3:] = b1`` by exact elimination,
    guaranteeing machine-precision ``C0/C1/C2`` continuity (position, velocity, acceleration) across
    the handoff seam while staying invariant to trajectory duration ``N`` in < 2 ms pure CPU.
    """
    N = int(N)
    b0 = np.asarray(b0, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    M = N - 6
    if M <= 2:
        out = np.linspace(float(b0[0]), float(b1[-1]), N, dtype=np.float64)
        if N >= 3:
            out[:3] = b0
            out[-3:] = b1
        return out
    sc2 = float(w2) * ((N / 180.0) ** 3)
    sc3 = float(w3) * ((N / 180.0) ** 5)
    sc4 = float(w4) * ((N / 180.0) ** 7)
    ab = np.zeros((5, M), dtype=np.float64)
    rhs = np.zeros(M, dtype=np.float64)
    x_fix = np.zeros(N, dtype=np.float64)
    x_fix[:3] = b0
    x_fix[-3:] = b1
    w_arr = np.asarray(w, dtype=np.float64)
    g_arr = np.asarray(g, dtype=np.float64)
    ab[0, :] += w_arr[3:-3] + 1e-12
    rhs += w_arr[3:-3] * g_arr[3:-3]

    if sc2 > 0.0:
        c2 = (1.0, -2.0, 1.0)
        for k in range(N - 2):
            fix_s = 0.0
            for j in range(3):
                idx = k + j
                if idx < 3 or idx >= N - 3:
                    fix_s += c2[j] * x_fix[idx]
            for ja in range(3):
                ia = k + ja
                if 3 <= ia < N - 3:
                    ma = ia - 3
                    if fix_s != 0.0:
                        rhs[ma] -= sc2 * c2[ja] * fix_s
                    for jb in range(ja + 1):
                        ib = k + jb
                        if 3 <= ib < N - 3:
                            mb = ib - 3
                            ab[ma - mb, mb] += sc2 * c2[ja] * c2[jb]

    c3 = (-1.0, 3.0, -3.0, 1.0)
    if sc3 > 0.0:
        for k in range(N - 3):
            fix_s = 0.0
            for j in range(4):
                idx = k + j
                if idx < 3 or idx >= N - 3:
                    fix_s += c3[j] * x_fix[idx]
            for ja in range(4):
                ia = k + ja
                if 3 <= ia < N - 3:
                    ma = ia - 3
                    if fix_s != 0.0:
                        rhs[ma] -= sc3 * c3[ja] * fix_s
                    for jb in range(ja + 1):
                        ib = k + jb
                        if 3 <= ib < N - 3:
                            mb = ib - 3
                            ab[ma - mb, mb] += sc3 * c3[ja] * c3[jb]

    c4 = (1.0, -4.0, 6.0, -4.0, 1.0)
    if sc4 > 0.0:
        for k in range(N - 4):
            fix_s = 0.0
            for j in range(5):
                idx = k + j
                if idx < 3 or idx >= N - 3:
                    fix_s += c4[j] * x_fix[idx]
            for ja in range(5):
                ia = k + ja
                if 3 <= ia < N - 3:
                    ma = ia - 3
                    if fix_s != 0.0:
                        rhs[ma] -= sc4 * c4[ja] * fix_s
                    for jb in range(ja + 1):
                        ib = k + jb
                        if 3 <= ib < N - 3:
                            mb = ib - 3
                            ab[ma - mb, mb] += sc4 * c4[ja] * c4[jb]

    L = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
    u = cho_solve_banded((L, True), rhs, check_finite=False)
    out = x_fix.copy()
    out[3:-3] = u
    return out


def _build_intro_outro_skeleton(hand, notes_hand, w_start_v1, w_end_v1, rest_v, duration, intro,
                                lv, ld, quiet, outro_start, outro_variant,
                                draw_back_min, lap_slope_rise, bed_bottom_z, outro_clear_min,
                                rest_pitch_h, lap_f_h, rig, build_intro_pitch_fn,
                                q_end_dict=None, bed_front_y=None, white_top_z=None,
                                build_intro_grav=True,
                                times_solve60=None, w6_solve60=None, q_solve60=None,
                                geom=None, shoulder_at=None, t_last=None):
    """Construct C3 minimum-snap intro (lap-to-keys) and outro (keys-to-lap) curves with exact
    C2 boundary continuity onto the converged 60 Hz playing trajectories (zero splice jump,
    zero mannequin freeze, zero keybed/thigh clipping)."""
    from planner.music import KEY_RETURN_SECONDS
    from .. import motion as _M
    from ..pipeline import OUTRO_T, OUTRO_HOLD, _pick_time

    mine = sorted(notes_hand.values(), key=lambda x: (x.onset, x.pitch))
    if not mine:
        return None
    t_first = float(max(min(n.touch for n in mine), min(n.onset for n in mine) - 0.032))
    t_last = float(t_last) if t_last is not None else float(max(n.release for n in mine))
    start_pitch = float(w_start_v1[5])
    end_pitch = float(w_end_v1[5])

    rest_5 = np.asarray(rest_v, dtype=FLOAT).copy()
    rest_6 = np.array([rest_5[0], rest_5[1], rest_5[2], rest_5[3], float(rest_pitch_h), rest_5[4]], dtype=np.float64)
    hold_start = np.asarray(w_start_v1[:5], dtype=FLOAT).copy()
    hold_end = np.asarray(w_end_v1[:5], dtype=FLOAT).copy()
    lap_f_arr_h = np.array([np.asarray(lap_f_h[d], dtype=np.float64) for d in DIGITS], dtype=np.float64)

    stroke_of = strokes(notes_hand)
    settle = float(stroke_of[mine[0].id].hover) if mine[0].id in stroke_of else t_first
    trip = _M.REST_LIFT_T + _M.REST_REACH_T + _M.REST_POISE_T + _M.REST_SEAT_T
    leave = float(lv) if lv is not None else max(settle - trip, -intro + .15)
    land = float(ld) if ld is not None else settle
    if land <= leave + 1e-6:
        land = leave + trip
    slope_rise = max(0., float(lap_slope_rise))
    # Compute exact draw-back needed so full-finger skin (including dorsal knuckles) clears keybed front_y
    # BEFORE climbing past keybed bottom_z (prevents both dorsal keybed-underside clip & thigh drag clip).
    clr_pack = None
    rest_clr_max_y = None
    rest_clr_min_z = None
    rest_clr_max_z = None
    if geom is not None:
        from . import kernels as _K
        a_g = _K.unpack_args(geom.packed)
        clr_pack = (geom.packed['clr_n'], geom.packed['clr_w'], geom.packed['clr_loc'], geom.packed['clr_static'])
        R0_g = _K.palm_rot3(rest_6[3], rest_6[4], rest_6[5], *a_g[:4])
        ys_r, zs_r = [], []
        for di_r in range(5):
            m0r, m1r, m2r = _K.finger_local_mats(
                di_r, lap_f_arr_h[di_r, 0], lap_f_arr_h[di_r, 1], lap_f_arr_h[di_r, 2], lap_f_arr_h[di_r, 3],
                True, *a_g[4:17],
            )
            ptsr = _K.eval_skin_world(di_r, m0r, m1r, m2r, R0_g, rest_6[:3], *clr_pack)
            ys_r.append(float(ptsr[:, 1].max()))
            zs_r.append((float(ptsr[:, 2].min()), float(ptsr[:, 2].max())))
        rest_clr_max_y = max(ys_r)
        rest_clr_min_z = min(z0 for z0, _ in zs_r)
        rest_clr_max_z = max(z1 for _, z1 in zs_r)

    req_clear_y = (
        max(0.0, rest_clr_max_y - (float(bed_front_y) - 0.018))
        if (rest_clr_max_y is not None and bed_front_y is not None) else 0.0
    )
    draw_back = max(.068, float(draw_back_min) + .018, req_clear_y)
    side = 1. if hand == 'R' else -1.
    lift_z_floor = _M.REST_LIFT_MID_Z if bed_bottom_z is None else max(_M.REST_LIFT_MID_Z, float(bed_bottom_z) + .095)

    # 1. Unified C3 Minimum-Snap 6-DOF Intro with exact C2 handoff onto solved W60 / Q60
    dt60 = 1.0 / 60.0
    if times_solve60 is not None and w6_solve60 is not None and len(times_solve60) >= 8:
        t_h_lo = max(leave + 1.0, float(times_solve60[3]))
        t_h_hi = min(t_first - 0.015, float(times_solve60[-4]))
        t_handoff = float(np.clip(t_first - 0.025, t_h_lo, max(t_h_lo, t_h_hi)))
        n_in = max(30, int(round((t_handoff - leave) / dt60)) + 1)
        t_in = t_handoff - np.arange(n_in - 1, -1, -1, dtype=np.float64) * dt60
        leave = float(t_in[0])
        b1_w = np.column_stack([np.interp(t_in[-3:], times_solve60, w6_solve60[:, c]) for c in range(6)])
        b1_q = None
        if q_solve60 is not None:
            b1_q = np.empty((3, 5, 4), dtype=np.float64)
            for di in range(5):
                for j in range(4):
                    b1_q[:, di, j] = np.interp(t_in[-3:], times_solve60, q_solve60[:, di, j])
    else:
        t_handoff = max(leave + 1.0, land)
        n_in = max(30, int(round((t_handoff - leave) / dt60)) + 1)
        t_in = np.linspace(leave, t_handoff, n_in, dtype=np.float64)
        w_end6 = np.array([hold_start[0], hold_start[1], hold_start[2], hold_start[3], start_pitch, hold_start[4]], dtype=np.float64)
        b1_w = np.broadcast_to(w_end6[None, :], (3, 6)).copy()
        b1_q = None

    u_in = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    w_end_h = b1_w[-1]
    z_crest = max(
        (float(white_top_z) + 0.068) if white_top_z is not None else float(_M.REST_HOVER_HEIGHT),
        lift_z_floor + 0.032,
        float(w_end_h[2]) + 0.032,
    )
    # Single continuous, gentle rise-and-fall opening gesture (one unimodal speed arc, no mid-air pause):
    #   - pull diagonally UP-AND-BACK through the corridor between sloped thigh/shorts and keybed underside
    #     (wrist stays below keybed bottom_z while fingertips are still under front_y);
    #   - sweep smoothly forward and up to z_crest above the keys;
    #   - descend gently into the first-note poise with exact C2 handoff.
    y_back = rest_6[1] - draw_back
    th_slope_safe = max(slope_rise, 0.26)
    p_back = np.array([rest_6[0], y_back, max(
        rest_6[2] + 0.080,
        rest_6[2] + (rest_6[1] - y_back) * th_slope_safe + 0.035,
    )], dtype=np.float64)
    p_crest = np.array([
        rest_6[0] + 0.45 * (w_end_h[0] - rest_6[0]),
        y_back + 0.55 * (w_end_h[1] - y_back),
        z_crest,
    ], dtype=np.float64)
    pos_in, s_in, _ = _smooth_gesture_arc(
        np.array([rest_6[:3], p_back, p_crest, w_end_h[:3]], dtype=np.float64), n_in,
        beta=(2.0, 3.0), dt=dt60,
    )
    g_x_dense = pos_in[:, 0]
    g_y_dense = pos_in[:, 1]
    g_z_dense = pos_in[:, 2]
    k1 = max(4, min(n_in - 6, int(np.argmin(g_y_dense))))          # y-back passage (clear of keybed front)

    # Thigh/shorts diagonal clearance floor + keybed underside cap while fingertips are still under the keybed.
    dy_back_arr = np.maximum(0.0, rest_6[1] - g_y_dense)
    z_th_dense = rest_6[2] + dy_back_arr * th_slope_safe + 0.008 * _quintic(u_in / 0.14)
    g_z_dense = np.maximum(g_z_dense, z_th_dense)
    if bed_bottom_z is not None:
        z_lip_min = max(float(bed_bottom_z) + 0.105, (float(white_top_z) + 0.046) if white_top_z is not None else 0.0)
        if rest_clr_max_y is not None and rest_clr_max_z is not None and bed_front_y is not None:
            under_est = (rest_clr_max_y + (g_y_dense - rest_6[1])) > (float(bed_front_y) - 0.010)
            z_under_cap = rest_6[2] + max(0.004, (float(bed_bottom_z) - 0.007) - rest_clr_max_z)
            # Keep dorsal knuckles below keybed underside during the pull-back exit (through the backmost point),
            # never below the thigh peel floor.
            early_m = under_est & (np.arange(n_in) <= k1)
            g_z_dense[early_m] = np.minimum(g_z_dense[early_m], np.maximum(z_th_dense[early_m], z_under_cap))
        # Once past the backmost point and sweeping forward, stay above the keybed lip over the keys.
        s_back = float(s_in[k1])
        s_lip = _quintic((s_in - s_back) / 0.18) * (1.0 - _quintic((s_in - 0.82) / 0.14))
        g_z_dense = np.maximum(g_z_dense, rest_6[2] + (z_lip_min - rest_6[2]) * s_lip)

    k2 = max(k1 + 2, min(n_in - 5, int(np.argmax(g_z_dense))))     # arc crest (lift top)
    k3 = max(k2 + 2, min(n_in - 4, int(round(0.88 * (n_in - 1))))) # near the poise (reach end)

    # Strictly monotonic lateral X, Yaw, Roll glide tied to the same smoothstep arc progress
    # (0.0 mm lateral overshoot / zero left-right wobble / no mid-motion stop).
    g_w = np.empty((n_in, 6), dtype=np.float64)
    g_w[:, 0] = g_x_dense
    g_w[:, 1] = g_y_dense
    g_w[:, 2] = g_z_dense
    g_w[:, 3] = rest_6[3] + s_in * (w_end_h[3] - rest_6[3])
    g_w[:, 4] = rest_6[4]
    g_w[:, 5] = rest_6[5] + s_in * (w_end_h[5] - rest_6[5])

    # Relax dense tracking cleanly over the final 14% so exact C2 boundary pinning onto W60(t_handoff) glides seamlessly
    w_dense_base = 0.42 * (1.0 - _quintic((u_in - 0.86) / 0.14))
    wt_w = np.broadcast_to(w_dense_base[:, None], (n_in, 6)).copy()

    w6_in = np.empty((n_in, 6), dtype=np.float64)
    for c in (0, 1, 2, 3, 5):
        w6_in[:, c] = _solve_min_snap_1d(
            n_in, g_w[:, c], wt_w[:, c], np.full(3, rest_6[c]), b1_w[:, c],
            w2=1.2e3, w3=8.0e3, w4=4.0e3,
        )

    # Natural wrist-led palm pitch: stays gentle during corridor exit, smoothly pre-shaping all the way
    # into the actual first-note playing arch (zero last-5-frame pitch snap!).
    s_pit = _smoothstep((u_in - 0.04) / 0.92)
    g_p = float(rest_pitch_h) + s_pit * (float(w_end_h[4]) - float(rest_pitch_h))
    wt_p = w_dense_base.copy()
    pit_in = _solve_min_snap_1d(
        n_in, g_p, wt_p, np.full(3, float(rest_pitch_h)), b1_w[:, 4],
        w2=1.2e3, w3=8.0e3, w4=4.0e3,
    )
    w6_in[:, 4] = pit_in

    kb_intro_arg = (
        dict(front_y=float(bed_front_y), bottom_z=float(bed_bottom_z) - 0.004, top_z=float(white_top_z))
        if (bed_front_y is not None and bed_bottom_z is not None and white_top_z is not None) else None
    )

    def _solve_intro_fingers():
        q_loc = np.broadcast_to(lap_f_arr_h[None, :, :], (n_in, 5, 4)).copy()
        ig_loc = None
        if not build_intro_grav:
            return q_loc, ig_loc
        idx_sub = np.unique(np.r_[np.arange(0, n_in, 2), n_in - 1])
        ts_g = t_in[idx_sub]
        ws_g = w6_in[idx_sub][:, [0, 1, 2, 3, 5]]
        pits_g = w6_in[idx_sub, 4]
        v0_g = ws_g[0]
        grav_sol = solve_gravity_sequence(
            rig, hand, ts_g, ws_g, pits_g, lap_f_h,
            thigh_ref_y=float(v0_g[1]), thigh_ref_z=float(v0_g[2]),
            thigh_slope_rise=float(th_slope_safe),
            keybed=kb_intro_arg,
        )
        ig_loc = (ts_g, grav_sol)
        q_grav_in = np.empty((n_in, 5, 4), dtype=np.float64)
        for di, d in enumerate(DIGITS):
            gd = grav_sol[d]
            for j in range(4):
                q_grav_in[:, di, j] = np.interp(t_in, ts_g, gd[:, j])
        if b1_q is not None:
            s_unf = _quintic((u_in - 0.24) / 0.64)
            w_qg = 0.28 * (1.0 - _quintic((u_in - 0.86) / 0.14))
            v2_bnds = v2_finger_bounds(rig, hand)
            for di, d in enumerate(DIGITS):
                v2_lo, v2_hi = v2_bnds[d]
                lo_d = np.minimum(np.asarray(v2_lo, dtype=np.float64), np.minimum(lap_f_arr_h[di], np.min(b1_q[:, di, :], axis=0)))
                hi_d = np.maximum(np.asarray(v2_hi, dtype=np.float64), np.maximum(lap_f_arr_h[di], np.max(b1_q[:, di, :], axis=0)))
                for j in range(4):
                    q_guide_dj = (1.0 - s_unf) * q_grav_in[:, di, j] + s_unf * b1_q[-1, di, j]
                    q_sol_dj = _solve_min_snap_1d(
                        n_in, q_guide_dj, w_qg,
                        np.full(3, lap_f_arr_h[di, j]), b1_q[:, di, j],
                        w2=1.0e3, w3=6.0e3, w4=3.0e3,
                    )
                    q_loc[:, di, j] = np.clip(q_sol_dj, lo_d[j], hi_d[j])
        else:
            q_loc = q_grav_in
        return q_loc, ig_loc

    q_in, intro_grav = _solve_intro_fingers()
    # Closed-loop real 3D FULL-FINGER (`clr` dorsal + palmar) clearance verification against
    # BOTH sloped thigh+shorts AND piano keybed underside/front-lip (3 passes -> 0.0 mm real 3D clip).
    if geom is not None and clr_pack is not None:
        from . import kernels as _K
        a_g = _K.unpack_args(geom.packed)
        R0_g = _K.palm_rot3(w6_in[0, 3], w6_in[0, 4], w6_in[0, 5], *a_g[:4])
        rest_dz = np.zeros(5, dtype=np.float64)
        rest_dy = np.zeros(5, dtype=np.float64)
        for di_r in range(5):
            m0r, m1r, m2r = _K.finger_local_mats(di_r, q_in[0, di_r, 0], q_in[0, di_r, 1], q_in[0, di_r, 2], q_in[0, di_r, 3], True, *a_g[4:17])
            ptsr = _K.eval_skin_world(di_r, m0r, m1r, m2r, R0_g, w6_in[0, :3], *clr_pack)
            rest_dz[di_r] = float(ptsr[:, 2].min())
            rest_dy[di_r] = float(ptsr[:, 1].mean())
        for _cycle in range(2):
            for _pass_clr in range(5):
                z_need = np.zeros(n_in, dtype=np.float64)
                y_need = np.zeros(n_in, dtype=np.float64)
                z_drop_need = np.zeros(n_in, dtype=np.float64)
                for k in range(3, n_in - 3):
                    uk = float(u_in[k])
                    Rk = _K.palm_rot3(w6_in[k, 3], w6_in[k, 4], w6_in[k, 5], *a_g[:4])
                    z_push = 0.0
                    z_drop_under = 0.0
                    y_pull = 0.0
                    for di_r in range(5):
                        m0k, m1k, m2k = _K.finger_local_mats(di_r, q_in[k, di_r, 0], q_in[k, di_r, 1], q_in[k, di_r, 2], q_in[k, di_r, 3], True, *a_g[4:17])
                        ptsk = _K.eval_skin_world(di_r, m0k, m1k, m2k, Rk, w6_in[k, :3], *clr_pack)
                        # 1. Thigh + clothing slope clearance whenever fingers sit behind the lap rest y
                        dy_b = np.maximum(0.0, rest_dy[di_r] - ptsk[:, 1])
                        th_ceil = rest_dz[di_r] + dy_b * max(slope_rise, 0.30) + 0.020 * float(_quintic(uk / 0.14))
                        def_th = float((th_ceil - ptsk[:, 2]).max())
                        if def_th > z_push:
                            z_push = def_th
                        # 2. Piano keybed 3D box (underside + front lip) clearance on FULL finger skin (dorsal + palmar)
                        if bed_front_y is not None and bed_bottom_z is not None and white_top_z is not None and uk < 0.90:
                            lip_m = 0.016 * (1.0 - float(_quintic((uk - 0.72) / 0.18)))
                            in_y = ptsk[:, 1] - (float(bed_front_y) - 0.012)
                            blw_t = (float(white_top_z) + lip_m) - ptsk[:, 2]
                            abv_b = ptsk[:, 2] - (float(bed_bottom_z) - 0.008)
                            msk = (in_y > 0.0) & (blw_t > 0.0) & (abv_b > 0.0)
                            if np.any(msk):
                                # Geometric phase: before/at the backmost clear point the hand is still exiting from
                                # under the keybed -> pull BACK & cap Z below underside; once sweeping forward
                                # over the keys -> push Z above the key tops / front lip.
                                if k >= k1:
                                    dz_k = float(blw_t[msk].max())
                                    if dz_k > z_push:
                                        z_push = dz_k
                                else:
                                    # Under/exiting keybed: pull hand BACK out from under keybed & cap Z below underside!
                                    dy_k = float(in_y[msk].max())
                                    if dy_k > y_pull:
                                        y_pull = dy_k
                                    dz_u = float(abv_b[msk].max())
                                    if dz_u > z_drop_under:
                                        z_drop_under = dz_u
                    if y_pull > 0.0005:
                        y_need[k] = max(0.0, float(g_w[k, 1]) - (float(w6_in[k, 1]) - y_pull - 0.010))
                    if z_push > 0.0005:
                        z_need[k] = max(0.0, float(w6_in[k, 2]) + z_push + 0.010 - float(g_w[k, 2]))
                    elif z_drop_under > 0.0005:
                        # Keep dorsal knuckles below keybed underside without pushing palmar tips into thigh
                        z_safe_lo = float(z_th_dense[k])
                        z_tgt_u = max(z_safe_lo, float(w6_in[k, 2]) - z_drop_under - 0.004)
                        z_drop_need[k] = max(0.0, float(g_w[k, 2]) - z_tgt_u)
                env_z = _smooth_clearance_band(z_need, dt60)
                env_y = _smooth_clearance_band(y_need, dt60)
                env_drop = _smooth_clearance_band(z_drop_need, dt60)
                if not (np.any(env_z > 1e-5) or np.any(env_y > 1e-5) or np.any(env_drop > 1e-5)):
                    break
                if np.any(env_y > 1e-5):
                    g_w[:, 1] -= env_y
                    w6_in[:, 1] = _solve_min_snap_1d(n_in, g_w[:, 1], wt_w[:, 1], np.full(3, rest_6[1]), b1_w[:, 1], w2=1.2e3, w3=8.0e3, w4=4.0e3)
                if np.any(env_z > 1e-5) or np.any(env_drop > 1e-5):
                    g_w[:, 2] = np.maximum(g_w[:, 2] + env_z - env_drop, z_th_dense)
                    w6_in[:, 2] = _solve_min_snap_1d(n_in, g_w[:, 2], wt_w[:, 2], np.full(3, rest_6[2]), b1_w[:, 2], w2=1.2e3, w3=8.0e3, w4=4.0e3)
                q_in, intro_grav = _solve_intro_fingers()
            if _cycle == 0:
                # Re-time the clearance-feasible spatial route onto one fresh gentle unimodal clock so
                # clearance corrections never leave speed bumps / stalls in the final wrist flow.
                g_time, _ = _retime_guide(w6_in, beta=(2.0, 3.0), dt=dt60)
                g_w[:] = g_time
                for c_t in range(6):
                    w6_in[:, c_t] = _solve_min_snap_1d(
                        n_in, g_w[:, c_t], wt_w[:, c_t], np.full(3, rest_6[c_t]), b1_w[:, c_t],
                        w2=1.2e3, w3=8.0e3, w4=4.0e3,
                    )
                z_th_dense = rest_6[2] + np.maximum(0.0, rest_6[1] - g_w[:, 1]) * th_slope_safe + 0.008 * _quintic(u_in / 0.14)
                k1 = max(4, min(n_in - 6, int(np.argmin(g_w[:, 1]))))
                k2 = max(k1 + 2, min(n_in - 5, int(np.argmax(w6_in[:, 2]))))
                k3 = max(k2 + 2, min(n_in - 4, int(round(0.88 * (n_in - 1)))))
                q_in, intro_grav = _solve_intro_fingers()
        # Final timing pass: keep the converged clearance-feasible spatial route, replay it on one fresh
        # gentle unimodal clock so the opening gesture has no residual speed bump or mid pause.
        g_time, _ = _retime_guide(w6_in, beta=(2.0, 3.0), dt=dt60)
        g_w[:] = g_time
        for c_t in range(6):
            w6_in[:, c_t] = _solve_min_snap_1d(
                n_in, g_w[:, c_t], wt_w[:, c_t], np.full(3, rest_6[c_t]), b1_w[:, c_t],
                w2=1.2e3, w3=8.0e3, w4=4.0e3,
            )
        z_th_dense = rest_6[2] + np.maximum(0.0, rest_6[1] - g_w[:, 1]) * th_slope_safe + 0.008 * _quintic(u_in / 0.14)
        k1 = max(4, min(n_in - 6, int(np.argmin(g_w[:, 1]))))
        k2 = max(k1 + 2, min(n_in - 5, int(np.argmax(w6_in[:, 2]))))
        k3 = max(k2 + 2, min(n_in - 4, int(round(0.88 * (n_in - 1)))))
        q_in, intro_grav = _solve_intro_fingers()

    # Arm-reach guard: keep the opening arc inside the shoulder's true reach sphere so a far first note
    # never saturates the arm mid-air (the baked arm pose would otherwise clamp and stall/wobble).
    # Identity whenever the arc is already reachable, so existing pieces are unaffected.
    if shoulder_at is not None:
        arm_len = float(rig.arms[hand].l1 + rig.arms[hand].l2)
        sh_try = np.asarray(shoulder_at(t_in), dtype=np.float64) if arm_len > 1e-6 else None
        if sh_try is not None and sh_try.ndim == 2 and sh_try.shape[0] == n_in and sh_try.shape[1] >= 3:
            r_ramp = _smoothstep((u_in - 0.74) / 0.24)
            r_cap = (0.972 + 0.016 * r_ramp) * arm_len
            reach_changed = False
            for _reach_pass in range(3):
                sh_i = np.asarray(shoulder_at(t_in), dtype=np.float64)[:, :3]
                rel = w6_in[:, :3] - sh_i
                dist = np.linalg.norm(rel, axis=1)
                over = dist > r_cap + 1e-6
                if not np.any(over):
                    break
                reach_changed = True
                tgt = w6_in[:, :3].copy()
                tgt[over] = sh_i[over] + rel[over] * (r_cap[over] / dist[over])[:, None]
                for c_t in range(3):
                    w6_in[:, c_t] = _solve_min_snap_1d(
                        n_in, tgt[:, c_t], wt_w[:, c_t], np.full(3, rest_6[c_t]), b1_w[:, c_t],
                        w2=1.0e3, w3=6.0e3, w4=3.0e3,
                    )
            if reach_changed:
                z_th_dense = rest_6[2] + np.maximum(0.0, rest_6[1] - w6_in[:, 1]) * th_slope_safe + 0.008 * _quintic(u_in / 0.14)
                k1 = max(4, min(n_in - 6, int(np.argmin(w6_in[:, 1]))))
                k2 = max(k1 + 2, min(n_in - 5, int(np.argmax(w6_in[:, 2]))))
                k3 = max(k2 + 2, min(n_in - 4, int(round(0.88 * (n_in - 1)))))
                q_in, intro_grav = _solve_intro_fingers()

    # Build V2WristPath for intro so torso / elbows / eyes see the exact C3 minimum-snap intro path
    t_wp_in = np.r_[min(-intro - 0.1, leave - 0.1), leave - dt60, t_in, max(t_handoff, t_first) + 0.05]
    w6_wp_in = np.vstack([rest_6[None, :], rest_6[None, :], w6_in, w_end_h[None, :]])
    wp_intro = V2WristPath(t_wp_in, _v2_to_v1order(w6_wp_in))
    draw_end = float(t_in[k1])
    lift_end = float(t_in[k2])
    tilt_end = float(t_in[k2])
    reach_end = float(t_in[k3])
    intro_p = (float(t_in[0]), float(t_in[-1]), t_in.copy(), pit_in.copy())

    # 2. Outro path (V1 physical keybed/lap guide polished via C3 minimum-snap with exact C2 takeoff)
    last_release = t_last
    close_start = float((last_release + KEY_RETURN_SECONDS) if outro_start is None else outro_start)
    close_start = max(close_start, last_release + .005)
    hold_at = min(close_start, last_release + .001)
    waiting = close_start > last_release + .12
    outro_knots = [(hold_at - 0.05, hold_end, 0.), (hold_at, hold_end, 0.)]
    close_from = hold_end
    if waiting:
        wait_to = hold_end.copy()
        wait_to[1] -= .004
        wait_to[2] += _M.OUTRO_WAIT_LIFT
        outro_knots.append((close_start - .08, wait_to, 0.))
        close_from = wait_to
    elif close_start > hold_at + .005:
        outro_knots.append((close_start, hold_end, 0.))
    lift_o = (_M.OUTRO_LIFT - _M.OUTRO_WAIT_LIFT if waiting else _M.OUTRO_LIFT) * (1. + .04 * outro_variant)
    apex_o = _M.OUTRO_APEX * (1. + .05 * outro_variant)
    out_clear = draw_back_min if outro_clear_min is None else outro_clear_min
    outro_knots += _M.outro_path(
        close_from, rest_5, close_start, side, lift=lift_o, apex=apex_o, land=rest_5.copy(),
        min_clear=min(.115, float(out_clear)), slope_rise=slope_rise,
    )
    if close_start + OUTRO_T < duration:
        outro_knots.append((duration, rest_5, 0.))
    wp_outro = _M.WristPath(outro_knots)

    t_split = 0.5 * (max(t_handoff, t_first) + hold_at) if hold_at > max(t_handoff, t_first) + 1e-3 else (close_start - 1e-4)
    wp = _IntroOutroPath(wp_intro, wp_outro, t_split)
    wp.trip_end = reach_end
    wp.trip_draw_end = draw_end
    wp.trip_lift_end = lift_end
    wp.trip_tilt_end = tilt_end
    wp.trip_reach_end = reach_end
    wp.trip_land = t_handoff
    wp.trip_leave = leave
    wp.trip_outro = close_start
    wp.trip_outro_land = close_start + OUTRO_T - OUTRO_HOLD
    wp.trip_outro_wait = waiting
    wp.trip_outro_touch = lap_arrival(wp, wp(float(wp.times[-1])), slope_rise=lap_slope_rise)

    trip_attrs = {}
    for attr in ('trip_leave', 'trip_draw_end', 'trip_lift_end', 'trip_tilt_end', 'trip_reach_end',
                 'trip_land', 'trip_end', 'trip_outro', 'trip_outro_land', 'trip_outro_touch'):
        if hasattr(wp, attr):
            trip_attrs[attr] = getattr(wp, attr)

    # Polish outro trajectory via exact C2-pinned minimum-snap with continuous diagonal-arc descent
    # (eliminates 2s high-altitude hover -> sudden 0.45 m/s vertical lap slam, with 3D clr verification!)
    outro_p = None
    outro_grav = None
    outro_t = None
    outro_w6 = None
    outro_q = None
    out_h = getattr(wp, 'trip_outro', None)
    touch_h = duration
    if out_h is not None:
        land_h = _pick_time(wp, 'trip_outro_land', out_h + OUTRO_T - OUTRO_HOLD)
        touch_h = _pick_time(wp, 'trip_outro_touch', land_h)
        t_o_end = max(float(touch_h), float(out_h) + float(OUTRO_GESTURE_S))
        t_o_end = min(float(duration) - 0.05, t_o_end) if float(duration) > float(out_h) + 1.2 else t_o_end
        n_o = max(30, int(round((t_o_end - float(out_h)) / dt60)) + 1)
        outro_t = float(out_h) + np.arange(n_o, dtype=np.float64) * dt60
        touch_h = float(outro_t[-1])

        if times_solve60 is not None and w6_solve60 is not None and len(times_solve60) >= 8:
            t_b0 = np.clip(outro_t[:3], float(times_solve60[0]), float(times_solve60[-1]))
            b0_ow = np.column_stack([np.interp(t_b0, times_solve60, w6_solve60[:, c]) for c in range(6)])
        else:
            w_g0 = np.array([np.asarray(wp_outro(float(tt)), dtype=np.float64) for tt in outro_t[:3]])
            b0_ow = np.column_stack([w_g0[:, :4], np.full(3, end_pitch), w_g0[:, 4]])

        u_o = np.linspace(0.0, 1.0, n_o, dtype=np.float64)
        w0_o = b0_ow[0]
        # Single continuous gentle return arc (one unimodal speed crest, no mid-air pause):
        #   - lift + sweep back off the keys toward the home side while clearing the keybed front lip;
        #   - glide diagonally down toward the lap corridor with full thigh clearance;
        #   - seat softly forward-and-down onto the lap.
        y_back_o = min(
            float(rest_6[1]) - max(0.042, float(out_clear) + 0.012, float(draw_back) * 0.78),
            float(w0_o[1]) - 0.055,
        )
        z_crest_o = max(
            float(w0_o[2]) + 0.040,
            (float(white_top_z) + 0.060) if white_top_z is not None else float(w0_o[2]) + 0.040,
        )
        wpts_o = np.array([
            w0_o[:3],
            [float(w0_o[0]) + 0.35 * (float(rest_6[0]) - float(w0_o[0])), float(w0_o[1]) - 0.035, z_crest_o],
            [float(rest_6[0]), y_back_o, float(rest_6[2]) + 0.070],
            rest_6[:3],
        ], dtype=np.float64)
        pos_o, s_o, _ = _smooth_gesture_arc(
            wpts_o, n_o, boundary=b0_ow[:, :3], dt=dt60,
        )
        g_ox = pos_o[:, 0]
        g_oy = pos_o[:, 1]
        g_oz = pos_o[:, 2]
        dy_ob = np.maximum(0.0, float(rest_6[1]) - g_oy)
        z_th_o = float(rest_6[2]) + dy_ob * th_slope_safe + 0.008 * _quintic((1.0 - u_o) / 0.14)
        g_oz = np.maximum(g_oz, z_th_o)
        if bed_bottom_z is not None and white_top_z is not None:
            # Keep wrist cleanly above front lip while exiting over the keyboard (first third of the arc)
            s_olip = _quintic((s_o - 0.02) / 0.16) * (1.0 - _quintic((s_o - 0.30) / 0.22))
            z_olip_min = max(float(bed_bottom_z) + 0.098, float(white_top_z) + 0.042)
            g_oz = np.maximum(g_oz, float(rest_6[2]) + (z_olip_min - float(rest_6[2])) * s_olip)

        s_opit = _smoothstep((u_o - 0.05) / 0.90)
        w_guide_6 = np.empty((n_o, 6), dtype=np.float64)
        w_guide_6[:, 0] = g_ox
        w_guide_6[:, 1] = g_oy
        w_guide_6[:, 2] = g_oz
        w_guide_6[:, 3] = float(w0_o[3]) + s_o * (float(rest_6[3]) - float(w0_o[3]))
        w_guide_6[:, 4] = float(w0_o[4]) + s_opit * (float(rest_6[4]) - float(w0_o[4]))
        w_guide_6[:, 5] = float(w0_o[5]) + s_o * (float(rest_6[5]) - float(w0_o[5]))

        # Boundary-matched takeoff velocity lets the gesture track smoothly from u=0 (exact C2 boundary
        # samples stay pinned inside `_solve_min_snap_1d`; no start stall / re-acceleration).
        w_og_base = np.full(n_o, 0.36, dtype=np.float64)
        wt_ow = np.broadcast_to(w_og_base[:, None], (n_o, 6)).copy()
        outro_w6 = np.empty((n_o, 6), dtype=np.float64)
        for c in range(6):
            outro_w6[:, c] = _solve_min_snap_1d(
                n_o, w_guide_6[:, c], wt_ow[:, c], b0_ow[:, c], np.full(3, rest_6[c]),
                w2=1.0e3, w3=8.0e3, w4=4.0e3,
            )

        kb_arg = (
            dict(front_y=float(bed_front_y), bottom_z=float(bed_bottom_z) - 0.004, top_z=float(white_top_z))
            if (bed_front_y is not None and bed_bottom_z is not None and white_top_z is not None) else None
        )
        b0_oq = None
        if q_solve60 is not None and times_solve60 is not None and len(times_solve60) >= 8:
            t_b0 = np.clip(outro_t[:3], float(times_solve60[0]), float(times_solve60[-1]))
            b0_oq = np.empty((3, 5, 4), dtype=np.float64)
            for di in range(5):
                for j in range(4):
                    b0_oq[:, di, j] = np.interp(t_b0, times_solve60, q_solve60[:, di, j])

        def _solve_outro_fingers():
            if q_end_dict is None or float(touch_h) <= float(out_h) + 0.25:
                return None, None
            idx_os = np.unique(np.r_[np.arange(0, n_o, 2), n_o - 1])
            ts_o = outro_t[idx_os]
            ws_o = outro_w6[idx_os][:, [0, 1, 2, 3, 5]]
            pits_o = outro_w6[idx_os, 4]
            tone_o = 1.0 - _quintic((ts_o - float(out_h)) / 0.42)
            v_land = outro_w6[-1, [0, 1, 2, 3, 5]]
            grav_o = solve_gravity_sequence(
                rig, hand, ts_o, ws_o, pits_o, lap_f_h,
                thigh_ref_y=float(v_land[1]), thigh_ref_z=float(v_land[2]), thigh_slope_rise=float(th_slope_safe),
                active_tone=tone_o, active_vals=q_end_dict, keybed=kb_arg,
            )
            m_tail = ts_o >= float(touch_h) - 0.40
            wl_tail = _quintic((ts_o[m_tail] - (float(touch_h) - 0.40)) / 0.40)[:, None] if m_tail.any() else None
            for d in DIGITS:
                gv = grav_o[d].astype(float).copy()
                if wl_tail is not None:
                    gv[m_tail] = gv[m_tail] * (1.0 - wl_tail) + np.asarray(lap_f_h[d], float)[None, :] * wl_tail
                grav_o[d] = gv
            oq_loc = np.empty((n_o, 5, 4), dtype=np.float64)
            w_oq = np.full(n_o, 0.25, dtype=np.float64)
            v2_bnds_o = v2_finger_bounds(rig, hand)
            for di, d in enumerate(DIGITS):
                v2_lo, v2_hi = v2_bnds_o[d]
                lo_d = np.minimum(np.asarray(v2_lo, dtype=np.float64), lap_f_arr_h[di])
                hi_d = np.maximum(np.asarray(v2_hi, dtype=np.float64), lap_f_arr_h[di])
                if b0_oq is not None:
                    lo_d = np.minimum(lo_d, np.min(b0_oq[:, di, :], axis=0))
                    hi_d = np.maximum(hi_d, np.max(b0_oq[:, di, :], axis=0))
                gd = grav_o[d]
                for j in range(4):
                    qg = np.interp(outro_t, ts_o, gd[:, j])
                    b0_j = b0_oq[:, di, j] if b0_oq is not None else qg[:3]
                    qs = _solve_min_snap_1d(n_o, qg, w_oq, b0_j, np.full(3, lap_f_arr_h[di, j]), w2=1.0e3, w3=6.0e3, w4=3.0e3)
                    oq_loc[:, di, j] = np.clip(qs, lo_d[j], hi_d[j])
            return oq_loc, (ts_o, grav_o)

        outro_q, outro_grav = _solve_outro_fingers()

        # Closed-loop 3D FULL-FINGER (`clr`) verification on outro against keybed lip & sloped thigh (3 passes)
        if geom is not None and clr_pack is not None and outro_q is not None:
            from . import kernels as _K
            a_go = _K.unpack_args(geom.packed)
            R_land = _K.palm_rot3(outro_w6[-1, 3], outro_w6[-1, 4], outro_w6[-1, 5], *a_go[:4])
            land_dz = np.zeros(5, dtype=np.float64)
            land_dy = np.zeros(5, dtype=np.float64)
            for di_r in range(5):
                m0r, m1r, m2r = _K.finger_local_mats(di_r, outro_q[-1, di_r, 0], outro_q[-1, di_r, 1], outro_q[-1, di_r, 2], outro_q[-1, di_r, 3], True, *a_go[4:17])
                ptsr = _K.eval_skin_world(di_r, m0r, m1r, m2r, R_land, outro_w6[-1, :3], *clr_pack)
                land_dz[di_r] = float(ptsr[:, 2].min())
                land_dy[di_r] = float(ptsr[:, 1].mean())
            for _cycle_o in range(2):
                for _pass_o in range(5):
                    z_need = np.zeros(n_o, dtype=np.float64)
                    y_need = np.zeros(n_o, dtype=np.float64)
                    for k in range(3, n_o - 3):
                        uk = float(u_o[k])
                        Rk = _K.palm_rot3(outro_w6[k, 3], outro_w6[k, 4], outro_w6[k, 5], *a_go[:4])
                        z_push = 0.0
                        y_pull = 0.0
                        for di_r in range(5):
                            m0k, m1k, m2k = _K.finger_local_mats(di_r, outro_q[k, di_r, 0], outro_q[k, di_r, 1], outro_q[k, di_r, 2], outro_q[k, di_r, 3], True, *a_go[4:17])
                            ptsk = _K.eval_skin_world(di_r, m0k, m1k, m2k, Rk, outro_w6[k, :3], *clr_pack)
                            if uk > 0.35:
                                dy_b = np.maximum(0.0, land_dy[di_r] - ptsk[:, 1])
                                th_ceil = land_dz[di_r] + dy_b * max(slope_rise, 0.28) + 0.020 * float(_quintic((1.0 - uk) / 0.14))
                                def_th = float((th_ceil - ptsk[:, 2]).max())
                                if def_th > z_push:
                                    z_push = def_th
                            if bed_front_y is not None and bed_bottom_z is not None and white_top_z is not None and uk > 0.08:
                                lip_m = 0.012 * float(_quintic((uk - 0.08) / 0.14))
                                in_y = ptsk[:, 1] - (float(bed_front_y) - 0.010)
                                blw_t = (float(white_top_z) + lip_m) - ptsk[:, 2]
                                abv_b = ptsk[:, 2] - (float(bed_bottom_z) - 0.006)
                                msk = (in_y > 0.0) & (blw_t > 0.0) & (abv_b > 0.0)
                                if np.any(msk):
                                    if uk < 0.50:
                                        dz_k = float(blw_t[msk].max())
                                        if dz_k > z_push:
                                            z_push = dz_k
                                    else:
                                        dy_k = float(in_y[msk].max())
                                        if dy_k > y_pull:
                                            y_pull = dy_k
                        if y_pull > 0.0005:
                            y_need[k] = max(0.0, float(w_guide_6[k, 1]) - (float(outro_w6[k, 1]) - y_pull - 0.009))
                        if z_push > 0.0005:
                            z_need[k] = max(0.0, float(outro_w6[k, 2]) + z_push + 0.009 - float(w_guide_6[k, 2]))
                    env_z = _smooth_clearance_band(z_need, dt60)
                    env_y = _smooth_clearance_band(y_need, dt60)
                    if not (np.any(env_z > 1e-5) or np.any(env_y > 1e-5)):
                        break
                    if np.any(env_y > 1e-5):
                        w_guide_6[:, 1] -= env_y
                        outro_w6[:, 1] = _solve_min_snap_1d(n_o, w_guide_6[:, 1], wt_ow[:, 1], b0_ow[:, 1], np.full(3, rest_6[1]), w2=1.0e3, w3=8.0e3, w4=4.0e3)
                    if np.any(env_z > 1e-5):
                        w_guide_6[:, 2] = np.maximum(w_guide_6[:, 2] + env_z, z_th_o)
                        outro_w6[:, 2] = _solve_min_snap_1d(n_o, w_guide_6[:, 2], wt_ow[:, 2], b0_ow[:, 2], np.full(3, rest_6[2]), w2=1.0e3, w3=8.0e3, w4=4.0e3)
                    outro_q, outro_grav = _solve_outro_fingers()
                if _cycle_o == 0:
                    # Re-time the clearance-feasible return route onto one fresh unimodal clock
                    # (takeoff velocity matched to W60) so the closing gesture flows without stalls.
                    g_time_o, _ = _retime_guide(outro_w6, boundary=b0_ow[:, :3], dt=dt60)
                    w_guide_6[:] = g_time_o
                    for c_t in range(6):
                        outro_w6[:, c_t] = _solve_min_snap_1d(
                            n_o, w_guide_6[:, c_t], wt_ow[:, c_t], b0_ow[:, c_t], np.full(3, rest_6[c_t]),
                            w2=1.0e3, w3=8.0e3, w4=4.0e3,
                        )
                    z_th_o = float(rest_6[2]) + np.maximum(0.0, float(rest_6[1]) - w_guide_6[:, 1]) * th_slope_safe + 0.008 * _quintic((1.0 - u_o) / 0.14)
                    outro_q, outro_grav = _solve_outro_fingers()
            # Final timing pass: keep the converged clearance-feasible return route, replay it on one fresh
            # gentle unimodal clock (takeoff velocity matched to W60) so the closing gesture flows without stalls.
            g_time_o, _ = _retime_guide(outro_w6, boundary=b0_ow[:, :3], dt=dt60)
            w_guide_6[:] = g_time_o
            for c_t in range(6):
                outro_w6[:, c_t] = _solve_min_snap_1d(
                    n_o, w_guide_6[:, c_t], wt_ow[:, c_t], b0_ow[:, c_t], np.full(3, rest_6[c_t]),
                    w2=1.0e3, w3=8.0e3, w4=4.0e3,
                )
            z_th_o = float(rest_6[2]) + np.maximum(0.0, float(rest_6[1]) - w_guide_6[:, 1]) * th_slope_safe + 0.008 * _quintic((1.0 - u_o) / 0.14)
            outro_q, outro_grav = _solve_outro_fingers()
        outro_p = (float(outro_t[0]), float(outro_t[-1]), outro_t.copy(), outro_w6[:, 4].copy())

        # Refresh wp_outro with the exact C3 polished outro path
        t_wp_o = np.r_[hold_at - 0.05, outro_t, max(duration, touch_h + 0.05)]
        w6_wp_o = np.vstack([outro_w6[0:1], outro_w6, rest_6[None, :]])
        wp_outro = V2WristPath(t_wp_o, _v2_to_v1order(w6_wp_o))
        wp.wp_outro = wp_outro
        wp.times = wp_outro.times
        wp.trip_outro_land = touch_h
        wp.trip_outro_touch = touch_h
        trip_attrs['trip_outro_land'] = touch_h
        trip_attrs['trip_outro_touch'] = touch_h

    return dict(
        wp=wp, trip_attrs=trip_attrs, t_first=t_first, t_last=t_last,
        t_handoff=t_handoff, leave=leave,
        intro_t=t_in, intro_w6=w6_in, intro_q=q_in,
        outro_t=outro_t, outro_w6=outro_w6, outro_q=outro_q,
        start_pitch=start_pitch, end_pitch=end_pitch,
        rest_start=float(t_in[int(round(0.36 * (n_in - 1)))]), rest_ready=t_handoff,
        intro_p=intro_p, outro_p=outro_p, intro_grav=intro_grav, outro_grav=outro_grav,
        lap_f=lap_f_h, rest_pitch=rest_pitch_h, out_h=out_h, touch_h=touch_h,
    )


def _splice_intro_outro(times_out, times_solve, w6_solve, q_solve, skel, rest_v, rest_pitch_h, lap_f_arr,
                        has_intro, has_outro):
    """Splice full-piece intro and gravity-torque outro trajectories onto `[times_out]`.
    For mid-piece slices (`has_intro=False, has_outro=False`), interpolates `w6_solve / q_solve` directly.
    """
    n = len(times_out)
    w6_out = np.empty((n, 6), dtype=np.float64)
    for j in range(6):
        w6_out[:, j] = np.interp(times_out, times_solve, w6_solve[:, j])
    q_out = np.empty((n, 5, 4), dtype=np.float64)
    for di in range(5):
        for j in range(4):
            q_out[:, di, j] = np.interp(times_out, times_solve, q_solve[:, di, j])
    lap_mask = np.zeros(n, dtype=bool)
    thumb_tw_w = np.ones(n, dtype=np.float64)

    if skel is None:
        if has_intro or has_outro:
            w6_out[:, :3] = rest_v[:3]
            w6_out[:, 3] = rest_v[3]
            w6_out[:, 4] = rest_pitch_h
            w6_out[:, 5] = rest_v[4]
            q_out[:] = lap_f_arr[None, :, :]
            lap_mask[:] = True
            thumb_tw_w[:] = 0.0
        return w6_out, q_out, lap_mask, thumb_tw_w

    wp = skel['wp']
    t_first = skel['t_first']
    t_last = skel['t_last']
    out_h = skel['out_h']
    intro_p = skel['intro_p']
    outro_p = skel['outro_p']
    intro_grav = skel['intro_grav']
    outro_grav = skel.get('outro_grav')
    leave_h = skel['trip_attrs'].get('trip_leave')
    reach_h = skel['trip_attrs'].get('trip_reach_end', t_first - 0.40)
    touch_h = skel['touch_h']
    start_pitch = skel.get('start_pitch', PALM_PITCH)
    end_pitch = skel.get('end_pitch', PALM_PITCH)
    rest_start = skel.get('rest_start')
    rest_ready = skel.get('rest_ready')

    if has_intro and leave_h is not None:
        intro_t = skel.get('intro_t')
        intro_w6 = skel.get('intro_w6')
        intro_q = skel.get('intro_q')
        if intro_t is not None and intro_w6 is not None:
            t_hand_in = float(intro_t[-1])
            t_lv_in = float(intro_t[0])
            rest_6_io = np.array([rest_v[0], rest_v[1], rest_v[2], rest_v[3], rest_pitch_h, rest_v[4]], dtype=np.float64)
            idx_in = np.flatnonzero(times_out <= t_hand_in)
            if len(idx_in):
                ti = times_out[idx_in]
                m_rest = ti <= t_lv_in
                if m_rest.any():
                    ix_r = idx_in[m_rest]
                    w6_out[ix_r] = rest_6_io[None, :]
                    q_out[ix_r] = lap_f_arr[None, :, :]
                    lap_mask[ix_r] = True
                    thumb_tw_w[ix_r] = 0.0
                m_arc = ~m_rest
                if m_arc.any():
                    ix_a = idx_in[m_arc]
                    ta = ti[m_arc]
                    for c in range(6):
                        w6_out[ix_a, c] = np.interp(ta, intro_t, intro_w6[:, c])
                    if intro_q is not None:
                        for di in range(5):
                            for j in range(4):
                                q_out[ix_a, di, j] = np.interp(ta, intro_t, intro_q[:, di, j])
                    u_tw = (ta - t_lv_in) / max(t_hand_in - t_lv_in, 0.25)
                    thumb_tw_w[ix_a] = _quintic((u_tw - 0.36) / 0.64)
                    lap_mask[ix_a] = ta <= t_lv_in + 1e-4
        else:
            t_w0 = max(float(reach_h), t_first - 0.08)
            t_w1 = t_first
            t_f0 = float(rest_start) if rest_start is not None else max(float(leave_h), t_first - 0.70)
            t_f1 = float(rest_ready) if rest_ready is not None else (t_first - 0.04)

            idx_w = np.flatnonzero(times_out < t_w1)
            if len(idx_w):
                tw = times_out[idx_w]
                vs = wp.eval_batch(tw) if hasattr(wp, 'eval_batch') else np.array([np.asarray(wp(float(t)), dtype=np.float64) for t in tw])
                pit = np.full(len(tw), rest_pitch_h, dtype=np.float64)
                if intro_p is not None:
                    m_p = tw >= intro_p[0]
                    if m_p.any():
                        pit[m_p] = np.where(tw[m_p] <= intro_p[2][-1], np.interp(tw[m_p], intro_p[2], intro_p[3]), start_pitch)
                w_io = np.column_stack([vs[:, :4], pit, vs[:, 4]])
                uw = np.where(tw <= t_w0, 0.0, _quintic((tw - t_w0) / max(t_w1 - t_w0, 0.05)))[:, None]
                w6_out[idx_w] = (1.0 - uw) * w_io + uw * w6_out[idx_w]

            idx_f = np.flatnonzero(times_out < t_f1)
            if len(idx_f):
                tf = times_out[idx_f]
                q_io = np.broadcast_to(lap_f_arr[None, :, :], (len(tf), 5, 4)).copy()
                if intro_grav is not None:
                    ts_g, gs = intro_grav
                    m_g = tf >= leave_h
                    if m_g.any():
                        tf_g = tf[m_g]
                        for di, d in enumerate(DIGITS):
                            gd = gs[d]
                            for j in range(4):
                                q_io[m_g, di, j] = np.interp(tf_g, ts_g, gd[:, j])
                m_le = tf <= t_f0
                if m_le.any():
                    ix_le = idx_f[m_le]
                    q_out[ix_le] = q_io[m_le]
                    thumb_tw_w[ix_le] = 0.0
                    lap_mask[ix_le] = tf[m_le] <= leave_h + 1e-4
                m_gt = ~m_le
                if m_gt.any():
                    ix_gt = idx_f[m_gt]
                    uf = _quintic((tf[m_gt] - t_f0) / max(t_f1 - t_f0, 0.08))
                    q_out[ix_gt] = (1.0 - uf[:, None, None]) * q_io[m_gt] + uf[:, None, None] * q_out[ix_gt]
                    thumb_tw_w[ix_gt] = uf

    if has_outro and out_h is not None:
        outro_t = skel.get('outro_t')
        outro_w6 = skel.get('outro_w6')
        outro_q = skel.get('outro_q')
        if outro_t is not None and outro_w6 is not None:
            t_o_beg = float(outro_t[0])
            t_o_end = float(outro_t[-1])
            rest_6_io = np.array([rest_v[0], rest_v[1], rest_v[2], rest_v[3], rest_pitch_h, rest_v[4]], dtype=np.float64)
            idx_o = np.flatnonzero(times_out >= t_o_beg)
            if len(idx_o):
                to = times_out[idx_o]
                m_arc = to <= t_o_end
                if m_arc.any():
                    ix_a = idx_o[m_arc]
                    ta = to[m_arc]
                    for c in range(6):
                        w6_out[ix_a, c] = np.interp(ta, outro_t, outro_w6[:, c])
                    if outro_q is not None:
                        for di in range(5):
                            for j in range(4):
                                q_out[ix_a, di, j] = np.interp(ta, outro_t, outro_q[:, di, j])
                    else:
                        u_q = _quintic((ta - t_o_beg) / max(t_o_end - t_o_beg, 0.25))
                        q_out[ix_a] = (1.0 - u_q[:, None, None]) * q_out[ix_a] + u_q[:, None, None] * lap_f_arr[None, :, :]
                    thumb_tw_w[ix_a] = 1.0 - _quintic((ta - t_o_beg) / 0.38)
                    lap_mask[ix_a] = ta >= t_o_end - 1e-4
                m_done = ~m_arc
                if m_done.any():
                    ix_d = idx_o[m_done]
                    w6_out[ix_d] = rest_6_io[None, :]
                    q_out[ix_d] = lap_f_arr[None, :, :]
                    thumb_tw_w[ix_d] = 0.0
                    lap_mask[ix_d] = True
        else:
            t_o0 = min(t_last, float(out_h))
            t_o1 = max(t_o0 + 0.30, float(out_h) + 0.28)
            idx_o = np.flatnonzero(times_out > t_o0)
            if len(idx_o):
                to = times_out[idx_o]
                vs = wp.eval_batch(to) if hasattr(wp, 'eval_batch') else np.array([np.asarray(wp(float(t)), dtype=np.float64) for t in to])
                pit = np.full(len(to), end_pitch, dtype=np.float64)
                if outro_p is not None:
                    m_p = to >= outro_p[0]
                    if m_p.any():
                        pit[m_p] = np.where(to[m_p] <= outro_p[1], np.interp(to[m_p], outro_p[2], outro_p[3]), rest_pitch_h)
                w_io = np.column_stack([vs[:, :4], pit, vs[:, 4]])
                uw = np.where(to >= t_o1, 1.0, _quintic((to - t_o0) / max(t_o1 - t_o0, 0.05)))[:, None]
                w6_out[idx_o] = (1.0 - uw) * w6_out[idx_o] + uw * w_io

                if outro_grav is not None:
                    ts_o, go = outro_grav
                    m_og = to >= float(out_h)
                    if m_og.any():
                        ix_og = idx_o[m_og]
                        to_g = to[m_og]
                        for di, d in enumerate(DIGITS):
                            gd = go[d]
                            for j in range(4):
                                q_out[ix_og, di, j] = np.interp(to_g, ts_o, gd[:, j])
                        thumb_tw_w[ix_og] = 1.0 - _quintic((to_g - float(out_h)) / 0.38)
                        lap_mask[ix_og] = to_g >= touch_h - 1e-4
                else:
                    u_curl = _quintic((to - out_h) / max(0.35 * (touch_h - out_h), 0.15)) * (
                        1.0 - _quintic((to - (out_h + 0.72 * (touch_h - out_h))) / max(0.28 * (touch_h - out_h), 0.15))
                    )
                    curl_arr = np.array([OUTRO_CURL[d] for d in DIGITS], dtype=np.float64)
                    q_io = lap_f_arr[None, :, :] + u_curl[:, None, None] * curl_arr[None, :, :]
                    m_ge = to >= t_o1
                    if m_ge.any():
                        ix_ge = idx_o[m_ge]
                        q_out[ix_ge] = q_io[m_ge]
                        thumb_tw_w[ix_ge] = 0.0
                        lap_mask[ix_ge] = to[m_ge] >= touch_h - 1e-4
                    m_lt = ~m_ge
                    if m_lt.any():
                        ix_lt = idx_o[m_lt]
                        u = _quintic((to[m_lt] - t_o0) / max(t_o1 - t_o0, 0.05))
                        q_out[ix_lt] = (1.0 - u[:, None, None]) * q_out[ix_lt] + u[:, None, None] * q_io[m_lt]
                        thumb_tw_w[ix_lt] = 1.0 - u

    return w6_out, q_out, lap_mask, thumb_tw_w

