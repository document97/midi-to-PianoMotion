"""Typed ``NamedTuple`` data packs for compiled ``livelier_faster_rewrite`` Numba kernels.

Grouping related arrays and scalars into ``typing.NamedTuple`` structs replaces 50–98-parameter flat
argument lists with 5–10 self-documenting packs while preserving zero runtime overhead and full
Numba disk caching (``@njit(cache=True, nogil=True)``).
"""
from typing import NamedTuple

import numpy as np


class HandGeomPack(NamedTuple):
    """Per-hand skeletal FK, fingertip pad skinning, and keyboard zone geometry."""
    palm_bake: np.ndarray
    palm_axis: np.ndarray
    palm_forward: np.ndarray
    palm_scale: np.ndarray
    pre: np.ndarray
    links: np.ndarray
    root_loc: np.ndarray
    root_scale: np.ndarray
    child_loc: np.ndarray
    child_scale: np.ndarray
    neutral_mat: np.ndarray
    base_vec: np.ndarray
    normal_vec: np.ndarray
    lift_vec: np.ndarray
    child_zero: np.ndarray
    child_axis: np.ndarray
    child_sign: np.ndarray
    pad_n: np.ndarray
    pad_w: np.ndarray
    pad_loc: np.ndarray
    pad_static: np.ndarray
    keys_raw: np.ndarray
    zones: np.ndarray
    black_front_y: float


class HeightfieldPack(NamedTuple):
    """Clearance vertex skinning and 1 mm keyboard heightfield grid."""
    clr_n: np.ndarray
    clr_w: np.ndarray
    clr_loc: np.ndarray
    clr_static: np.ndarray
    has_hf: bool
    hf_top: np.ndarray
    hf_bottom: np.ndarray
    hf_pitch: np.ndarray
    hf_origin: np.ndarray
    hf_top_max: float


class ArmRigPack(NamedTuple):
    """Compiled arm IK & dual swing-twist rig calibration for one side."""
    l1: float
    l2: float
    side: float
    polarity: float
    has_wall: bool
    wall: float
    rest_uq: np.ndarray
    rest_eq: np.ndarray
    rest_ub: np.ndarray
    rest_eb: np.ndarray
    sc_u: np.ndarray
    sc_e: np.ndarray
    sc_w: np.ndarray
    uel3: np.ndarray
    etl3: np.ndarray
    twl3: np.ndarray
    twi3: np.ndarray
    has_utwist: bool
    uul4: np.ndarray
    uel_ut4: np.ndarray
    v_el_rest: np.ndarray
    p_ax: np.ndarray
    p_fwd: np.ndarray
    p_bake: np.ndarray


class BakeHandIn(NamedTuple):
    """Per-hand trajectory inputs and check parameters for Stage 5 frame baking."""
    w6_in: np.ndarray
    q_in: np.ndarray
    lap_mask: np.ndarray
    thumb_tw_w: np.ndarray
    active_pitch: np.ndarray
    kd128: np.ndarray
    pre_upper: np.ndarray
    phi_arr: np.ndarray
    has_phi: bool
    f_twists: np.ndarray
    key_tops_128: np.ndarray
    pitch_to_col_128: np.ndarray
    do_checks: bool
    cap_tip_len: np.ndarray
    cap_rad: np.ndarray
    lap_ref_5: np.ndarray


class BakeHandOut(NamedTuple):
    """Preallocated per-hand output buffers written by ``_bake_hand_chunk``."""
    wrist: np.ndarray
    pitch: np.ndarray
    arm_q: np.ndarray
    utw_q: np.ndarray
    arm_world: np.ndarray
    palm_deg: np.ndarray
    arm_ok: np.ndarray
    thumb_tw: np.ndarray
    values: np.ndarray
    root_q: np.ndarray
    child_euler: np.ndarray
    pen: np.ndarray
    lap_pen: np.ndarray
    brush: np.ndarray
    f_gap: np.ndarray
    f_overlap: np.ndarray
    pointing: np.ndarray
    raised: np.ndarray
    segs_s: np.ndarray
    segs_e: np.ndarray
    kd_clamp: np.ndarray


class Spacetime30Pack(NamedTuple):
    """Window timeline, targets, bounds, and ALM weights for 30 Hz Pass-1 envelope solver."""
    W6: np.ndarray
    Q54: np.ndarray
    R0_all: np.ndarray
    active_mask: np.ndarray
    act_pitches: np.ndarray
    act_depths: np.ndarray
    hover_pitches: np.ndarray
    hover_weights: np.ndarray
    hover_heights: np.ndarray
    kd128: np.ndarray
    q_pref: np.ndarray
    w_flat: np.ndarray
    lb54: np.ndarray
    ub54: np.ndarray
    lam_hit: np.ndarray
    s_neck_open: np.ndarray
    rho_hit: float
    w_pen: float
    w_hov: float
    w_tprev: float


class WristPriors30Pack(NamedTuple):
    """Window wrist preferences, playing-envelope bounds, and shoulder/elbow/other-hand barriers."""
    aw_w: np.ndarray
    act_any_w: np.ndarray
    wflat_w: np.ndarray
    dist_w: np.ndarray
    still_h_w: np.ndarray
    wpref_w: np.ndarray
    w_ov_anc: np.ndarray
    w_init_fit: np.ndarray
    w_scales: np.ndarray
    w_lb6: np.ndarray
    w_ub6: np.ndarray
    z_lo_play: float
    z_lo_all: float
    y_lo_play: float
    y_lo_all: float
    p_lo_all: float
    r_lo_play: float
    r_hi_play: float
    r_lo_all: float
    r_hi_all: float
    nw_y: float
    white_top: float
    side: float
    r_soft_lim: float
    sh_w: np.ndarray
    has_sh: bool
    el_w: np.ndarray
    has_el: bool
    ow_w: np.ndarray
    has_ow: bool
    w_pref_boost: np.ndarray
    act_env_w: np.ndarray
    n_act_w: np.ndarray


class Coupled26WindowPack(NamedTuple):
    """Per-window 60 Hz trajectory targets, anchors, and body/bimanual trajectories."""
    active_mask: np.ndarray
    act_p: np.ndarray
    act_dep: np.ndarray
    act_blend: np.ndarray
    hov_p: np.ndarray
    hov_w: np.ndarray
    hov_h: np.ndarray
    rel_p: np.ndarray
    rel_blend: np.ndarray
    kd128: np.ndarray
    stick_xy: np.ndarray
    stick_wx: np.ndarray
    stick_wy: np.ndarray
    w_pref: np.ndarray
    q_pref: np.ndarray
    w_flat: np.ndarray
    still_h: np.ndarray
    still_d: np.ndarray
    lap_arc_w: np.ndarray
    dist_act: np.ndarray
    x_anc: np.ndarray
    w_anc_w: np.ndarray
    w_anc_q: np.ndarray
    sh_arr: np.ndarray
    el_arr: np.ndarray
    other_w: np.ndarray
    other_joints: np.ndarray
    other_el: np.ndarray
    lam_hit: np.ndarray
    w_pref_boost: np.ndarray
    w_damp_scale: np.ndarray
    act_env: np.ndarray


class Coupled26RigPack(NamedTuple):
    """Per-hand static bounds, playing-envelope corridors, capsules, and web calibration for 60 Hz."""
    w_lb6: np.ndarray
    w_ub6: np.ndarray
    q_lb: np.ndarray
    q_ub: np.ndarray
    y_lo_play: float
    z_lo_play: float
    r_lo_play: float
    r_hi_play: float
    nw_y: float
    white_top: float
    side: float
    has_sh: bool
    has_el: bool
    r_soft_lim: float
    other_rad: np.ndarray
    has_other: bool
    has_other_el: bool
    cap_rad: np.ndarray
    cap_tip_len: np.ndarray
    web_rest: np.ndarray
    web_slope: np.ndarray
    web_wsign: np.ndarray


class Coupled26Weights(NamedTuple):
    """Scalar and vector objective weights for 60 Hz coupled 26-DOF spacetime optimization."""
    dt: float
    w_scales: np.ndarray
    rho_hit: float
    w_pen_act: float
    w_pen_idl: float
    w_hov_xy: float
    w_hov_z: float
    w_stick: float
    w_cap_intra: float
    cap_margin: float
    k_bi: float
    bi_margin: float
    w_wd1: np.ndarray
    w_vknee: np.ndarray
    w_wd2: np.ndarray
    w_wd3: np.ndarray
    q_wd1: np.ndarray
    q_wd2: np.ndarray
    q_wd3: np.ndarray


def pack_hand_geom(geom_or_packed) -> HandGeomPack:
    """Build a ``HandGeomPack`` from a ``V2HandGeometry`` instance or its ``.packed`` dict."""
    pk = geom_or_packed.packed if hasattr(geom_or_packed, 'packed') else geom_or_packed
    return HandGeomPack(
        palm_bake=pk['palm_bake'], palm_axis=pk['palm_axis'],
        palm_forward=pk['palm_forward'], palm_scale=pk['palm_scale'],
        pre=pk['pre'], links=pk['links'],
        root_loc=pk['root_loc'], root_scale=pk['root_scale'],
        child_loc=pk['child_loc'], child_scale=pk['child_scale'],
        neutral_mat=pk['neutral_mat'], base_vec=pk['base_vec'],
        normal_vec=pk['normal_vec'], lift_vec=pk['lift_vec'],
        child_zero=pk['child_zero'], child_axis=pk['child_axis'], child_sign=pk['child_sign'],
        pad_n=pk['pad_n'], pad_w=pk['pad_w'], pad_loc=pk['pad_loc'], pad_static=pk['pad_static'],
        keys_raw=pk['keys_raw'], zones=pk['zones'], black_front_y=float(pk['black_front_y']),
    )


def pack_heightfield(geom_or_packed, hf=None) -> HeightfieldPack:
    """Build a ``HeightfieldPack`` from ``V2HandGeometry`` (or ``.packed``) and optional ``Heightfield``."""
    pk = geom_or_packed.packed if hasattr(geom_or_packed, 'packed') else geom_or_packed
    if hf is not None:
        hf_top = np.ascontiguousarray(hf.top, dtype=np.float64)
        hf_bottom = np.ascontiguousarray(hf.bottom, dtype=np.float64)
        hf_pitch = np.ascontiguousarray(hf.pitch, dtype=np.int32)
        hf_origin = np.ascontiguousarray(hf.origin, dtype=np.float64)
        has_hf = True
    elif 'hf_top' in pk and pk['hf_top'] is not None and bool(np.any(np.isfinite(pk['hf_top']))):
        hf_top = np.ascontiguousarray(pk['hf_top'], dtype=np.float64)
        hf_bottom = np.ascontiguousarray(pk['hf_bottom'], dtype=np.float64)
        hf_pitch = np.ascontiguousarray(pk['hf_pitch'], dtype=np.int32)
        hf_origin = np.ascontiguousarray(pk['hf_origin'], dtype=np.float64)
        has_hf = True
    else:
        hf_top = np.full((1, 1), -np.inf, dtype=np.float64)
        hf_bottom = np.full((1, 1), -np.inf, dtype=np.float64)
        hf_pitch = np.zeros((1, 1), dtype=np.int32)
        hf_origin = np.zeros(2, dtype=np.float64)
        has_hf = False
    if has_hf:
        fin = hf_top[np.isfinite(hf_top)]
        hf_top_max = (float(np.max(fin)) + 0.001) if fin.size else 1e9
    else:
        hf_top_max = 1e9
    return HeightfieldPack(
        clr_n=pk['clr_n'], clr_w=pk['clr_w'], clr_loc=pk['clr_loc'], clr_static=pk['clr_static'],
        has_hf=has_hf, hf_top=hf_top, hf_bottom=hf_bottom, hf_pitch=hf_pitch,
        hf_origin=hf_origin, hf_top_max=hf_top_max,
    )


def pack_arm_rig(arm) -> ArmRigPack:
    """Build an ``ArmRigPack`` from an ``arm.Arm`` instance."""
    has_utwist = arm.upper_twist_name is not None
    uul4 = np.ascontiguousarray(arm.upper_utwist_link, dtype=np.float64) if has_utwist else np.eye(4, dtype=np.float64)
    uel_ut4 = np.ascontiguousarray(arm.utwist_elbow_link, dtype=np.float64) if has_utwist else np.eye(4, dtype=np.float64)
    v_el_rest = np.ascontiguousarray(arm._v_elbow_rest, dtype=np.float64) if has_utwist else np.zeros(3, dtype=np.float64)
    return ArmRigPack(
        l1=float(arm.l1), l2=float(arm.l2), side=float(arm.side), polarity=float(arm.polarity),
        has_wall=(arm.wall is not None), wall=float(arm.wall) if arm.wall is not None else 0.0,
        rest_uq=np.ascontiguousarray(arm.rest_upper_q, dtype=np.float64),
        rest_eq=np.ascontiguousarray(arm.rest_elbow_q, dtype=np.float64),
        rest_ub=np.ascontiguousarray(arm.rest_upper_basis, dtype=np.float64),
        rest_eb=np.ascontiguousarray(arm.rest_elbow_basis, dtype=np.float64),
        sc_u=np.ascontiguousarray(arm.scale['upper'], dtype=np.float64),
        sc_e=np.ascontiguousarray(arm.scale['elbow'], dtype=np.float64),
        sc_w=np.ascontiguousarray(arm.scale['wrist'], dtype=np.float64),
        uel3=np.ascontiguousarray(arm.upper_elbow_link[:3, :3], dtype=np.float64),
        etl3=np.ascontiguousarray(arm.elbow_twist_link[:3, :3], dtype=np.float64),
        twl3=np.ascontiguousarray(arm.twist_wrist_link[:3, :3], dtype=np.float64),
        twi3=np.ascontiguousarray(arm.twist_wrist_inv[:3, :3], dtype=np.float64),
        has_utwist=has_utwist, uul4=uul4, uel_ut4=uel_ut4, v_el_rest=v_el_rest,
        p_ax=np.ascontiguousarray(arm.palm_axis, dtype=np.float64),
        p_fwd=np.ascontiguousarray(arm.palm_forward, dtype=np.float64),
        p_bake=np.ascontiguousarray(arm.palm_bake, dtype=np.float64),
    )
