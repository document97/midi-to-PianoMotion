"""Centralized biomechanical and spacetime-solver configuration.

Single source of truth for:
  1. Anatomical piano hand joint limits, rig-calibrated wrist bridge geometry, and mobility hierarchy
  2. Structural finger arch stiffness, C2 anti-fold/anti-collapse walls, dual-state PIP-DIP tendon
     coupling, MCP collateral-ligament abduction-flexion tightening, inter-finger spread limits,
     and Juncturae Tendinum dual-layer MCP+PIP cohesion
  3. Progressively differentiated natural hand arch presets
  4. Critically-damped 60 Hz 26-DOF spacetime inertia, anisotropic X/Y key static friction,
     velocity-scaled anticipatory hover, and idle choreography
"""
import numpy as np
from ..kinematics import FLOAT

# ==============================================================================
# 1. Contact & Keyboard Geometry
# ==============================================================================
PAD_SMOOTH_TAU = 0.0015             # m: C-infinity Boltzmann smooth-support pad rolling temperature
KEY_TRAVEL = 0.0095                 # m: nominal full key depression depth
KEY_RETURN_VISCOUS_S = 0.155        # s: full viscous-damped key return envelope (~60 ms 95%->5%, gentle upper-rail settle)
KEY_RETURN_ASYM_EXP = 2.65          # asymmetric viscous return exponent (brisk felt escape -> cushioned top stop)

# Anatomical per-digit axial pressing strength & curvature-dependent keybed compliance (d1..d5):
#   - Strong arched pillars (d3, d2, d1) transfer vertical force crisply with minimal joint collapse.
#   - Weaker outer digits (d4 constrained by JT, d5 smaller lever) and flattened/extended fingers
#     yield more elastically at the keybed and draw subtle Taubman forearm-roll + arm-weight assist.
DIGIT_PRESS_STRENGTH = (0.95, 0.92, 1.00, 0.66, 0.72)
DIGIT_KEYBED_COMPLIANCE_DEG = (0.0, 0.65, 0.55, 1.85, 2.05)
DIGIT_DIP_COMPLIANCE_RATIO = 0.44
CURVATURE_COMPLIANCE_GAIN = 1.25
DIGIT_ROLL_ASSIST_DEG = (-1.8, -0.4, 0.0, 1.8, 2.6)

# ==============================================================================
# 2. Anatomical Joint Limits & Rig-Calibrated Playing Bridge Geometry
# ==============================================================================
PITCH_BOUNDS = (-24.0, 32.0)
PLAY_PITCH_BOUNDS = (9.0, 31.0)
YAW_BOUNDS = (-42.0, 42.0)
ROLL_BOUNDS = (-22.0, 22.0)

# Rig-agnostic playing wrist height calibration: target height of arched active d2..d4 fingertip
# pads above white_top_z at Q_ARCH & PLAY_PITCH_NOMINAL_DEG (+16.0 mm keeps a clean conservatory
# wrist bridge without jacking the wrist up or collapsing pitch into downward finger pokes).
PLAY_PAD_CLEARANCE_M = 0.0150       # m: neutral Q_ARCH d2..d4 pad clearance above white keys (keeps short thumb keybed reach & sculpted arch)
PLAY_PITCH_NOMINAL_DEG = 17.5       # deg: natural dorsal-extension arch from wrist to knuckles
PLAY_PITCH_FLOOR_DEG = 9.0          # deg: active key-contact arch floor (prevents nose-diving wrist & downward poking)
PLAY_PITCH_CEIL_DEG = 31.0          # deg: generous dorsal-extension cushion headroom for liquid-soft wrist
PLAY_Z_FLOOR_DROP_M = 0.0135        # m: vertical wrist drop headroom for arm-weight accents without sinking into black keys
PLAY_Z_FLAT_DROP_M = 0.006          # m: additional vertical drop headroom on simultaneous wide chords (keeps palm clear of black keys)
PLAY_Z_CEIL_OFFSET_M = 0.088        # m: active playing wrist Z ceiling above white_top (allows thumb-under & phrase roll)

# Anatomical radial-high wrist roll corridor during active playing (deg):
# Solo play keeps outward roll <= 14.8 deg (widening smoothly by +4.7 deg to 19.5 deg on chords via chord_t/wf_t)
PLAY_ROLL_OUTWARD_DEG = 14.8        # solo pinky-side drop ceiling preventing sideways roll-stab
PLAY_ROLL_INWARD_DEG = 6.5          # thumb-side pronation headroom for fluid forearm axial rotation
PLAY_ROLL_NOMINAL_DEG = 6.2         # balanced natural radial-high metacarpal tilt (MCP2 > MCP3 > MCP4 > MCP5)

# Asymmetric human wrist deviation relative to forearm (deg):
# Two-stage C2 guard eliminating outward wrist flare & radial kink in single-note play while yielding
# cleanly via chord-count scaling on simultaneous 2+/3+/4+ chords:
WRIST_YAW_CAP_ULNAR = 4.0           # deg gentle compliant key-aim yield (hand tracks forearm arc co-linearly)
WRIST_YAW_CAP_RADIAL = 2.5          # deg gentle compliant radial key-aim yield
WRIST_RADIAL_GUARD_DEG = -8.5
WRIST_ULNAR_GUARD_DEG = 10.5
WRIST_DEV_GUARD_K = 21.0            # deg^-1: firm solo anti-kink comfort wall (yields via dev_chord_sc on chords)
WRIST_RADIAL_HARD_DEG = -14.5
WRIST_ULNAR_HARD_DEG = 16.5
WRIST_DEV_HARD_K = 48.0             # deg^-1: anatomical wrist-break guard (scaled down on multi-note chords)
WRIST_RADIAL_GUARD_CHORD_DEG = -10.5
WRIST_ULNAR_GUARD_CHORD_DEG = 12.0
WRIST_DEV_GUARD_CHORD_K = 12.5      # deg^-1: relaxed chord wrist comfort wall (preserves cross-center chord contact)
WRIST_RADIAL_HARD_CHORD_DEG = -18.5
WRIST_ULNAR_HARD_CHORD_DEG = 21.0
WRIST_DEV_HARD_CHORD_K = 30.0       # deg^-1: chord emergency wrist-break guard

# Lateral swing bounds per digit (deg): (toward_thumb/radial, toward_pinky/ulnar)
LATERAL_BOUNDS = {
    1: (46.0, 10.0),                # radial reach for full chromatic octaves; restrain ulnar crowding into index
    2: (22.0, 10.0),                # index radial range for even wide-span fanning
    3: (14.0, 14.0),                # middle symmetric swing to bisect wide spans
    4: (10.0, 20.0),                # ring ulnar range so 2-3, 3-4, 4-5 webs open evenly
    5: ( 6.0, 28.0),                # controlled pinky abduction
}

# Thumb CMC coupled axial pronation (within -7..+8 deg anatomical range)
THUMB_CMC_TWIST_RATIO = -0.25
THUMB_CMC_TWIST_CAP_DEG = 7.5

# Skeletal PIP / DIP hard box bounds (deg): keep full skeletal range open for genuine
# simultaneous black-thumb + narrow-white-neck chords while structural arch springs and C2
# anti-fold walls keep typical playing motion cleanly inside physiological corridors.
THUMB_PIP_BOUNDS = (8.0, 32.0)
THUMB_DIP_BOUNDS = (7.5, 24.0)
LONG_PIP_BOUNDS = (7.5, 54.0)
LONG_DIP_BOUNDS = (5.5, 37.0)

# ==============================================================================
# 3. Differentiated Hand Arch Presets
#    (lateral, MCP lift, PIP flex, DIP flex) in degrees; DIP calibrated to 0.68 * PIP
#    Spans real pianist hand vocabulary: flat/elongated caress (11-14 deg PIP),
#    natural lyrical arch (26-30 deg), compact vaulted dome (38-43 deg), and draped air.
# ==============================================================================
SHAPE_ELONGATED = {
    1: np.array([0.0,  -2.2, 14.0, 10.8], dtype=FLOAT),
    2: np.array([0.0, -13.0, 22.0, 15.0], dtype=FLOAT),
    3: np.array([0.0, -14.0, 23.5, 16.0], dtype=FLOAT),
    4: np.array([0.0, -13.5, 24.5, 16.7], dtype=FLOAT),
    5: np.array([0.0, -12.5, 23.5, 16.0], dtype=FLOAT),
}
SHAPE_CURVED = {
    1: np.array([0.0,  -3.5, 17.0, 13.2], dtype=FLOAT),
    2: np.array([0.0, -17.5, 31.0, 21.1], dtype=FLOAT),
    3: np.array([0.0, -18.5, 33.5, 22.8], dtype=FLOAT),
    4: np.array([0.0, -17.5, 35.0, 23.8], dtype=FLOAT),
    5: np.array([0.0, -16.5, 33.5, 22.8], dtype=FLOAT),
}
SHAPE_IDLE_CASCADE = {
    1: np.array([0.0,   3.5, 16.5, 12.5], dtype=FLOAT),
    2: np.array([0.0, -12.0, 31.0, 21.1], dtype=FLOAT),
    3: np.array([0.0, -11.5, 34.5, 23.5], dtype=FLOAT),
    4: np.array([0.0, -11.0, 37.5, 25.5], dtype=FLOAT),
    5: np.array([0.0, -10.5, 39.0, 26.5], dtype=FLOAT),
}
# Additional living hand-shape archetypes (morphed continuously by MusicalIntent, geometry & tenodesis):
#   - SHAPE_CARESS / SHAPE_IDLE_OPEN: graceful lyrical cantabile (rounded conservatory dome, never flat plank)
#   - SHAPE_VAULTED / SHAPE_IDLE_VAULTED: compact high-arch dome (fast runs, pearls & strong chords)
#   - SHAPE_DRAPED_AIR: wrist-led swan-neck floating drape (MCP drapes softly under elevated wrist)
SHAPE_CARESS = {
    1: np.array([0.0,  -2.5, 14.5, 11.2], dtype=FLOAT),
    2: np.array([0.0, -14.5, 25.0, 17.0], dtype=FLOAT),
    3: np.array([0.0, -15.5, 26.5, 18.0], dtype=FLOAT),
    4: np.array([0.0, -15.0, 28.0, 19.0], dtype=FLOAT),
    5: np.array([0.0, -14.0, 27.0, 18.4], dtype=FLOAT),
}
SHAPE_IDLE_OPEN = {
    1: np.array([0.0,   3.0, 15.0, 11.5], dtype=FLOAT),
    2: np.array([0.0, -11.5, 28.5, 19.4], dtype=FLOAT),
    3: np.array([0.0, -11.0, 31.0, 21.1], dtype=FLOAT),
    4: np.array([0.0, -10.5, 33.5, 22.8], dtype=FLOAT),
    5: np.array([0.0, -10.0, 34.5, 23.5], dtype=FLOAT),
}
SHAPE_VAULTED = {
    1: np.array([0.0,  -4.0, 19.5, 15.0], dtype=FLOAT),
    2: np.array([0.0, -14.0, 38.0, 25.8], dtype=FLOAT),
    3: np.array([0.0, -15.0, 41.5, 28.2], dtype=FLOAT),
    4: np.array([0.0, -14.0, 43.0, 29.2], dtype=FLOAT),
    5: np.array([0.0, -13.0, 40.5, 27.5], dtype=FLOAT),
}
SHAPE_IDLE_VAULTED = {
    1: np.array([0.0,   4.5, 18.5, 14.2], dtype=FLOAT),
    2: np.array([0.0,  -9.0, 36.5, 24.8], dtype=FLOAT),
    3: np.array([0.0,  -8.5, 40.5, 27.5], dtype=FLOAT),
    4: np.array([0.0,  -8.0, 43.5, 29.6], dtype=FLOAT),
    5: np.array([0.0,  -7.5, 44.5, 30.3], dtype=FLOAT),
}
SHAPE_DRAPED_AIR = {
    1: np.array([0.0,   1.0, 14.0, 11.0], dtype=FLOAT),
    2: np.array([0.0, -10.5, 30.0, 20.4], dtype=FLOAT),
    3: np.array([0.0, -12.0, 34.5, 23.5], dtype=FLOAT),
    4: np.array([0.0, -13.0, 39.0, 26.5], dtype=FLOAT),
    5: np.array([0.0, -11.0, 41.0, 27.9], dtype=FLOAT),
}
# Rest-length stratified idle-hand presets (relaxed, gathered fingers instead of playing-ready splay):
#   - Short free gaps (<1.2 s over keys): soft natural arch, fingertips lightly near the keys
#   - Long rests (>=1.2 s over keys): more curled/gathered relaxed hover (paired with wrist lift)
SHAPE_IDLE_REST_SHORT = {
    1: np.array([-4.0,   4.0, 16.0, 11.5], dtype=FLOAT),
    2: np.array([-3.0,  -8.5, 26.0, 17.7], dtype=FLOAT),
    3: np.array([ 0.0,  -9.0, 29.0, 19.7], dtype=FLOAT),
    4: np.array([ 3.0,  -8.5, 31.0, 21.1], dtype=FLOAT),
    5: np.array([ 5.0,  -7.5, 30.0, 20.4], dtype=FLOAT),
}
SHAPE_IDLE_REST_LONG = {
    1: np.array([-6.0,   2.5, 20.0, 13.6], dtype=FLOAT),
    2: np.array([-4.0, -11.0, 33.0, 22.4], dtype=FLOAT),
    3: np.array([ 0.0, -12.0, 36.0, 24.5], dtype=FLOAT),
    4: np.array([ 4.0, -10.0, 38.0, 25.8], dtype=FLOAT),
    5: np.array([ 5.5,  -8.0, 37.0, 25.2], dtype=FLOAT),
}

# Soft per-finger posture corridors (Numba-compatible tuples): SOLO vs MULTI-NOTE CHORD decoupled
POSTURE_LAT_FREE = (24.0, 6.0, 4.5, 5.2, 6.8)
POSTURE_LAT_FREE_CHORD = (24.0, 7.5, 5.5, 6.2, 9.5)
POSTURE_MCP_LIFT_GUARD = -4.0       # crisp dorsal arch guard preventing horizontal plank & cocked d4/d5 knuckles
POSTURE_PIP_LO = (21.0, 22.5, 23.5, 22.5)
POSTURE_PIP_HI = (46.0, 48.5, 49.5, 48.0)
POSTURE_DIP_LO = (14.3, 15.3, 16.0, 15.3)
POSTURE_DIP_HI = (32.0, 33.5, 34.5, 33.0)

# ==============================================================================
# 4. Coupled 26-DOF Biomechanical Stiffness & Anatomical Coupling
#    Calibrated in deg^-1 to balance RHO_HIT = 44,000 /m without breaking contact
# ==============================================================================
# Legacy scaling tuples retained for 30 Hz warm-start compatibility
Q_SC_ACT = (8.0, 24.0, 12.5, 10.0)
Q_SC_IDL = (5.5, 18.0,  8.5,  7.0)
PB_GAIN_ACT = 1.65
PB_GAIN_IDL = 2.25

# Supple structural arch stiffness (deg^-1): guides living archetypes (flat caress <-> lyrical arch
# <-> compact dome) while allowing 26-DOF key geometry (black/white Y depth, wrist height/pitch) to
# organically sculpt per-digit PIP/DIP curvature instead of locking fingers into one rigid mold.
# (lat, mcp, pip, dip) for long fingers (d2..d5): firm lateral & curved-arch discipline so the wrist
# glides under the active finger instead of leaving the wrist short and splaying/poking sideways
LONG_STIFF_ACT = (3.60, 0.84, 1.72, 1.20)
LONG_STIFF_ACT_LAT_CHORD = 2.15     # multi-note chord active lateral stiffness (yields cleanly to RHO_HIT)
LONG_STIFF_IDL = (2.4, 1.25, 1.85, 1.15)
LONG_STIFF_IDL_INTERIOR_LAT = 0.80  # soft centering for idle d2..d4 so even web-fan governs wide spans
# Independent thumb (d1) arch & lateral return stiffness: (lat_act, lat_idl, mcp_act, mcp_idl, pip, dip)
# Keep firm thumb IP/MCP arch so wide-abducted thumbs contact keys with their tip/pad instead of side-clipping neighbors.
THUMB_STIFF = (0.55, 2.0, 0.85, 1.30, 3.2, 3.0)
# Elastic keybed reaction-force unloading: subtle PIP compliance at key bottom while preserving curved arch
PIP_STRIKE_EXTEND_DEG = 0.9

# C2 smooth anti-fold / anti-collapse / anti-hyperextension wall gains (deg^-1) & ramp widths (deg)
PIP_WALL_K = 16.0                   # steep anti-fold barrier above POSTURE_PIP_HI (+5*w_flat)
PIP_EXT_WALL_K = 14.0               # prevents straight-stick hyperextension below POSTURE_PIP_LO
DIP_WALL_K = 12.0
MCP_LIFT_WALL_K = 26.0              # crisp dorsal arch barrier preventing cocked idle d4/d5 knuckles
LAT_SOFT_WALL_K = 26.0              # firm solo long-finger (d2..d5) lateral discipline
LAT_SOFT_WALL_K_CHORD = 12.0        # multi-note chord long-finger lateral wall (plus wf_t relaxation)
THUMB_LAT_SOFT_WALL_K = 3.2         # thumb CMC saddle joint naturally abducts 24-38 deg on spans without pulling off keys
C2_HINGE_DELTA_DEG = 3.0            # C2 quadratic-to-linear barrier transition width (deg)

# Dual-state PIP-DIP flexor tendon synergy (d2..d5): natural FDP coupling without freezing curvature
PIP_DIP_SYN_RATIO = 0.68
PIP_DIP_SYN_W_ACT = 3.4             # active contact compliance under upward keybed reaction force
PIP_DIP_SYN_W_IDL = 4.8             # natural free-air flexor digitorum profundus tendon coupling

# MCP collateral-ligament abduction-flexion cross-coupling (d2..d5 only; thumb CMC is a saddle joint):
# As MCP flexes downward beyond COL_LIG_START_DEG, available lateral swing narrows smoothly by up to 28%.
COL_LIG_START_DEG = 26.0
COL_LIG_SPAN_DEG = 28.0
COL_LIG_SHRINK = 0.28
COL_LIG_K = 4.5

# Inter-finger web spread limits (SOLO vs MULTI-NOTE CHORD decoupled) & even fan
WEB_MAX_SPREAD_DEG = (92.0, 20.0, 19.0, 22.0)
WEB_MAX_SPREAD_CHORD_DEG = (92.0, 35.0, 33.0, 41.0)
WEB_MIN_SPREAD_DEG = (26.5, -1.0, -1.0,  0.0)
WEB_PREF_SPREAD_DEG = (36.5, 4.0,  4.0,  4.5)
WEB_SPRING_WEIGHT = (3.5, 2.5, 2.5, 2.8)
WEB_SPRING_WEIGHT_CHORD = (3.5, 1.6, 1.6, 1.6)
WEB_LIMIT_K = (18.0, 28.0, 28.0, 30.0)
WEB_LIMIT_K_CHORD = (18.0, 20.0, 20.0, 20.0)
WEB_PINCH_K = 24.0
WEB_FAN_EQ_W = 3.6                  # baseline even-fan stiffness equalizing idle long-finger webs
WEB_FAN_EQ_WIDE_W = 3.8             # extra even-fan stiffness on wide spans so 2-3 ~= 3-4 ~= 4-5

# Juncturae Tendinum dual-layer inter-finger cohesion across pairs (1-2, 2-3, 3-4, 4-5):
#   - Cohesive MCP + PIP bonding when both neighbors are idle without dragging poised outer fingers down
#   - Flexor independence when either neighbor is actively depressing a key (strongest anatomical coupling on 4-5)
JT_MCP_WEIGHT = (0.0, 0.6, 1.5, 2.1)
JT_MCP_ACT_SCALE = 0.08
JT_MCP_CASCADE_DEG = (0.0, 0.0, 0.4, 0.6)
JT_MCP_MAX_DIFF_DEG = (99.0, 30.0, 26.0, 28.0)
JT_MCP_ACT_HEADROOM_DEG = 14.0
JT_MCP_LIM_K = 12.0
JT_PIP_WEIGHT = (0.0, 0.55, 0.95, 0.95)
JT_PIP_CASCADE_DEG = (0.0, 2.0, 1.8, 0.5)

# ==============================================================================
# 5. Critically-Damped 60 Hz 26-DOF Spacetime Weights, Friction & Idle Policy
# ==============================================================================
W_SCALES = (0.28, 0.035, 0.030, 16.0, 10.0, 8.0)
# Single-source wrist preference weights (x, y, z, yaw, pitch, roll) & wide-span relaxation fractions
# Liquid-supple wrist pitch + responsive co-linear yaw + compliant roll allow damped follow-through.
WRIST_PREF_W = (2.65, 0.90, 7.8, 3.20, 2.10, 2.9)
WRIST_PREF_WIDE_REL = (0.0, 0.0, 0.72, 0.45, 0.52, 0.55)
WRIST_PREF_IDLE_X = (85.0, 28.0)    # calm Fitts bell tracking during true leaps without yanking rapid ostinatos
WRIST_PREF_IDLE_Z = (32.0, 12.0)    # calm free-air wrist Z guidance preventing post-release vertical pops
PASS1_WRIST_PREF_W = (0.70, 0.85, 5.4, 2.50, 1.80, 2.1)
PASS1_WRIST_PREF_WIDE_REL = (0.0, 0.0, 0.55, 0.45, 0.50, 0.50)

# Anisotropic wrist temporal inertia (60 Hz coupled & 30 Hz Pass-1 warm-start):
#   - X arm inertia stays quadratic up to v_knee=0.85 m/s so wide ballistic leaps spread smoothly across
#     the full flight window instead of bursting at >1.6 m/s (eliminates >500 deg/s elbow-angle whips)
#   - Y arm inertia stays high & non-collapsing (v_knee=0.30, strong D1/D2/D3) because real pianists
#     absorb adjacent-note depth differences via finger PIP/MCP flexion-extension rather than sawing
#     the entire forearm/wrist in-and-out between consecutive notes
#   - Liquid-supple Pitch + agile co-linear Yaw + compliant Roll pass causal spring-damper follow-through
#     and forearm-arc swing without lag
W_WD1 = (22.2, 64.0, 20.0, 0.20, 0.072, 0.165)
W_VKNEE = (0.85, 0.30, 0.18, 32.0, 70.0, 40.0)
W_WD2 = (12.5, 26.0, 7.6, 0.075, 0.018, 0.052)
W_WD3 = (0.145, 0.24, 0.115, 0.0015, 0.00040, 0.0010)  # Flash-Hogan Minimum-Jerk D3 (poised glide & damped wrist pitch/Z)
PASS1_W_WD1 = (13.0, 62.0, 12.5, 0.14, 0.048, 0.08)
PASS1_W_WD2 = (3.0, 16.0, 2.2, 0.022, 0.0095, 0.013)

# Causal 2nd-order wrist spring-damper oscillator parameters (natural freq rad/s, damping ratio zeta)
WRIST_PITCH_OMEGA_N = 13.5
WRIST_PITCH_ZETA = 0.74
WRIST_ROLL_OMEGA_N = 17.5
WRIST_ROLL_ZETA = 0.72
WRIST_YAW_OMEGA_N = 14.5
WRIST_YAW_ZETA = 0.80

# Two-stage C2 shoulder arm-reach guard:
#   - Soft cushion starts at 0.935*(l1+l2) (~138 deg elbow) before d(elbow_ang)/d(d) steepens
#   - Hard singularity wall at 0.965*(l1+l2) (~149 deg elbow) prevents >158 deg extension & elbow snaps
#     without pulling legitimate outer-register reaches off their keys
ARM_REACH_SOFT_RATIO = 0.935
ARM_REACH_GUARD_K = 3000.0
ARM_REACH_HINGE_DELTA_M = 0.012
ARM_REACH_HARD_RATIO = 0.965
ARM_REACH_HARD_K = 45000.0
ARM_REACH_HARD_DELTA_M = 0.006

# C2 analytical elbow-angle-rate guard (zero penalty below 370 deg/s; matches D2 scale to round >500 deg/s ballistic whips):
ELBOW_VEL_GUARD_DEG_S = 370.0
ELBOW_VEL_HINGE_DELTA_DEG_S = 35.0
ELBOW_VEL_GUARD_K = 2.60

# 60 Hz Coupled Spacetime LM stages:
# Pass-1 30 Hz already converges exact ALM contact multipliers; running single-stage 60 Hz coupled LM
# (stages=1) achieves identical sub-mm feasible contact (p50 = 0.00 mm) via RHO_HIT=44,000 while
# completely eliminating 30 Hz per-frame ALM limit-cycle chatter on tight/infeasible held chords!
ALM_60HZ_STAGES = 1                 # single monotonic 60 Hz LM pass (zero per-frame multiplier chatter)
ALM_60HZ_POLISH_STAGES = 1          # single monotonic polish pass (zero held-key sawtooth)
ALM_60HZ_ALPHA = 0.65               # multiplier update step size (retained for API compatibility)
ALM_60HZ_LAM_CAP_M = 0.006          # m: safe multiplier cap
ALM_60HZ_MIN_DEP_M = 0.0020         # m: minimum key depression for multiplier engagement

# Rig-agnostic ergonomic rolled-chord & pedal-aware air-time scheduling
# Note: geom.max_pair_span measures neutral-roll pad centroids (~119 mm on petite hands, ~143 mm on adult hands);
# adding honest key-edge + roll allowance keeps adult 2-note octaves simultaneous (142.9 + 24.0 = 166.9 > 164.5 mm)
# while smoothly auto-rolling genuinely over-span 2-note / 3-note / 4-note octaves on petite hands.
ROLL_CHORD_EDGE_TOL_M = 0.018       # m: key-edge allowance for dense 4+ note chords
ROLL_TRIPLE_EDGE_TOL_M = 0.017      # m: honest multi-finger span allowance for sustained 3-note chords
ROLL_TRIPLE_FAST_EDGE_TOL_M = 0.018 # m: honest span allowance for rapid 3-note chords (auto-rolls petite-hand 7ths/octaves)
ROLL_PAIR_EDGE_TOL_M = 0.024        # m: honest key-edge + roll allowance (adult octaves unrolled; petite octaves auto-roll)
ROLL_STEP_S = 0.042                 # s: graceful concert-pianist sequential note-to-note arpeggio stagger
ROLL_MIN_STEP_S = 0.024             # s: minimum sequential roll stagger in denser passages
PEDAL_ARP_MIN_HOLD_L_S = 0.095      # s: crisp accompaniment hold under pedal before air release
PEDAL_ARP_MIN_HOLD_R_S = 0.130      # s: lyrical melody hold under pedal before air release
TOUCH_LEAD_SOFT_S = 0.062           # s: gentle pressed-touch downstroke duration (zero brick-wall keybed slam)
TOUCH_LEAD_LOUD_S = 0.024           # s: crisp yet C2-cushioned forte downstroke duration

# Explicit Strike vs Crawl ("敲 / 爬") wrist & finger dynamics + 5-regime touch physics
STRIKE_LEGATO_MARGIN_S = 0.030      # s: free gap below this stays in smooth crawl mode (unless leap)
STRIKE_SHIFT_M = 0.065              # m: lateral shift (~3 white keys) that transitions crawl -> strike
STRIKE_REST_S = 0.28                # s: free hand duration triggering a phrase-breath strike lift
STRIKE_LIFT_WINDOWS_S = (0.04, 0.12, 0.24, 0.45, 0.80)
STRIKE_LIFT_HEIGHTS_M = (0.004, 0.014, 0.024, 0.040, 0.054)
STRIKE_LIFT_MAX_M = 0.054           # m: peak pre-strike wrist rise on ballistic ff chords/phrase breaths
ACCENT_CHORD_DROP_M = (0.0010, 0.0175)   # m: pp (whisper-still) -> ff (deep weight) chord wrist cushion drop
ACCENT_SINGLE_DROP_M = (0.0008, 0.0155)  # m: pp -> ff single-note singing/accent arm-weight wrist drop
ACCENT_PITCH_CUSHION_DEG = (1.0, 6.8)    # deg: pp -> ff null-space dorsal-extension yield on impact (+dp)
ACCENT_REL_GAIN = 0.55              # blend share of piece-relative loudness
HOVER_APEX_M = (0.0065, 0.0145)     # m: low poised anti-brush hover (6.5-14.5 mm; never jacks wrist up or pokes down)
HOVER_REBOUND_M = (0.0050, 0.0105)  # m: soft -> loud smooth post-release peel-off lift (avoids neighbor key brushing)
THUMB_UNDER_LIFT_M = 0.0110         # m: smooth dorsal wrist arch tunnel during thumb-under / cross-over
THUMB_UNDER_PITCH_DEG = 3.2         # deg: gentle palm arch lift creating thumb-under clearance
THUMB_UNDER_ROLL_DEG = 3.5          # deg: forearm pronation/supination pivot assist during passage
IMPACT_DAMP_FLOOR = 0.72            # min wrist Y/Z/Pitch D1 velocity damping multiplier during impacts (D2/D3 stay 100% protected)

# Finger temporal inertia: balanced human MCP strike/release inertia (eliminates 30 deg/frame release
# catapults while preserving crisp articulation) + silky PIP/DIP flow for living hand-shape morphing
Q_WD1 = (0.155, 0.095, 0.115, 0.105)
Q_WD2 = (0.0040, 0.0048, 0.0036, 0.0032)
Q_WD3 = (7.5e-5, 9.5e-5, 6.8e-5, 6.0e-5)
Q_IDLE_D1_MULT = 3.6                # calm graceful idle damping (no release snaps, no frozen molasses)
Q_IDLE_D2_MULT = 2.5                # smooth free-air acceleration envelope
Q_IDLE_D3_MULT = 2.2                # minimum-jerk idle lift-off & co-articulation
Q_IDLE_TEMP_MULT = Q_IDLE_D1_MULT   # alias for legacy callers
PREP_ACT_BLEND_GAIN = 0.58          # gradually releases idle damping on approaching/hovering digits

RHO_HIT = 44000.0
W_PEN_ACT = 62000.0
W_PEN_IDL = 52000.0
W_HOV_Z = 1400.0                    # balanced preparatory/rebound lift (clean landings without jacking wrist up)
W_HOV_XY = 700.0                    # gentle pre-touch fingertip landing convergence (never rips active hand sideways)
W_HOV = W_HOV_Z                     # alias for legacy callers
W_QPREF_ACT = 0.90
W_QPREF_IDL = 2.10
W_STICK_FRICTION = 18000.0          # Coulomb static friction on key contacts (full X at touch, progressive Y)
W_CAP_INTRA = 26000.0               # 3D intra-hand phalanx capsule separation
CAP_INTRA_MARGIN_M = 0.0012
K_BIMANUAL = 24000.0                # 3D bimanual hand-capsule clearance (C2 smooth_hinge, non-explosive)
BIMANUAL_MARGIN_M = 0.016           # 16 mm realistic skin clearance cushion eliminating close-crossing touches

# Idle-hand choreography thresholds
LONG_REST_LAP_SECONDS = 18.0        # default legacy threshold; single-hand mid-length rest drops gracefully at >= SINGLE_HAND_REST_LAP_S
SINGLE_HAND_REST_LAP_S = 6.0        # withdraw single idle hand gracefully to lap during >= 6 s solo rests
OPENING_NO_LAP_SECONDS = 10.0       # keep hand poised over keys after a brief opening entry
IDLE_LONG_PAUSE_LIFT_M = 0.030      # m: relaxed long-pause idle hover wrist lift above playing height
IDLE_REST_SHORT_RELAX_W = 0.80      # blend share toward the soft natural short-gap idle hand preset
IDLE_REST_LONG_RELAX_W = 0.90       # blend share toward the curled/gathered long-rest idle hand preset
IDLE_WAIT_LATERAL_CLEAR_M = 0.14    # m: idle wrist waits this far beyond the other hand's outermost active key center
IDLE_WAIT_MAX_OFFSET_M = 0.34       # m: clamp for idle wait excursion from neutral wrist when the other hand occupies an extreme end
IDLE_APPROACH_KEY_CLEAR_M = 0.05    # m: other-hand keys this close to the landing key zone delay the pre-arrival glide
IDLE_APPROACH_MIN_S = 0.42          # s: minimum smooth pre-arrival glide duration into the landing zone
IDLE_SHORT_GAP_MIN_S = 0.40         # s: minimum short free gap eligible for conflict-gated idle-hand setback
IDLE_SHORT_GAP_RAMP_S = 0.04        # s: smooth ramp in/out for the short-gap idle-hand setback
IDLE_SHORT_GAP_CLEAR_M = 0.18       # m: idle wrist clearance beyond the other hand's nearest active key center in short gaps (L side)
IDLE_SHORT_GAP_PREF_BOOST = 3.0     # multiplier boost on wrist-X preference tracking during the short-gap setback
IDLE_SHORT_GAP_MIN_RETREAT_M = 0.005  # m: ignore negligible short-gap lateral conflicts below this
IDLE_SHORT_GAP_MAX_RETREAT_M = 0.080  # m: cap for short-gap idle-hand lateral setback
