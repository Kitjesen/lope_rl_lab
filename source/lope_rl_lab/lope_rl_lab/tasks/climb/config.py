"""Pure-Python constants for v5.8 uniform symmetric command sampling + Teacher stairs + blind climbing (10 -> 70 cm)."""

CLIMB_TASK_ID = "lope-climb-high-platform"
CLIMB_EXPERIMENT_NAME = "lope_climb_high_platform"

CLIMB_EPISODE_LENGTH_S = 20.0
CLIMB_RESAMPLING_TIME_S = 8.0
# Fraction of moving commands (|vx| > 0.20 m/s) snapped to pure straight drive (vy=0, yaw=0),
# keeping E[vy]=0 & E[yaw]=0 strictly symmetric while heavily covering straight-ahead climbs/stairs.
CLIMB_STRAIGHT_COMMAND_PROB = 0.40
# Fine-grained 25-row height curriculum: 10 cm -> 70 cm in exact 2.5 cm increments.
CLIMB_NUM_ROWS = 25
CLIMB_NUM_COLS = 16
CLIMB_HEIGHT_RANGE_M = (0.10, 0.70)
# Keep concurrent visual Teacher (50%) + blind Student (50%) under MoE-CTS so Teacher
# retains full height-scan perception (distinguishing stairs vs vertical walls) while v5.2's
# anti-dodge + velocity-gated summit rewards keep both Teacher and blind Student moving cleanly.
CLIMB_TEACHER_ENV_RATIO = 0.5
# Tempered entropy under two-segment MoE-CTS (surrogate weight 2.0): keeps std ~0.30-0.42
# with zero exploration blowup.
CLIMB_ENTROPY_COEF = 0.004

# Allow clean sagittal rearing (~85 deg) with small bounce margin while rejecting flips/rolls.
CLIMB_BAD_ORIENTATION_LIMIT_RAD = 1.85

# Centered 1.6 m x 1.0 m height scanner (still sees +0.80 m ahead for Teacher while measuring
# true ground elevation directly under the robot belly on stairs_up, avoiding phantom upward bias).
CLIMB_HEIGHT_SCAN_OFFSET_X = 0.0

CLIMB_TERRAIN = {
    # 11 m x 11 m tiles give a wide 4.0-4.4 m summit landing deck around the 2.2-3.0 m pit so
    # robots keep trotting briskly forward after summiting instead of braking to avoid edge drops.
    "size": (11.0, 11.0),
    "border_width": 25.0,
    "num_rows": CLIMB_NUM_ROWS,
    "num_cols": CLIMB_NUM_COLS,
    "max_init_terrain_level": 24,  # Uniform full-height init (10 -> 70 cm) so Teacher/Student practice 30-70 cm equally
    "height_range": CLIMB_HEIGHT_RANGE_M,
    # Randomized 4-sided walled pit (2.6-4.4 m) inside 11 m x 11 m tiles:
    # 0.5*2.6=1.30 m wall distance guarantees clean flat approach before the 0.80 m Teacher scan horizon
    # while leaving 3.3-4.2 m summit landing decks on all 4 sides.
    "platform_width_range": (2.6, 4.4),
    "mid_tread_width": 0.70,
    # Exact integer columns on num_cols=16:
    # 6 box_ring_up + 3 stepped_high_platform + 4 stairs_up + 3 flat (43.75% stair/flat anchor)
    "box_ring_up_proportion": 0.375,
    "stepped_high_platform_proportion": 0.1875,
    "stairs_up_proportion": 0.25,
    "flat_proportion": 0.1875,
}

# Command bounds: expose bidirectional reversal on flat from iter 0 (eliminating Student reverse-lock)
# while clamping climb walls and stairs to [0.0, 1.0] (strictly forward drive + exact 0.0 zero-cmd stop).
CLIMB_INITIAL_RANGES = {
    "lin_vel_x": (-0.5, 1.0),
    "lin_vel_y": (-0.30, 0.30),
    "ang_vel_yaw": (-0.6, 0.6),
}
CLIMB_COMMAND_RANGE_CURRICULUM = (
    {"iter": 3000, "lin_vel_x": (-0.8, 1.2), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)},
    {"iter": 10000, "lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
)
CLIMB_TERRAIN_MAX_COMMANDS = {
    "box_ring_up": {"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stepped_high_platform": {"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stairs_up": {"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.6, 0.6)},
    "flat": {"lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
}
CLIMB_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 2000,
    "start_value": 0.0,
    "end_value": 0.10,
}

# v5 blind-climb guidance + clean-posture recipe:
# - Anti-dodge desired-heading linear velocity tracking (+2.0) + yaw tracking (+1.0):
#   turning 90 deg to run parallel along a wall collapses velocity reward to ~0.01.
# - Dense capped elevation progress (+1.5, capped at H -> zero overshoot leaping).
# - One-time upright summit completion milestone (+250.0 * dt = +5.0 per episode).
# - Posture-gated clean summit reward (+1.8/step, full score only when level & near 29.5 cm).
# - Strict posture guardrails preserved while light tactile shin probing is allowed during ascent.
CLIMB_TRACK_LIN_WEIGHT = 2.0
CLIMB_TRACK_YAW_WEIGHT = 1.0
CLIMB_HEIGHT_PROGRESS_WEIGHT = 1.5
CLIMB_HEIGHT_PROGRESS_REF_M = 0.50
# Lightweight velocity-gated ascent progress on stairs_up so visual Teacher actively climbs 20-25 cm
# stairs instead of avoiding them (pure velocity-gating prevents freezing on intermediate steps).
CLIMB_STAIRS_PROGRESS_SCALE = 0.35
CLIMB_STAIRS_PROGRESS_MAX_M = 2.0
# Once on summit, scale height progress by (floor + (1 - floor) * vel_gate) so stopping still
# on the summit loses 75%+ of the height bonus (eliminating both summit freeze & spawn freeze).
CLIMB_SUMMIT_HEIGHT_VEL_FLOOR = 0.20
CLIMB_SUMMIT_SUCCESS_WEIGHT = 250.0
CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT = 0.80
CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.8
CLIMB_ON_SUMMIT_TILT_STD = 0.35
CLIMB_ON_SUMMIT_HEIGHT_STD = 0.12
# Forward-asymmetric active wall-climb zone aligned with Teacher's +0.80 m forward scan horizon:
# allows Teacher to pre-pitch/pre-lift on approaching walls while preventing rear walls (-0.80 m)
# from falsely unlocking flat-approach posture locks for blind Student.
CLIMB_ACTIVE_ZONE_SCAN_X_M = 0.80
CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M = 0.30
CLIMB_ACTIVE_ZONE_SCAN_Y_M = 0.35
CLIMB_ACTIVE_ZONE_SPAN_M = 0.08
CLIMB_ACTIVE_ZONE_DZ_M = 0.08
CLIMB_BODY_ROLL_WEIGHT = -2.0
CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT = -2.5
CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT = -10.0
# On stairs_up, soften base_height_l2 to -3.0 so stepping across 20-25 cm 90-deg riser edges
# does not punish visual Teacher for unavoidable belly height-scan jumps (flat/summit stay -10.0).
CLIMB_STAIRS_BASE_HEIGHT_SCALE = 0.30
CLIMB_FEET_REGULATION_WEIGHT = -0.25
# On stairs_up, scale feet_regulation down to locomotion's exact -0.05 and widen joint excess deadband
# to 0.65 rad (while keeping orientation_l2 off on stairs so 25-30 deg stair pitch is unimpeded).
CLIMB_STAIRS_FEET_REGULATION_SCALE = 0.20
# Quadratic non-climb posture locks (active on flat, approach floor, and summit; off in active wall zone):
# eliminates crab-splayed hips and stretched-forward "wall-probing" scorpion legs without restricting 70 cm wall reach.
CLIMB_FLAT_OR_SUMMIT_HIP_L2_WEIGHT = -2.5
CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_DEADBAND_RAD = 0.35
CLIMB_STAIRS_JOINT_EXCESS_DEADBAND_RAD = 0.65
CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_L2_WEIGHT = -1.5
CLIMB_FLAT_OR_SUMMIT_JOINT_L2_WEIGHT = -0.25
CLIMB_ANG_VEL_XY_WEIGHT = -0.04
CLIMB_JOINT_TORQUE_WEIGHT = -4.0e-5
CLIMB_JOINT_ACC_WEIGHT = -2.0e-7
CLIMB_JOINT_POWER_WEIGHT = -1.2e-5
CLIMB_JOINT_POS_LIMITS_WEIGHT = -2.0
CLIMB_ACTION_RATE_WEIGHT = -0.012
CLIMB_ACTION_SMOOTHNESS_WEIGHT = -0.012
CLIMB_FEET_SLIDE_WEIGHT = -0.15
CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N = 15.0
CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N = 60.0
CLIMB_LEG_ASCENT_CONTACT_SCALE = 0.25
# On stairs_up, relax shin/thigh riser-brushing contacts so visual Teacher steps onto 20-25 cm stairs.
CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N = 45.0
CLIMB_LEG_STAIRS_CONTACT_SCALE = 0.35
CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT = -0.35
# v5.7 Teacher-aligned anti-reverse & anti-strafe wall-entry:
# - Tile-wide anti-reverse (-1.8) + lateral-dodge (-1.2, deadband 0.15 m/s) close both backward
#   and sideways wall-dodging loopholes without creating a harsh wall-entry contact cliff.
# - Balanced ascent chest contact (50 N / 0.45x / -0.80) and proportional base-stall (-0.5).
CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N = 40.0
CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N = 50.0
CLIMB_BASE_ASCENT_CONTACT_SCALE = 0.45
CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT = -0.80
CLIMB_REBOUND_DEADBAND_MPS = 0.05
CLIMB_REBOUND_WEIGHT = -1.8
CLIMB_LATERAL_DODGE_DEADBAND_MPS = 0.15
CLIMB_LATERAL_DODGE_WEIGHT = -1.2
CLIMB_WALL_STALL_MIN_DZ_M = 0.10
CLIMB_WALL_STALL_MIN_VX_MPS = 0.25
CLIMB_WALL_STALL_WEIGHT = -0.5
CLIMB_HIP_POS_WEIGHT = -0.10
CLIMB_JOINT_POS_WEIGHT = -0.015

# Curriculum promotion/demotion fractions of target platform height H.
# Relaxed demote ratio (0.25) lets envs practice 55-70 cm climbs without avalanche demotions.
CLIMB_PROMOTE_HEIGHT_RATIO = 0.85
CLIMB_DEMOTE_HEIGHT_RATIO = 0.25
CLIMB_SUMMIT_CLEARANCE_M = 0.14
