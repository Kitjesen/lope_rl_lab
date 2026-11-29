"""Pure-Python constants for Lope blind high-platform climbing (15 cm -> 85 cm)."""

CLIMB_TASK_ID = "lope-climb-high-platform"
CLIMB_EXPERIMENT_NAME = "lope_climb_high_platform"

CLIMB_EPISODE_LENGTH_S = 20.0
CLIMB_RESAMPLING_TIME_S = 8.0
# Fine-grained 26-row height curriculum: 10 cm -> 85 cm in exact 3.0 cm increments
# (10, 13, 16, ..., 40, ..., 70, 73, 76, 79, 82, 85 cm) to bridge step -> rear -> wall-kick transitions.
CLIMB_NUM_ROWS = 26
CLIMB_NUM_COLS = 16
CLIMB_HEIGHT_RANGE_M = (0.10, 0.85)
CLIMB_TEACHER_ENV_RATIO = 0.5
CLIMB_ENTROPY_COEF = 0.01

# Relaxed orientation limit (~143 deg) so the robot can rear vertically up to ~95 deg
# against an 80-85 cm wall while still terminating upside-down flips.
CLIMB_BAD_ORIENTATION_LIMIT_RAD = 2.50

# Teacher height scanner shifted +0.35 m forward (still 17x11=187 rays, symmetric in Y)
# so Teacher sees 1.15 m ahead to plan rearing/vaulting while Critic dim stays 275-D.
CLIMB_HEIGHT_SCAN_OFFSET_X = 0.35

CLIMB_TERRAIN = {
    "size": (9.0, 9.0),
    "border_width": 25.0,
    "num_rows": CLIMB_NUM_ROWS,
    "num_cols": CLIMB_NUM_COLS,
    "max_init_terrain_level": 3,  # Init across L0..L3 (10, 13, 16, 19 cm)
    "height_range": CLIMB_HEIGHT_RANGE_M,
    "platform_width_range": (3.2, 4.2),
    "mid_tread_width": 0.70,
    # Exact integer columns on num_cols=16: 10 box_ring_up + 4 stepped_high_platform + 2 flat
    "box_ring_up_proportion": 0.625,
    "stepped_high_platform_proportion": 0.25,
    "flat_proportion": 0.125,
}

# Command bounds: strong forward drive into walls on climb tiles; full omnidirectional on flat.
CLIMB_INITIAL_RANGES = {
    "lin_vel_x": (0.2, 1.0),
    "lin_vel_y": (-0.25, 0.25),
    "ang_vel_yaw": (-0.5, 0.5),
}
CLIMB_COMMAND_RANGE_CURRICULUM = (
    {"iter": 3000, "lin_vel_x": (-0.2, 1.2), "lin_vel_y": (-0.4, 0.4), "ang_vel_yaw": (-0.8, 0.8)},
    {"iter": 10000, "lin_vel_x": (-0.5, 1.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_yaw": (-1.2, 1.2)},
)
CLIMB_TERRAIN_MAX_COMMANDS = {
    "box_ring_up": {"lin_vel_x": (-0.2, 1.0), "lin_vel_y": (-0.3, 0.3), "ang_vel_yaw": (-0.6, 0.6)},
    "stepped_high_platform": {"lin_vel_x": (-0.2, 1.0), "lin_vel_y": (-0.3, 0.3), "ang_vel_yaw": (-0.6, 0.6)},
    "flat": {"lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
}
CLIMB_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 2000,
    "start_value": 0.0,
    "end_value": 0.10,
}

# Reward weights tuned from Parkour / ANYmal / APEX principles for pure-blind tactile climbing.
CLIMB_TRACK_LIN_WEIGHT = 1.5
CLIMB_TRACK_YAW_WEIGHT = 0.75
CLIMB_HEIGHT_PROGRESS_WEIGHT = 2.0
# APEX-style generalized ratchet progress: delta_max_z / H integrates to +3.0 per full ascent (dt=0.02s).
CLIMB_RATCHET_PROGRESS_WEIGHT = 150.0
CLIMB_ON_PLATFORM_BONUS_WEIGHT = 4.0
CLIMB_FRONT_REACH_WEIGHT = 0.8
CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT = -1.5
CLIMB_ANG_VEL_XY_WEIGHT = -0.01
CLIMB_JOINT_TORQUE_WEIGHT = -3.0e-5
CLIMB_JOINT_ACC_WEIGHT = -1.5e-7
CLIMB_JOINT_POWER_WEIGHT = -1.0e-5
CLIMB_JOINT_POS_LIMITS_WEIGHT = -2.0
CLIMB_ACTION_RATE_WEIGHT = -0.01
CLIMB_ACTION_SMOOTHNESS_WEIGHT = -0.005
CLIMB_FEET_SLIDE_WEIGHT = -0.05
CLIMB_LEG_IMPACT_THRESHOLD_N = 60.0
CLIMB_LEG_IMPACT_WEIGHT = -0.10
CLIMB_BASE_IMPACT_THRESHOLD_N = 120.0
CLIMB_BASE_IMPACT_WEIGHT = -0.20
CLIMB_HIP_POS_WEIGHT = -0.02
CLIMB_JOINT_POS_WEIGHT = -0.003

# Curriculum promotion/demotion fractions of target platform height H.
CLIMB_PROMOTE_HEIGHT_RATIO = 0.85
CLIMB_DEMOTE_HEIGHT_RATIO = 0.45
CLIMB_SUMMIT_CLEARANCE_M = 0.14
CLIMB_SUMMIT_MIN_UPRIGHT = 0.60
