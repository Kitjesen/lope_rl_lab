"""Pure-Python constants for posture-first Lope blind high-platform climbing (10 cm -> 70 cm)."""

CLIMB_TASK_ID = "lope-climb-high-platform"
CLIMB_EXPERIMENT_NAME = "lope_climb_high_platform"

CLIMB_EPISODE_LENGTH_S = 20.0
CLIMB_RESAMPLING_TIME_S = 8.0
# Fine-grained 25-row height curriculum: 10 cm -> 70 cm in exact 2.5 cm increments
# (10.0, 12.5, 15.0, ..., 67.5, 70.0 cm) so clean climbing emerges naturally from
# velocity tracking + posture regularization without climb-hacking rewards.
CLIMB_NUM_ROWS = 25
CLIMB_NUM_COLS = 16
CLIMB_HEIGHT_RANGE_M = (0.10, 0.70)
CLIMB_TEACHER_ENV_RATIO = 0.5
# Keep exploration noise tight so motions stay crisp and natural instead of bouncy.
CLIMB_ENTROPY_COEF = 0.003

# Allow clean sagittal rearing (~85 deg) against tall walls while rejecting sideways rolls / flips.
CLIMB_BAD_ORIENTATION_LIMIT_RAD = 1.65

# Teacher height scanner shifted +0.35 m forward (still 17x11=187 rays, symmetric in Y)
# so Teacher sees 1.15 m ahead while Critic dim stays 275-D.
CLIMB_HEIGHT_SCAN_OFFSET_X = 0.35

CLIMB_TERRAIN = {
    "size": (9.0, 9.0),
    "border_width": 25.0,
    "num_rows": CLIMB_NUM_ROWS,
    "num_cols": CLIMB_NUM_COLS,
    "max_init_terrain_level": 3,  # Init across L0..L3 (10.0, 12.5, 15.0, 17.5 cm)
    "height_range": CLIMB_HEIGHT_RANGE_M,
    "platform_width_range": (3.2, 4.2),
    "mid_tread_width": 0.70,
    # Exact integer columns on num_cols=16:
    # 7 box_ring_up + 3 stepped_high_platform + 2 stairs_up + 4 flat (37.5% gait anchor)
    "box_ring_up_proportion": 0.4375,
    "stepped_high_platform_proportion": 0.1875,
    "stairs_up_proportion": 0.125,
    "flat_proportion": 0.25,
}

# Command bounds: steady forward drive on climb walls; omnidirectional on stairs & flat.
CLIMB_INITIAL_RANGES = {
    "lin_vel_x": (0.3, 1.0),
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
    "stairs_up": {"lin_vel_x": (-0.6, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)},
    "flat": {"lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
}
CLIMB_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 2000,
    "start_value": 0.0,
    "end_value": 0.10,
}

# Posture-first, minimal-reward recipe:
# Zero climb-specific Z/ratchet/front-reach/summit hacks. Only standard velocity tracking
# paired with strong posture, symmetry, smoothness, and non-foot contact regularization.
CLIMB_TRACK_LIN_WEIGHT = 2.0
CLIMB_TRACK_YAW_WEIGHT = 1.0
CLIMB_BODY_ROLL_WEIGHT = -2.5
CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT = -1.0
CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT = -10.0
CLIMB_BILATERAL_SYMMETRY_WEIGHT = -0.15
CLIMB_ANG_VEL_XY_WEIGHT = -0.05
CLIMB_JOINT_TORQUE_WEIGHT = -5.0e-5
CLIMB_JOINT_ACC_WEIGHT = -2.5e-7
CLIMB_JOINT_POWER_WEIGHT = -1.5e-5
CLIMB_JOINT_POS_LIMITS_WEIGHT = -2.0
CLIMB_ACTION_RATE_WEIGHT = -0.015
CLIMB_ACTION_SMOOTHNESS_WEIGHT = -0.015
CLIMB_FEET_SLIDE_WEIGHT = -0.10
CLIMB_FEET_STUMBLE_WEIGHT = -0.15
CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N = 10.0
CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT = -0.60
CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N = 20.0
CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT = -1.50
CLIMB_HIP_POS_WEIGHT = -0.12
CLIMB_JOINT_POS_WEIGHT = -0.025

# Curriculum promotion/demotion fractions of target platform height H.
CLIMB_PROMOTE_HEIGHT_RATIO = 0.85
CLIMB_DEMOTE_HEIGHT_RATIO = 0.45
CLIMB_SUMMIT_CLEARANCE_M = 0.14
