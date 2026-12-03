"""Pure-Python constants for Lope Vision All-Terrain & Parkour (Teacher PPO + Depth+GRU Student)."""
from __future__ import annotations

import math

VISION_TEACHER_TASK_ID = "lope-vision-teacher"
VISION_STUDENT_TASK_ID = "lope-vision-student"
VISION_TEACHER_EXPERIMENT_NAME = "lope_vision_teacher"
VISION_STUDENT_EXPERIMENT_NAME = "lope_vision_student"

# Timing (identical to locked 50 Hz Lope control contract)
VISION_EPISODE_LENGTH_S = 22.0
VISION_RESAMPLING_TIME_S = 8.0
VISION_STRAIGHT_COMMAND_PROB = 0.45

# Envs & training budgets
VISION_TEACHER_NUM_ENVS = 16384
VISION_STUDENT_NUM_ENVS = 4096
VISION_TEACHER_MAX_ITERATIONS = 10000
VISION_STUDENT_MAX_ITERATIONS = 3000
VISION_SAVE_INTERVAL = 250
VISION_ROLLOUT_STEPS = 24

# Forward-shifted 21 x 13 privileged height scanner covering x in [-0.50, +1.50] m, y in [-0.60, +0.60] m
VISION_HEIGHT_SCAN_RESOLUTION_M = 0.10
VISION_HEIGHT_SCAN_SIZE_M = (2.0, 1.2)
VISION_HEIGHT_SCAN_OFFSET_M = (0.50, 0.0, 20.0)
VISION_HEIGHT_SCAN_NX = 21
VISION_HEIGHT_SCAN_NY = 13
VISION_HEIGHT_RAYS = VISION_HEIGHT_SCAN_NX * VISION_HEIGHT_SCAN_NY  # 273
VISION_HEIGHT_CLAMP = (-1.5, 1.5)
VISION_HEIGHT_OFFSET_M = 0.50

# Dimensions
VISION_FRAME_DIM = 45
VISION_HISTORY_LENGTH = 10
VISION_POLICY_DIM = VISION_FRAME_DIM * VISION_HISTORY_LENGTH  # 450
VISION_CRITIC_PROPRIO_DIM = 88  # lin3 + ang3 + grav3 + cmd3 + q12 + dq12 + act12 + acc12 + torque12 + foot16
VISION_CRITIC_DIM = VISION_CRITIC_PROPRIO_DIM + VISION_HEIGHT_RAYS  # 361
VISION_PROPRIO_LATENT_DIM = 32
VISION_TERRAIN_LATENT_DIM = 64
VISION_EXPERTS = 8

# Front-facing RealSense D435i pinhole depth camera contract
VISION_DEPTH_HEIGHT = 36
VISION_DEPTH_WIDTH = 64
VISION_DEPTH_HFOV_DEG = 87.0
VISION_DEPTH_VFOV_DEG = 58.0
VISION_DEPTH_FOCAL_LENGTH = 10.0
VISION_DEPTH_H_APERTURE = 2.0 * VISION_DEPTH_FOCAL_LENGTH * math.tan(math.radians(VISION_DEPTH_HFOV_DEG * 0.5))
VISION_DEPTH_V_APERTURE = 2.0 * VISION_DEPTH_FOCAL_LENGTH * math.tan(math.radians(VISION_DEPTH_VFOV_DEG * 0.5))
VISION_DEPTH_MOUNT_POS_M = (0.20, 0.0, 0.08)
VISION_DEPTH_MOUNT_PITCH_DEG = 25.0
VISION_DEPTH_MIN_M = 0.15
VISION_DEPTH_MAX_M = 3.00
VISION_DEPTH_UPDATE_PERIOD_S = 0.10  # 10 Hz (every 5 policy steps)
# Realistic stereo depth noise & pipeline latency for Stage 2 Student training
VISION_DEPTH_NOISE_BASE_M = 0.01
VISION_DEPTH_NOISE_QUAD_M = 0.015
VISION_DEPTH_DROPOUT_PROB = 0.015
VISION_DEPTH_HOLE_COUNT = 2
VISION_DEPTH_HOLE_MAX_PX = 4
VISION_DEPTH_LATENCY_STEPS = (0, 2)  # 0..40 ms
VISION_DEPTH_POS_DRIFT_M = (-0.015, 0.015)
VISION_DEPTH_ROT_DRIFT_RAD = (-0.04, 0.04)  # ~ +/- 2.3 deg mount jitter

# All-terrain + parkour curriculum: 20 rows x 20 cols = 400 watertight 11 m x 11 m tiles
VISION_NUM_ROWS = 20
VISION_NUM_COLS = 20
VISION_TILE_SIZE_M = (11.0, 11.0)
VISION_EDGE_GRID_RES_M = 0.05  # 220 x 220 per tile -> 19 MB GPU bool mask
VISION_EDGE_DROP_THRESHOLD_M = 0.12

VISION_HIGH_PLATFORM_HEIGHT_RANGE_M = (0.10, 0.85)
VISION_BOX_UP_DOWN_HEIGHT_RANGE_M = (0.10, 0.75)
VISION_GAP_WIDTH_RANGE_M = (0.15, 0.85)
VISION_GAP_CHASM_DEPTH_M = 1.20
VISION_STONE_WIDTH_RANGE_M = (0.55, 0.26)  # level 0 (wide/easy) -> level 19 (narrow 26 cm)
VISION_STONE_GAP_RANGE_M = (0.10, 0.32)    # level 0 (10 cm) -> level 19 (32 cm)
VISION_STONE_HEIGHT_JITTER_MAX_M = 0.08
VISION_STONE_XY_JITTER_MAX_M = 0.04
VISION_STONE_CHASM_DEPTH_M = 1.00
VISION_DISCRETE_BOX_HEIGHT_RANGE_M = (0.06, 0.38)
VISION_STAIR_HEIGHT_RANGE_M = (0.05, 0.24)
VISION_STAIR_TREAD_WIDTH_RANGE_M = (0.26, 0.30)
VISION_SLOPE_MAX_DEG = 30.0
VISION_SLOPE_RANGE = (0.05, math.tan(math.radians(VISION_SLOPE_MAX_DEG)))

VISION_TERRAIN = {
    "size": VISION_TILE_SIZE_M,
    "border_width": 25.0,
    "num_rows": VISION_NUM_ROWS,
    "num_cols": VISION_NUM_COLS,
    "max_init_terrain_level": 2,
    # 20 columns exact allocation (sum = 1.00):
    #   flat:            2 cols (0.10)
    #   rough_slope:     2 cols (0.10)
    #   stairs_up:       3 cols (0.15)
    #   stairs_down:     2 cols (0.10)
    #   high_platform:   2 cols (0.10)  [single-wall 10 -> 85 cm]
    #   box_up_down:     1 col  (0.05)  [climb +H -> top trot -> drop -H, 10 -> 75 cm]
    #   gap:             3 cols (0.15)  [2 sequential concentric chasms 15 -> 85 cm]
    #   stepping_stones: 3 cols (0.15)  [watertight pillars 55->26 cm, gap 10->32 cm]
    #   discrete_boxes:  2 cols (0.10)  [random +/-6 -> +/-38 cm blocks]
    "flat_proportion": 0.10,
    "rough_slope_proportion": 0.10,
    "stairs_up_proportion": 0.15,
    "stairs_down_proportion": 0.10,
    "high_platform_proportion": 0.10,
    "box_up_down_proportion": 0.05,
    "gap_proportion": 0.15,
    "stepping_stones_proportion": 0.15,
    "discrete_boxes_proportion": 0.10,
}

# Commands: front-facing camera requires forward traversal on extreme parkour tiles (gap/stones/high platforms)
# while flat/slopes/discrete_boxes keep full omnidirectional commands + standing stops.
VISION_INITIAL_RANGES = {
    "lin_vel_x": (-0.6, 1.0),
    "lin_vel_y": (-0.4, 0.4),
    "ang_vel_yaw": (-0.8, 0.8),
}
VISION_COMMAND_RANGE_CURRICULUM = (
    {"iter": 1500, "lin_vel_x": (-1.0, 1.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_yaw": (-1.2, 1.2)},
    {"iter": 4000, "lin_vel_x": (-1.2, 2.0), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
)
VISION_TERRAIN_MAX_COMMANDS = {
    "flat": {"lin_vel_x": (-1.2, 2.2), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
    "rough_slope": {"lin_vel_x": (-1.0, 1.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_yaw": (-1.2, 1.2)},
    "discrete_boxes": {"lin_vel_x": (-0.8, 1.4), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)},
    "stairs_up": {"lin_vel_x": (0.25, 1.1), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "stairs_down": {"lin_vel_x": (0.25, 1.1), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "high_platform": {"lin_vel_x": (0.35, 1.2), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "box_up_down": {"lin_vel_x": (0.35, 1.2), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "gap": {"lin_vel_x": (0.45, 1.6), "lin_vel_y": (-0.20, 0.20), "ang_vel_yaw": (-0.4, 0.4)},
    "stepping_stones": {"lin_vel_x": (0.35, 1.3), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
}
VISION_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 1500,
    "start_value": 0.0,
    "end_value": 0.08,
}

# Terminations
VISION_BAD_ORIENTATION_LIMIT_RAD = 2.05  # allows dynamic high-platform rearing (~117 deg) while rejecting flips
VISION_PIT_FALL_DEPTH_M = 0.45           # terminate on gap/stepping_stones when root_z < origin_z - 0.45 m
VISION_BASE_ILLEGAL_CONTACT_N = 1.0      # on non-climb tiles (flat/gap/stones/slopes/stairs)

# Core target posture & reward weights
VISION_BASE_HEIGHT_TARGET_M = 0.310
VISION_STAIRS_BASE_HEIGHT_TARGET_M = 0.295
VISION_TRACK_LIN_WEIGHT = 2.2
VISION_TRACK_YAW_WEIGHT = 1.0
VISION_CLIMB_HEIGHT_PROGRESS_WEIGHT = 1.5
VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT = 220.0
VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.5
VISION_FEET_EDGE_PENALTY_WEIGHT = -1.2
VISION_FEET_STUMBLE_WEIGHT = -0.45
VISION_FEET_SLIDE_WEIGHT = -0.20
VISION_FEET_AIR_TIME_WEIGHT = 1.8
VISION_FEET_AIR_TIME_MIN_S = 0.18
VISION_FEET_AIR_TIME_MAX_S = 0.30
VISION_TROT_GAIT_SYNC_WEIGHT = 0.60
VISION_BASE_HEIGHT_WEIGHT = -6.0
VISION_ORIENTATION_WEIGHT = -2.5
VISION_BODY_ROLL_WEIGHT = -1.5
VISION_LIN_VEL_Z_WEIGHT = -0.6
VISION_ANG_VEL_XY_WEIGHT = -0.04
VISION_JOINT_TORQUE_WEIGHT = -3.5e-5
VISION_JOINT_ACC_WEIGHT = -2.0e-7
VISION_JOINT_POWER_WEIGHT = -1.2e-5
VISION_JOINT_POS_LIMITS_WEIGHT = -2.0
VISION_ACTION_RATE_WEIGHT = -0.012
VISION_ACTION_SMOOTHNESS_WEIGHT = -0.010
VISION_HIP_POS_L2_WEIGHT = -1.5
VISION_JOINT_POS_L1_WEIGHT = -0.015
VISION_LEG_UNDESIRED_CONTACT_WEIGHT = -0.50
VISION_BASE_UNDESIRED_CONTACT_WEIGHT = -1.0
VISION_PARKOUR_STALL_WEIGHT = -1.5
VISION_PARKOUR_REBOUND_WEIGHT = -1.5
VISION_LATERAL_DODGE_WEIGHT = -1.0

# Curriculum promotion/demotion thresholds
VISION_CLIMB_PROMOTE_RATIO = 0.85
VISION_CLIMB_DEMOTE_RATIO = 0.60
VISION_TRAVERSE_PROMOTE_DIST_M = 4.2
VISION_STALL_DEMOTE_RATIO = 0.45
VISION_ANCHOR_TERRAINS = ("high_platform", "gap", "stepping_stones", "stairs_up")
