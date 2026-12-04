"""Pure-Python constants for Lope Vision All-Terrain & Parkour (Teacher/Student & Single-Stage PIE-START E2E)."""
from __future__ import annotations

import math

VISION_TEACHER_TASK_ID = "lope-vision-teacher"
VISION_STUDENT_TASK_ID = "lope-vision-student"
VISION_E2E_TASK_ID = "lope-vision-e2e"
VISION_TEACHER_EXPERIMENT_NAME = "lope_vision_teacher"
VISION_STUDENT_EXPERIMENT_NAME = "lope_vision_student"
VISION_E2E_EXPERIMENT_NAME = "lope_vision_e2e"

# Timing (identical to locked 50 Hz Lope control contract)
VISION_EPISODE_LENGTH_S = 22.0
VISION_RESAMPLING_TIME_S = 8.0
VISION_STRAIGHT_COMMAND_PROB = 0.45

# Envs & training budgets
VISION_TEACHER_NUM_ENVS = 16384
VISION_STUDENT_NUM_ENVS = 4096
VISION_E2E_NUM_ENVS = 4096
VISION_TEACHER_MAX_ITERATIONS = 10000
VISION_STUDENT_MAX_ITERATIONS = 3000
VISION_E2E_MAX_ITERATIONS = 8000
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
# Spatially weighted elevation reconstruction: emphasize near-foothold / camera blind zone (2.5x vs 1.0x)
VISION_HMAP_NEAR_X_RANGE_M = (-0.30, 0.70)
VISION_HMAP_NEAR_Y_ABS_M = 0.40
VISION_HMAP_NEAR_WEIGHT = 3.0

# Dimensions
VISION_FRAME_DIM = 45
VISION_HISTORY_LENGTH = 10
VISION_POLICY_DIM = VISION_FRAME_DIM * VISION_HISTORY_LENGTH  # 450
VISION_CRITIC_PROPRIO_DIM = 88  # lin3 + ang3 + grav3 + cmd3 + q12 + dq12 + act12 + acc12 + torque12 + foot16
VISION_CRITIC_DIM = VISION_CRITIC_PROPRIO_DIM + VISION_HEIGHT_RAYS  # 361
VISION_PROPRIO_LATENT_DIM = 32
VISION_TERRAIN_LATENT_DIM = 64
VISION_IMPLICIT_LATENT_DIM = 16
VISION_EXPLICIT_VEL_DIM = 3
VISION_FOOT_CLEARANCE_DIM = 4
VISION_FOOT_CLEARANCE_CLAMP = (-0.5, 1.0)
VISION_DEPTH_FEATURE_DIM = 128
VISION_GRU_HIDDEN_DIM = 256
VISION_EXPERTS = 8
VISION_E2E_ACTOR_INPUT_DIM = (
    VISION_FRAME_DIM
    + VISION_EXPLICIT_VEL_DIM
    + VISION_FOOT_CLEARANCE_DIM
    + VISION_PROPRIO_LATENT_DIM
    + VISION_TERRAIN_LATENT_DIM
    + VISION_IMPLICIT_LATENT_DIM
)  # 164

# Front-facing RealSense D435i pinhole depth camera contract
# Scheme A Forehead Brow Mount: verified zero STL body clash & zero FOV occlusion against real Lope CAD
VISION_DEPTH_HEIGHT = 36
VISION_DEPTH_WIDTH = 64
VISION_DEPTH_HFOV_DEG = 87.0
VISION_DEPTH_VFOV_DEG = 58.0
VISION_DEPTH_FOCAL_LENGTH = 10.0
VISION_DEPTH_H_APERTURE = 2.0 * VISION_DEPTH_FOCAL_LENGTH * math.tan(math.radians(VISION_DEPTH_HFOV_DEG * 0.5))
VISION_DEPTH_V_APERTURE = 2.0 * VISION_DEPTH_FOCAL_LENGTH * math.tan(math.radians(VISION_DEPTH_VFOV_DEG * 0.5))
VISION_DEPTH_MOUNT_POS_M = (0.195, 0.0, 0.145)
VISION_DEPTH_MOUNT_PITCH_DEG = 25.0
VISION_DEPTH_MIN_M = 0.15
VISION_DEPTH_MAX_M = 3.00
VISION_DEPTH_UPDATE_PERIOD_S = 0.10  # 10 Hz (every 5 policy steps)
# Realistic stereo depth noise, D435i USB frame freeze/blackout, and pipeline latency
VISION_DEPTH_NOISE_BASE_M = 0.01
VISION_DEPTH_NOISE_QUAD_M = 0.015
VISION_DEPTH_DROPOUT_PROB = 0.015
VISION_DEPTH_HOLE_COUNT = 2
VISION_DEPTH_HOLE_MAX_PX = 4
VISION_DEPTH_FREEZE_PROB = 0.05    # 5% per-step whole-frame freeze (repeat prev depth frame)
VISION_DEPTH_BLACKOUT_PROB = 0.01  # 1% per-step whole-frame max-range blackout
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
VISION_STONE_WIDTH_RANGE_M = (0.60, 0.30)  # level 0 (wide/easy) -> level 19 (30 cm matched to 25.2 cm stance)
VISION_STONE_GAP_RANGE_M = (0.08, 0.28)    # level 0 (8 cm) -> level 19 (28 cm)
VISION_STONE_HEIGHT_JITTER_MAX_M = 0.08
VISION_STONE_XY_JITTER_MAX_M = 0.04
VISION_STONE_CHASM_DEPTH_M = 1.00
VISION_DISCRETE_BOX_HEIGHT_RANGE_M = (0.04, 0.24)  # max adjacent step 0.48 m (prevents 0.76 m unclimbable cliffs)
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
    # 20 columns exact allocation (sum = 1.00; focus compute on practical parkour + climb + stairs):
    #   flat:            2 cols (0.10)  [crisp proud 32 cm diagonal trot anchor]
    #   rough_slope:     1 col  (0.05)  [up to 30 deg rough slopes]
    #   stairs_up:       3 cols (0.15)  [5 -> 24 cm stairs up]
    #   stairs_down:     1 col  (0.05)  [5 -> 24 cm stairs down]
    #   high_platform:   4 cols (0.20)  [single-wall 10 -> 85 cm]
    #   box_up_down:     3 cols (0.15)  [climb +H -> top trot -> drop -H, 10 -> 75 cm]
    #   gap:             3 cols (0.15)  [2 sequential concentric chasms 15 -> 85 cm]
    #   stepping_stones: 1 col  (0.05)  [watertight pillars 60->30 cm, gap 8->28 cm]
    #   discrete_boxes:  2 cols (0.10)  [random +/-4 -> +/-24 cm blocks]
    "flat_proportion": 0.10,
    "rough_slope_proportion": 0.05,
    "stairs_up_proportion": 0.15,
    "stairs_down_proportion": 0.05,
    "high_platform_proportion": 0.20,
    "box_up_down_proportion": 0.15,
    "gap_proportion": 0.15,
    "stepping_stones_proportion": 0.05,
    "discrete_boxes_proportion": 0.10,
}

# Commands: front-facing camera requires forward traversal on parkour/stairs/discrete_boxes tiles
# while flat/slopes keep full omnidirectional commands + standing stops.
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
    "discrete_boxes": {"lin_vel_x": (0.25, 1.2), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stairs_up": {"lin_vel_x": (0.25, 1.1), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "stairs_down": {"lin_vel_x": (0.25, 1.1), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "high_platform": {"lin_vel_x": (0.35, 1.2), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "box_up_down": {"lin_vel_x": (0.35, 1.2), "lin_vel_y": (-0.25, 0.25), "ang_vel_yaw": (-0.5, 0.5)},
    "gap": {"lin_vel_x": (0.65, 1.6), "lin_vel_y": (-0.20, 0.20), "ang_vel_yaw": (-0.4, 0.4)},
    "stepping_stones": {"lin_vel_x": (0.30, 1.00), "lin_vel_y": (-0.15, 0.15), "ang_vel_yaw": (-0.30, 0.30)},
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
VISION_BASE_ILLEGAL_CONTACT_N = 35.0     # blocks hard crashes (>35 N) without insta-killing minor stair/gap lip grazes

# Grounded high-platform summit & drop-zone geometry thresholds (prevents mid-air pit pogo-jump reward hacking)
VISION_CLIMB_SUMMIT_CLEARANCE_M = 0.14
VISION_CLIMB_DECK_MARGIN_M = 0.08
VISION_CLIMB_MIN_DECK_Z_M = 0.05
VISION_CLIMB_MIN_FEET_CONTACT = 2
VISION_CLIMB_CONTACT_THRESHOLD_N = 5.0
VISION_GAP_NEAR_CHASM_DROP_M = 0.25
VISION_BOX_DROP_ZONE_M = 0.16

# Core target posture & reward weights (v4: proud 32 cm ~2.2 Hz trot + uncapped 50-85 cm 4-leg climb)
VISION_BASE_HEIGHT_TARGET_M = 0.320
VISION_STAIRS_BASE_HEIGHT_TARGET_M = 0.295
VISION_TRACK_LIN_WEIGHT = 2.2
VISION_TRACK_YAW_WEIGHT = 1.0
VISION_CLIMB_HEIGHT_PROGRESS_WEIGHT = 1.8
VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT = 260.0
VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.6
VISION_FEET_EDGE_PENALTY_WEIGHT = -1.2
VISION_FEET_STUMBLE_WEIGHT = -0.45
VISION_FEET_SLIDE_WEIGHT = -0.25
# Natural long-stride swing target (0.18-0.28 s flat -> ~2.1-2.4 Hz) without inducing low-rider crouching
VISION_FEET_AIR_TIME_WEIGHT = 2.6
VISION_FEET_AIR_TIME_MIN_S = 0.18
VISION_STAIRS_FEET_AIR_TIME_MIN_S = 0.12
VISION_FEET_AIR_TIME_MAX_S = 0.28
VISION_STAIRS_FEET_AIR_TIME_MAX_S = 0.22
# Gentle cadence-gated diagonal trot sync (0 reward for frantic <0.13 s pitter-patter vibration)
VISION_TROT_GAIT_SYNC_WEIGHT = 0.60
VISION_TROT_GAIT_SYNC_STD_FLAT = 0.045
VISION_TROT_GAIT_SYNC_STD_STAIRS = 0.060
VISION_TROT_GAIT_SYNC_STD_BOXES = 0.070
VISION_TROT_GAIT_SYNC_STD_STONES = 0.070
VISION_TROT_GAIT_SYNC_MAX_ERR_S = 0.20
VISION_TROT_MIN_SWING_S = 0.13
VISION_TROT_FULL_SWING_S = 0.20
# Soft anti-pronk guard (flight0-only on flat/approach/boxes so natural stride transitions stay unobstructed)
VISION_AIRBORNE_HOP_WEIGHT = -1.0
VISION_PAIR_MEAN_POSTURE_WEIGHT = -1.2
VISION_JOINT_EXCESS_L2_WEIGHT = -1.5
VISION_JOINT_EXCESS_DEADBAND_FLAT_RAD = 0.42
VISION_JOINT_EXCESS_DEADBAND_STAIRS_RAD = 0.75
VISION_FOOT_IMPACT_WEIGHT = -0.50
VISION_FOOT_IMPACT_THRESHOLD_FLAT_N = 95.0
VISION_FOOT_IMPACT_THRESHOLD_STAIRS_N = 135.0
VISION_FOOT_IMPACT_SCALE_N = 50.0
# Climb-zone-only anti-air-whip guard (12 rad/s, 0.0 on flat/stairs where joint_acc & action_rate handle frequency)
VISION_JOINT_VEL_EXCESS_WEIGHT = -0.025
VISION_JOINT_VEL_DEADBAND_CLIMB_RAD_S = 12.0
VISION_CLIMB_FRONT_SYNC_WEIGHT = -0.55
VISION_CLIMB_FRONT_SYNC_DEADBAND_RAD = 0.40
VISION_CLIMB_REAR_SYNC_SCALE = 0.50
VISION_BASE_HEIGHT_WEIGHT = -11.0
VISION_ORIENTATION_WEIGHT = -3.5
VISION_BODY_ROLL_WEIGHT = -1.6
VISION_LIN_VEL_Z_WEIGHT = -1.0
VISION_ANG_VEL_XY_WEIGHT = -0.04
VISION_JOINT_TORQUE_WEIGHT = -4.5e-5
VISION_JOINT_ACC_WEIGHT = -3.0e-7
VISION_JOINT_POWER_WEIGHT = -1.3e-5
VISION_JOINT_POS_LIMITS_WEIGHT = -2.0
VISION_ACTION_RATE_WEIGHT = -0.015
VISION_ACTION_SMOOTHNESS_WEIGHT = -0.015
VISION_HIP_POS_L2_WEIGHT = -1.8
VISION_JOINT_POS_L1_WEIGHT = -0.015
VISION_LEG_UNDESIRED_CONTACT_WEIGHT = -0.50
VISION_BASE_UNDESIRED_CONTACT_WEIGHT = -1.0
VISION_PARKOUR_STALL_WEIGHT = -1.6
VISION_PARKOUR_REBOUND_WEIGHT = -1.6
VISION_LATERAL_DODGE_WEIGHT = -1.0

# Curriculum promotion/demotion thresholds
VISION_CLIMB_PROMOTE_RATIO = 0.85
VISION_CLIMB_DEMOTE_RATIO = 0.60
VISION_TRAVERSE_PROMOTE_DIST_M = 4.2
VISION_STALL_DEMOTE_RATIO = 0.45
VISION_ANCHOR_TERRAINS = ("high_platform", "box_up_down", "gap", "stairs_up")
