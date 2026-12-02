"""Pure-Python constants for v5.14 pure-blind PPO: level-torso rhythmic trot on 20 cm stairs (fwd & rev) + silky 70 cm climb."""

CLIMB_TASK_ID = "lope-climb-high-platform"
CLIMB_EXPERIMENT_NAME = "lope_climb_high_platform"

CLIMB_EPISODE_LENGTH_S = 20.0
# 6.0 s resampling covers full high-platform climbs (3.5-4.8 s) while triggering frequent mid-staircase stop/reverse transitions.
CLIMB_RESAMPLING_TIME_S = 6.0
# Fraction of moving commands (|vx| > 0.20 m/s) snapped to pure straight drive (vy=0, yaw=0),
# keeping E[vy]=0 & E[yaw]=0 strictly symmetric while heavily covering straight-ahead climbs/stairs.
CLIMB_STRAIGHT_COMMAND_PROB = 0.40
# Fine-grained 25-row height curriculum: 10 cm -> 70 cm in exact 2.5 cm increments.
CLIMB_NUM_ROWS = 25
CLIMB_NUM_COLS = 16
CLIMB_HEIGHT_RANGE_M = (0.10, 0.70)
# Proud athletic flat/summit target height (+2.5 cm over 0.300 m -> ~38.5 cm hip height),
# paired with a 0.295 m stair target that preserves +3 cm extra downward leg reach on 20 cm stairs_down.
CLIMB_BASE_HEIGHT_TARGET_M = 0.325
CLIMB_STAIRS_BASE_HEIGHT_TARGET_M = 0.295
# Pure-blind asymmetric PPO (100% blind Student envs, privileged height-scan + contact Critic):
# warm-starting from a 100%-climbing v5.11 checkpoint removes the shared-Actor visual-Teacher
# 35 cm run-up-leap bias that caused blind Student to step back 15-20 cm after wall contact,
# while doubling blind Student sample throughput to all 16,384 envs.
CLIMB_TEACHER_ENV_RATIO = 0.0
CLIMB_STUDENT_PPO_GRAD = True
CLIMB_STUDENT_LATENT_LOSS_COEF = 0.0
# Tempered entropy under single-segment pure_blind_ppo (surrogate weight 1.0x vs 2.0x in two-segment
# Route A): 0.002 preserves the exact same entropy-to-surrogate ratio (std ~0.30-0.38, crisp light gait).
CLIMB_ENTROPY_COEF = 0.002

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
    # 3 box_ring_up (18.75%) + 2 stepped_high_platform (12.50%) = 31.25% high platforms (>5,100 parallel climbing envs)
    # 4 stairs_up (25.00%) + 4 stairs_down (25.00%) = 50.00% balanced bidirectional GB stairs up/down
    # 3 flat (18.75%) = bidirectional flat anchor
    "box_ring_up_proportion": 0.1875,
    "stepped_high_platform_proportion": 0.125,
    "stairs_up_proportion": 0.25,
    "stairs_down_proportion": 0.25,
    "flat_proportion": 0.1875,
}

# Command bounds: 50/50 symmetric bidirectional [-1.0, 1.0] from iter 0 on flat, stairs_up, and stairs_down
# so forward/reverse stair ascent & descent get equal training coverage; vertical walls stay [0.0, 1.0].
CLIMB_INITIAL_RANGES = {
    "lin_vel_x": (-1.0, 1.0),
    "lin_vel_y": (-0.30, 0.30),
    "ang_vel_yaw": (-0.6, 0.6),
}
CLIMB_COMMAND_RANGE_CURRICULUM = (
    {"iter": 3000, "lin_vel_x": (-1.0, 1.2), "lin_vel_y": (-0.5, 0.5), "ang_vel_yaw": (-1.0, 1.0)},
    {"iter": 10000, "lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
)
CLIMB_TERRAIN_MAX_COMMANDS = {
    "box_ring_up": {"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stepped_high_platform": {"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.30, 0.30), "ang_vel_yaw": (-0.6, 0.6)},
    "stairs_up": {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.6, 0.6)},
    "stairs_down": {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.35, 0.35), "ang_vel_yaw": (-0.6, 0.6)},
    "flat": {"lin_vel_x": (-1.2, 1.5), "lin_vel_y": (-0.8, 0.8), "ang_vel_yaw": (-1.5, 1.5)},
}
CLIMB_ZERO_COMMAND_CURRICULUM = {
    "start_iter": 0,
    "end_iter": 2000,
    "start_value": 0.0,
    "end_value": 0.10,
}

# v5.12 pure-blind zero-rebound climbing + light springy trot + bidirectional stairs recipe:
CLIMB_TRACK_LIN_WEIGHT = 2.0
CLIMB_TRACK_YAW_WEIGHT = 1.0
CLIMB_HEIGHT_PROGRESS_WEIGHT = 1.5
CLIMB_HEIGHT_PROGRESS_REF_M = 0.50
# Lightweight velocity-gated ascent progress on stairs_up so blind Student actively climbs
# 20-25 cm stairs (both forward and reverse) without intermediate-step freezing.
CLIMB_STAIRS_PROGRESS_SCALE = 0.35
CLIMB_STAIRS_PROGRESS_MAX_M = 2.0
# Once on summit, scale height progress by (floor + (1 - floor) * vel_gate) so stopping still
# on the summit loses 75%+ of the height bonus (eliminating both summit freeze & spawn freeze).
CLIMB_SUMMIT_HEIGHT_VEL_FLOOR = 0.20
CLIMB_SUMMIT_SUCCESS_WEIGHT = 250.0
CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT = 0.80
# Zero-step-back summit gating: accumulate wall-zone backward recoil distance beyond a 0.12 m/s
# rigid-body contact elasticity deadband; stepping back 15 cm slashes summit bonus to the 0.25 floor
# (-3.75 reward lost) while keeping climbing strictly preferred over giving up.
CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS = 0.12
CLIMB_SUMMIT_RECOIL_DECAY_M = 0.04
CLIMB_SUMMIT_RECOIL_MIN_SCALE = 0.25
CLIMB_ON_SUMMIT_CLEAN_WEIGHT = 1.8
CLIMB_ON_SUMMIT_TILT_STD = 0.35
CLIMB_ON_SUMMIT_HEIGHT_STD = 0.12
# Forward-asymmetric active wall-climb zone.
CLIMB_ACTIVE_ZONE_SCAN_X_M = 0.80
CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M = 0.30
CLIMB_ACTIVE_ZONE_SCAN_Y_M = 0.35
CLIMB_ACTIVE_ZONE_SPAN_M = 0.08
CLIMB_ACTIVE_ZONE_DZ_M = 0.08
CLIMB_BODY_ROLL_WEIGHT = -2.0
# Strict level-torso guardrail on flat/approach/summit (-4.0) keeps torso level (0 deg) without rear hunching.
CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT = -4.0
# Deadband stair pitch regulation: stops 35-41 deg nose-diving on stairs_down (14 deg deadband, -3.5)
# while keeping 20-25 cm stairs_up brisk up to 22 deg (0.45x -> -1.58 beyond 22 deg); strictly 0 on walls/flat.
CLIMB_STAIRS_PITCH_WEIGHT = -3.5
CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN = 0.24
CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN = 0.38
CLIMB_STAIRS_UP_PITCH_SCALE = 0.45
CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT = -10.0
# Gentle vertical velocity smoothness strictly on flat/approach/summit (0.0 on walls & stairs):
# keeps the torso gliding smoothly without bouncy vertical bobbing.
CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT = -0.60
# Differentiated stair scaling: stairs use 0.295 m height target with relaxed scales (0.30x uphill, 0.45x downhill)
# so downhill legs can reach freely into 20 cm drops without fighting ray-mean height jumps.
CLIMB_STAIRS_BASE_HEIGHT_SCALE = 0.30
CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE = 0.45
CLIMB_FEET_REGULATION_WEIGHT = -0.08
CLIMB_STAIRS_FEET_REGULATION_SCALE = 0.20
CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE = 0.35
# Non-climb posture locks designed for a LIGHT, SPRINGY, LONG-STRIDE TROT on flat/summit:
# - Pair-mean posture lock (-1.5) is strictly 0.0 on ALL stairs so downhill legs can extend longer than uphill
#   legs (keeping the torso level at ~14 deg instead of pitching nose-down 35 deg).
# - Soft touchdown impact cap (95 N flat/summit, 135 N at 0.60x on downhill stairs) eliminates heavy stomping.
# - Per-joint L2 stays -0.05 & deadband 0.42 rad on flat, widened to 0.75 rad on ALL stairs for full 20-25 cm reach.
CLIMB_FLAT_OR_SUMMIT_HIP_L2_WEIGHT = -2.5
CLIMB_FLAT_OR_SUMMIT_PAIR_MEAN_POSTURE_WEIGHT = -1.5
CLIMB_STAIRS_UP_PAIR_MEAN_SCALE = 0.0
CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE = 0.0
CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N = 95.0
CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N = 135.0
CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE = 0.60
CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N = 50.0
CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_WEIGHT = -0.80
# Sharpened NVIDIA IsaacLab Spot-style diagonal trot contact-timing reward across flat, summit, AND ALL stairs:
# corrected variance denominator (0.030 flat / 0.045 stairs vs over-wide 0.10) crushes 4-foot shuffling (<0.08)
# and rabbit-bounding (<0.14) while rewarding clean diagonal trotting on stairs_down (1.50x) & stairs_up (0.80x).
CLIMB_TROT_GAIT_SYNC_WEIGHT = 0.80
CLIMB_TROT_GAIT_SYNC_STD = 0.030
CLIMB_STAIRS_TROT_GAIT_SYNC_STD = 0.045
CLIMB_TROT_GAIT_SYNC_MAX_ERR_S = 0.20
CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE = 1.50
CLIMB_STAIRS_UP_TROT_GAIT_SCALE = 0.80
CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_DEADBAND_RAD = 0.42
CLIMB_STAIRS_JOINT_EXCESS_DEADBAND_RAD = 0.75
CLIMB_STAIRS_DOWN_JOINT_EXCESS_DEADBAND_RAD = 0.75
CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_L2_WEIGHT = -1.5
CLIMB_FLAT_OR_SUMMIT_JOINT_L2_WEIGHT = -0.05
CLIMB_STAIRS_JOINT_L2_SCALE = 0.15
# Sweet-spot feet_air_time: 0.20-0.28s on flat/summit (2.3-2.6 Hz long stride), calibrated 0.12-0.22s on stairs
# (0.45x stairs_down, 0.25x stairs_up) so brisk stair stepping earns positive reward instead of penalty; 0 on walls.
CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_WEIGHT = 3.0
CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S = 0.20
CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S = 0.28
CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S = 0.12
CLIMB_STAIRS_FEET_AIR_TIME_MAX_S = 0.22
CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE = 0.45
CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE = 0.25
CLIMB_ANG_VEL_XY_WEIGHT = -0.04
CLIMB_JOINT_TORQUE_WEIGHT = -4.0e-5
CLIMB_JOINT_ACC_WEIGHT = -2.0e-7
CLIMB_JOINT_POWER_WEIGHT = -1.2e-5
CLIMB_JOINT_POS_LIMITS_WEIGHT = -2.0
CLIMB_ACTION_RATE_WEIGHT = -0.012
CLIMB_ACTION_SMOOTHNESS_WEIGHT = -0.012
CLIMB_FEET_SLIDE_WEIGHT = -0.25
# Climb-zone-exempt foot stumble penalty (|F_xy| > 3.5*|F_z| & > 5 N): forces proactive toe/shin clearance on
# forward & reverse 20 cm stairs while staying strictly 0.0 inside active vertical climb zones.
CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO = 3.5
CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N = 5.0
CLIMB_STAIR_FEET_STUMBLE_WEIGHT = -0.45
CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N = 15.0
CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N = 60.0
CLIMB_LEG_ASCENT_CONTACT_SCALE = 0.25
# Strong stair shin clearance (15 N / 2.0x -> -0.70 effective): eliminates 31.5% reverse-stair shin hooking
# while keeping vertical climb walls completely relaxed at 60 N / 0.25x.
CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N = 15.0
CLIMB_LEG_STAIRS_CONTACT_SCALE = 2.0
CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT = -0.35
CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N = 40.0
CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N = 50.0
CLIMB_BASE_ASCENT_CONTACT_SCALE = 0.45
CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT = -0.80
# Full-climb-zone 8.0x (-14.4 effective) L1+L2 anti-bounce: 0.08 m/s deadband forgives brief physical
# wall impact elasticity while heavily punishing deliberate -0.25..-0.60 m/s back-stepping.
CLIMB_REBOUND_DEADBAND_MPS = 0.08
CLIMB_REBOUND_L1_WEIGHT = 1.0
CLIMB_REBOUND_L2_WEIGHT = 2.0
CLIMB_REBOUND_WEIGHT = -1.8
CLIMB_ACTIVE_ZONE_REBOUND_SCALE = 8.0
CLIMB_LATERAL_DODGE_DEADBAND_MPS = 0.15
CLIMB_LATERAL_DODGE_WEIGHT = -1.2
# Full-ascent momentum continuity (eliminates the 0.36 s ledge-hanging pause at dz=+21..24 cm):
# requires forward + 1.5*upward speed >= 0.30 m/s throughout the entire ascent up to target_h - 0.06 m.
CLIMB_WALL_STALL_MIN_DZ_M = 0.10
CLIMB_WALL_STALL_TOP_MARGIN_M = 0.06
CLIMB_WALL_STALL_MIN_VX_MPS = 0.30
CLIMB_WALL_STALL_VZ_SCALE = 1.5
CLIMB_WALL_STALL_WEIGHT = -1.0
# Strong active stair stall penalty (-2.5) on stairs_up & stairs_down breaks mid-stair stop->reverse deadlock.
CLIMB_STAIR_STALL_MIN_VX_MPS = 0.25
CLIMB_STAIR_STALL_WEIGHT = -2.5
# Active-ascent-only anti-flail constraints (both front & rear bilateral sync + tighter 7.5 rad/s vel cap):
# eliminates rear-leg 16 rad/s air-whipping & 1.52 rad scissoring during wall pull-over.
CLIMB_FRONT_SYNC_MIN_DZ_M = 0.04
CLIMB_FRONT_SYNC_DEADBAND_RAD = 0.25
CLIMB_REAR_SYNC_SCALE = 0.80
CLIMB_FRONT_SYNC_WEIGHT = -1.5
CLIMB_JOINT_VEL_DEADBAND_RAD_S = 7.5
CLIMB_JOINT_VEL_EXCESS_WEIGHT = -0.06
# Stair vertical & anti-bounding guards:
# - stairs_down vz down-deadband widened to 0.95 m/s so brisk 0.85 m/s descent (-0.61 m/s steady vz) isn't braked.
# - airborne/paired-leg hop penalty stays 1.0x on stairs_down & gently 0.35x on stairs_up to stop double-leg hopping.
CLIMB_STAIRS_DOWN_VZ_WEIGHT = -1.2
CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS = 0.10
CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS = 0.95
CLIMB_STAIRS_DOWN_UPHILL_DELTA_M = 0.05
CLIMB_STAIRS_DOWN_AIRBORNE_HOP_WEIGHT = -1.5
CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE = 0.35
CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N = 5.0
CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT = 1.0
CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT = 0.5
CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT = 0.3
CLIMB_HIP_POS_WEIGHT = -0.10
CLIMB_JOINT_POS_WEIGHT = -0.015

# Curriculum promotion/demotion thresholds:
CLIMB_PROMOTE_HEIGHT_RATIO = 0.85
CLIMB_DEMOTE_HEIGHT_RATIO = 0.25
CLIMB_STAIRS_PROMOTE_DISTANCE_M = 3.6
CLIMB_SUMMIT_CLEARANCE_M = 0.14
