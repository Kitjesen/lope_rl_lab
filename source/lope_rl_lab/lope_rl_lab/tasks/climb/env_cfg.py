"""Balanced posture-aware blind high-platform climbing task (10 cm -> 70 cm) on locked 14S RS02 Lope hardware."""
import isaaclab.sim as sim_utils
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from lope_rl_lab.assets.lope_cfg import (
    ACTION_DIM,
    FOOT_BODIES,
    JOINT_NAMES,
    SPAWN_HEIGHT_M,
    robot_cfg,
)
from lope_rl_lab.tasks.climb.commands_cfg import ClimbCommandsCfg
from lope_rl_lab.tasks.climb.config import (
    CLIMB_ACTION_RATE_WEIGHT,
    CLIMB_ACTION_SMOOTHNESS_WEIGHT,
    CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    CLIMB_ANG_VEL_XY_WEIGHT,
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_BASE_ASCENT_CONTACT_SCALE,
    CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_BASE_HEIGHT_TARGET_M,
    CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT,
    CLIMB_BODY_ROLL_WEIGHT,
    CLIMB_EPISODE_LENGTH_S,
    CLIMB_FEET_REGULATION_WEIGHT,
    CLIMB_FEET_SLIDE_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S,
    CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S,
    CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N,
    CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N,
    CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_HIP_L2_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_DEADBAND_RAD,
    CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_L2_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_JOINT_L2_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_PAIR_MEAN_POSTURE_WEIGHT,
    CLIMB_FRONT_SYNC_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_MIN_DZ_M,
    CLIMB_FRONT_SYNC_WEIGHT,
    CLIMB_HEIGHT_PROGRESS_WEIGHT,
    CLIMB_HEIGHT_SCAN_OFFSET_X,
    CLIMB_HIP_POS_WEIGHT,
    CLIMB_JOINT_ACC_WEIGHT,
    CLIMB_JOINT_POS_LIMITS_WEIGHT,
    CLIMB_JOINT_POS_WEIGHT,
    CLIMB_JOINT_POWER_WEIGHT,
    CLIMB_JOINT_TORQUE_WEIGHT,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_JOINT_VEL_EXCESS_WEIGHT,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_LATERAL_DODGE_WEIGHT,
    CLIMB_LEG_ASCENT_CONTACT_SCALE,
    CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_LEG_STAIRS_CONTACT_SCALE,
    CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N,
    CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT,
    CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
    CLIMB_REAR_SYNC_SCALE,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_REBOUND_L1_WEIGHT,
    CLIMB_REBOUND_L2_WEIGHT,
    CLIMB_REBOUND_WEIGHT,
    CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO,
    CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N,
    CLIMB_STAIR_FEET_STUMBLE_WEIGHT,
    CLIMB_STAIR_STALL_MIN_VX_MPS,
    CLIMB_STAIR_STALL_WEIGHT,
    CLIMB_STAIRS_BASE_HEIGHT_SCALE,
    CLIMB_STAIRS_BASE_HEIGHT_TARGET_M,
    CLIMB_STAIRS_DOWN_AIRBORNE_HOP_WEIGHT,
    CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE,
    CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT,
    CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT,
    CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N,
    CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE,
    CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE,
    CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT,
    CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE,
    CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N,
    CLIMB_STAIRS_DOWN_JOINT_EXCESS_DEADBAND_RAD,
    CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE,
    CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN,
    CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE,
    CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
    CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
    CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    CLIMB_STAIRS_DOWN_VZ_WEIGHT,
    CLIMB_STAIRS_FEET_AIR_TIME_MAX_S,
    CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S,
    CLIMB_STAIRS_FEET_REGULATION_SCALE,
    CLIMB_STAIRS_JOINT_EXCESS_DEADBAND_RAD,
    CLIMB_STAIRS_JOINT_L2_SCALE,
    CLIMB_STAIRS_PITCH_WEIGHT,
    CLIMB_STAIRS_TROT_GAIT_SYNC_STD,
    CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE,
    CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE,
    CLIMB_STAIRS_UP_PAIR_MEAN_SCALE,
    CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
    CLIMB_STAIRS_UP_PITCH_SCALE,
    CLIMB_STAIRS_UP_TROT_GAIT_SCALE,
    CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    CLIMB_SUMMIT_PAUSE_DECAY_S,
    CLIMB_SUMMIT_PAUSE_GRACE_S,
    CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    CLIMB_SUMMIT_SUCCESS_WEIGHT,
    CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    CLIMB_TALL_WALL_REBOUND_SCALE,
    CLIMB_TALL_WALL_RECOIL_DECAY_M,
    CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    CLIMB_TALL_WALL_THRESHOLD_M,
    CLIMB_TERRAIN,
    CLIMB_TRACK_LIN_WEIGHT,
    CLIMB_TRACK_YAW_WEIGHT,
    CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
    CLIMB_TROT_GAIT_SYNC_STD,
    CLIMB_TROT_GAIT_SYNC_WEIGHT,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
    CLIMB_WALL_STALL_TOP_MARGIN_M,
    CLIMB_WALL_STALL_VZ_SCALE,
    CLIMB_WALL_STALL_WEIGHT,
)
from lope_rl_lab.tasks.climb.mdp.curriculums import LopeClimbCurriculum
from lope_rl_lab.tasks.climb.mdp.observations import climb_critic_frame
from lope_rl_lab.tasks.climb.mdp.rewards import (
    body_roll_l2,
    climb_aware_feet_stumble,
    climb_aware_undesired_contacts,
    climb_front_leg_sync_l2,
    climb_height_progress,
    climb_joint_vel_excess_l2,
    climb_lateral_dodge_penalty,
    climb_rebound_penalty,
    climb_summit_success,
    climb_wall_stall_penalty,
    flat_or_stairs_down_trot_gait_reward,
    flat_or_summit_base_height_l2,
    flat_or_summit_feet_air_time,
    flat_or_summit_feet_regulation,
    flat_or_summit_foot_impact_l2,
    flat_or_summit_joint_deviation_l2,
    flat_or_summit_lin_vel_z_l2,
    flat_or_summit_orientation_l2,
    flat_or_summit_pair_mean_posture_l2,
    on_summit_clean,
    stair_stall_penalty,
    stairs_down_airborne_hop_penalty,
    stairs_down_lin_vel_z_l2,
    stairs_pitch_l2,
    track_lin_vel_xy_anti_dodge,
)
from lope_rl_lab.tasks.climb.terrain_cfg import LopeTerrainImporterCfg, climb_terrain_cfg
from lope_rl_lab.tasks.locomotion.config import (
    DECIMATION,
    HEIGHT_SCAN_X,
    HEIGHT_SCAN_Y,
    HIP_STAND_STILL_SCALE,
    NUM_ENVS,
    PHYSICS_DT_S,
    TRACK_LIN_STD,
    TRACK_YAW_STD,
)
from lope_rl_lab.tasks.locomotion.env_cfg import EventsCfg, ObservationsCfg, configure_playback
from lope_rl_lab.tasks.locomotion.mdp.events import configure_randomization
from lope_rl_lab.tasks.locomotion.mdp.observations import NoisyPolicyFrame
from lope_rl_lab.tasks.locomotion.mdp.rewards import feet_slide
from lope_rl_lab.tasks.locomotion.scene_cfg import ActionsCfg, SceneCfg, actions_cfg

ROBOT = SceneEntityCfg("robot")
LEGS = SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)
HIPS = SceneEntityCfg("robot", joint_names=[".*_hip_joint"])
THIGH_CALF = SceneEntityCfg("robot", joint_names=[".*_(thigh|calf)_joint"])
THIGH_CALF_PAIRS = SceneEntityCfg(
    "robot",
    joint_names=[
        "fr_thigh_joint",
        "fl_thigh_joint",
        "rr_thigh_joint",
        "rl_thigh_joint",
        "fr_calf_joint",
        "fl_calf_joint",
        "rr_calf_joint",
        "rl_calf_joint",
    ],
    preserve_order=True,
)
FRONT_THIGH_CALF = SceneEntityCfg(
    "robot",
    joint_names=["fr_thigh_joint", "fl_thigh_joint", "fr_calf_joint", "fl_calf_joint"],
    preserve_order=True,
)
FEET = SceneEntityCfg("robot", body_names=list(FOOT_BODIES), preserve_order=True)
FOOT_CONTACTS = SceneEntityCfg("contact_forces", body_names=list(FOOT_BODIES), preserve_order=True)
LEG_CONTACTS = SceneEntityCfg("contact_forces", body_names=[".*_(thigh|calf)_Link"])
BASE_CONTACT = SceneEntityCfg("contact_forces", body_names=["base_link"])
HEIGHT_SENSOR = SceneEntityCfg("height_scanner")


@configclass
class ClimbRewardsCfg:
    """Anti-dodge tracking + climb guidance + proud long-stride trot + full-ascent anti-bounce + bidirectional stairs."""

    track_lin_vel_xy_exp = RewardTermCfg(
        func=track_lin_vel_xy_anti_dodge,
        weight=CLIMB_TRACK_LIN_WEIGHT,
        params={"command_name": "base_velocity", "std": TRACK_LIN_STD, "asset_cfg": ROBOT},
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=go2_rewards.track_ang_vel_z_exp,
        weight=CLIMB_TRACK_YAW_WEIGHT,
        params={"command_name": "base_velocity", "std": TRACK_YAW_STD},
    )
    climb_height_progress = RewardTermCfg(
        func=climb_height_progress,
        weight=CLIMB_HEIGHT_PROGRESS_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    climb_summit_success = RewardTermCfg(
        func=climb_summit_success,
        weight=CLIMB_SUMMIT_SUCCESS_WEIGHT,
        params={
            "command_name": "base_velocity",
            "height_bonus_slope": CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
            "tall_wall_threshold_m": CLIMB_TALL_WALL_THRESHOLD_M,
            "tall_recoil_decay_m": CLIMB_TALL_WALL_RECOIL_DECAY_M,
            "tall_recoil_min_scale": CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
            "pause_max_dz_m": CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
            "pause_max_vx_mps": CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
            "pause_max_vz_mps": CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
            "pause_grace_s": CLIMB_SUMMIT_PAUSE_GRACE_S,
            "pause_decay_s": CLIMB_SUMMIT_PAUSE_DECAY_S,
            "pause_min_scale": CLIMB_SUMMIT_PAUSE_MIN_SCALE,
        },
    )
    on_summit_clean = RewardTermCfg(
        func=on_summit_clean,
        weight=CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
        params={"asset_cfg": ROBOT, "target_height": CLIMB_BASE_HEIGHT_TARGET_M, "command_name": "base_velocity"},
    )
    body_roll_l2 = RewardTermCfg(
        func=body_roll_l2,
        weight=CLIMB_BODY_ROLL_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    flat_or_summit_orientation_l2 = RewardTermCfg(
        func=flat_or_summit_orientation_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    stairs_pitch_l2 = RewardTermCfg(
        func=stairs_pitch_l2,
        weight=CLIMB_STAIRS_PITCH_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "command_name": "base_velocity",
            "sensor_cfg": HEIGHT_SENSOR,
            "up_deadband_sin": CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
            "down_deadband_sin": CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN,
            "up_scale": CLIMB_STAIRS_UP_PITCH_SCALE,
        },
    )
    flat_or_summit_base_height_l2 = RewardTermCfg(
        func=flat_or_summit_base_height_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT,
        params={
            "target_height": CLIMB_BASE_HEIGHT_TARGET_M,
            "stair_target_height": CLIMB_STAIRS_BASE_HEIGHT_TARGET_M,
            "asset_cfg": ROBOT,
            "sensor_cfg": HEIGHT_SENSOR,
            "x_range": HEIGHT_SCAN_X,
            "y_range": HEIGHT_SCAN_Y,
            "stair_up_scale": CLIMB_STAIRS_BASE_HEIGHT_SCALE,
            "stair_down_scale": CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE,
            "command_name": "base_velocity",
        },
    )
    flat_or_summit_lin_vel_z_l2 = RewardTermCfg(
        func=flat_or_summit_lin_vel_z_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT,
        params={"asset_cfg": ROBOT},
    )
    ang_vel_xy_l2 = RewardTermCfg(
        func=go2_rewards.ang_vel_xy_l2,
        weight=CLIMB_ANG_VEL_XY_WEIGHT,
    )
    joint_torques_l2 = RewardTermCfg(
        func=lab_mdp.joint_torques_l2,
        weight=CLIMB_JOINT_TORQUE_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    joint_acc_l2 = RewardTermCfg(
        func=go2_rewards.clipped_joint_acc_l2,
        weight=CLIMB_JOINT_ACC_WEIGHT,
        params={"asset_cfg": LEGS, "max_penalty": 1.0e8},
    )
    joint_power = RewardTermCfg(
        func=go2_rewards.joint_power,
        weight=CLIMB_JOINT_POWER_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    joint_pos_limits = RewardTermCfg(
        func=lab_mdp.joint_pos_limits,
        weight=CLIMB_JOINT_POS_LIMITS_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    action_rate_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_rate_l2,
        weight=CLIMB_ACTION_RATE_WEIGHT,
        params={"max_penalty": 20.0},
    )
    action_smoothness_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_smoothness_l2,
        weight=CLIMB_ACTION_SMOOTHNESS_WEIGHT,
        params={"max_penalty": 50.0},
    )
    flat_or_summit_feet_regulation = RewardTermCfg(
        func=flat_or_summit_feet_regulation,
        weight=CLIMB_FEET_REGULATION_WEIGHT,
        params={
            "base_height_target": CLIMB_BASE_HEIGHT_TARGET_M,
            "asset_cfg": FEET,
            "sensor_cfg": HEIGHT_SENSOR,
            "x_range": HEIGHT_SCAN_X,
            "y_range": HEIGHT_SCAN_Y,
            "stair_up_scale": CLIMB_STAIRS_FEET_REGULATION_SCALE,
            "stair_down_scale": CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE,
            "command_name": "base_velocity",
        },
    )
    flat_or_summit_feet_air_time = RewardTermCfg(
        func=flat_or_summit_feet_air_time,
        weight=CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_WEIGHT,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": FOOT_CONTACTS,
            "asset_cfg": ROBOT,
            "height_sensor_cfg": HEIGHT_SENSOR,
            "threshold_s": CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S,
            "max_air_time_s": CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S,
            "stair_threshold_s": CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S,
            "stair_max_air_time_s": CLIMB_STAIRS_FEET_AIR_TIME_MAX_S,
            "stairs_down_scale": CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE,
            "stairs_up_scale": CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE,
        },
    )
    trot_gait_sync = RewardTermCfg(
        func=flat_or_stairs_down_trot_gait_reward,
        weight=CLIMB_TROT_GAIT_SYNC_WEIGHT,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": FOOT_CONTACTS,
            "asset_cfg": ROBOT,
            "height_sensor_cfg": HEIGHT_SENSOR,
            "std": CLIMB_TROT_GAIT_SYNC_STD,
            "stair_std": CLIMB_STAIRS_TROT_GAIT_SYNC_STD,
            "max_err_s": CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
            "stairs_down_scale": CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE,
            "stairs_up_scale": CLIMB_STAIRS_UP_TROT_GAIT_SCALE,
        },
    )
    flat_or_summit_foot_impact_l2 = RewardTermCfg(
        func=flat_or_summit_foot_impact_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_WEIGHT,
        params={
            "sensor_cfg": FOOT_CONTACTS,
            "asset_cfg": ROBOT,
            "command_name": "base_velocity",
            "height_sensor_cfg": HEIGHT_SENSOR,
            "threshold_n": CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N,
            "stairs_down_threshold_n": CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N,
            "stairs_down_scale": CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE,
            "scale_n": CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N,
        },
    )
    feet_slide = RewardTermCfg(
        func=feet_slide,
        weight=CLIMB_FEET_SLIDE_WEIGHT,
        params={"sensor_cfg": FOOT_CONTACTS, "asset_cfg": FEET},
    )
    feet_stumble = RewardTermCfg(
        func=climb_aware_feet_stumble,
        weight=CLIMB_STAIR_FEET_STUMBLE_WEIGHT,
        params={
            "sensor_cfg": FOOT_CONTACTS,
            "asset_cfg": ROBOT,
            "height_sensor_cfg": HEIGHT_SENSOR,
            "force_ratio": CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO,
            "min_xy_force": CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N,
        },
    )
    leg_undesired_contacts = RewardTermCfg(
        func=climb_aware_undesired_contacts,
        weight=CLIMB_LEG_UNDESIRED_CONTACT_WEIGHT,
        params={
            "normal_threshold": CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
            "climb_threshold": CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N,
            "climb_scale": CLIMB_LEG_ASCENT_CONTACT_SCALE,
            "stair_threshold": CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N,
            "stair_scale": CLIMB_LEG_STAIRS_CONTACT_SCALE,
            "sensor_cfg": LEG_CONTACTS,
        },
    )
    base_undesired_contacts = RewardTermCfg(
        func=climb_aware_undesired_contacts,
        weight=CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT,
        params={
            "normal_threshold": CLIMB_BASE_UNDESIRED_CONTACT_THRESHOLD_N,
            "climb_threshold": CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N,
            "climb_scale": CLIMB_BASE_ASCENT_CONTACT_SCALE,
            "sensor_cfg": BASE_CONTACT,
        },
    )
    climb_rebound_penalty = RewardTermCfg(
        func=climb_rebound_penalty,
        weight=CLIMB_REBOUND_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_mps": CLIMB_REBOUND_DEADBAND_MPS,
            "tall_deadband_mps": CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
            "active_zone_scale": CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
            "tall_active_zone_scale": CLIMB_TALL_WALL_REBOUND_SCALE,
            "tall_wall_threshold_m": CLIMB_TALL_WALL_THRESHOLD_M,
            "l1_weight": CLIMB_REBOUND_L1_WEIGHT,
            "l2_weight": CLIMB_REBOUND_L2_WEIGHT,
        },
    )
    climb_front_leg_sync_l2 = RewardTermCfg(
        func=climb_front_leg_sync_l2,
        weight=CLIMB_FRONT_SYNC_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF_PAIRS,
            "deadband_rad": CLIMB_FRONT_SYNC_DEADBAND_RAD,
            "min_dz_m": CLIMB_FRONT_SYNC_MIN_DZ_M,
            "rear_scale": CLIMB_REAR_SYNC_SCALE,
        },
    )
    climb_joint_vel_excess_l2 = RewardTermCfg(
        func=climb_joint_vel_excess_l2,
        weight=CLIMB_JOINT_VEL_EXCESS_WEIGHT,
        params={
            "asset_cfg": LEGS,
            "deadband_rad_s": CLIMB_JOINT_VEL_DEADBAND_RAD_S,
        },
    )
    stairs_down_lin_vel_z_l2 = RewardTermCfg(
        func=stairs_down_lin_vel_z_l2,
        weight=CLIMB_STAIRS_DOWN_VZ_WEIGHT,
        params={
            "asset_cfg": ROBOT,
            "command_name": "base_velocity",
            "sensor_cfg": HEIGHT_SENSOR,
            "up_deadband_mps": CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
            "down_deadband_mps": CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
            "uphill_delta_m": CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
        },
    )
    stairs_down_airborne_hop_penalty = RewardTermCfg(
        func=stairs_down_airborne_hop_penalty,
        weight=CLIMB_STAIRS_DOWN_AIRBORNE_HOP_WEIGHT,
        params={
            "sensor_cfg": FOOT_CONTACTS,
            "command_name": "base_velocity",
            "height_sensor_cfg": HEIGHT_SENSOR,
            "contact_threshold_n": CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N,
            "flight0_weight": CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT,
            "both_front_weight": CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT,
            "both_rear_weight": CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT,
            "uphill_delta_m": CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
            "stairs_up_scale": CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE,
        },
    )
    climb_lateral_dodge_penalty = RewardTermCfg(
        func=climb_lateral_dodge_penalty,
        weight=CLIMB_LATERAL_DODGE_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "deadband_mps": CLIMB_LATERAL_DODGE_DEADBAND_MPS,
        },
    )
    climb_wall_stall_penalty = RewardTermCfg(
        func=climb_wall_stall_penalty,
        weight=CLIMB_WALL_STALL_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "min_dz_m": CLIMB_WALL_STALL_MIN_DZ_M,
            "min_vx_mps": CLIMB_WALL_STALL_MIN_VX_MPS,
            "top_margin_m": CLIMB_WALL_STALL_TOP_MARGIN_M,
            "vz_scale": CLIMB_WALL_STALL_VZ_SCALE,
        },
    )
    stair_stall_penalty = RewardTermCfg(
        func=stair_stall_penalty,
        weight=CLIMB_STAIR_STALL_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": ROBOT,
            "min_vx_mps": CLIMB_STAIR_STALL_MIN_VX_MPS,
        },
    )
    flat_or_summit_hip_pos_l2 = RewardTermCfg(
        func=flat_or_summit_joint_deviation_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_HIP_L2_WEIGHT,
        params={"asset_cfg": HIPS, "deadband_rad": 0.0},
    )
    flat_or_summit_pair_mean_posture_l2 = RewardTermCfg(
        func=flat_or_summit_pair_mean_posture_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_PAIR_MEAN_POSTURE_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF_PAIRS,
            "stair_up_scale": CLIMB_STAIRS_UP_PAIR_MEAN_SCALE,
            "stair_down_scale": CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE,
            "command_name": "base_velocity",
            "sensor_cfg": HEIGHT_SENSOR,
        },
    )
    flat_or_summit_joint_excess_l2 = RewardTermCfg(
        func=flat_or_summit_joint_deviation_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_L2_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF,
            "deadband_rad": CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_DEADBAND_RAD,
            "stair_up_deadband_rad": CLIMB_STAIRS_JOINT_EXCESS_DEADBAND_RAD,
            "stair_down_deadband_rad": CLIMB_STAIRS_DOWN_JOINT_EXCESS_DEADBAND_RAD,
            "command_name": "base_velocity",
            "sensor_cfg": HEIGHT_SENSOR,
        },
    )
    flat_or_summit_joint_pos_l2 = RewardTermCfg(
        func=flat_or_summit_joint_deviation_l2,
        weight=CLIMB_FLAT_OR_SUMMIT_JOINT_L2_WEIGHT,
        params={
            "asset_cfg": THIGH_CALF,
            "deadband_rad": 0.0,
            "stair_scale": CLIMB_STAIRS_JOINT_L2_SCALE,
        },
    )
    hip_pos_penalty_l1 = RewardTermCfg(
        func=go2_rewards.joint_pos_penalty_l1,
        weight=CLIMB_HIP_POS_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": HIPS,
            "stand_still_scale": HIP_STAND_STILL_SCALE,
            "stand_cmd_idxs": [1, 2],
        },
    )
    joint_pos_penalty_l1 = RewardTermCfg(
        func=go2_rewards.joint_pos_penalty_l1,
        weight=CLIMB_JOINT_POS_WEIGHT,
        params={
            "command_name": "base_velocity",
            "asset_cfg": THIGH_CALF,
            "stand_still_scale": HIP_STAND_STILL_SCALE,
        },
    )


@configclass
class ClimbTerminationsCfg:
    """Allow clean sagittal rearing; terminate on timeout or roll/flip beyond 106 deg."""

    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    bad_orientation = TerminationTermCfg(
        func=lab_mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "limit_angle": CLIMB_BAD_ORIENTATION_LIMIT_RAD,
        },
    )


@configclass
class ClimbCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=LopeClimbCurriculum)


@configclass
class LopeClimbHighPlatformEnvCfg(ManagerBasedRLEnvCfg):
    """12-DoF balanced posture-aware blind high-platform climbing task (10 cm -> 70 cm)."""

    scene = SceneCfg(num_envs=NUM_ENVS, env_spacing=0.5, lazy_sensor_update=False)
    observations = ObservationsCfg()
    actions = ActionsCfg()
    commands = ClimbCommandsCfg()
    events = EventsCfg()
    rewards = ClimbRewardsCfg()
    terminations = ClimbTerminationsCfg()
    curriculum = ClimbCurriculumCfg()
    lope_history_layout: str = "frame_major_current_last"
    lope_timeout_bootstrap: str = "terminal_observation"
    lope_action_dim: int = ACTION_DIM
    lope_robot: str = "lope_rs02_12dof"
    compute_final_obs: bool = True
    lope_terrain_schema: str = "lope_climb_v5p16_pure_blind_zeropause_10_100cm"
    lope_physics_schema: str = "newton_mjwarp_triangle_clean_self_col_rs02_14s_v4"

    def __post_init__(self):
        self.scene.robot = robot_cfg()
        self.scene.terrain = LopeTerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=climb_terrain_cfg(),
            max_init_terrain_level=CLIMB_TERRAIN["max_init_terrain_level"],
            collision_group=-1,
            visual_material=None,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="average",
                restitution_combine_mode="average",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        )
        self.scene.height_scanner.mesh_prim_paths = ["/World/ground/terrain/mesh"]
        self.scene.height_scanner.offset.pos = (CLIMB_HEIGHT_SCAN_OFFSET_X, 0.0, 20.0)
        self.decimation = DECIMATION
        self.episode_length_s = CLIMB_EPISODE_LENGTH_S
        self.sim = sim_utils.SimulationCfg(
            dt=PHYSICS_DT_S,
            render_interval=DECIMATION,
            use_newton_actuators=False,
            physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False), num_substeps=1),
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000)
        self.sim.physics.solver_cfg.integrator = "implicitfast"
        self.sim.physics.solver_cfg.nconmax = 128
        self.sim.physics.default_shape_cfg = NewtonShapeCfg(margin=0.01)
        self.actions = actions_cfg()
        self.observations.policy.frame.func = NoisyPolicyFrame
        self.observations.single_obs.frame.func = NoisyPolicyFrame
        self.observations.critic.frame.func = climb_critic_frame
        self.observations.policy.enable_corruption = True
        self.observations.single_obs.enable_corruption = True
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        configure_randomization(self)
        if self.scene.robot.init_state.pos[2] != SPAWN_HEIGHT_M:
            raise ValueError("Lope must spawn at initial_root_height_m")


@configclass
class LopeClimbHighPlatformPlayEnvCfg(LopeClimbHighPlatformEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_playback(self)
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        for name in vars(self.events):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.sim.physics.solver_cfg.body_com_buckets = None
