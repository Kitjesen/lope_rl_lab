"""Lope Vision All-Terrain & Parkour environment configs (Teacher/Student & Single-Stage PIE-START E2E)."""
from __future__ import annotations

import isaaclab.sim as sim_utils
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from lope_rl_lab.assets.lope_cfg import ACTION_DIM, FOOT_BODIES, JOINT_NAMES, SPAWN_HEIGHT_M, robot_cfg
from lope_rl_lab.tasks.locomotion.config import DECIMATION, HIP_STAND_STILL_SCALE, PHYSICS_DT_S, TRACK_LIN_STD, TRACK_YAW_STD
from lope_rl_lab.tasks.locomotion.env_cfg import EventsCfg, configure_playback
from lope_rl_lab.tasks.locomotion.mdp.events import configure_randomization
from lope_rl_lab.tasks.locomotion.mdp.observations import NoisyPolicyFrame
from lope_rl_lab.tasks.locomotion.mdp.rewards import feet_slide
from lope_rl_lab.tasks.locomotion.scene_cfg import ActionsCfg, actions_cfg
from lope_rl_lab.tasks.vision.commands_cfg import VisionCommandsCfg
from lope_rl_lab.tasks.vision.config import (
    VISION_ACTION_RATE_WEIGHT,
    VISION_ACTION_SMOOTHNESS_WEIGHT,
    VISION_AIRBORNE_HOP_WEIGHT,
    VISION_ANG_VEL_XY_WEIGHT,
    VISION_BAD_ORIENTATION_LIMIT_RAD,
    VISION_BASE_HEIGHT_WEIGHT,
    VISION_BASE_ILLEGAL_CONTACT_N,
    VISION_BASE_UNDESIRED_CONTACT_WEIGHT,
    VISION_BODY_ROLL_WEIGHT,
    VISION_CLIMB_FRONT_SYNC_WEIGHT,
    VISION_CLIMB_HEIGHT_PROGRESS_WEIGHT,
    VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
    VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT,
    VISION_DEPTH_BLACKOUT_PROB,
    VISION_DEPTH_FREEZE_PROB,
    VISION_E2E_NUM_ENVS,
    VISION_EPISODE_LENGTH_S,
    VISION_FEET_AIR_TIME_WEIGHT,
    VISION_FEET_EDGE_PENALTY_WEIGHT,
    VISION_FEET_SLIDE_WEIGHT,
    VISION_FEET_STUMBLE_WEIGHT,
    VISION_FOOT_IMPACT_WEIGHT,
    VISION_HIP_POS_L2_WEIGHT,
    VISION_JOINT_ACC_WEIGHT,
    VISION_JOINT_EXCESS_L2_WEIGHT,
    VISION_JOINT_POS_L1_WEIGHT,
    VISION_JOINT_POS_LIMITS_WEIGHT,
    VISION_JOINT_POWER_WEIGHT,
    VISION_JOINT_TORQUE_WEIGHT,
    VISION_JOINT_VEL_EXCESS_WEIGHT,
    VISION_LATERAL_DODGE_WEIGHT,
    VISION_LEG_UNDESIRED_CONTACT_WEIGHT,
    VISION_LIN_VEL_Z_WEIGHT,
    VISION_ORIENTATION_WEIGHT,
    VISION_PAIR_MEAN_POSTURE_WEIGHT,
    VISION_PARKOUR_REBOUND_WEIGHT,
    VISION_PARKOUR_STALL_WEIGHT,
    VISION_PIT_FALL_DEPTH_M,
    VISION_STUDENT_NUM_ENVS,
    VISION_TEACHER_NUM_ENVS,
    VISION_TERRAIN,
    VISION_TRACK_LIN_WEIGHT,
    VISION_TRACK_YAW_WEIGHT,
    VISION_TROT_GAIT_SYNC_WEIGHT,
)
from lope_rl_lab.tasks.vision.mdp.curriculums import LopeVisionCurriculum
from lope_rl_lab.tasks.vision.mdp.observations import (
    VisionDepthObservation,
    vision_critic_frame,
    vision_foot_clearance,
    vision_height_scan,
)
from lope_rl_lab.tasks.vision.mdp.rewards import (
    vision_airborne_hop_penalty,
    vision_base_height_l2,
    vision_body_roll_l2,
    vision_climb_front_leg_sync_l2,
    vision_climb_height_progress,
    vision_climb_summit_success,
    vision_feet_air_time,
    vision_feet_edge_penalty,
    vision_feet_stumble,
    vision_foot_impact_l2,
    vision_hip_pos_l2,
    vision_joint_excess_l2,
    vision_joint_vel_excess_l2,
    vision_lateral_dodge_penalty,
    vision_lin_vel_z_l2,
    vision_on_summit_clean,
    vision_orientation_l2,
    vision_pair_mean_posture_l2,
    vision_parkour_rebound_penalty,
    vision_parkour_stall_penalty,
    vision_track_lin_vel_xy,
    vision_trot_gait_sync,
    vision_undesired_contacts,
)
from lope_rl_lab.tasks.vision.mdp.terminations import vision_non_climb_base_contact, vision_pit_fall
from lope_rl_lab.tasks.vision.scene_cfg import VisionStudentSceneCfg, VisionTeacherSceneCfg
from lope_rl_lab.tasks.vision.terrain_cfg import LopeVisionTerrainImporterCfg, vision_terrain_cfg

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
FEET = SceneEntityCfg("robot", body_names=list(FOOT_BODIES), preserve_order=True)
FOOT_CONTACTS = SceneEntityCfg("contact_forces", body_names=list(FOOT_BODIES), preserve_order=True)
LEG_CONTACTS = SceneEntityCfg("contact_forces", body_names=[".*_(thigh|calf)_Link"])
BASE_CONTACT = SceneEntityCfg("contact_forces", body_names=["base_link"])


@configclass
class VisionTeacherObservationsCfg:
    @configclass
    class Policy(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyPolicyFrame, history_length=10, flatten_history_dim=True)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class SingleObs(ObservationGroupCfg):
        frame = ObservationTermCfg(func=NoisyPolicyFrame)
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class HeightScan(ObservationGroupCfg):
        scan = ObservationTermCfg(func=vision_height_scan)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class Critic(ObservationGroupCfg):
        frame = ObservationTermCfg(func=vision_critic_frame)
        enable_corruption = False
        concatenate_terms = True

    policy = Policy()
    single_obs = SingleObs()
    height_scan = HeightScan()
    critic = Critic()


@configclass
class VisionStudentObservationsCfg(VisionTeacherObservationsCfg):
    @configclass
    class Depth(ObservationGroupCfg):
        image = ObservationTermCfg(
            func=VisionDepthObservation,
            params={
                "sensor_name": "depth_camera",
                "enable_noise": True,
                "freeze_prob": VISION_DEPTH_FREEZE_PROB,
                "blackout_prob": VISION_DEPTH_BLACKOUT_PROB,
            },
        )
        enable_corruption = False
        concatenate_terms = True

    depth = Depth()


@configclass
class VisionE2EObservationsCfg(VisionStudentObservationsCfg):
    """Single-stage PIE-START observations: adds zero-raycast 4-D privileged foot clearance."""

    @configclass
    class FootClearance(ObservationGroupCfg):
        clearance = ObservationTermCfg(func=vision_foot_clearance)
        enable_corruption = False
        concatenate_terms = True

    foot_clearance = FootClearance()


@configclass
class VisionRewardsCfg:
    """Unified context-gated all-terrain + parkour reward suite."""

    track_lin_vel_xy_exp = RewardTermCfg(
        func=vision_track_lin_vel_xy,
        weight=VISION_TRACK_LIN_WEIGHT,
        params={"command_name": "base_velocity", "std": TRACK_LIN_STD, "asset_cfg": ROBOT},
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=go2_rewards.track_ang_vel_z_exp,
        weight=VISION_TRACK_YAW_WEIGHT,
        params={"command_name": "base_velocity", "std": TRACK_YAW_STD},
    )
    climb_height_progress = RewardTermCfg(
        func=vision_climb_height_progress,
        weight=VISION_CLIMB_HEIGHT_PROGRESS_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    climb_summit_success = RewardTermCfg(
        func=vision_climb_summit_success,
        weight=VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    on_summit_clean = RewardTermCfg(
        func=vision_on_summit_clean,
        weight=VISION_CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    feet_edge_penalty = RewardTermCfg(
        func=vision_feet_edge_penalty,
        weight=VISION_FEET_EDGE_PENALTY_WEIGHT,
        params={"asset_cfg": FEET, "sensor_cfg": FOOT_CONTACTS},
    )
    base_height_l2 = RewardTermCfg(func=vision_base_height_l2, weight=VISION_BASE_HEIGHT_WEIGHT)
    orientation_l2 = RewardTermCfg(func=vision_orientation_l2, weight=VISION_ORIENTATION_WEIGHT)
    body_roll_l2 = RewardTermCfg(func=vision_body_roll_l2, weight=VISION_BODY_ROLL_WEIGHT)
    lin_vel_z_l2 = RewardTermCfg(func=vision_lin_vel_z_l2, weight=VISION_LIN_VEL_Z_WEIGHT)
    ang_vel_xy_l2 = RewardTermCfg(func=go2_rewards.ang_vel_xy_l2, weight=VISION_ANG_VEL_XY_WEIGHT)
    feet_air_time = RewardTermCfg(
        func=vision_feet_air_time,
        weight=VISION_FEET_AIR_TIME_WEIGHT,
        params={"command_name": "base_velocity", "sensor_cfg": FOOT_CONTACTS},
    )
    trot_gait_sync = RewardTermCfg(
        func=vision_trot_gait_sync,
        weight=VISION_TROT_GAIT_SYNC_WEIGHT,
        params={"command_name": "base_velocity", "sensor_cfg": FOOT_CONTACTS},
    )
    airborne_hop_penalty = RewardTermCfg(
        func=vision_airborne_hop_penalty,
        weight=VISION_AIRBORNE_HOP_WEIGHT,
        params={"command_name": "base_velocity", "sensor_cfg": FOOT_CONTACTS},
    )
    pair_mean_posture_l2 = RewardTermCfg(
        func=vision_pair_mean_posture_l2,
        weight=VISION_PAIR_MEAN_POSTURE_WEIGHT,
        params={"asset_cfg": THIGH_CALF_PAIRS},
    )
    joint_excess_l2 = RewardTermCfg(
        func=vision_joint_excess_l2,
        weight=VISION_JOINT_EXCESS_L2_WEIGHT,
        params={"asset_cfg": THIGH_CALF},
    )
    foot_impact_l2 = RewardTermCfg(
        func=vision_foot_impact_l2,
        weight=VISION_FOOT_IMPACT_WEIGHT,
        params={"sensor_cfg": FOOT_CONTACTS},
    )
    joint_vel_excess_l2 = RewardTermCfg(
        func=vision_joint_vel_excess_l2,
        weight=VISION_JOINT_VEL_EXCESS_WEIGHT,
        params={"asset_cfg": LEGS},
    )
    climb_front_leg_sync_l2 = RewardTermCfg(
        func=vision_climb_front_leg_sync_l2,
        weight=VISION_CLIMB_FRONT_SYNC_WEIGHT,
        params={"asset_cfg": THIGH_CALF_PAIRS},
    )
    feet_slide = RewardTermCfg(
        func=feet_slide,
        weight=VISION_FEET_SLIDE_WEIGHT,
        params={"sensor_cfg": FOOT_CONTACTS, "asset_cfg": FEET},
    )
    feet_stumble = RewardTermCfg(
        func=vision_feet_stumble,
        weight=VISION_FEET_STUMBLE_WEIGHT,
        params={"sensor_cfg": FOOT_CONTACTS},
    )
    leg_undesired_contacts = RewardTermCfg(
        func=vision_undesired_contacts,
        weight=VISION_LEG_UNDESIRED_CONTACT_WEIGHT,
        params={"sensor_cfg": LEG_CONTACTS, "normal_threshold_n": 15.0, "ascent_threshold_n": 80.0, "ascent_scale": 0.15},
    )
    base_undesired_contacts = RewardTermCfg(
        func=vision_undesired_contacts,
        weight=VISION_BASE_UNDESIRED_CONTACT_WEIGHT,
        params={"sensor_cfg": BASE_CONTACT, "normal_threshold_n": 20.0, "ascent_threshold_n": 80.0, "ascent_scale": 0.20},
    )
    parkour_stall_penalty = RewardTermCfg(
        func=vision_parkour_stall_penalty,
        weight=VISION_PARKOUR_STALL_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    parkour_rebound_penalty = RewardTermCfg(
        func=vision_parkour_rebound_penalty,
        weight=VISION_PARKOUR_REBOUND_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    lateral_dodge_penalty = RewardTermCfg(
        func=vision_lateral_dodge_penalty,
        weight=VISION_LATERAL_DODGE_WEIGHT,
        params={"command_name": "base_velocity"},
    )
    hip_pos_l2 = RewardTermCfg(
        func=vision_hip_pos_l2,
        weight=VISION_HIP_POS_L2_WEIGHT,
        params={"asset_cfg": HIPS},
    )
    joint_pos_penalty_l1 = RewardTermCfg(
        func=go2_rewards.joint_pos_penalty_l1,
        weight=VISION_JOINT_POS_L1_WEIGHT,
        params={"command_name": "base_velocity", "asset_cfg": THIGH_CALF, "stand_still_scale": HIP_STAND_STILL_SCALE},
    )
    joint_torques_l2 = RewardTermCfg(
        func=lab_mdp.joint_torques_l2, weight=VISION_JOINT_TORQUE_WEIGHT, params={"asset_cfg": LEGS}
    )
    joint_acc_l2 = RewardTermCfg(
        func=go2_rewards.clipped_joint_acc_l2,
        weight=VISION_JOINT_ACC_WEIGHT,
        params={"asset_cfg": LEGS, "max_penalty": 1.0e8},
    )
    joint_power = RewardTermCfg(
        func=go2_rewards.joint_power, weight=VISION_JOINT_POWER_WEIGHT, params={"asset_cfg": LEGS}
    )
    joint_pos_limits = RewardTermCfg(
        func=lab_mdp.joint_pos_limits, weight=VISION_JOINT_POS_LIMITS_WEIGHT, params={"asset_cfg": LEGS}
    )
    action_rate_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_rate_l2, weight=VISION_ACTION_RATE_WEIGHT, params={"max_penalty": 20.0}
    )
    action_smoothness_l2 = RewardTermCfg(
        func=go2_rewards.clipped_action_smoothness_l2,
        weight=VISION_ACTION_SMOOTHNESS_WEIGHT,
        params={"max_penalty": 50.0},
    )


@configclass
class VisionTerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    bad_orientation = TerminationTermCfg(
        func=lab_mdp.bad_orientation,
        params={"asset_cfg": ROBOT, "limit_angle": VISION_BAD_ORIENTATION_LIMIT_RAD},
    )
    pit_fall = TerminationTermCfg(
        func=vision_pit_fall,
        params={"depth_threshold": VISION_PIT_FALL_DEPTH_M},
    )
    non_climb_base_contact = TerminationTermCfg(
        func=vision_non_climb_base_contact,
        params={"sensor_cfg": BASE_CONTACT, "threshold": VISION_BASE_ILLEGAL_CONTACT_N},
    )


@configclass
class VisionCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=LopeVisionCurriculum)


def _configure_common_vision_env(cfg: ManagerBasedRLEnvCfg, *, num_envs: int, terrain_schema: str) -> None:
    cfg.decimation = DECIMATION
    cfg.episode_length_s = VISION_EPISODE_LENGTH_S
    cfg.scene.num_envs = int(num_envs)
    cfg.scene.env_spacing = 0.5
    cfg.scene.lazy_sensor_update = False
    cfg.scene.robot = robot_cfg()
    cfg.scene.robot.init_state.pos = (0.0, 0.0, SPAWN_HEIGHT_M)
    cfg.scene.terrain = LopeVisionTerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=vision_terrain_cfg(),
        max_init_terrain_level=VISION_TERRAIN["max_init_terrain_level"],
        collision_group=-1,
        visual_material=None,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    cfg.scene.height_scanner.mesh_prim_paths = ["/World/ground/terrain/mesh"]
    if getattr(cfg.scene, "depth_camera", None) is not None:
        cfg.scene.depth_camera.mesh_prim_paths = ["/World/ground/terrain/mesh"]
    cfg.sim = sim_utils.SimulationCfg(
        dt=PHYSICS_DT_S,
        render_interval=DECIMATION,
        use_newton_actuators=False,
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False), num_substeps=1),
    )
    cfg.sim.physics_material = cfg.scene.terrain.physics_material
    cfg.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000)
    cfg.sim.physics.solver_cfg.integrator = "implicitfast"
    cfg.sim.physics.solver_cfg.nconmax = 128
    cfg.sim.physics.default_shape_cfg = NewtonShapeCfg(margin=0.01)
    cfg.actions = actions_cfg()
    cfg.scene.contact_forces.update_period = cfg.sim.dt
    cfg.scene.height_scanner.update_period = cfg.decimation * cfg.sim.dt
    cfg.events.reset_root.params["pose_range"] = {
        "x": (-0.30, 0.30),
        "y": (-0.30, 0.30),
        "z": (0.0, 0.06),
        "yaw": (-3.14, 3.14),
    }
    configure_randomization(cfg)
    cfg.compute_final_obs = True
    cfg.lope_robot = "lope_rs02_12dof"
    cfg.lope_action_dim = ACTION_DIM
    cfg.lope_history_layout = "frame_major_current_last"
    cfg.lope_terrain_schema = terrain_schema
    cfg.lope_physics_schema = "newton_mjwarp_triangle_clean_self_col_rs02_14s_v4"
    cfg.viewer.eye = (4.5, 4.5, 3.2)
    cfg.viewer.lookat = (0.0, 0.0, 0.5)


def _configure_depth_play_env(cfg: ManagerBasedRLEnvCfg) -> None:
    configure_playback(cfg)
    cfg.observations.policy.enable_corruption = False
    cfg.observations.single_obs.enable_corruption = False
    cfg.observations.depth.image.params["enable_noise"] = False
    cfg.observations.depth.image.params["freeze_prob"] = 0.0
    cfg.observations.depth.image.params["blackout_prob"] = 0.0
    cfg.scene.depth_camera.drift_range = (0.0, 0.0)
    cfg.scene.depth_camera.ray_cast_drift_range = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    for name in vars(cfg.events):
        if name.startswith("randomize_"):
            setattr(cfg.events, name, None)
    cfg.sim.physics.solver_cfg.body_com_buckets = None
    cfg.events.reset_root.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0)}


@configclass
class LopeVisionTeacherEnvCfg(ManagerBasedRLEnvCfg):
    """Stage 1 Oracle Teacher training env (16,384 envs, 21x13 forward height scan, zero camera rays)."""

    scene: VisionTeacherSceneCfg = VisionTeacherSceneCfg(num_envs=VISION_TEACHER_NUM_ENVS, env_spacing=0.5)
    observations: VisionTeacherObservationsCfg = VisionTeacherObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: VisionCommandsCfg = VisionCommandsCfg()
    rewards: VisionRewardsCfg = VisionRewardsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: VisionCurriculumCfg = VisionCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_common_vision_env(self, num_envs=VISION_TEACHER_NUM_ENVS, terrain_schema="lope_vision_teacher_v1")


@configclass
class LopeVisionTeacherPlayEnvCfg(LopeVisionTeacherEnvCfg):
    """Deterministic Stage 1 Teacher playback & evaluation env."""

    def __post_init__(self):
        super().__post_init__()
        configure_playback(self)
        self.observations.policy.enable_corruption = False
        self.observations.single_obs.enable_corruption = False
        for name in vars(self.events):
            if name.startswith("randomize_"):
                setattr(self.events, name, None)
        self.sim.physics.solver_cfg.body_com_buckets = None
        self.events.reset_root.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0)}


@configclass
class LopeVisionStudentEnvCfg(ManagerBasedRLEnvCfg):
    """Stage 2 End-to-End Depth-Camera Student training env (4,096 envs, D435i RayCasterCamera @ 10 Hz)."""

    scene: VisionStudentSceneCfg = VisionStudentSceneCfg(num_envs=VISION_STUDENT_NUM_ENVS, env_spacing=0.5)
    observations: VisionStudentObservationsCfg = VisionStudentObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: VisionCommandsCfg = VisionCommandsCfg()
    rewards: VisionRewardsCfg = VisionRewardsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: VisionCurriculumCfg = VisionCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_common_vision_env(self, num_envs=VISION_STUDENT_NUM_ENVS, terrain_schema="lope_vision_student_v1")
        # In Stage 2 DAgger, expose ALL curriculum difficulties from iter 0 so the depth encoder learns
        # across easy-to-extreme terrains immediately (with curriculum still tracking/promoting).
        self.scene.terrain.max_init_terrain_level = VISION_TERRAIN["num_rows"] - 1


@configclass
class LopeVisionStudentPlayEnvCfg(LopeVisionStudentEnvCfg):
    """Stage 2 End-to-End Depth-Camera Student playback & evaluation env."""

    def __post_init__(self):
        super().__post_init__()
        _configure_depth_play_env(self)


@configclass
class LopeVisionE2EEnvCfg(ManagerBasedRLEnvCfg):
    """Single-stage PIE-START End-to-End Depth Vision training env (4,096 envs, Scheme A D435i @ 10 Hz)."""

    scene: VisionStudentSceneCfg = VisionStudentSceneCfg(num_envs=VISION_E2E_NUM_ENVS, env_spacing=0.5)
    observations: VisionE2EObservationsCfg = VisionE2EObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: VisionCommandsCfg = VisionCommandsCfg()
    rewards: VisionRewardsCfg = VisionRewardsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: VisionCurriculumCfg = VisionCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_common_vision_env(self, num_envs=VISION_E2E_NUM_ENVS, terrain_schema="lope_vision_e2e_v1")
        # Single-stage RL starts cleanly from curriculum levels 0..2 and advances naturally
        self.scene.terrain.max_init_terrain_level = VISION_TERRAIN["max_init_terrain_level"]


@configclass
class LopeVisionE2EPlayEnvCfg(LopeVisionE2EEnvCfg):
    """Deterministic single-stage PIE-START End-to-End Depth Vision playback & evaluation env."""

    def __post_init__(self):
        super().__post_init__()
        _configure_depth_play_env(self)


__all__ = [
    "LopeVisionE2EEnvCfg",
    "LopeVisionE2EPlayEnvCfg",
    "LopeVisionStudentEnvCfg",
    "LopeVisionStudentPlayEnvCfg",
    "LopeVisionTeacherEnvCfg",
    "LopeVisionTeacherPlayEnvCfg",
    "VisionE2EObservationsCfg",
    "VisionStudentObservationsCfg",
    "VisionTeacherObservationsCfg",
]
