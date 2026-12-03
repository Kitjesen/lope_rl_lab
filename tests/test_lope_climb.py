"""Static, geometry, curriculum & checkpoint checks for Lope balanced posture-aware high-platform climbing."""
import json
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_SOURCE = ROOT / "source" / "lope_rl_lab"
RSL_RL_SOURCE = ROOT / "source" / "rsl_rl"
for _src in (EXTENSION_SOURCE, RSL_RL_SOURCE):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from lope_rl_lab.tasks.climb import config as climb_config
from lope_rl_lab.tasks.climb.config import (
    CLIMB_ACTIVE_ZONE_DZ_M,
    CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_Y_M,
    CLIMB_ACTIVE_ZONE_SPAN_M,
    CLIMB_ANCHOR_COL_COUNT,
    CLIMB_ANCHOR_MAX_HEIGHT_M,
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_BASE_ASCENT_CONTACT_SCALE,
    CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_BASE_HEIGHT_TARGET_M,
    CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT,
    CLIMB_BODY_ROLL_WEIGHT,
    CLIMB_CRITIC_HEIGHT_CLAMP,
    CLIMB_DEMOTE_HEIGHT_RATIO,
    CLIMB_ENTROPY_COEF,
    CLIMB_EXPERIMENT_NAME,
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
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_PROGRESS_WEIGHT,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_HEIGHT_SCAN_OFFSET_X,
    CLIMB_HIP_POS_WEIGHT,
    CLIMB_INITIAL_RANGES,
    CLIMB_JOINT_POS_WEIGHT,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_JOINT_VEL_EXCESS_WEIGHT,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_LATERAL_DODGE_WEIGHT,
    CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N,
    CLIMB_LEG_STAIRS_CONTACT_SCALE,
    CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N,
    CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_ON_SUMMIT_CLEAN_WEIGHT,
    CLIMB_REAR_SYNC_SCALE,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_REBOUND_L1_WEIGHT,
    CLIMB_REBOUND_L2_WEIGHT,
    CLIMB_REBOUND_WEIGHT,
    CLIMB_RESAMPLING_TIME_S,
    CLIMB_SAVE_INTERVAL,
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
    CLIMB_STAIRS_PROGRESS_MAX_M,
    CLIMB_STAIRS_PROGRESS_SCALE,
    CLIMB_STAIRS_PROMOTE_DISTANCE_M,
    CLIMB_STAIRS_TROT_GAIT_SYNC_STD,
    CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE,
    CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE,
    CLIMB_STAIRS_UP_PAIR_MEAN_SCALE,
    CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
    CLIMB_STAIRS_UP_PITCH_SCALE,
    CLIMB_STAIRS_UP_TROT_GAIT_SCALE,
    CLIMB_STRAIGHT_COMMAND_PROB,
    CLIMB_STUDENT_LATENT_LOSS_COEF,
    CLIMB_STUDENT_PPO_GRAD,
    CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
    CLIMB_SUMMIT_PAUSE_DECAY_S,
    CLIMB_SUMMIT_PAUSE_GRACE_S,
    CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_DECAY_M,
    CLIMB_SUMMIT_RECOIL_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS,
    CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    CLIMB_SUMMIT_SUCCESS_WEIGHT,
    CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    CLIMB_TALL_WALL_REBOUND_SCALE,
    CLIMB_TALL_WALL_RECOIL_DECAY_M,
    CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    CLIMB_TALL_WALL_THRESHOLD_M,
    CLIMB_TASK_ID,
    CLIMB_TEACHER_ENV_RATIO,
    CLIMB_TERRAIN,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_TRACK_LIN_WEIGHT,
    CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
    CLIMB_TROT_GAIT_SYNC_STD,
    CLIMB_TROT_GAIT_SYNC_WEIGHT,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
    CLIMB_WALL_STALL_TOP_MARGIN_M,
    CLIMB_WALL_STALL_VZ_SCALE,
    CLIMB_WALL_STALL_WEIGHT,
)


def _load_climb_terrain_helpers():
    saved = {
        name: sys.modules[name]
        for name in list(sys.modules)
        if name.startswith(("isaaclab", "go2_rl_lab"))
    }
    isaaclab = types.ModuleType("isaaclab")
    isaaclab_terrains = types.ModuleType("isaaclab.terrains")
    isaaclab_utils = types.ModuleType("isaaclab.utils")
    isaaclab_terrains.SubTerrainBaseCfg = object
    isaaclab_terrains.TerrainGeneratorCfg = object
    isaaclab_terrains.TerrainImporterCfg = object
    isaaclab_utils.configclass = lambda cls: cls
    isaaclab.terrains = isaaclab_terrains
    isaaclab.utils = isaaclab_utils

    go2 = types.ModuleType("go2_rl_lab")
    go2_tasks = types.ModuleType("go2_rl_lab.tasks")
    go2_mixed = types.ModuleType("go2_rl_lab.tasks.mixed")
    go2_terrain = types.ModuleType("go2_rl_lab.tasks.mixed.terrain")
    go2_terrain.MESH_BASE_THICKNESS = 0.10
    go2_tmesh = types.ModuleType("go2_rl_lab.tasks.mixed.terrain_mesh")
    go2_tmesh.MIXED_MESH_TERRAIN_CFG = None
    go2_tmesh.MixedMeshTerrainGenerator = object
    go2_tmesh.MixedTerrainImporter = object
    installed = {
        "isaaclab": isaaclab,
        "isaaclab.terrains": isaaclab_terrains,
        "isaaclab.utils": isaaclab_utils,
        "go2_rl_lab": go2,
        "go2_rl_lab.tasks": go2_tasks,
        "go2_rl_lab.tasks.mixed": go2_mixed,
        "go2_rl_lab.tasks.mixed.terrain": go2_terrain,
        "go2_rl_lab.tasks.mixed.terrain_mesh": go2_tmesh,
    }
    sys.modules.update(installed)
    for mod in (
        "lope_rl_lab.tasks.locomotion.terrain_cfg",
        "lope_rl_lab.tasks.climb.terrain_cfg",
    ):
        sys.modules.pop(mod, None)
    try:
        from lope_rl_lab.tasks.climb.terrain_cfg import (
            build_box_ring_up_mesh,
            build_stepped_high_platform_mesh,
            climb_level_height_m,
            difficulty_to_row_index,
        )
    finally:
        for name in installed:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return (
        build_box_ring_up_mesh,
        build_stepped_high_platform_mesh,
        climb_level_height_m,
        difficulty_to_row_index,
    )


def _load_compute_climb_level_updates():
    saved = {
        name: sys.modules[name]
        for name in list(sys.modules)
        if name.startswith(("go2_rl_lab", "isaaclab"))
    }
    go2 = types.ModuleType("go2_rl_lab")
    go2_tasks = types.ModuleType("go2_rl_lab.tasks")
    go2_mixed = types.ModuleType("go2_rl_lab.tasks.mixed")
    go2_mdp = types.ModuleType("go2_rl_lab.tasks.mixed.mdp")
    go2_cur = types.ModuleType("go2_rl_lab.tasks.mixed.mdp.curriculums")
    go2_rew = types.ModuleType("go2_rl_lab.tasks.mixed.mdp.rewards")
    go2_obs = types.ModuleType("go2_rl_lab.tasks.mixed.mdp.observations")
    go2_obs.foot_contact_force_norm = lambda *a, **k: None
    go2_utils = types.ModuleType("go2_rl_lab.utils")
    go2_hs = types.ModuleType("go2_rl_lab.utils.height_scan")
    go2_hs.ray_caster_height_scan = lambda *a, **k: None
    go2_terrain = types.ModuleType("go2_rl_lab.tasks.mixed.terrain")
    go2_terrain.MESH_BASE_THICKNESS = 0.10
    go2_tmesh = types.ModuleType("go2_rl_lab.tasks.mixed.terrain_mesh")
    go2_tmesh.MIXED_MESH_TERRAIN_CFG = None
    go2_tmesh.MixedMeshTerrainGenerator = object
    go2_tmesh.MixedTerrainImporter = object

    class _StubTerrainLevelsVelGym:
        pass

    go2_cur.TerrainLevelsVelGym = _StubTerrainLevelsVelGym

    class _StubSceneEntityCfg:
        def __init__(self, name, **kwargs):
            self.name = name
            for k, v in kwargs.items():
                setattr(self, k, v)

    isaaclab = types.ModuleType("isaaclab")
    isaaclab_managers = types.ModuleType("isaaclab.managers")
    isaaclab_managers.ManagerTermBase = object
    isaaclab_managers.SceneEntityCfg = _StubSceneEntityCfg
    isaaclab_terrains = types.ModuleType("isaaclab.terrains")
    isaaclab_terrains.SubTerrainBaseCfg = object
    isaaclab_terrains.TerrainGeneratorCfg = object
    isaaclab_terrains.TerrainImporterCfg = object
    isaaclab_utils = types.ModuleType("isaaclab.utils")
    isaaclab_utils.configclass = lambda cls: cls
    isaaclab.managers = isaaclab_managers
    isaaclab.terrains = isaaclab_terrains
    isaaclab.utils = isaaclab_utils

    installed = {
        "isaaclab": isaaclab,
        "isaaclab.managers": isaaclab_managers,
        "isaaclab.terrains": isaaclab_terrains,
        "isaaclab.utils": isaaclab_utils,
        "go2_rl_lab": go2,
        "go2_rl_lab.utils": go2_utils,
        "go2_rl_lab.utils.height_scan": go2_hs,
        "go2_rl_lab.tasks": go2_tasks,
        "go2_rl_lab.tasks.mixed": go2_mixed,
        "go2_rl_lab.tasks.mixed.terrain": go2_terrain,
        "go2_rl_lab.tasks.mixed.terrain_mesh": go2_tmesh,
        "go2_rl_lab.tasks.mixed.mdp": go2_mdp,
        "go2_rl_lab.tasks.mixed.mdp.curriculums": go2_cur,
        "go2_rl_lab.tasks.mixed.mdp.rewards": go2_rew,
        "go2_rl_lab.tasks.mixed.mdp.observations": go2_obs,
    }
    sys.modules.update(installed)
    for mod in list(sys.modules):
        if mod.startswith(("lope_rl_lab.tasks.climb", "lope_rl_lab.tasks.locomotion.mdp")):
            sys.modules.pop(mod, None)
    try:
        from lope_rl_lab.tasks.climb.mdp.curriculums import (
            compute_anchor_level_override,
            compute_climb_level_updates,
            select_anchor_columns,
        )
        from lope_rl_lab.tasks.climb.mdp.observations import clamp_climb_height_scan
        from lope_rl_lab.tasks.climb.mdp.rewards import (
            _HEADING_LOCKED_SUB_TERRAINS,
            climb_aware_feet_stumble,
            climb_front_leg_sync_l2,
            climb_lateral_dodge_penalty,
            climb_rebound_penalty,
            compute_absolute_height_progress,
            compute_active_climb_zone,
            compute_anti_dodge_lin_vel_exp,
            compute_climb_aware_feet_stumble,
            compute_climb_front_leg_sync_l2,
            compute_climb_joint_vel_excess_l2,
            compute_climb_lateral_dodge_l2,
            compute_climb_rebound_l2,
            compute_climb_wall_stall,
            compute_commanded_uphill_mask,
            compute_deadband_joint_deviation_l2,
            compute_flat_or_summit_feet_air_time,
            compute_flat_or_summit_foot_impact_l2,
            compute_flat_or_summit_lin_vel_z_l2,
            compute_on_summit_clean,
            compute_pair_mean_posture_l2,
            compute_stair_stall,
            compute_stairs_down_airborne_hop,
            compute_stairs_down_lin_vel_z_l2,
            compute_stairs_pitch_l2,
            compute_summit_success_pulse,
            compute_trot_gait_sync,
            flat_or_summit_base_height_l2,
            flat_or_summit_pair_mean_posture_l2,
        )
        import inspect
        reb_src = inspect.getsource(climb_rebound_penalty)
        lat_src = inspect.getsource(climb_lateral_dodge_penalty)
        sync_src = inspect.getsource(climb_front_leg_sync_l2)
        bh_src = inspect.getsource(flat_or_summit_base_height_l2)
        pm_src = inspect.getsource(flat_or_summit_pair_mean_posture_l2)
        st_src = inspect.getsource(climb_aware_feet_stumble)
    finally:
        for name in installed:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return (
        compute_climb_level_updates,
        compute_anchor_level_override,
        select_anchor_columns,
        clamp_climb_height_scan,
        compute_absolute_height_progress,
        compute_active_climb_zone,
        compute_anti_dodge_lin_vel_exp,
        compute_climb_aware_feet_stumble,
        compute_climb_front_leg_sync_l2,
        compute_climb_joint_vel_excess_l2,
        compute_climb_lateral_dodge_l2,
        compute_climb_rebound_l2,
        compute_climb_wall_stall,
        compute_commanded_uphill_mask,
        compute_deadband_joint_deviation_l2,
        compute_flat_or_summit_feet_air_time,
        compute_flat_or_summit_foot_impact_l2,
        compute_flat_or_summit_lin_vel_z_l2,
        compute_pair_mean_posture_l2,
        compute_stair_stall,
        compute_stairs_down_airborne_hop,
        compute_stairs_down_lin_vel_z_l2,
        compute_stairs_pitch_l2,
        compute_summit_success_pulse,
        compute_trot_gait_sync,
        compute_on_summit_clean,
        _HEADING_LOCKED_SUB_TERRAINS,
        reb_src,
        lat_src,
        sync_src,
        bh_src,
        pm_src,
        st_src,
    )


class LopeClimbTests(unittest.TestCase):
    def test_v5p6_teacher_aligned_anti_reverse_and_stair_compatible_config(self):
        self.assertEqual(CLIMB_TASK_ID, "lope-climb-high-platform")
        self.assertEqual(CLIMB_EXPERIMENT_NAME, "lope_climb_high_platform")
        self.assertEqual(CLIMB_HEIGHT_RANGE_M, (0.10, 1.00))
        self.assertEqual(CLIMB_TERRAIN["size"], (11.0, 11.0))
        self.assertEqual(CLIMB_TERRAIN["num_rows"], 37)
        self.assertEqual(CLIMB_TERRAIN["num_cols"], 16)
        self.assertEqual(CLIMB_TERRAIN["max_init_terrain_level"], 28)
        self.assertEqual(CLIMB_TERRAIN["platform_width_range"], (2.6, 4.4))
        self.assertEqual(CLIMB_TERRAIN["box_ring_up_proportion"], 0.5625)
        self.assertEqual(CLIMB_TERRAIN["stepped_high_platform_proportion"], 0.25)
        self.assertEqual(CLIMB_TERRAIN["stairs_up_proportion"], 0.0)
        self.assertEqual(CLIMB_TERRAIN["stairs_down_proportion"], 0.0)
        self.assertEqual(CLIMB_TERRAIN["flat_proportion"], 0.1875)
        self.assertAlmostEqual(CLIMB_RESAMPLING_TIME_S, 10.0, places=6)
        # 50/50 symmetric bidirectional [-1.0, 1.0] from iter 0 on flat, stairs_up, and stairs_down;
        # vertical climb walls clamp to [0.0, 1.0] (preserving exact 0.0 stop).
        self.assertEqual(CLIMB_INITIAL_RANGES["lin_vel_x"], (-1.0, 1.0))
        for fwd_tile in ("box_ring_up", "stepped_high_platform"):
            self.assertEqual(CLIMB_TERRAIN_MAX_COMMANDS[fwd_tile]["lin_vel_x"], (0.0, 1.0))
        for stair_tile in ("stairs_up", "stairs_down"):
            self.assertEqual(CLIMB_TERRAIN_MAX_COMMANDS[stair_tile]["lin_vel_x"], (-1.0, 1.0))
        self.assertLess(CLIMB_TERRAIN_MAX_COMMANDS["flat"]["lin_vel_x"][0], -1.0)
        # v5.16 zero-pause pure-blind 1.00 m specialist (100% blind Student, 132 cm Critic, tempered 0.002 entropy, 250-iter save)
        self.assertEqual(CLIMB_TEACHER_ENV_RATIO, 0.0)
        self.assertTrue(CLIMB_STUDENT_PPO_GRAD)
        self.assertAlmostEqual(CLIMB_STUDENT_LATENT_LOSS_COEF, 0.0, places=6)
        self.assertEqual(CLIMB_ENTROPY_COEF, 0.002)
        self.assertEqual(CLIMB_SAVE_INTERVAL, 250)
        self.assertEqual(CLIMB_CRITIC_HEIGHT_CLAMP, (-1.5, 1.0))
        self.assertAlmostEqual(CLIMB_BAD_ORIENTATION_LIMIT_RAD, 2.05, places=6)
        self.assertEqual(CLIMB_HEIGHT_SCAN_OFFSET_X, 0.0)
        # Guided convex climbing + height-scaled summit jackpot + <=82.5 cm strict recoil + wall-base pause gating
        self.assertAlmostEqual(CLIMB_HEIGHT_PROGRESS_WEIGHT, 1.5, places=6)
        self.assertAlmostEqual(CLIMB_HEIGHT_PROGRESS_REF_M, 0.50, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_HEIGHT_VEL_FLOOR, 0.20, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_SUCCESS_WEIGHT, 250.0, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE, 0.60, places=6)
        self.assertGreaterEqual(CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT, 0.75)
        self.assertAlmostEqual(CLIMB_TALL_WALL_THRESHOLD_M, 0.825, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS, 0.12, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_RECOIL_DECAY_M, 0.04, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_RECOIL_MIN_SCALE, 0.25, places=6)
        self.assertAlmostEqual(CLIMB_TALL_WALL_RECOIL_DECAY_M, 0.10, places=6)
        self.assertAlmostEqual(CLIMB_TALL_WALL_RECOIL_MIN_SCALE, 0.45, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_MAX_DZ_M, 0.12, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_MAX_VX_MPS, 0.25, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS, 0.25, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_GRACE_S, 0.12, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_DECAY_S, 0.30, places=6)
        self.assertAlmostEqual(CLIMB_SUMMIT_PAUSE_MIN_SCALE, 0.35, places=6)
        self.assertAlmostEqual(CLIMB_ON_SUMMIT_CLEAN_WEIGHT, 1.8, places=6)
        self.assertAlmostEqual(CLIMB_TRACK_LIN_WEIGHT, 2.0, places=6)
        self.assertAlmostEqual(CLIMB_DEMOTE_HEIGHT_RATIO, 0.65, places=6)
        self.assertEqual(CLIMB_ANCHOR_COL_COUNT, 3)
        self.assertAlmostEqual(CLIMB_ANCHOR_MAX_HEIGHT_M, 0.80, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_PROMOTE_DISTANCE_M, 3.6, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_SCAN_X_M, 0.80, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M, 0.30, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_SCAN_Y_M, 0.35, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_SPAN_M, 0.08, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_DZ_M, 0.08, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_PROGRESS_SCALE, 0.35, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_PROGRESS_MAX_M, 2.0, places=6)
        self.assertAlmostEqual(CLIMB_STRAIGHT_COMMAND_PROB, 0.40, places=6)
        self.assertAlmostEqual(CLIMB_BASE_HEIGHT_TARGET_M, 0.325, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_BASE_HEIGHT_TARGET_M, 0.295, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_BASE_HEIGHT_SCALE, 0.30, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE, 0.45, places=6)
        self.assertAlmostEqual(CLIMB_FEET_REGULATION_WEIGHT, -0.08, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_FEET_REGULATION_SCALE, 0.20, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE, 0.35, places=6)
        self.assertAlmostEqual(CLIMB_FEET_SLIDE_WEIGHT, -0.25, places=6)
        self.assertAlmostEqual(CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO, 3.5, places=6)
        self.assertAlmostEqual(CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N, 5.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIR_FEET_STUMBLE_WEIGHT, -0.45, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT, -4.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_PITCH_WEIGHT, -3.5, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN, 0.24, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN, 0.38, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_PITCH_SCALE, 0.45, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT, -10.0, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_LIN_VEL_Z_WEIGHT, -0.60, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_HIP_L2_WEIGHT, -2.5, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_PAIR_MEAN_POSTURE_WEIGHT, -1.5, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_PAIR_MEAN_SCALE, 0.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE, 0.0, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N, 95.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N, 135.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE, 0.60, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N, 50.0, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_WEIGHT, -0.80, places=6)
        self.assertAlmostEqual(CLIMB_TROT_GAIT_SYNC_WEIGHT, 0.80, places=6)
        self.assertAlmostEqual(CLIMB_TROT_GAIT_SYNC_STD, 0.030, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_TROT_GAIT_SYNC_STD, 0.045, places=6)
        self.assertAlmostEqual(CLIMB_TROT_GAIT_SYNC_MAX_ERR_S, 0.20, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE, 1.50, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_TROT_GAIT_SCALE, 0.80, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_DEADBAND_RAD, 0.42, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_JOINT_EXCESS_DEADBAND_RAD, 0.75, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_JOINT_EXCESS_DEADBAND_RAD, 0.75, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_JOINT_EXCESS_L2_WEIGHT, -1.5, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_JOINT_L2_WEIGHT, -0.05, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_JOINT_L2_SCALE, 0.15, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_WEIGHT, 3.0, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S, 0.20, places=6)
        self.assertAlmostEqual(CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S, 0.28, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S, 0.12, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_FEET_AIR_TIME_MAX_S, 0.22, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE, 0.45, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE, 0.25, places=6)
        # Excessive overshoot / waving hacks, dz<0.15m anti-bounce loophole & deadlocking terms stay removed
        for removed in (
            "CLIMB_RATCHET_PROGRESS_WEIGHT",
            "CLIMB_ON_PLATFORM_BONUS_WEIGHT",
            "CLIMB_FRONT_REACH_WEIGHT",
            "CLIMB_BILATERAL_SYMMETRY_WEIGHT",
            "CLIMB_FEET_STUMBLE_WEIGHT",
            "CLIMB_NON_CLIMB_LIN_VEL_Z_WEIGHT",
            "CLIMB_WALL_BASE_REBOUND_SCALE",
            "CLIMB_WALL_BASE_REBOUND_MAX_DZ_M",
        ):
            self.assertFalse(hasattr(climb_config, removed), f"{removed} should be removed")
        # Stronger stair/flat/approach orientation guardrail + clean shin clearance while wall/stairs relax
        self.assertLessEqual(CLIMB_BODY_ROLL_WEIGHT, -1.5)
        self.assertLessEqual(CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT, -3.5)
        self.assertLessEqual(CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT, -5.0)
        self.assertLessEqual(CLIMB_HIP_POS_WEIGHT, -0.08)
        self.assertLess(CLIMB_JOINT_POS_WEIGHT, 0.0)
        self.assertGreaterEqual(CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N, 12.0)
        self.assertGreater(CLIMB_LEG_ASCENT_CONTACT_THRESHOLD_N, CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N)
        self.assertAlmostEqual(CLIMB_LEG_STAIRS_CONTACT_THRESHOLD_N, 15.0, places=6)
        self.assertAlmostEqual(CLIMB_LEG_STAIRS_CONTACT_SCALE, 2.0, places=6)
        # Full-climb-zone L1+L2 anti-bounce + anti-strafe + stairs_down anti-hop + strong stair stall
        self.assertAlmostEqual(CLIMB_BASE_ASCENT_CONTACT_THRESHOLD_N, 80.0, places=6)
        self.assertAlmostEqual(CLIMB_BASE_ASCENT_CONTACT_SCALE, 0.20, places=6)
        self.assertAlmostEqual(CLIMB_BASE_UNDESIRED_CONTACT_WEIGHT, -0.80, places=6)
        self.assertAlmostEqual(CLIMB_REBOUND_DEADBAND_MPS, 0.08, places=6)
        self.assertAlmostEqual(CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS, 0.14, places=6)
        self.assertAlmostEqual(CLIMB_REBOUND_L1_WEIGHT, 1.0, places=6)
        self.assertAlmostEqual(CLIMB_REBOUND_L2_WEIGHT, 2.0, places=6)
        self.assertAlmostEqual(CLIMB_REBOUND_WEIGHT, -1.8, places=6)
        self.assertAlmostEqual(CLIMB_ACTIVE_ZONE_REBOUND_SCALE, 8.0, places=6)
        self.assertAlmostEqual(CLIMB_TALL_WALL_REBOUND_SCALE, 4.0, places=6)
        self.assertAlmostEqual(CLIMB_FRONT_SYNC_MIN_DZ_M, 0.04, places=6)
        self.assertAlmostEqual(CLIMB_FRONT_SYNC_DEADBAND_RAD, 0.40, places=6)
        self.assertAlmostEqual(CLIMB_REAR_SYNC_SCALE, 0.50, places=6)
        self.assertAlmostEqual(CLIMB_FRONT_SYNC_WEIGHT, -0.80, places=6)
        self.assertAlmostEqual(CLIMB_JOINT_VEL_DEADBAND_RAD_S, 12.0, places=6)
        self.assertAlmostEqual(CLIMB_JOINT_VEL_EXCESS_WEIGHT, -0.03, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_VZ_WEIGHT, -1.2, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS, 0.10, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS, 0.95, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_UPHILL_DELTA_M, 0.05, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_AIRBORNE_HOP_WEIGHT, -1.5, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE, 0.35, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N, 5.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT, 1.0, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT, 0.5, places=6)
        self.assertAlmostEqual(CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT, 0.3, places=6)
        self.assertAlmostEqual(CLIMB_LATERAL_DODGE_DEADBAND_MPS, 0.15, places=6)
        self.assertAlmostEqual(CLIMB_LATERAL_DODGE_WEIGHT, -1.2, places=6)
        self.assertAlmostEqual(CLIMB_WALL_STALL_MIN_DZ_M, 0.10, places=6)
        self.assertAlmostEqual(CLIMB_WALL_STALL_TOP_MARGIN_M, 0.06, places=6)
        self.assertAlmostEqual(CLIMB_WALL_STALL_MIN_VX_MPS, 0.30, places=6)
        self.assertAlmostEqual(CLIMB_WALL_STALL_VZ_SCALE, 0.8, places=6)
        self.assertAlmostEqual(CLIMB_WALL_STALL_WEIGHT, -1.8, places=6)
        self.assertAlmostEqual(CLIMB_STAIR_STALL_MIN_VX_MPS, 0.25, places=6)
        self.assertAlmostEqual(CLIMB_STAIR_STALL_WEIGHT, -2.5, places=6)
        self.assertEqual(
            set(CLIMB_TERRAIN_MAX_COMMANDS),
            {"box_ring_up", "stepped_high_platform", "stairs_up", "stairs_down", "flat"},
        )
        prop_sum = (
            CLIMB_TERRAIN["box_ring_up_proportion"]
            + CLIMB_TERRAIN["stepped_high_platform_proportion"]
            + CLIMB_TERRAIN["stairs_up_proportion"]
            + CLIMB_TERRAIN["stairs_down_proportion"]
            + CLIMB_TERRAIN["flat_proportion"]
        )
        self.assertAlmostEqual(prop_sum, 1.0, places=9)

    def test_v5p8_uniform_symmetric_command_sampling_and_straight_snap(self):
        import inspect
        import torch

        saved = {
            name: sys.modules[name]
            for name in list(sys.modules)
            if name.startswith(("isaaclab", "go2_rl_lab", "lope_rl_lab.tasks.locomotion.commands_cfg", "lope_rl_lab.tasks.climb.commands_cfg"))
        }

        class _StubRanges:
            lin_vel_x = (-0.5, 0.5)
            lin_vel_y = (-0.5, 0.5)
            ang_vel_yaw = (-1.0, 1.0)

        class _StubRLGymVelCommandCfg:
            dynamic_resample_commands: bool = True

            def __init__(self):
                self.ranges = _StubRanges()
                self.dynamic_resample_commands = True

        isaaclab = types.ModuleType("isaaclab")
        isaaclab_managers = types.ModuleType("isaaclab.managers")
        isaaclab_managers.ManagerTermBase = object
        isaaclab_managers.SceneEntityCfg = object
        isaaclab_utils = types.ModuleType("isaaclab.utils")
        isaaclab_utils.configclass = lambda cls: cls
        isaaclab.managers = isaaclab_managers
        isaaclab.utils = isaaclab_utils

        go2 = types.ModuleType("go2_rl_lab")
        go2_cmd_utils = types.ModuleType("go2_rl_lab.cmd_utils")
        go2_rl_gym = types.ModuleType("go2_rl_lab.cmd_utils.rl_gym_cmd")
        go2_rl_gym.RLGymVelCommand = object
        go2_rl_gym.RLGymVelCommandCfg = _StubRLGymVelCommandCfg
        go2_tasks = types.ModuleType("go2_rl_lab.tasks")
        go2_mixed = types.ModuleType("go2_rl_lab.tasks.mixed")
        go2_mdp = types.ModuleType("go2_rl_lab.tasks.mixed.mdp")
        go2_obs = types.ModuleType("go2_rl_lab.tasks.mixed.mdp.observations")
        go2_obs.foot_contact_force_norm = lambda *a, **k: None
        go2_utils = types.ModuleType("go2_rl_lab.utils")
        go2_hs = types.ModuleType("go2_rl_lab.utils.height_scan")
        go2_hs.ray_caster_height_scan = lambda *a, **k: None
        installed = {
            "isaaclab": isaaclab,
            "isaaclab.managers": isaaclab_managers,
            "isaaclab.utils": isaaclab_utils,
            "go2_rl_lab": go2,
            "go2_rl_lab.cmd_utils": go2_cmd_utils,
            "go2_rl_lab.cmd_utils.rl_gym_cmd": go2_rl_gym,
            "go2_rl_lab.tasks": go2_tasks,
            "go2_rl_lab.tasks.mixed": go2_mixed,
            "go2_rl_lab.tasks.mixed.mdp": go2_mdp,
            "go2_rl_lab.tasks.mixed.mdp.observations": go2_obs,
            "go2_rl_lab.utils": go2_utils,
            "go2_rl_lab.utils.height_scan": go2_hs,
        }
        sys.modules.update(installed)
        for mod in (
            "lope_rl_lab.tasks.locomotion.commands_cfg",
            "lope_rl_lab.tasks.locomotion.mdp.observations",
            "lope_rl_lab.tasks.climb.commands_cfg",
        ):
            sys.modules.pop(mod, None)
        try:
            from lope_rl_lab.tasks.climb.commands_cfg import (
                LopeClimbVelCommand,
                apply_straight_command_snap,
                lope_climb_velocity_command_cfg,
            )

            cfg = lope_climb_velocity_command_cfg()
            self.assertFalse(cfg.dynamic_resample_commands)
            self.assertAlmostEqual(cfg.straight_command_prob, 0.40, places=6)
            resample_src = inspect.getsource(LopeClimbVelCommand._resample)
            self.assertIn("_requested_velocity_command_b[resolved] = snapped", resample_src)
            reset_src = inspect.getsource(LopeClimbVelCommand.reset)
            self.assertIn("self.wall_recoil_m[resolved] = 0.0", reset_src)
            self.assertIn("self.wall_base_pause_s[resolved] = 0.0", reset_src)

            # Deterministic edge cases:
            # 0: forward moving + rand_u < 0.40 -> snapped to (0.80, 0.0, 0.0)
            # 1: forward moving + rand_u >= 0.40 -> unchanged (0.80, -0.30, 0.40)
            # 2: backward moving + rand_u < 0.40 -> snapped to (-0.45, 0.0, 0.0)
            # 3: slow vx <= 0.20 + rand_u < 0.40 -> NOT snapped (preserves pure sideways / zero-cmd)
            cmds = torch.tensor(
                [
                    [0.80, 0.25, -0.50],
                    [0.80, -0.30, 0.40],
                    [-0.45, 0.20, 0.30],
                    [0.10, 0.28, -0.20],
                ],
                dtype=torch.float32,
            )
            rand_u = torch.tensor([0.10, 0.80, 0.20, 0.05], dtype=torch.float32)
            out = apply_straight_command_snap(cmds, straight_prob=0.40, min_vx_mps=0.20, rand_u=rand_u)
            expected = torch.tensor(
                [
                    [0.80, 0.0, 0.0],
                    [0.80, -0.30, 0.40],
                    [-0.45, 0.0, 0.0],
                    [0.10, 0.28, -0.20],
                ],
                dtype=torch.float32,
            )
            torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)

            # Monte Carlo symmetry check across 20k uniform moving samples
            torch.manual_seed(0)
            n = 20000
            mc = torch.empty((n, 3), dtype=torch.float32)
            mc[:, 0] = 0.25 + 0.75 * torch.rand(n)
            mc[:, 1] = -0.30 + 0.60 * torch.rand(n)
            mc[:, 2] = -0.60 + 1.20 * torch.rand(n)
            snapped = apply_straight_command_snap(mc, straight_prob=0.40)
            straight_frac = float(((snapped[:, 1] == 0.0) & (snapped[:, 2] == 0.0)).float().mean())
            pos_y_frac = float((snapped[:, 1] > 0.0).float().mean())
            neg_y_frac = float((snapped[:, 1] < 0.0).float().mean())
            self.assertAlmostEqual(straight_frac, 0.40, delta=0.02)
            self.assertAlmostEqual(pos_y_frac, neg_y_frac, delta=0.02)
            self.assertLess(abs(float(snapped[:, 1].mean())), 0.01)
            self.assertLess(abs(float(snapped[:, 2].mean())), 0.02)
        finally:
            for name in installed:
                sys.modules.pop(name, None)
            for mod in (
                "lope_rl_lab.tasks.locomotion.commands_cfg",
                "lope_rl_lab.tasks.locomotion.mdp.observations",
                "lope_rl_lab.tasks.climb.commands_cfg",
            ):
                sys.modules.pop(mod, None)
            sys.modules.update(saved)

    def test_exact_watertight_climb_meshes_10_to_70cm_2p5cm_steps(self):
        build_ring, build_stepped, level_h, diff_to_row = _load_climb_terrain_helpers()
        self.assertAlmostEqual(level_h(0), 0.10, places=6)
        self.assertAlmostEqual(level_h(1), 0.125, places=6)
        self.assertAlmostEqual(level_h(12), 0.40, places=6)
        self.assertAlmostEqual(level_h(24), 0.70, places=6)
        self.assertAlmostEqual(level_h(28), 0.80, places=6)
        self.assertAlmostEqual(level_h(32), 0.90, places=6)
        self.assertAlmostEqual(level_h(36), 1.00, places=6)
        for row in range(37):
            self.assertEqual(diff_to_row(row / 37.0), row)
            self.assertEqual(diff_to_row((row + 0.5) / 37.0), row)
            if row > 0:
                self.assertAlmostEqual(level_h(row) - level_h(row - 1), 0.025, places=6)
        self.assertEqual(diff_to_row(1.0), 36)

        for h in (0.15, 0.45, 0.70, 1.00):
            for pw in (2.6, 4.4):
                mesh, origin = build_ring(size=CLIMB_TERRAIN["size"], platform_width=pw, wall_height=h)
                self.assertTrue(np.isfinite(mesh.vertices).all())
                self.assertAlmostEqual(origin[2], 0.0, places=9)
                z_vals = np.unique(np.round(mesh.vertices[:, 2], 6))
                self.assertAlmostEqual(float(z_vals[-1]), h, places=6)
                self.assertIn(0.0, z_vals.tolist())

                smesh, sorigin = build_stepped(
                    size=CLIMB_TERRAIN["size"], platform_width=pw, total_height=h, mid_tread_width=0.70
                )
                self.assertTrue(np.isfinite(smesh.vertices).all())
                self.assertAlmostEqual(sorigin[2], 0.0, places=9)
                sz_vals = np.unique(np.round(smesh.vertices[:, 2], 6))
                self.assertAlmostEqual(float(sz_vals[-1]), h, places=6)
                self.assertTrue(any(abs(v - 0.5 * h) < 1e-5 for v in sz_vals))

    def test_climb_elevation_curriculum_and_v5p5_reward_helpers(self):
        import math
        import torch

        (
            compute_updates,
            anchor_override,
            pick_anchors,
            clamp_scan,
            abs_progress,
            active_zone,
            anti_dodge_vel,
            feet_stumble_fn,
            front_sync_l2,
            jvel_excess_l2,
            lateral_dodge_l2,
            rebound_l2,
            wall_stall,
            cmd_uphill_mask,
            deadband_l2,
            flat_air_time,
            foot_impact_l2,
            flat_vz_l2,
            pair_mean_l2,
            stair_stall,
            sd_airborne_hop,
            sd_vz_l2,
            stairs_pitch_fn,
            summit_pulse,
            trot_gait_sync,
            summit_clean,
            heading_locked_terrains,
            reb_src,
            lat_src,
            sync_src,
            bh_src,
            pm_src,
            st_src,
        ) = _load_compute_climb_level_updates()
        # v5.14: full-ascent 8.0x L1+L2 anti-bounce, uphill-aware stair scaling, climb-exempt feet_stumble,
        # and ascent-only front-leg sync (no flat approach bleed).
        self.assertIn("env_is_heading_locked(env)", reb_src)
        self.assertIn("_active_climb_zone_mask", reb_src)
        self.assertIn("active_zone_scale", reb_src)
        self.assertNotIn("wall_base_max_dz_m", reb_src)
        self.assertIn("env_is_heading_locked(env)", lat_src)
        self.assertIn("_active_wall_ascent_mask", sync_src)
        self.assertNotIn("_active_climb_zone_mask", sync_src)
        self.assertIn("_stairs_ascent_descent_masks", bh_src)
        self.assertIn("stair_target_height", bh_src)
        self.assertIn("_stairs_ascent_descent_masks", pm_src)
        self.assertIn("_active_climb_zone_mask", st_src)
        # Full-zone 8.0x L1+L2 anti-bounce (deadband=0.08 m/s -> -0.58 yields r=0.50 -> 1.0*0.50 + 2.0*0.25 = 1.00):
        # 0: -0.58 m/s in active climb zone -> 8.0 * 1.0 = 8.0
        # 1: -0.58 m/s on flat approach (outside active zone) -> 1.0
        # 2: -0.28 m/s in active climb zone -> 8.0 * (1.0*0.20 + 2.0*0.04) = 2.24 (L1 catches mild back-step!)
        # 3: commanded reverse (-0.70 obeyed at -0.70) -> 0.0
        reb_boost = rebound_l2(
            torch.tensor([[-0.58, 0.0], [-0.58, 0.0], [-0.28, 0.0], [-0.70, 0.0]], dtype=torch.float32),
            torch.tensor([[0.80, 0.0], [0.80, 0.0], [0.80, 0.0], [-0.70, 0.0]], dtype=torch.float32),
            torch.zeros(4, dtype=torch.float32),
            torch.tensor([True, True, True, True], dtype=torch.bool),
            wall_base_mask=torch.tensor([True, False, True, False], dtype=torch.bool),
            wall_base_scale=8.0,
        )
        self.assertAlmostEqual(float(reb_boost[0]), 8.0, places=5)
        self.assertAlmostEqual(float(reb_boost[1]), 1.0, places=5)
        self.assertAlmostEqual(float(reb_boost[2]), 2.24, places=5)
        self.assertAlmostEqual(float(reb_boost[3]), 0.0, places=6)
        # v5.13 flat/summit & stairs_down foot impact penalty (per-env threshold: 95 N flat vs 135 N stairs_down):
        # 0: soft cat-like trot (85 N, 0, 0, 90 N) -> 0.0
        # 1: heavy flat stomping (145 N on 1 foot -> (145-95)/50 = 1.0 -> 1.0)
        # 2: gentle stairs_down landing (130 N <= 135 N) -> 0.0
        # 3: brutal stairs_down slam (185 N -> (185-135)/50 = 1.0 -> 1.0)
        # 4: wall/uphill stairs (active_mask=False) -> 0.0
        fi = foot_impact_l2(
            torch.tensor(
                [
                    [85.0, 0.0, 0.0, 90.0],
                    [145.0, 0.0, 0.0, 70.0],
                    [130.0, 0.0, 0.0, 120.0],
                    [185.0, 0.0, 0.0, 60.0],
                    [250.0, 250.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
            ),
            torch.tensor([True, True, True, True, False], dtype=torch.bool),
            threshold_n=torch.tensor([95.0, 95.0, 135.0, 135.0, 95.0], dtype=torch.float32),
        )
        self.assertAlmostEqual(float(fi[0]), 0.0, places=6)
        self.assertAlmostEqual(float(fi[1]), 1.0, places=5)
        self.assertAlmostEqual(float(fi[2]), 0.0, places=6)
        self.assertAlmostEqual(float(fi[3]), 1.0, places=5)
        self.assertAlmostEqual(float(fi[4]), 0.0, places=6)
        # v5.14 sharpened diagonal trot GaitReward ([FR, FL, RR, RL], std=0.030 flat / 0.045 stairs):
        # 0: perfect diagonal trot (FR=RL air 0.16s, FL=RR contact 0.16s) -> 1.0
        # 1: sagittal mirror (FL=RR air 0.16s, FR=RL contact 0.16s) -> 1.0 (mirror invariant!)
        # 2: 4-foot dragging/shuffling (all contact 0.12s, air 0.0) on flat (std=0.030) -> < 0.03 (crushed!)
        # 3: paired rabbit-bounding (FR+FL air 0.10s, RR+RL contact 0.10s) on flat -> < 0.08 (crushed!)
        # 4: realistic 20 cm stair diagonal trot (FR drops 50 ms after RL) on stairs (std=0.045) -> > 0.65
        # 5: zero cmd -> 0.0
        tg = trot_gait_sync(
            current_air_time=torch.tensor(
                [
                    [0.16, 0.0, 0.0, 0.16],
                    [0.0, 0.16, 0.16, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.10, 0.10, 0.0, 0.0],
                    [0.15, 0.0, 0.0, 0.10],
                    [0.16, 0.0, 0.0, 0.16],
                ],
                dtype=torch.float32,
            ),
            current_contact_time=torch.tensor(
                [
                    [0.0, 0.16, 0.16, 0.0],
                    [0.16, 0.0, 0.0, 0.16],
                    [0.12, 0.12, 0.12, 0.12],
                    [0.0, 0.0, 0.10, 0.10],
                    [0.0, 0.12, 0.12, 0.0],
                    [0.0, 0.16, 0.16, 0.0],
                ],
                dtype=torch.float32,
            ),
            cmd_speed=torch.tensor([0.85, 0.85, 0.85, 0.85, 0.85, 0.0], dtype=torch.float32),
            upright_scale=torch.ones(6, dtype=torch.float32),
            active_mask=torch.tensor([True, True, True, True, True, True], dtype=torch.bool),
            std=torch.tensor([0.030, 0.030, 0.030, 0.030, 0.045, 0.030], dtype=torch.float32),
        )
        self.assertAlmostEqual(float(tg[0]), 1.0, places=6)
        self.assertAlmostEqual(float(tg[1]), 1.0, places=6)
        self.assertLess(float(tg[2]), 0.03)
        self.assertLess(float(tg[3]), 0.08)
        self.assertGreater(float(tg[4]), 0.65)
        self.assertAlmostEqual(float(tg[5]), 0.0, places=6)
        # v5.14 deadband stair pitch guardrail (kills 35-41 deg nose-dive on stairs_down; 0 on walls & flat):
        # 0: stairs_down calm 12 deg (|gx|=0.21 <= 0.24) -> 0.0
        # 1: stairs_down 35 deg nose-dive (gx=+0.574) -> (0.574-0.24)^2 = 0.1116
        # 2: stairs_down reverse 35 deg tail-dive (gx=-0.574) -> identical 0.1116 (fwd/rev symmetric!)
        # 3: stairs_up brisk 20 deg tilt (|gx|=0.342 <= 0.38) -> 0.0 (zero slowdown on stairs_up!)
        # 4: stairs_up extreme 36 deg rearing (|gx|=0.58) -> 0.45 * (0.58-0.38)^2 = 0.018
        # 5: vertical wall 80 deg rearing (both masks False) -> 0.0!
        sp_g = torch.tensor(
            [
                [0.21, 0.0, -0.978],
                [0.574, 0.0, -0.819],
                [-0.574, 0.0, -0.819],
                [-0.342, 0.0, -0.940],
                [-0.58, 0.0, -0.815],
                [-0.985, 0.0, -0.174],
            ],
            dtype=torch.float32,
        )
        sp = stairs_pitch_fn(
            sp_g,
            is_eff_up=torch.tensor([False, False, False, True, True, False], dtype=torch.bool),
            is_eff_down=torch.tensor([True, True, True, False, False, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(sp[0]), 0.0, places=6)
        self.assertAlmostEqual(float(sp[1]), (0.574 - 0.24) ** 2, places=5)
        self.assertAlmostEqual(float(sp[2]), float(sp[1]), places=6)
        self.assertAlmostEqual(float(sp[3]), 0.0, places=6)
        self.assertAlmostEqual(float(sp[4]), 0.45 * (0.58 - 0.38) ** 2, places=5)
        self.assertAlmostEqual(float(sp[5]), 0.0, places=6)
        # v5.14 climb-zone-exempt feet_stumble (detects horizontal riser strikes on stairs, 0 in active climb zone):
        # Shape [N, H=2, F=4, 3]:
        # 0: clean vertical landing (Fx=2, Fz=50) -> 0.0
        # 1: 2 rear feet hitting 20 cm riser horizontally (Fx=25, Fz=3 -> 25 > 3.5*3) -> 2.0
        # 2: pushing vertically against climb wall (active_mask=False) -> 0.0!
        f_hist = torch.zeros((3, 2, 4, 3), dtype=torch.float32)
        f_hist[0, :, :, 2] = 50.0
        f_hist[0, :, :, 0] = 2.0
        f_hist[1, 1, 2:4, 0] = 25.0
        f_hist[1, 1, 2:4, 2] = 3.0
        f_hist[2, 1, :, 0] = 60.0
        f_hist[2, 1, :, 2] = 2.0
        fs_cnt = feet_stumble_fn(f_hist, torch.tensor([True, True, False], dtype=torch.bool))
        self.assertEqual(fs_cnt.tolist(), [0.0, 2.0, 0.0])
        # v5.12 flat/summit vertical smoothness (0 on walls/stairs):
        fvz = flat_vz_l2(
            torch.tensor([0.30, 0.50], dtype=torch.float32),
            torch.tensor([True, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(fvz[0]), 0.09, places=5)
        self.assertAlmostEqual(float(fvz[1]), 0.0, places=6)
        # v5.11 stride-amplitude-invariant pair-mean posture lock:
        # Columns: [fr_t, fl_t, rr_t, rl_t, fr_c, fl_c, rr_c, rl_c] (left URDF axes negated vs right)
        # 0: huge +/-0.38 rad symmetric diagonal trot (FR+RL forward, FL+RR backward) + uniform -0.15 calf extension -> 0.0!
        # 1: sagittal mirror of row 0 (dq_fr'=-dq_fl, dq_fl'=-dq_fr, ...) -> exact 0.0!
        # 2: static front-forward / rear-back skew (m_ft=+0.30, m_rt=-0.30) -> (0.60)^2 + 0.5*(0.09+0.09) = 0.45
        # 3: paired rabbit-bounding (front forward +0.35, rear backward -0.35) -> (0.70)^2 + 0.5*(0.1225+0.1225) = 0.6125
        # 4: hunched rear calves only (m_fc=0.0, m_rc=+0.25 -> dq_rr=+0.25, dq_rl=-0.25) -> 0.0625
        pm_in = torch.tensor(
            [
                [+0.38, +0.38, -0.38, -0.38, -0.15 + 0.30, +0.15 + 0.30, -0.15 - 0.30, +0.15 - 0.30],
                [-0.38, -0.38, +0.38, +0.38, -0.15 - 0.30, +0.15 - 0.30, -0.15 + 0.30, +0.15 + 0.30],
                [+0.30, -0.30, -0.30, +0.30, 0.0, 0.0, 0.0, 0.0],
                [+0.35, -0.35, -0.35, +0.35, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, +0.25, -0.25],
            ],
            dtype=torch.float32,
        )
        pm_out = pair_mean_l2(pm_in)
        self.assertAlmostEqual(float(pm_out[0]), 0.0, places=6)
        self.assertAlmostEqual(float(pm_out[1]), 0.0, places=6)
        self.assertAlmostEqual(float(pm_out[2]), 0.45, places=5)
        self.assertAlmostEqual(float(pm_out[3]), 0.6125, places=5)
        self.assertAlmostEqual(float(pm_out[4]), 0.0625, places=5)
        # Sagittal mirror invariance on arbitrary asymmetric pose:
        asym = torch.tensor([[0.21, -0.13, -0.09, 0.31, 0.17, -0.22, -0.05, 0.19]], dtype=torch.float32)
        asym_mirror = torch.tensor(
            [[-asym[0, 1], -asym[0, 0], -asym[0, 3], -asym[0, 2], -asym[0, 5], -asym[0, 4], -asym[0, 7], -asym[0, 6]]],
            dtype=torch.float32,
        )
        self.assertAlmostEqual(float(pair_mean_l2(asym)[0]), float(pair_mean_l2(asym_mirror)[0]), places=6)
        # Ascent-only bilateral front + rear leg sync (8-col THIGH_CALF_PAIRS: deadband=0.40, rear_scale=0.50 in v5.15):
        fs8 = front_sync_l2(
            torch.tensor(
                [
                    [-0.82, 0.82, -0.82, 0.82, 1.32, -1.32, 1.32, -1.32],
                    [-0.80, 2.20, -0.82, 0.82, 1.30, -1.30, 1.32, -1.32],
                    [-0.82, 0.82, -0.80, 2.20, 1.32, -1.32, 1.30, -1.30],
                    [-0.80, 2.20, -0.80, 2.20, 1.30, -1.30, 1.30, -1.30],
                ],
                dtype=torch.float32,
            ),
            torch.tensor([True, True, True, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(fs8[0]), 0.0, places=6)
        self.assertAlmostEqual(float(fs8[1]), 1.0, places=5)
        self.assertAlmostEqual(float(fs8[2]), 0.50, places=5)
        self.assertAlmostEqual(float(fs8[3]), 0.0, places=6)
        # Climb-zone joint velocity excess (deadband=12.0 rad/s in v5.15 unlocks RS02 launch impulse for 1.00 m):
        # 0: explosive launch (11.5 rad/s) -> 0.0
        # 1: wild air-whip (18.0 rad/s on 1 joint) -> (18.0 - 12.0)^2 = 36.0
        # 2: outside climb zone -> 0.0
        jv = jvel_excess_l2(
            torch.tensor([[11.5, -10.5], [18.0, 4.0], [18.0, 4.0]], dtype=torch.float32),
            torch.tensor([True, True, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(jv[0]), 0.0, places=6)
        self.assertAlmostEqual(float(jv[1]), 36.0, places=4)
        self.assertAlmostEqual(float(jv[2]), 0.0, places=6)
        # v5.10 commanded uphill detection from height scan:
        # 3 rays: rear (-0.5, 0), under (0, 0), front (+0.5, 0)
        ray_xy = torch.tensor([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]], dtype=torch.float32)
        # Env 0: cmd +0.85 going DOWN stairs_down (front -0.30 < under 0.0) -> False
        # Env 1: cmd -0.70 backing UP stairs_down (rear +0.30 > under 0.0) -> True
        # Env 2: cmd -0.70 backing DOWN stairs_down (rear -0.30 < under 0.0) -> False
        # Env 3: zero cmd (0, 0) on stairs -> False
        tz_rel = torch.tensor(
            [
                [+0.30, 0.0, -0.30],
                [+0.30, 0.0, -0.30],
                [-0.30, 0.0, +0.30],
                [+0.30, 0.0, +0.30],
            ],
            dtype=torch.float32,
        )
        cmd_u = torch.tensor([[0.85, 0.0], [-0.70, 0.0], [-0.70, 0.0], [0.0, 0.0]], dtype=torch.float32)
        uphill = cmd_uphill_mask(ray_xy, tz_rel, cmd_u)
        self.assertEqual(uphill.tolist(), [False, True, False, False])
        # v5.14 descent-only stairs_down lin_vel_z guard (down_deadband=0.95 allows brisk 0.85 m/s descent without braking):
        # 0: flat bobbing (+0.50, is_stairs_down=False) -> 0.0 (flat trot rhythm untouched!)
        # 1: stairs_down brisk descent (-0.65 in [-0.95, +0.10]) -> 0.0
        # 2: stairs_down hop (+0.50 > +0.10) -> (0.50-0.10)^2 = 0.16
        # 3: stairs_down free-fall drop (-1.35 < -0.95) -> (1.35-0.95)^2 = 0.16
        # 4: reversing UPHILL on stairs_down (+0.60, is_uphill=True) -> 0.0 (exempt!)
        vz_pen = sd_vz_l2(
            torch.tensor([0.50, -0.65, 0.50, -1.35, 0.60], dtype=torch.float32),
            is_stairs_down=torch.tensor([False, True, True, True, True], dtype=torch.bool),
            is_uphill=torch.tensor([False, False, False, False, True], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(vz_pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(vz_pen[1]), 0.0, places=6)
        self.assertAlmostEqual(float(vz_pen[2]), 0.16, places=5)
        self.assertAlmostEqual(float(vz_pen[3]), 0.16, places=5)
        self.assertAlmostEqual(float(vz_pen[4]), 0.0, places=6)
        # v5.14 stair anti-bounding airborne hop penalty (1.0x stairs_down, gentle 0.35x stairs_up; 0 for diagonal trot):
        # 0: clean alternating diagonal trot (FR+RL grounded) -> 0.0
        # 1: full 4-foot rabbit hop on stairs_down (all 0 N) -> 1.0 + 0.5 + 0.3 = 1.8
        # 2: paired front drop on stairs_down (FR+FL air, rear grounded) -> 0.5
        # 3: paired rear air on stairs_down (front grounded, RR+RL air) -> 0.3
        # 4: reversing uphill double-rear hop with stairs_up_scale=0.35 -> 0.35 * 0.3 = 0.105
        # 5: zero cmd -> 0.0
        f_norm = torch.tensor(
            [
                [40.0, 0.0, 0.0, 40.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 40.0, 40.0],
                [40.0, 40.0, 0.0, 0.0],
                [40.0, 40.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        hop_pen = sd_airborne_hop(
            f_norm,
            is_stairs_down=torch.tensor([True, True, True, True, True, True], dtype=torch.bool),
            is_uphill=torch.tensor([False, False, False, False, True, False], dtype=torch.bool),
            cmd_speed=torch.tensor([0.85, 0.85, 0.85, 0.85, 0.70, 0.0], dtype=torch.float32),
            stairs_up_scale=0.35,
        )
        self.assertAlmostEqual(float(hop_pen[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hop_pen[1]), 1.8, places=5)
        self.assertAlmostEqual(float(hop_pen[2]), 0.5, places=5)
        self.assertAlmostEqual(float(hop_pen[3]), 0.3, places=5)
        self.assertAlmostEqual(float(hop_pen[4]), 0.105, places=5)
        self.assertAlmostEqual(float(hop_pen[5]), 0.0, places=6)
        # v5.14 per-env flat (0.20-0.28s) vs stair (0.12-0.22s) feet_air_time:
        # 0: choppy flat shuffle (air=0.16s < 0.20s) -> -0.04
        # 1: light flat trot (air=0.24s in 0.20-0.28s) -> +0.04
        # 2: brisk stair step (air=0.16s in 0.12-0.22s) -> +0.04 (positive on stairs instead of penalty!)
        # 3: wall climb (active_mask=False) -> 0.0
        # 4: zero command (cmd_speed=0.0) -> 0.0
        at_rew = flat_air_time(
            first_contact=torch.tensor([[1, 0, 0, 0]] * 5, dtype=torch.float32),
            last_air_time=torch.tensor([[0.16, 0, 0, 0], [0.24, 0, 0, 0], [0.16, 0, 0, 0], [0.24, 0, 0, 0], [0.24, 0, 0, 0]], dtype=torch.float32),
            cmd_speed=torch.tensor([0.80, 0.80, 0.80, 0.80, 0.0], dtype=torch.float32),
            upright_scale=torch.ones(5, dtype=torch.float32),
            active_mask=torch.tensor([True, True, True, False, True], dtype=torch.bool),
            threshold_s=torch.tensor([0.20, 0.20, 0.12, 0.20, 0.20], dtype=torch.float32),
            max_air_time_s=torch.tensor([0.28, 0.28, 0.22, 0.28, 0.28], dtype=torch.float32),
        )
        self.assertAlmostEqual(float(at_rew[0]), -0.04, places=5)
        self.assertAlmostEqual(float(at_rew[1]), 0.04, places=5)
        self.assertAlmostEqual(float(at_rew[2]), 0.04, places=5)
        self.assertAlmostEqual(float(at_rew[3]), 0.0, places=6)
        self.assertAlmostEqual(float(at_rew[4]), 0.0, places=6)
        # v5.10 stair stall penalty (breaks -0.70 reverse freeze without penalizing compliance or zero stop):
        # 0: frozen on -0.70 stair reverse (vel=0) -> 1.0
        # 1: reversing cleanly at -0.55 on -0.70 -> 0.0
        # 2: obeying slow -0.22 at -0.15 -> 0.0
        # 3: stopped on zero cmd (0, 0) -> 0.0
        # 4: flat tile (is_stairs=False) -> 0.0
        ss_pen = stair_stall(
            torch.tensor([[0.0, 0.0], [-0.55, 0.0], [-0.15, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float32),
            torch.tensor([[-0.70, 0.0], [-0.70, 0.0], [-0.22, 0.0], [0.0, 0.0], [-0.70, 0.0]], dtype=torch.float32),
            torch.zeros(5, dtype=torch.float32),
            torch.tensor([True, True, True, True, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(ss_pen[0]), 1.0, places=5)
        self.assertAlmostEqual(float(ss_pen[1]), 0.0, places=6)
        self.assertAlmostEqual(float(ss_pen[2]), 0.0, places=6)
        self.assertAlmostEqual(float(ss_pen[3]), 0.0, places=6)
        self.assertAlmostEqual(float(ss_pen[4]), 0.0, places=6)
        # v5.7 lateral dodge penalty:
        # 0: advancing straight (+0.80, 0.0) -> 0.0
        # 1: minor lateral sway (+0.80, -0.12) inside 0.15 deadband -> 0.0
        # 2: Teacher wall-strafing (+0.34, -0.55) -> (0.55 - 0.15)^2 = 0.16
        # 3: diagonal command obeyed exactly (cmd=(0.8,0.4), vel=(0.8,0.4)) -> 0.0
        # 4: flat tile (locked=False) -> 0.0
        lat_res = lateral_dodge_l2(
            torch.tensor([[0.80, 0.0], [0.80, -0.12], [0.34, -0.55], [0.80, 0.40], [0.0, -0.60]], dtype=torch.float32),
            torch.tensor([[0.80, 0.0], [0.80, 0.0], [0.80, 0.0], [0.80, 0.40], [0.80, 0.0]], dtype=torch.float32),
            torch.zeros(5, dtype=torch.float32),
            torch.tensor([True, True, True, True, False], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(lat_res[0]), 0.0, places=6)
        self.assertAlmostEqual(float(lat_res[1]), 0.0, places=6)
        self.assertAlmostEqual(float(lat_res[2]), 0.16, places=5)
        self.assertAlmostEqual(float(lat_res[3]), 0.0, places=6)
        self.assertAlmostEqual(float(lat_res[4]), 0.0, places=6)
        # v5.7 proportional wall-stall: obeying slow 0.22 m/s command must yield 0.0 stall penalty
        slow_stl = wall_stall(
            torch.tensor([[0.22, 0.0]], dtype=torch.float32),
            torch.tensor([[0.22, 0.0]], dtype=torch.float32),
            torch.zeros(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.float32),
            torch.tensor([True], dtype=torch.bool),
        )
        self.assertAlmostEqual(float(slow_stl[0]), 0.0, places=6)
        # v5.7 velocity-gated stair elevation progress:
        # 0: climbing 1.0 m up stairs at full speed (vel_gate=1.0) -> (1.0/0.5)*0.35 = 0.70
        # 1: freezing on 1.0 m stair step (vel_gate=0.05) -> 0.70*0.05 = 0.035 (freeze-proof)
        # 2: above 2.0 m cap -> capped at (2.0/0.5)*0.35 = 1.40
        stair_sc = abs_progress(
            dz=torch.tensor([1.0, 1.0, 2.8], dtype=torch.float32),
            target_h=torch.zeros(3, dtype=torch.float32),
            is_climb=torch.zeros(3, dtype=torch.bool),
            upright=torch.ones(3, dtype=torch.bool),
            vel_gate=torch.tensor([1.0, 0.05, 1.0], dtype=torch.float32),
            is_stairs=torch.ones(3, dtype=torch.bool),
        )
        self.assertAlmostEqual(float(stair_sc[0]), 0.70, places=5)
        self.assertAlmostEqual(float(stair_sc[1]), 0.035, places=5)
        self.assertAlmostEqual(float(stair_sc[2]), 1.40, places=5)
        # v5.12 L1+L2 anti-rebound (0.08 m/s deadband) & wall-stall helpers:
        # 0: advancing into wall (vx=+0.80, dz=0.0) -> rebound=0.0, stall=0.0
        # 1: elastic impact bump (vx=-0.07, dz=0.0) -> rebound=0.0 (inside 0.08 deadband), stall=1.0
        # 2: backward wall step-back (vx=-0.58, dz=0.0) -> r=0.50 -> 1.0*0.50 + 2.0*0.25 = 1.0, stall=1.0
        # 3: already lifting up wall (vx=0.0, dz=0.15>=0.10) -> rebound=0.0, stall=0.0
        # 4: outside climb zone (vx=-0.60, in_zone=False) -> rebound=0.0, stall=0.0
        # 5: zero command in climb zone (cmd=0, vx=-0.50) -> rebound=0.0, stall=0.0
        lin_w_r = torch.tensor(
            [[0.80, 0.0], [-0.07, 0.0], [-0.58, 0.0], [0.0, 0.0], [-0.60, 0.0], [-0.50, 0.0]],
            dtype=torch.float32,
        )
        cmd_r = torch.tensor(
            [[0.80, 0.0], [0.80, 0.0], [0.80, 0.0], [0.80, 0.0], [0.80, 0.0], [0.0, 0.0]],
            dtype=torch.float32,
        )
        yaw_r = torch.zeros(6, dtype=torch.float32)
        dz_r = torch.tensor([0.0, 0.0, 0.0, 0.15, 0.0, 0.0], dtype=torch.float32)
        zone_r = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
        reb = rebound_l2(lin_w_r, cmd_r, yaw_r, zone_r)
        stl = wall_stall(lin_w_r, cmd_r, yaw_r, dz_r, zone_r)
        self.assertAlmostEqual(float(reb[0]), 0.0, places=6)
        self.assertAlmostEqual(float(reb[1]), 0.0, places=6)
        self.assertAlmostEqual(float(reb[2]), 1.0, places=5)
        self.assertAlmostEqual(float(reb[3]), 0.0, places=6)
        self.assertAlmostEqual(float(reb[4]), 0.0, places=6)
        self.assertAlmostEqual(float(reb[5]), 0.0, places=6)
        self.assertAlmostEqual(float(stl[0]), 0.0, places=6)
        self.assertAlmostEqual(float(stl[1]), 1.0, places=5)
        self.assertAlmostEqual(float(stl[2]), 1.0, places=5)
        self.assertAlmostEqual(float(stl[3]), 0.0, places=6)
        self.assertAlmostEqual(float(stl[4]), 0.0, places=6)
        self.assertAlmostEqual(float(stl[5]), 0.0, places=6)
        # v5.16 full-ascent momentum continuity (min_vx=0.30 m/s, vz_scale=0.8 blocks micro-bob stall evasion):
        # 0: ledge pause (dz=0.22 < 0.54, vx=0.04, vz=0.02 -> v_eff=0.056 vs 0.30 -> (0.30-0.056)/0.30 = 0.8133)
        # 1: smooth upward climb (dz=0.22, vx=0.04, vz=0.50 -> v_eff=0.44 >= 0.30 -> 0.0)
        # 2: already near top (dz=0.56 >= 0.54, vx=0.0, vz=0.0 -> 0.0)
        stl_mid = wall_stall(
            torch.tensor([[0.04, 0.0], [0.04, 0.0], [0.0, 0.0]], dtype=torch.float32),
            torch.tensor([[0.80, 0.0], [0.80, 0.0], [0.80, 0.0]], dtype=torch.float32),
            torch.zeros(3, dtype=torch.float32),
            torch.tensor([0.22, 0.22, 0.56], dtype=torch.float32),
            torch.tensor([True, True, True], dtype=torch.bool),
            lin_vel_z=torch.tensor([0.02, 0.50, 0.0], dtype=torch.float32),
            target_h=torch.tensor([0.60, 0.60, 0.60], dtype=torch.float32),
        )
        self.assertAlmostEqual(float(stl_mid[0]), (0.30 - 0.056) / 0.30, places=4)
        self.assertAlmostEqual(float(stl_mid[1]), 0.0, places=6)
        self.assertAlmostEqual(float(stl_mid[2]), 0.0, places=6)
        # Stairs (up and down) must share anti-dodge heading lock with climb tiles; flat remains free body-frame.
        self.assertEqual(
            set(heading_locked_terrains),
            {"box_ring_up", "stepped_high_platform", "stairs_up", "stairs_down"},
        )
        # Deadband L2 joint posture lock:
        # 0: normal trotting swing (<= 0.35 rad) -> 0.0 excess penalty
        # 1: stretched-forward scorpion claw (+0.95 rad on 1 joint) -> (0.95 - 0.35)^2 = 0.36
        # 2: pure L2 (deadband=0) on 4 splayed hips (0.45 rad each) -> 4 * 0.45^2 = 0.81
        jdev = torch.tensor(
            [
                [0.25, -0.30, 0.15, -0.20],
                [0.95, 0.10, -0.20, 0.05],
                [0.45, -0.45, 0.45, -0.45],
            ],
            dtype=torch.float32,
        )
        ex = deadband_l2(jdev, deadband_rad=0.35)
        self.assertAlmostEqual(float(ex[0]), 0.0, places=6)
        self.assertAlmostEqual(float(ex[1]), 0.36, places=5)
        self.assertAlmostEqual(float(ex[2]), 0.04, places=5)
        pure = deadband_l2(jdev, deadband_rad=0.0)
        self.assertAlmostEqual(float(pure[2]), 0.81, places=5)
        # Per-env tensor deadband: 0.35 on flat/approach vs 0.65 on stairs_up
        per_env_db = torch.tensor([0.35, 0.65, 0.65], dtype=torch.float32)
        ex_vec = deadband_l2(jdev, deadband_rad=per_env_db)
        self.assertAlmostEqual(float(ex_vec[0]), 0.0, places=6)
        self.assertAlmostEqual(float(ex_vec[1]), (0.95 - 0.65) ** 2, places=5)  # 0.09 vs 0.36 on stairs
        self.assertAlmostEqual(float(ex_vec[2]), 0.0, places=6)  # 0.45 rad step fits inside 0.65 stair deadband
        # With demote_ratio=0.65 on H=0.70 (threshold=0.455) & H=0.90 (threshold=0.585):
        # 0: 0.62 >= 0.595 -> UP; 1: 0.50 (71% H) -> STAY; 2: 0.30 on 0.90 (33% H, wall-hugging) -> DOWN!
        # 3: flip -> DOWN; 4: zero cmd -> STAY; 5: flat 6.0 m -> UP
        max_z = np.array([0.62, 0.50, 0.30, 0.65, 0.05, 0.02])
        target_h = np.array([0.70, 0.70, 0.90, 0.70, 0.70, 0.0])
        is_climb = np.array([True, True, True, True, True, False])
        terminated = np.array([False, False, False, True, False, False])
        max_dist = np.array([2.5, 2.0, 1.0, 2.8, 0.1, 6.0])
        prog_dist = np.array([3.0, 2.5, 1.0, 3.0, 0.0, 10.0])
        cmd_dist = np.array([8.0, 8.0, 8.0, 8.0, 0.0, 12.0])
        up, down = compute_updates(
            max_z_gain=max_z,
            target_height=target_h,
            is_climb_tile=is_climb,
            terminated=terminated,
            maximum_distance=max_dist,
            terrain_length=11.0,
            projected_move_distance=prog_dist,
            commanded_move_distance=cmd_dist,
        )
        self.assertEqual(up.tolist(), [True, False, False, False, False, True])
        self.assertEqual(down.tolist(), [False, False, True, True, False, False])

        # v5.16 anti-forgetting anchor columns (3 of 9 box_ring_up cols = [0, 1, 2]) + level override:
        anchors = pick_anchors(
            ["box_ring_up", "stepped_high_platform", "flat"],
            [0.5625, 0.25, 0.1875],
            num_cols=16,
            target_name="box_ring_up",
            anchor_count=3,
        )
        self.assertEqual(anchors, [0, 1, 2])
        ov = anchor_override(
            current_levels=torch.tensor([34, 34, 34, 34], dtype=torch.long),
            is_anchor=torch.tensor([True, True, False, False], dtype=torch.bool),
            rand_levels=torch.tensor([8, 35, 10, 5], dtype=torch.long),
            max_anchor_row=28,
        )
        self.assertEqual(ov.tolist(), [8, 28, 34, 34])

        # v5.16 climb Critic height clamp (-1.5, 1.0): bit-exact <=82 cm, resolves 85/90/100/132 cm!
        raw_h = torch.tensor([0.10, -0.88, -0.98, -1.03, -1.08, -1.18, -1.50, -1.90], dtype=torch.float32)
        old_h = raw_h.clamp(-1.0, 1.0) * 2.5
        new_h = clamp_scan(raw_h)
        torch.testing.assert_close(new_h[:3], old_h[:3], atol=1e-6, rtol=0.0)
        self.assertLess(float(new_h[4]), float(new_h[3]))  # 90 cm < 85 cm (distinguishable!)
        self.assertLess(float(new_h[5]), float(new_h[4]))  # 100 cm < 90 cm (distinguishable!)
        self.assertAlmostEqual(float(new_h[6]), -3.75, places=5)
        self.assertAlmostEqual(float(new_h[7]), -3.75, places=5)

        # v5.10 stair curriculum promotion at 3.6 m (instead of 5.5 m outer edge on 11 m tiles):
        # 0: stairs tile walked 4.0 m (> 3.6 m, no fall) -> UP (whereas flat at 4.0 m stays STAY!)
        # 1: flat tile walked 4.0 m (<= 5.5 m, prog >= 0.5*cmd) -> STAY
        # 2: stairs tile stalled at 1.0 m (< 0.5*cmd) -> DOWN
        s_up, s_down = compute_updates(
            max_z_gain=np.array([0.80, 0.0, 0.10]),
            target_height=np.array([0.0, 0.0, 0.0]),
            is_climb_tile=np.array([False, False, False]),
            terminated=np.array([False, False, False]),
            maximum_distance=np.array([4.0, 4.0, 1.0]),
            terrain_length=11.0,
            projected_move_distance=np.array([4.0, 4.0, 1.0]),
            commanded_move_distance=np.array([6.0, 6.0, 6.0]),
            is_stairs_tile=np.array([True, False, True]),
        )
        self.assertEqual(s_up.tolist(), [True, False, False])
        self.assertEqual(s_down.tolist(), [False, False, True])

        # Active climb zone detection:
        # 0: flat/stairs tile near tall step -> False (never relaxes stairs/flat guardrails)
        # 1: flat approach floor inside pit (span=0.0, dz=0.0) -> False (strict clean trot)
        # 2: within 0.5 m of climb wall (span=0.35 >= 0.08, dz=0.0) -> True (allow rearing/shin probe)
        # 3: actively lifting up wall (span=0.02, dz=0.20 >= 0.08) -> True
        # 4: on summit near edge (span=0.70, dz=0.70, on_summit=True) -> False (strict clean summit trot)
        zone = active_zone(
            is_climb=torch.tensor([False, True, True, True, True], dtype=torch.bool),
            on_summit=torch.tensor([False, False, False, False, True], dtype=torch.bool),
            dz=torch.tensor([0.20, 0.0, 0.0, 0.20, 0.70], dtype=torch.float32),
            local_terrain_span=torch.tensor([0.35, 0.0, 0.35, 0.02, 0.70], dtype=torch.float32),
        )
        self.assertEqual(zone.tolist(), [False, False, True, True, False])

        # v5.16 convex pre-summit height progress (kills dz=30 cm wall-leaning on 90 cm walls) + velocity-gated summit:
        # 0: dz=0.35 on 0.35 (frac=1.0) -> 0.70
        # 1: dz=0.55 overshoot on 0.35 -> capped 0.70
        # 2: dz=0.30 wall-leaning on 0.90 (frac=1/3) -> (0.30/0.50)*(1/3) = 0.20 (vs 0.60 linear -> net negative vs stall!)
        # 3: dz=0.90 on 0.90 -> 1.80
        # 4: non-climb tile -> 0.0
        # 5: trotting on 0.65 summit -> full 1.30
        # 6: frozen on 0.65 summit -> 1.30 * (0.20 + 0.80 * 0.077)
        dz = torch.tensor([0.35, 0.55, 0.30, 0.90, 0.50, 0.65, 0.65], dtype=torch.float32)
        th = torch.tensor([0.35, 0.35, 0.90, 0.90, 0.00, 0.65, 0.65], dtype=torch.float32)
        ic = torch.tensor([True, True, True, True, False, True, True], dtype=torch.bool)
        ur = torch.tensor([True, True, True, True, True, True, True], dtype=torch.bool)
        os_mask = torch.tensor([False, False, False, False, False, True, True], dtype=torch.bool)
        vg = torch.tensor([0.05, 0.05, 0.05, 0.05, 1.0, 1.0, 0.077], dtype=torch.float32)
        scores = abs_progress(dz, th, ic, ur, on_summit=os_mask, vel_gate=vg)
        self.assertAlmostEqual(float(scores[0]), 0.70, places=5)
        self.assertAlmostEqual(float(scores[1]), 0.70, places=5)
        self.assertAlmostEqual(float(scores[2]), 0.20, places=5)
        self.assertAlmostEqual(float(scores[3]), 1.80, places=5)
        self.assertAlmostEqual(float(scores[4]), 0.00, places=5)
        self.assertAlmostEqual(float(scores[5]), 1.30, places=5)
        self.assertAlmostEqual(float(scores[6]), 1.30 * (0.20 + 0.80 * 0.077), places=4)

        # Anti-dodge velocity tracking:
        # 0: straight forward along desired_yaw=0 -> 1.0
        # 1: 90-deg dodge parallel to wall (body vx=0.8, world vy=0.8 while desired_yaw=0) -> ~0.006
        # 2: commanded 90-deg turn (desired_yaw=pi/2, world vy=0.8) -> 1.0
        # 3: flat tile body-frame tracking (is_climb=False) -> 1.0
        lin_b = torch.tensor([[0.8, 0.0], [0.8, 0.0], [0.8, 0.0], [0.8, 0.0]], dtype=torch.float32)
        lin_w = torch.tensor([[0.8, 0.0], [0.0, 0.8], [0.0, 0.8], [0.0, 0.8]], dtype=torch.float32)
        cmd_xy = torch.tensor([[0.8, 0.0]] * 4, dtype=torch.float32)
        des_yaw = torch.tensor([0.0, 0.0, 0.5 * math.pi, 0.0], dtype=torch.float32)
        climb_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
        vel_rew = anti_dodge_vel(lin_b, lin_w, cmd_xy, des_yaw, climb_mask, std=0.5)
        self.assertAlmostEqual(float(vel_rew[0]), 1.0, places=5)
        self.assertLess(float(vel_rew[1]), 0.01)
        self.assertAlmostEqual(float(vel_rew[2]), 1.0, places=5)
        self.assertAlmostEqual(float(vel_rew[3]), 1.0, places=5)

        # One-time upright summit completion milestone:
        # 0: first upright arrival -> 1.0 & marks reached
        # 1: already reached -> 0.0 (no double farming)
        # 2: tilted/flipped on summit (-gz=0.40) -> 0.0 & stays unreached
        # 3: still in pit -> 0.0
        # 4: flat tile -> 0.0
        root_z = torch.tensor([0.80, 0.80, 0.80, 0.30, 0.80], dtype=torch.float32)
        origin_z = torch.zeros(5, dtype=torch.float32)
        target_h_t = torch.tensor([0.50, 0.50, 0.50, 0.50, 0.00], dtype=torch.float32)
        is_climb_t = torch.tensor([True, True, True, True, False], dtype=torch.bool)
        grav_b = torch.tensor(
            [
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.9165, 0.0, -0.40],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        )
        reached = torch.tensor([False, True, False, False, False], dtype=torch.bool)
        pulse, updated = summit_pulse(root_z, origin_z, target_h_t, is_climb_t, grav_b, reached)
        self.assertEqual(pulse.tolist(), [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(updated.tolist(), [True, True, False, False, False])
        # v5.16 height-scaled summit jackpot + <=82.5 cm strict recoil + wall-base pause gating (0.12s grace, 0.30s decay, 0.35 floor):
        # 0: 50 cm, 0 recoil, 0.10s base pause (<=0.12s grace) -> 1.0
        # 1: 100 cm, 0 recoil, 0.12s base pause -> 1.60 (+60% jackpot!)
        # 2: 100 cm, 10 cm crouch-setup (decay=0.10, floor=0.45), 0.10s pause -> 1.60 * max(exp(-1), 0.45) = 0.72
        # 3: 80 cm (height_scale=1.36), 0 recoil, 0.42s base pause (excess=0.30s) -> 1.36 * exp(-1) = 0.5003
        # 4: 80 cm (height_scale=1.36), 0 recoil, 1.00s base pause -> floored at 1.36 * 0.35 = 0.476
        pulse_h, _ = summit_pulse(
            torch.tensor([0.80, 1.30, 1.30, 1.10, 1.10], dtype=torch.float32),
            torch.zeros(5, dtype=torch.float32),
            torch.tensor([0.50, 1.00, 1.00, 0.80, 0.80], dtype=torch.float32),
            torch.tensor([True] * 5, dtype=torch.bool),
            torch.tensor([[0.0, 0.0, -1.0]] * 5, dtype=torch.float32),
            torch.tensor([False] * 5, dtype=torch.bool),
            wall_recoil_m=torch.tensor([0.0, 0.0, 0.10, 0.0, 0.0], dtype=torch.float32),
            recoil_decay_m=torch.tensor([0.04, 0.10, 0.10, 0.04, 0.04], dtype=torch.float32),
            recoil_min_scale=torch.tensor([0.25, 0.45, 0.45, 0.25, 0.25], dtype=torch.float32),
            height_bonus_slope=0.60,
            wall_pause_s=torch.tensor([0.10, 0.12, 0.10, 0.42, 1.00], dtype=torch.float32),
        )
        self.assertAlmostEqual(float(pulse_h[0]), 1.0, places=5)
        self.assertAlmostEqual(float(pulse_h[1]), 1.60, places=5)
        self.assertAlmostEqual(float(pulse_h[2]), 0.72, places=5)
        self.assertAlmostEqual(float(pulse_h[3]), 1.36 * math.exp(-1.0), places=4)
        self.assertAlmostEqual(float(pulse_h[4]), 1.36 * 0.35, places=4)
        # Height-aware rebound helper: -0.13 m/s is penalized on <=82.5 cm (db=0.08, 8x) but 0.0 on >82.5 cm (db=0.14, 4x)
        reb_h = rebound_l2(
            torch.tensor([[-0.13, 0.0], [-0.13, 0.0]], dtype=torch.float32),
            torch.tensor([[0.80, 0.0], [0.80, 0.0]], dtype=torch.float32),
            torch.zeros(2, dtype=torch.float32),
            torch.tensor([True, True], dtype=torch.bool),
            deadband_mps=torch.tensor([0.08, 0.14], dtype=torch.float32),
            wall_base_mask=torch.tensor([True, True], dtype=torch.bool),
            wall_base_scale=torch.tensor([8.0, 4.0], dtype=torch.float32),
        )
        self.assertGreater(float(reb_h[0]), 0.4)
        self.assertAlmostEqual(float(reb_h[1]), 0.0, places=6)
        # Verify climb env_cfg wires climb_critic_frame & runner sets save_interval = CLIMB_SAVE_INTERVAL
        env_src = (EXTENSION_SOURCE / "lope_rl_lab" / "tasks" / "climb" / "env_cfg.py").read_text(encoding="utf-8")
        self.assertIn("self.observations.critic.frame.func = climb_critic_frame", env_src)
        runner_src = (EXTENSION_SOURCE / "lope_rl_lab" / "tasks" / "climb" / "agents" / "rsl_rl_moe_cts_cfg.py").read_text(encoding="utf-8")
        self.assertIn("save_interval = CLIMB_SAVE_INTERVAL", runner_src)

        # Posture- and velocity-gated clean summit reward:
        # 0: level, 0.30 m above 0.50 m deck, trotting (vel_gate=1.0) -> 1.0
        # 1: heavily tilted on deck (gx=0.70, gz=-0.714) -> < 0.05
        # 2: bouncing +25 cm overshoot (root_z=1.05) -> < 0.05
        # 3: still in pit -> 0.0
        # 4: level on deck but frozen (vel_gate=0.077) -> < 0.10 (blocks summit freeze)
        root_z_c = torch.tensor([0.80, 0.80, 1.05, 0.30, 0.80], dtype=torch.float32)
        origin_z_c = torch.zeros(5, dtype=torch.float32)
        target_h_c = torch.tensor([0.50, 0.50, 0.50, 0.50, 0.50], dtype=torch.float32)
        is_climb_c = torch.tensor([True, True, True, True, True], dtype=torch.bool)
        grav_c = torch.tensor(
            [
                [0.0, 0.0, -1.0],
                [0.70, 0.0, -0.7141],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        )
        vel_c = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.077], dtype=torch.float32)
        clean = summit_clean(root_z_c, origin_z_c, target_h_c, is_climb_c, grav_c, target_height=0.30, vel_gate=vel_c)
        self.assertAlmostEqual(float(clean[0]), 1.0, places=5)
        self.assertLess(float(clean[1]), 0.05)
        self.assertLess(float(clean[2]), 0.05)
        self.assertAlmostEqual(float(clean[3]), 0.0, places=5)
        self.assertLess(float(clean[4]), 0.10)

    def test_pure_blind_asymmetric_ppo_trains_student_encoder_and_actor_directly(self):
        import torch
        from tensordict import TensorDict

        stubbed = {}
        if "isaaclab" not in sys.modules:
            try:
                import isaaclab  # noqa: F401
            except ModuleNotFoundError:
                isaaclab_mod = types.ModuleType("isaaclab")
                isaaclab_utils = types.ModuleType("isaaclab.utils")
                isaaclab_cc = types.ModuleType("isaaclab.utils.configclass")
                isaaclab_cc.configclass = lambda cls: cls
                isaaclab_utils.configclass = isaaclab_cc
                isaaclab_mod.utils = isaaclab_utils
                stubbed = {
                    "isaaclab": isaaclab_mod,
                    "isaaclab.utils": isaaclab_utils,
                    "isaaclab.utils.configclass": isaaclab_cc,
                }
                sys.modules.update(stubbed)
        try:
            from lope_rl_lab.runners.timeout import terminal_timeout_reward
            from rsl_rl.moe_cts.algorithm import MoECTS
            from rsl_rl.moe_cts.modules.actor_critic import ActorCriticMoECTS
            from rsl_rl.moe_cts.storage import MoeCtsRolloutStorage

            torch.manual_seed(0)
            num_envs = 8
            steps = 4
            policy_dim = 450
            single_dim = 45
            critic_dim = 275
            num_actions = 12

            def make_obs():
                return TensorDict(
                    {
                        "policy": torch.randn(num_envs, policy_dim),
                        "single_obs": torch.randn(num_envs, single_dim),
                        "critic": torch.randn(num_envs, critic_dim),
                    },
                    batch_size=[num_envs],
                )

            obs = make_obs()
            policy = ActorCriticMoECTS(
                obs=obs,
                obs_groups={"policy": ["policy"], "critic": ["critic"]},
                num_actions=num_actions,
                actor_hidden_dims=(32, 32),
                critic_hidden_dims=(32, 32),
                teacher_encoder_hidden_dims=(32, 16),
                student_encoder_hidden_dims=(32, 16),
                expert_num=4,
                latent_dim=8,
            )
            storage = MoeCtsRolloutStorage(
                num_envs=num_envs,
                teacher_num_envs=0,
                num_transitions_per_env=steps,
                obs=obs,
                actions_shape=[num_actions],
                device="cpu",
            )
            alg = MoECTS(
                policy=policy,
                storage=storage,
                num_envs=num_envs,
                num_learning_epochs=2,
                num_mini_batches=2,
                teacher_env_ratio=0.0,
                device="cpu",
            )
            self.assertTrue(alg.pure_blind_ppo)
            self.assertEqual(alg.teacher_num_envs, 0)
            self.assertEqual(alg.student_num_envs, num_envs)
            self.assertEqual(alg.teacher_env_idxs.numel(), 0)
            self.assertEqual(alg.student_env_idxs.tolist(), list(range(num_envs)))

            before_student = [p.detach().clone() for p in policy.student_moe_encoder.parameters()]
            before_actor = [p.detach().clone() for p in policy.actor.parameters()]
            before_critic = [p.detach().clone() for p in policy.critic.parameters()]
            before_teacher = [p.detach().clone() for p in policy.teacher_encoder.parameters()]

            for step_idx in range(steps):
                actions = alg.act(obs)
                self.assertEqual(tuple(actions.shape), (num_envs, num_actions))
                next_obs = make_obs()
                rewards = torch.randn(num_envs)
                dones = torch.zeros(num_envs)
                extras = {}
                if step_idx == steps - 1:
                    dones[0] = 1.0
                    extras = {
                        "time_outs": dones.bool(),
                        "final_obs": {
                            "single_obs": next_obs["single_obs"],
                            "critic": next_obs["critic"],
                        },
                    }
                    rewards, extras, boot_count = terminal_timeout_reward(
                        alg, rewards, dones, extras, torch.zeros(num_envs, dtype=torch.bool)
                    )
                    self.assertEqual(boot_count, 1)
                alg.process_env_step(next_obs, rewards, dones, extras)
                obs = next_obs

            alg.compute_returns(obs)
            losses = alg.update()
            self.assertIn("surrogate", losses)
            self.assertIn("value", losses)
            self.assertIn("entropy", losses)
            self.assertIn("mean_load_balance_loss", losses)
            self.assertNotIn("mean_latent_loss", losses)
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(before_student, policy.student_moe_encoder.parameters())),
                "student_moe_encoder must receive direct PPO gradients in pure_blind_ppo mode",
            )
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(before_actor, policy.actor.parameters())),
                "actor must update in pure_blind_ppo mode",
            )
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(before_critic, policy.critic.parameters())),
                "critic must update in pure_blind_ppo mode",
            )
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(before_teacher, policy.teacher_encoder.parameters())),
                "teacher_encoder must remain untouched in pure_blind_ppo mode",
            )

            # Verify standard teacher_env_ratio=0.5 concurrent mode remains intact
            obs_ts = make_obs()
            storage_ts = MoeCtsRolloutStorage(
                num_envs=num_envs,
                teacher_num_envs=4,
                num_transitions_per_env=steps,
                obs=obs_ts,
                actions_shape=[num_actions],
                device="cpu",
            )
            alg_ts = MoECTS(
                policy=policy,
                storage=storage_ts,
                num_envs=num_envs,
                num_learning_epochs=1,
                num_mini_batches=2,
                teacher_env_ratio=0.5,
                device="cpu",
            )
            self.assertFalse(alg_ts.pure_blind_ppo)
            for _ in range(steps):
                alg_ts.act(obs_ts)
                next_obs_ts = make_obs()
                alg_ts.process_env_step(next_obs_ts, torch.randn(num_envs), torch.zeros(num_envs), {})
                obs_ts = next_obs_ts
            alg_ts.compute_returns(obs_ts)
            losses_ts = alg_ts.update()
            self.assertIn("mean_latent_loss", losses_ts)
            self.assertIn("mean_load_balance_loss", losses_ts)

            # Verify Route A hybrid mode (teacher_env_ratio=0.5, student_ppo_grad=True):
            # student_moe_encoder receives DIRECT PPO gradients even with student_latent_loss_coef=0.0,
            # and with 0.25x anchor updates all 4 modules while logging mean_latent_loss & load_balance_loss.
            for lat_coef in (0.25, 0.0):
                obs_hy = make_obs()
                storage_hy = MoeCtsRolloutStorage(
                    num_envs=num_envs,
                    teacher_num_envs=4,
                    num_transitions_per_env=steps,
                    obs=obs_hy,
                    actions_shape=[num_actions],
                    device="cpu",
                )
                alg_hy = MoECTS(
                    policy=policy,
                    storage=storage_hy,
                    num_envs=num_envs,
                    num_learning_epochs=1,
                    num_mini_batches=2,
                    teacher_env_ratio=0.5,
                    student_ppo_grad=True,
                    student_latent_loss_coef=lat_coef,
                    device="cpu",
                )
                self.assertTrue(alg_hy.student_ppo_grad)
                b_stu = [p.detach().clone() for p in policy.student_moe_encoder.parameters()]
                b_tea = [p.detach().clone() for p in policy.teacher_encoder.parameters()]
                for _ in range(steps):
                    alg_hy.act(obs_hy)
                    next_obs_hy = make_obs()
                    alg_hy.process_env_step(next_obs_hy, torch.randn(num_envs), torch.zeros(num_envs), {})
                    obs_hy = next_obs_hy
                alg_hy.compute_returns(obs_hy)
                losses_hy = alg_hy.update()
                self.assertIn("mean_latent_loss", losses_hy)
                self.assertIn("mean_load_balance_loss", losses_hy)
                self.assertTrue(
                    any(not torch.equal(a, b) for a, b in zip(b_stu, policy.student_moe_encoder.parameters())),
                    f"student_moe_encoder must update via PPO when student_ppo_grad=True (lat_coef={lat_coef})",
                )
                self.assertTrue(
                    any(not torch.equal(a, b) for a, b in zip(b_tea, policy.teacher_encoder.parameters())),
                    f"teacher_encoder must keep updating in Route A hybrid mode (lat_coef={lat_coef})",
                )
        finally:
            for name in stubbed:
                sys.modules.pop(name, None)

    def test_checkpoint_normalizer_accepts_warmstart_provenance_and_rejects_foreign(self):
        from lope_rl_lab.runners import FRESH_FORMAT, HISTORY_LAYOUT, UPSTREAM_COMMIT
        from lope_rl_lab.runners.checkpoint import fresh_signature, normalize_checkpoint

        base_ckpt = {
            "compat_format": FRESH_FORMAT,
            "compat_provenance": {"initialization": "warmstart_weights_only", "robot": "lope_rs02_12dof"},
            "upstream_commit": UPSTREAM_COMMIT,
            "history_layout": HISTORY_LAYOUT,
            "timeout_bootstrap": "terminal_observation",
            "iter": 500,
            "completed_updates": 500,
            "training_contract": {"robot": "lope_rs02_12dof"},
            "environment_state": {"terrain_levels": [0]},
            "signature": fresh_signature(),
            "learning_rate": 1.0e-3,
        }
        normalized = normalize_checkpoint(base_ckpt)
        self.assertEqual(normalized["compat_provenance"]["initialization"], "warmstart_weights_only")

        bad = dict(base_ckpt)
        bad["compat_provenance"] = {"initialization": "thunder_transfer", "robot": "lope_rs02_12dof"}
        with self.assertRaises(ValueError):
            normalize_checkpoint(bad)

    def test_launcher_supports_climb_task_and_warmstart_plan(self):
        entry = ROOT / "scripts" / "rsl_rl" / "launch.py"
        urdf = EXTENSION_SOURCE / "lope_rl_lab" / "assets" / "data" / "urdf" / "lope.urdf"

        def run_plan(*args, expect_ok=True):
            res = subprocess.run(
                [sys.executable, str(entry), *args, "--urdf", str(urdf)],
                capture_output=True,
                text=True,
            )
            if expect_ok:
                self.assertEqual(res.returncode, 0, res.stderr)
                return json.loads(res.stdout)
            self.assertNotEqual(res.returncode, 0, res.stdout)
            return None

        warm = run_plan(
            "train",
            "--task", CLIMB_TASK_ID,
            "--warmstart",
            "--checkpoint", "model_17001.pt",
            "--updates", "10000",
            "--run-name", "lope-climb-balanced-70cm",
        )
        self.assertEqual(warm["task"], CLIMB_TASK_ID)
        self.assertEqual(warm["training_state"], "warmstart_weights_only_from_0")
        self.assertIn("--resume", warm["argv"])
        self.assertIn("--checkpoint", warm["argv"])

        run_plan(
            "train",
            "--task", CLIMB_TASK_ID,
            "--resume",
            "--warmstart",
            "--checkpoint", "model_17001.pt",
            "--updates", "100",
            expect_ok=False,
        )
        play = run_plan(
            "play",
            "--task", CLIMB_TASK_ID,
            "--checkpoint", "model_1000.pt",
            "--terrain", "box_ring_up",
            "--level", "36",
        )
        self.assertEqual(play["play_terrain"], "box_ring_up")
        self.assertEqual(play["play_fixed_level"], 36)
        run_plan(
            "play",
            "--task", CLIMB_TASK_ID,
            "--checkpoint", "model_1000.pt",
            "--level", "37",
            expect_ok=False,
        )


if __name__ == "__main__":
    unittest.main()
