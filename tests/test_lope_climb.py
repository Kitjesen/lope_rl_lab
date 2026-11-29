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
if str(EXTENSION_SOURCE) not in sys.path:
    sys.path.insert(0, str(EXTENSION_SOURCE))

from lope_rl_lab.tasks.climb import config as climb_config
from lope_rl_lab.tasks.climb.config import (
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_BODY_ROLL_WEIGHT,
    CLIMB_DEMOTE_HEIGHT_RATIO,
    CLIMB_ENTROPY_COEF,
    CLIMB_EXPERIMENT_NAME,
    CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT,
    CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT,
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_PROGRESS_WEIGHT,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_HEIGHT_SCAN_OFFSET_X,
    CLIMB_HIP_POS_WEIGHT,
    CLIMB_JOINT_POS_WEIGHT,
    CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N,
    CLIMB_TASK_ID,
    CLIMB_TEACHER_ENV_RATIO,
    CLIMB_TERRAIN,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_TRACK_LIN_WEIGHT,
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

    isaaclab = types.ModuleType("isaaclab")
    isaaclab_managers = types.ModuleType("isaaclab.managers")
    isaaclab_managers.ManagerTermBase = object
    isaaclab_managers.SceneEntityCfg = object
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
        from lope_rl_lab.tasks.climb.mdp.curriculums import compute_climb_level_updates
        from lope_rl_lab.tasks.climb.mdp.rewards import compute_absolute_height_progress
    finally:
        for name in installed:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return compute_climb_level_updates, compute_absolute_height_progress


class LopeClimbTests(unittest.TestCase):
    def test_balanced_config_keeps_single_gentle_progress_and_clean_posture(self):
        self.assertEqual(CLIMB_TASK_ID, "lope-climb-high-platform")
        self.assertEqual(CLIMB_EXPERIMENT_NAME, "lope_climb_high_platform")
        self.assertEqual(CLIMB_HEIGHT_RANGE_M, (0.10, 0.70))
        self.assertEqual(CLIMB_TERRAIN["num_rows"], 25)
        self.assertEqual(CLIMB_TERRAIN["num_cols"], 16)
        self.assertEqual(CLIMB_TEACHER_ENV_RATIO, 0.5)
        self.assertEqual(CLIMB_ENTROPY_COEF, 0.005)
        self.assertLessEqual(CLIMB_BAD_ORIENTATION_LIMIT_RAD, 2.0)
        self.assertGreater(CLIMB_HEIGHT_SCAN_OFFSET_X, 0.0)
        # Single gentle elevation progress strictly smaller than velocity tracking
        self.assertGreater(CLIMB_HEIGHT_PROGRESS_WEIGHT, 0.0)
        self.assertLess(CLIMB_HEIGHT_PROGRESS_WEIGHT, CLIMB_TRACK_LIN_WEIGHT * 0.5)
        self.assertAlmostEqual(CLIMB_HEIGHT_PROGRESS_REF_M, 0.50, places=6)
        self.assertAlmostEqual(CLIMB_DEMOTE_HEIGHT_RATIO, 0.25, places=6)
        # Excessive climb hacks & deadlocking stumble/symmetry terms removed
        for removed in (
            "CLIMB_RATCHET_PROGRESS_WEIGHT",
            "CLIMB_ON_PLATFORM_BONUS_WEIGHT",
            "CLIMB_FRONT_REACH_WEIGHT",
            "CLIMB_BILATERAL_SYMMETRY_WEIGHT",
            "CLIMB_FEET_STUMBLE_WEIGHT",
        ):
            self.assertFalse(hasattr(climb_config, removed), f"{removed} should be removed")
        # Core posture guardrails preserved while tactile wall contact is allowed
        self.assertLessEqual(CLIMB_BODY_ROLL_WEIGHT, -1.5)
        self.assertLessEqual(CLIMB_FLAT_OR_SUMMIT_ORIENT_WEIGHT, -0.5)
        self.assertLessEqual(CLIMB_FLAT_OR_SUMMIT_HEIGHT_WEIGHT, -5.0)
        self.assertLessEqual(CLIMB_HIP_POS_WEIGHT, -0.08)
        self.assertLess(CLIMB_JOINT_POS_WEIGHT, 0.0)
        self.assertGreaterEqual(CLIMB_LEG_UNDESIRED_CONTACT_THRESHOLD_N, 20.0)
        self.assertEqual(
            set(CLIMB_TERRAIN_MAX_COMMANDS),
            {"box_ring_up", "stepped_high_platform", "stairs_up", "flat"},
        )
        prop_sum = (
            CLIMB_TERRAIN["box_ring_up_proportion"]
            + CLIMB_TERRAIN["stepped_high_platform_proportion"]
            + CLIMB_TERRAIN["stairs_up_proportion"]
            + CLIMB_TERRAIN["flat_proportion"]
        )
        self.assertAlmostEqual(prop_sum, 1.0, places=9)

    def test_exact_watertight_climb_meshes_10_to_70cm_2p5cm_steps(self):
        build_ring, build_stepped, level_h, diff_to_row = _load_climb_terrain_helpers()
        self.assertAlmostEqual(level_h(0), 0.10, places=6)
        self.assertAlmostEqual(level_h(1), 0.125, places=6)
        self.assertAlmostEqual(level_h(12), 0.40, places=6)
        self.assertAlmostEqual(level_h(24), 0.70, places=6)
        for row in range(25):
            self.assertEqual(diff_to_row(row / 25.0), row)
            self.assertEqual(diff_to_row((row + 0.5) / 25.0), row)
            if row > 0:
                self.assertAlmostEqual(level_h(row) - level_h(row - 1), 0.025, places=6)
        self.assertEqual(diff_to_row(1.0), 24)

        for h in (0.15, 0.45, 0.70):
            mesh, origin = build_ring(size=(9.0, 9.0), platform_width=3.8, wall_height=h)
            self.assertTrue(np.isfinite(mesh.vertices).all())
            self.assertAlmostEqual(origin[2], 0.0, places=9)
            z_vals = np.unique(np.round(mesh.vertices[:, 2], 6))
            self.assertAlmostEqual(float(z_vals[-1]), h, places=6)
            self.assertIn(0.0, z_vals.tolist())

            smesh, sorigin = build_stepped(
                size=(9.0, 9.0), platform_width=3.6, total_height=h, mid_tread_width=0.70
            )
            self.assertTrue(np.isfinite(smesh.vertices).all())
            self.assertAlmostEqual(sorigin[2], 0.0, places=9)
            sz_vals = np.unique(np.round(smesh.vertices[:, 2], 6))
            self.assertAlmostEqual(float(sz_vals[-1]), h, places=6)
            self.assertTrue(any(abs(v - 0.5 * h) < 1e-5 for v in sz_vals))

    def test_climb_elevation_curriculum_rules(self):
        import torch

        compute_updates, abs_progress = _load_compute_climb_level_updates()
        # With demote_ratio=0.25 on H=0.70 (threshold=0.175):
        # 0: 0.62 >= 0.595 -> UP; 1: 0.25 (36% H) -> STAY; 2: 0.14 (20% H) -> DOWN; 3: flip -> DOWN
        max_z = np.array([0.62, 0.25, 0.14, 0.65, 0.05, 0.02])
        target_h = np.array([0.70, 0.70, 0.70, 0.70, 0.70, 0.0])
        is_climb = np.array([True, True, True, True, True, False])
        terminated = np.array([False, False, False, True, False, False])
        max_dist = np.array([2.5, 2.0, 1.0, 2.8, 0.1, 5.0])
        prog_dist = np.array([3.0, 2.5, 1.0, 3.0, 0.0, 10.0])
        cmd_dist = np.array([8.0, 8.0, 8.0, 8.0, 0.0, 12.0])
        up, down = compute_updates(
            max_z_gain=max_z,
            target_height=target_h,
            is_climb_tile=is_climb,
            terminated=terminated,
            maximum_distance=max_dist,
            terrain_length=8.0,
            projected_move_distance=prog_dist,
            commanded_move_distance=cmd_dist,
        )
        self.assertEqual(up.tolist(), [True, False, False, False, False, True])
        self.assertEqual(down.tolist(), [False, False, True, True, False, False])

        # Absolute height progress: taller platforms score strictly higher; overshoot capped at H
        dz = torch.tensor([0.35, 0.55, 0.65, 0.90, 0.50], dtype=torch.float32)
        th = torch.tensor([0.35, 0.35, 0.65, 0.65, 0.00], dtype=torch.float32)
        ic = torch.tensor([True, True, True, True, False], dtype=torch.bool)
        ur = torch.tensor([True, True, True, True, True], dtype=torch.bool)
        scores = abs_progress(dz, th, ic, ur)
        self.assertAlmostEqual(float(scores[0]), 0.70, places=5)
        self.assertAlmostEqual(float(scores[1]), 0.70, places=5)  # overshoot capped at 0.35 m
        self.assertAlmostEqual(float(scores[2]), 1.30, places=5)  # 65 cm > 35 cm
        self.assertAlmostEqual(float(scores[3]), 1.30, places=5)  # overshoot capped at 0.65 m
        self.assertAlmostEqual(float(scores[4]), 0.00, places=5)  # non-climb tile -> 0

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
            "--level", "24",
        )
        self.assertEqual(play["play_terrain"], "box_ring_up")
        self.assertEqual(play["play_fixed_level"], 24)
        run_plan(
            "play",
            "--task", CLIMB_TASK_ID,
            "--checkpoint", "model_1000.pt",
            "--level", "25",
            expect_ok=False,
        )


if __name__ == "__main__":
    unittest.main()
