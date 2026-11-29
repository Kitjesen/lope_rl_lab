"""Static & geometry checks for Lope blind high-platform climbing (15 cm -> 85 cm)."""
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

from lope_rl_lab.tasks.climb.config import (
    CLIMB_BAD_ORIENTATION_LIMIT_RAD,
    CLIMB_DEMOTE_HEIGHT_RATIO,
    CLIMB_EXPERIMENT_NAME,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_HEIGHT_SCAN_OFFSET_X,
    CLIMB_PROMOTE_HEIGHT_RATIO,
    CLIMB_TASK_ID,
    CLIMB_TEACHER_ENV_RATIO,
    CLIMB_TERRAIN,
    CLIMB_TERRAIN_MAX_COMMANDS,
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
        if name == "torch" or name.startswith(("go2_rl_lab", "isaaclab"))
    }
    torch_mod = types.ModuleType("torch")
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
        "torch": torch_mod,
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
    finally:
        for name in installed:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return compute_climb_level_updates


class LopeClimbTests(unittest.TestCase):
    def test_climb_config_reaches_85cm_and_keeps_blind_contract(self):
        self.assertEqual(CLIMB_TASK_ID, "lope-climb-high-platform")
        self.assertEqual(CLIMB_EXPERIMENT_NAME, "lope_climb_high_platform")
        self.assertEqual(CLIMB_HEIGHT_RANGE_M, (0.10, 0.85))
        self.assertGreaterEqual(CLIMB_HEIGHT_RANGE_M[1], 0.80)
        self.assertEqual(CLIMB_TERRAIN["num_rows"], 26)
        self.assertEqual(CLIMB_TERRAIN["num_cols"], 16)
        self.assertEqual(CLIMB_TEACHER_ENV_RATIO, 0.5)
        self.assertGreaterEqual(CLIMB_BAD_ORIENTATION_LIMIT_RAD, 2.4)
        self.assertGreater(CLIMB_HEIGHT_SCAN_OFFSET_X, 0.0)
        self.assertEqual(
            set(CLIMB_TERRAIN_MAX_COMMANDS),
            {"box_ring_up", "stepped_high_platform", "flat"},
        )
        prop_sum = (
            CLIMB_TERRAIN["box_ring_up_proportion"]
            + CLIMB_TERRAIN["stepped_high_platform_proportion"]
            + CLIMB_TERRAIN["flat_proportion"]
        )
        self.assertAlmostEqual(prop_sum, 1.0, places=9)

    def test_exact_watertight_climb_meshes_up_to_85cm(self):
        build_ring, build_stepped, level_h, diff_to_row = _load_climb_terrain_helpers()
        self.assertAlmostEqual(level_h(0), 0.10, places=6)
        self.assertAlmostEqual(level_h(1), 0.13, places=6)
        self.assertAlmostEqual(level_h(10), 0.40, places=6)
        self.assertAlmostEqual(level_h(25), 0.85, places=6)
        for row in range(26):
            self.assertEqual(diff_to_row(row / 26.0), row)
            self.assertEqual(diff_to_row((row + 0.5) / 26.0), row)
            if row > 0:
                self.assertAlmostEqual(level_h(row) - level_h(row - 1), 0.03, places=6)
        self.assertEqual(diff_to_row(1.0), 25)

        for h in (0.15, 0.45, 0.80, 0.85):
            mesh, origin = build_ring(size=(9.0, 9.0), platform_width=3.8, wall_height=h)
            self.assertTrue(np.isfinite(mesh.vertices).all())
            self.assertAlmostEqual(origin[0], 4.5, places=9)
            self.assertAlmostEqual(origin[1], 4.5, places=9)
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
        compute_updates = _load_compute_climb_level_updates()
        # 0: climb tile reached 90% H cleanly -> UP
        # 1: climb tile reached 60% H cleanly -> STAY
        # 2: climb tile stuck at 20% H while moving -> DOWN
        # 3: climb tile reached 95% H but flipped -> DOWN
        # 4: climb tile zero command stand -> STAY
        # 5: flat tile walked > 4.5 m cleanly -> UP
        max_z = np.array([0.72, 0.48, 0.16, 0.76, 0.05, 0.02])
        target_h = np.array([0.80, 0.80, 0.80, 0.80, 0.80, 0.0])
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
            "--checkpoint", "model_14501.pt",
            "--updates", "10000",
            "--run-name", "lope-climb-85cm",
        )
        self.assertEqual(warm["task"], CLIMB_TASK_ID)
        self.assertEqual(warm["training_state"], "warmstart_weights_only_from_0")
        self.assertIn("--resume", warm["argv"])
        self.assertIn("--checkpoint", warm["argv"])

        # Cannot pass both --resume and --warmstart
        run_plan(
            "train",
            "--task", CLIMB_TASK_ID,
            "--resume",
            "--warmstart",
            "--checkpoint", "model_14501.pt",
            "--updates", "100",
            expect_ok=False,
        )
        # Play supports new climb terrain names and 0..25 fine-grained rows
        play = run_plan(
            "play",
            "--task", CLIMB_TASK_ID,
            "--checkpoint", "model_1000.pt",
            "--terrain", "box_ring_up",
            "--level", "25",
        )
        self.assertEqual(play["play_terrain"], "box_ring_up")
        self.assertEqual(play["play_fixed_level"], 25)
        run_plan(
            "play",
            "--task", CLIMB_TASK_ID,
            "--checkpoint", "model_1000.pt",
            "--level", "26",
            expect_ok=False,
        )


if __name__ == "__main__":
    unittest.main()
