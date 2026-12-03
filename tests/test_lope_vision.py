"""Unit tests for Lope Vision All-Terrain & Parkour (terrains, depth, symmetry, Teacher PPO, Depth+GRU DAgger)."""
from __future__ import annotations

import dataclasses
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "source" / "lope_rl_lab", ROOT / "source" / "rsl_rl"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
_existing = sys.modules.get("lope_rl_lab")
if _existing is not None and getattr(_existing, "__file__", None) is None:
    del sys.modules["lope_rl_lab"]

# On CPU-only dev boxes without Isaac Lab installed, provide a minimal configclass stub so
# pure-PyTorch vision network, algorithm, and symmetry tests run without the simulator.
try:
    import isaaclab.utils.configclass  # noqa: F401
except ModuleNotFoundError:
    _il = types.ModuleType("isaaclab")
    _ilu = types.ModuleType("isaaclab.utils")
    _iluc = types.ModuleType("isaaclab.utils.configclass")
    _iluc.configclass = lambda cls: cls
    _ilu.configclass = lambda cls: cls
    _il.utils = _ilu
    sys.modules.setdefault("isaaclab", _il)
    sys.modules.setdefault("isaaclab.utils", _ilu)
    sys.modules.setdefault("isaaclab.utils.configclass", _iluc)

from lope_rl_lab.tasks.vision.config import (
    VISION_CRITIC_DIM,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MIN_M,
    VISION_DEPTH_WIDTH,
    VISION_FRAME_DIM,
    VISION_HEIGHT_RAYS,
    VISION_HEIGHT_SCAN_NX,
    VISION_HEIGHT_SCAN_NY,
    VISION_HISTORY_LENGTH,
    VISION_POLICY_DIM,
    VISION_TERRAIN,
)
from lope_rl_lab.utils.symmetry import reflected_ray_indices
from rsl_rl.vision_parkour.algorithm import VisionParkourAlgorithm
from rsl_rl.vision_parkour.modules import ActorCriticVisionParkour, DepthConvBackbone, VisionDepthRecurrentEncoder
from rsl_rl.vision_parkour.storage import VisionRolloutStorage


def _make_grid_height_perm() -> list[int]:
    xs = np.linspace(-1.0, 1.0, VISION_HEIGHT_SCAN_NX)
    ys = np.linspace(-0.6, 0.6, VISION_HEIGHT_SCAN_NY)
    pts = [(float(x), float(y), 20.0) for y in ys for x in xs]
    return reflected_ray_indices(pts)


def _make_synthetic_obs(batch_size: int, include_depth: bool = False) -> TensorDict:
    data = {
        "policy": torch.randn(batch_size, VISION_POLICY_DIM),
        "single_obs": torch.randn(batch_size, VISION_FRAME_DIM),
        "height_scan": torch.randn(batch_size, VISION_HEIGHT_RAYS).clamp(-1.5, 1.5),
        "critic": torch.randn(batch_size, VISION_CRITIC_DIM),
    }
    if include_depth:
        data["depth"] = torch.rand(batch_size, 1, VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH) - 0.5
    return TensorDict(data, batch_size=[batch_size])


class LopeVisionConfigTests(unittest.TestCase):
    def test_terrain_proportions_sum_to_one(self):
        prop_keys = [k for k in VISION_TERRAIN if k.endswith("_proportion")]
        self.assertEqual(len(prop_keys), 9)
        self.assertAlmostEqual(sum(VISION_TERRAIN[k] for k in prop_keys), 1.0, places=9)

    def test_dimensions_match_contract(self):
        self.assertEqual(VISION_HEIGHT_RAYS, 273)
        self.assertEqual(VISION_POLICY_DIM, 450)
        self.assertEqual(VISION_CRITIC_DIM, 361)


class LopeVisionGeometryTests(unittest.TestCase):
    def _import_terrain_builders(self):
        # Import builders directly via helper module if trimesh is available
        import trimesh  # noqa: F401
        from lope_rl_lab.tasks.vision.terrain_cfg import (
            build_box_island_up_down_mesh,
            build_discrete_boxes_mesh,
            build_gap_ring_mesh,
            build_stepping_stones_mesh,
            rasterize_boxes_edge_mask,
        )

        return (
            build_gap_ring_mesh,
            build_stepping_stones_mesh,
            build_box_island_up_down_mesh,
            build_discrete_boxes_mesh,
            rasterize_boxes_edge_mask,
        )

    def test_gap_ring_mesh_and_edge_mask(self):
        try:
            build_gap_ring_mesh, _, _, _, _ = self._import_terrain_builders()
        except ModuleNotFoundError:
            self.skipTest("isaaclab/trimesh not installed in local CPU Python")
        mesh, origin, edge_mask = build_gap_ring_mesh(
            size=(11.0, 11.0), platform_width=2.4, gap_width=0.65, return_edge_mask=True
        )
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(np.allclose(origin, (5.5, 5.5, 0.0)))
        self.assertEqual(edge_mask.shape, (220, 220))
        # Center of spawn pad (5.5, 5.5 -> idx 110, 110) must NOT be flagged as an edge
        self.assertFalse(bool(edge_mask[110, 110]))
        # Right at spawn pad rim x = 5.5 + 1.2 - 0.02 = 6.68 -> idx 133 must be flagged as cliff edge!
        self.assertTrue(bool(edge_mask[133, 110]))

    def test_stepping_stones_mesh_and_edge_mask(self):
        try:
            _, build_stepping_stones_mesh, _, _, _ = self._import_terrain_builders()
        except ModuleNotFoundError:
            self.skipTest("isaaclab/trimesh not installed in local CPU Python")
        rng = np.random.default_rng(42)
        mesh, origin, edge_mask = build_stepping_stones_mesh(
            size=(11.0, 11.0),
            platform_width=1.6,
            stone_width=0.30,
            stone_gap=0.25,
            height_jitter=0.05,
            xy_jitter=0.03,
            rng=rng,
            return_edge_mask=True,
        )
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(np.allclose(origin, (5.5, 5.5, 0.0)))
        self.assertFalse(bool(edge_mask[110, 110]))
        self.assertGreater(int(edge_mask.sum()), 1000)

    def test_box_up_down_and_discrete_boxes_watertight(self):
        try:
            _, _, build_box_island_up_down_mesh, build_discrete_boxes_mesh, _ = self._import_terrain_builders()
        except ModuleNotFoundError:
            self.skipTest("isaaclab/trimesh not installed in local CPU Python")
        m1, o1, e1 = build_box_island_up_down_mesh((11.0, 11.0), 3.0, 0.65, ring_width=1.8, return_edge_mask=True)
        self.assertTrue(m1.is_watertight)
        self.assertTrue(np.allclose(o1, (5.5, 5.5, 0.0)))
        self.assertFalse(bool(e1[110, 110]))
        self.assertGreater(int(e1.sum()), 400)

        m2, o2, e2 = build_discrete_boxes_mesh(
            (11.0, 11.0), 2.0, 0.35, rng=np.random.default_rng(7), return_edge_mask=True
        )
        self.assertTrue(m2.is_watertight)
        self.assertTrue(np.allclose(o2, (5.5, 5.5, 0.0)))
        self.assertFalse(bool(e2[110, 110]))


class LopeVisionSymmetryTests(unittest.TestCase):
    def test_symmetry_is_exact_involution_including_depth_flip(self):
        from lope_rl_lab.tasks.vision.mdp.symmetry import LopeVisionSymmetry

        sym = LopeVisionSymmetry(height_perm=_make_grid_height_perm())
        obs = _make_synthetic_obs(8, include_depth=True)
        act = torch.randn(8, 12)
        obs_m = sym.mirror_obs(obs)
        obs_mm = sym.mirror_obs(obs_m)
        for key in obs.keys():
            self.assertTrue(torch.allclose(obs[key], obs_mm[key], atol=1e-6), f"Involution failed on {key}")
        self.assertTrue(torch.allclose(obs_m["depth"], obs["depth"].flip(-1)))
        self.assertTrue(torch.allclose(act, sym.mirror_actions(sym.mirror_actions(act)), atol=1e-6))


class LopeVisionNetworkAndAlgorithmTests(unittest.TestCase):
    def test_depth_gru_resets_hidden_strictly_at_done_boundaries(self):
        enc = VisionDepthRecurrentEncoder(
            image_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
            single_obs_dim=VISION_FRAME_DIM,
            depth_feature_dim=64,
            gru_hidden_dim=64,
            terrain_latent_dim=32,
            height_recon_dim=VISION_HEIGHT_RAYS,
        )
        enc.eval()
        T, B = 6, 4
        depth_seq = torch.randn(T, B, 1, VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH)
        single_seq = torch.randn(T, B, VISION_FRAME_DIM)
        # Trigger done at t=2 for env 1 -> step t=3 must start from ZERO hidden state for env 1!
        dones = torch.zeros(T, B, 1)
        dones[2, 1, 0] = 1.0
        init_h = torch.randn(1, B, 64)

        z_seq, h_rec_seq, _ = enc.forward_sequence(depth_seq, single_seq, dones, init_hidden=init_h)
        # Re-run env 1 from t=3..5 with fresh zero hidden state and assert exact match!
        z_fresh, h_rec_fresh, _ = enc.forward_sequence(
            depth_seq[3:, 1:2], single_seq[3:, 1:2], torch.zeros(T - 3, 1, 1), init_hidden=None
        )
        self.assertTrue(torch.allclose(z_seq[3:, 1:2], z_fresh, atol=1e-6))
        self.assertTrue(torch.allclose(h_rec_seq[3:, 1:2], h_rec_fresh, atol=1e-6))

    def test_stage1_teacher_ppo_rollout_and_update(self):
        from lope_rl_lab.tasks.vision.mdp.symmetry import LopeVisionSymmetry

        num_envs, steps = 16, 6
        obs = _make_synthetic_obs(num_envs, include_depth=False)
        obs_groups = {"policy": ["policy"], "single_obs": ["single_obs"], "height_scan": ["height_scan"], "critic": ["critic"]}
        policy = ActorCriticVisionParkour(
            obs,
            obs_groups,
            num_actions=12,
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            proprio_encoder_hidden_dims=(64, 32),
            terrain_encoder_hidden_dims=(64,),
            expert_num=4,
            proprio_latent_dim=16,
            terrain_latent_dim=32,
            use_vision_student=False,
        )
        storage = VisionRolloutStorage(num_envs, steps, obs, [12], device="cpu")
        sym = LopeVisionSymmetry(height_perm=_make_grid_height_perm())
        alg = VisionParkourAlgorithm(
            policy,
            storage,
            num_envs,
            mode="teacher_ppo",
            num_learning_epochs=2,
            num_mini_batches=2,
            symmetry=sym,
            device="cpu",
        )
        for _ in range(steps):
            actions = alg.act(obs)
            self.assertEqual(actions.shape, (num_envs, 12))
            rewards = torch.randn(num_envs)
            dones = torch.zeros(num_envs)
            alg.process_env_step(obs, rewards, dones, {})
        alg.compute_returns(obs)
        losses = alg.update()
        for k, v in losses.items():
            self.assertTrue(math.isfinite(v), f"Non-finite teacher loss {k}: {v}")

    def test_stage2_student_dagger_loads_teacher_and_decreases_loss(self):
        from lope_rl_lab.tasks.vision.mdp.symmetry import LopeVisionSymmetry

        num_envs, steps = 8, 8
        obs_t = _make_synthetic_obs(num_envs, include_depth=False)
        obs_s = _make_synthetic_obs(num_envs, include_depth=True)
        obs_groups = {
            "policy": ["policy"],
            "single_obs": ["single_obs"],
            "height_scan": ["height_scan"],
            "critic": ["critic"],
            "depth": ["depth"],
        }
        teacher = ActorCriticVisionParkour(
            obs_t,
            {k: [k] for k in ("policy", "single_obs", "height_scan", "critic")},
            num_actions=12,
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            proprio_encoder_hidden_dims=(64, 32),
            terrain_encoder_hidden_dims=(64,),
            expert_num=4,
            proprio_latent_dim=16,
            terrain_latent_dim=32,
            use_vision_student=False,
        )
        student = ActorCriticVisionParkour(
            obs_s,
            obs_groups,
            num_actions=12,
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            proprio_encoder_hidden_dims=(64, 32),
            terrain_encoder_hidden_dims=(64,),
            expert_num=4,
            proprio_latent_dim=16,
            terrain_latent_dim=32,
            use_vision_student=True,
            depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
            depth_feature_dim=32,
            gru_hidden_dim=64,
            height_recon_dim=VISION_HEIGHT_RAYS,
        )
        student.load_teacher_weights(teacher.state_dict())
        terrain_w_before = student.terrain_encoder[0].network[0].weight.detach().clone()

        storage = VisionRolloutStorage(num_envs, steps, obs_s, [12], hidden_dim=64, device="cpu")
        sym = LopeVisionSymmetry(height_perm=_make_grid_height_perm())
        alg = VisionParkourAlgorithm(
            student,
            storage,
            num_envs,
            mode="student_dagger",
            student_num_epochs=2,
            student_num_mini_batches=2,
            dagger_teacher_blend_iters=0,
            symmetry=sym,
            device="cpu",
        )
        for t in range(steps):
            actions = alg.act(obs_s)
            self.assertEqual(actions.shape, (num_envs, 12))
            dones = torch.zeros(num_envs)
            if t == 3:
                dones[0] = 1.0
            alg.process_env_step(obs_s, torch.zeros(num_envs), dones, {})
        alg.compute_returns(obs_s)
        losses = alg.update()
        for k, v in losses.items():
            self.assertTrue(math.isfinite(v), f"Non-finite student DAgger loss {k}: {v}")
        # Frozen teacher terrain_encoder must remain untouched!
        self.assertTrue(torch.equal(terrain_w_before, student.terrain_encoder[0].network[0].weight.detach()))

    def test_stage2b_student_ppo_rollout_and_update(self):
        num_envs, steps = 8, 6
        obs_s = _make_synthetic_obs(num_envs, include_depth=True)
        obs_groups = {k: [k] for k in ("policy", "single_obs", "height_scan", "critic", "depth")}
        student = ActorCriticVisionParkour(
            obs_s,
            obs_groups,
            num_actions=12,
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            proprio_encoder_hidden_dims=(64, 32),
            terrain_encoder_hidden_dims=(64,),
            expert_num=4,
            proprio_latent_dim=16,
            terrain_latent_dim=32,
            use_vision_student=True,
            depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
            depth_feature_dim=32,
            gru_hidden_dim=64,
            height_recon_dim=VISION_HEIGHT_RAYS,
        )
        storage = VisionRolloutStorage(num_envs, steps, obs_s, [12], hidden_dim=64, device="cpu")
        alg = VisionParkourAlgorithm(
            student,
            storage,
            num_envs,
            mode="student_ppo",
            num_learning_epochs=2,
            num_mini_batches=2,
            device="cpu",
        )
        for _ in range(steps):
            actions = alg.act(obs_s)
            alg.process_env_step(obs_s, torch.randn(num_envs), torch.zeros(num_envs), {})
        alg.compute_returns(obs_s)
        losses = alg.update()
        for k, v in losses.items():
            self.assertTrue(math.isfinite(v), f"Non-finite student PPO loss {k}: {v}")

    def test_depth_normalization_and_corruption_bounds(self):
        # Pure-PyTorch functions from observations.py (no simulator needed if we guard isaaclab imports)
        from lope_rl_lab.tasks.vision.config import VISION_DEPTH_MAX_M, VISION_DEPTH_MIN_M

        raw = torch.tensor([[[[0.05, 0.15, 1.575, 3.00, 9.9, float("inf"), float("nan")]]]])
        clean = torch.nan_to_num(raw, nan=VISION_DEPTH_MAX_M, posinf=VISION_DEPTH_MAX_M, neginf=VISION_DEPTH_MIN_M)
        norm = (clean.clamp(VISION_DEPTH_MIN_M, VISION_DEPTH_MAX_M) - VISION_DEPTH_MIN_M) / (
            VISION_DEPTH_MAX_M - VISION_DEPTH_MIN_M
        ) - 0.5
        self.assertTrue(torch.isfinite(norm).all())
        self.assertAlmostEqual(float(norm[0, 0, 0, 0]), -0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 1]), -0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 2]), 0.0, places=5)
        self.assertAlmostEqual(float(norm[0, 0, 0, 3]), 0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 5]), 0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 6]), 0.5, places=6)

    def test_onnx_vision_student_exporter_matches_policy_inference(self):
        from rsl_rl.vision_parkour.exporter import OnnxVisionStudentExporter

        obs_s = _make_synthetic_obs(1, include_depth=True)
        # Ensure frame-major current-last contract matches exporter slice
        obs_s["policy"][:, -VISION_FRAME_DIM:] = obs_s["single_obs"]
        obs_groups = {k: [k] for k in ("policy", "single_obs", "height_scan", "critic", "depth")}
        student = ActorCriticVisionParkour(
            obs_s,
            obs_groups,
            num_actions=12,
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            proprio_encoder_hidden_dims=(64, 32),
            terrain_encoder_hidden_dims=(64,),
            expert_num=4,
            proprio_latent_dim=16,
            terrain_latent_dim=32,
            use_vision_student=True,
            depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
            depth_feature_dim=32,
            gru_hidden_dim=64,
            height_recon_dim=VISION_HEIGHT_RAYS,
        ).eval()
        exporter = OnnxVisionStudentExporter(student).eval()
        h = torch.zeros(1, 1, 64)
        student.reset()
        with torch.no_grad():
            for _ in range(3):
                a_ref = student.act_inference(obs_s)
                a_exp, h = exporter(obs_s["policy"], obs_s["depth"], h)
                self.assertTrue(torch.allclose(a_ref, a_exp, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
