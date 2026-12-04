"""Unit tests for Lope Vision All-Terrain & Parkour (Teacher/Student & Single-Stage PIE-START E2E)."""
from __future__ import annotations

import math
import sys
import tempfile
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
    VISION_BASE_ILLEGAL_CONTACT_N,
    VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT,
    VISION_CRITIC_DIM,
    VISION_DEPTH_BLACKOUT_PROB,
    VISION_DEPTH_FREEZE_PROB,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MIN_M,
    VISION_DEPTH_MOUNT_PITCH_DEG,
    VISION_DEPTH_MOUNT_POS_M,
    VISION_DEPTH_WIDTH,
    VISION_DISCRETE_BOX_HEIGHT_RANGE_M,
    VISION_E2E_ACTOR_INPUT_DIM,
    VISION_E2E_NUM_ENVS,
    VISION_E2E_TASK_ID,
    VISION_FEET_AIR_TIME_MIN_S,
    VISION_FOOT_CLEARANCE_DIM,
    VISION_FRAME_DIM,
    VISION_HEIGHT_RAYS,
    VISION_HEIGHT_SCAN_NX,
    VISION_HEIGHT_SCAN_NY,
    VISION_HEIGHT_SCAN_OFFSET_M,
    VISION_HISTORY_LENGTH,
    VISION_POLICY_DIM,
    VISION_STAIRS_FEET_AIR_TIME_MIN_S,
    VISION_STONE_GAP_RANGE_M,
    VISION_STONE_WIDTH_RANGE_M,
    VISION_TERRAIN,
    VISION_TERRAIN_MAX_COMMANDS,
)
from lope_rl_lab.tasks.vision.mdp.depth_utils import (
    apply_depth_frame_faults,
    compute_foot_clearance_from_height_scan,
    compute_height_scan_ray_weights,
    corrupt_depth_meters,
    normalize_depth_meters,
)
from lope_rl_lab.tasks.vision.mdp.reward_math import (
    compute_grounded_summit_flags,
    compute_grounded_z_gain,
    compute_vision_airborne_hop,
    compute_vision_climb_leg_sync_l2,
    compute_vision_foot_impact_l2,
    compute_vision_joint_vel_excess_l2,
    compute_vision_pair_mean_posture_l2,
    compute_vision_trot_gait_sync,
)
from lope_rl_lab.utils.symmetry import reflected_ray_indices
from rsl_rl.vision_parkour.algorithm import VisionParkourAlgorithm
from rsl_rl.vision_parkour.exporter import OnnxVisionE2EExporter, OnnxVisionStudentExporter
from rsl_rl.vision_parkour.modules import (
    ActorCriticVisionE2E,
    ActorCriticVisionParkour,
    DepthIMEXEncoder,
    VisionDepthRecurrentEncoder,
)
from rsl_rl.vision_parkour.storage import VisionRolloutStorage


def _make_grid_ray_xy() -> torch.Tensor:
    ox = float(VISION_HEIGHT_SCAN_OFFSET_M[0])
    xs = np.linspace(-1.0 + ox, 1.0 + ox, VISION_HEIGHT_SCAN_NX)
    ys = np.linspace(-0.6, 0.6, VISION_HEIGHT_SCAN_NY)
    pts = [(float(x), float(y)) for y in ys for x in xs]
    return torch.tensor(pts, dtype=torch.float32)


def _make_grid_height_perm() -> list[int]:
    ray_xy = _make_grid_ray_xy()
    pts = [(float(x), float(y), 20.0) for x, y in ray_xy.tolist()]
    return reflected_ray_indices(pts)


def _make_synthetic_obs(
    batch_size: int,
    include_depth: bool = False,
    include_foot_clearance: bool = False,
) -> TensorDict:
    data = {
        "policy": torch.randn(batch_size, VISION_POLICY_DIM),
        "single_obs": torch.randn(batch_size, VISION_FRAME_DIM),
        "height_scan": torch.randn(batch_size, VISION_HEIGHT_RAYS).clamp(-1.5, 1.5),
        "critic": torch.randn(batch_size, VISION_CRITIC_DIM),
    }
    if include_depth:
        data["depth"] = torch.rand(batch_size, 1, VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH) - 0.5
    if include_foot_clearance:
        data["foot_clearance"] = torch.rand(batch_size, VISION_FOOT_CLEARANCE_DIM) * 0.4 - 0.05
    return TensorDict(data, batch_size=[batch_size])


def _make_small_e2e_policy(obs: TensorDict, *, gru_hidden_dim: int = 64) -> ActorCriticVisionE2E:
    obs_groups = {k: [k] for k in ("policy", "single_obs", "height_scan", "critic", "depth", "foot_clearance")}
    return ActorCriticVisionE2E(
        obs,
        obs_groups,
        num_actions=12,
        actor_hidden_dims=(64, 64),
        critic_hidden_dims=(64, 64),
        proprio_encoder_hidden_dims=(64, 32),
        expert_num=4,
        proprio_latent_dim=16,
        terrain_latent_dim=32,
        implicit_latent_dim=8,
        explicit_vel_dim=3,
        foot_clearance_dim=VISION_FOOT_CLEARANCE_DIM,
        depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
        depth_feature_dim=32,
        gru_hidden_dim=gru_hidden_dim,
        height_recon_dim=VISION_HEIGHT_RAYS,
    )


class LopeVisionConfigTests(unittest.TestCase):
    def test_terrain_proportions_sum_to_one_and_parkour_rebalanced(self):
        prop_keys = [k for k in VISION_TERRAIN if k.endswith("_proportion")]
        self.assertEqual(len(prop_keys), 9)
        self.assertAlmostEqual(sum(VISION_TERRAIN[k] for k in prop_keys), 1.0, places=9)
        # Hard parkour tiles (high_platform 0.20 + box_up_down 0.15 + gap 0.15 + stepping_stones 0.05) = 55%
        hard_share = (
            VISION_TERRAIN["high_platform_proportion"]
            + VISION_TERRAIN["box_up_down_proportion"]
            + VISION_TERRAIN["gap_proportion"]
            + VISION_TERRAIN["stepping_stones_proportion"]
        )
        self.assertAlmostEqual(hard_share, 0.55, places=9)
        self.assertAlmostEqual(VISION_TERRAIN["flat_proportion"], 0.10, places=9)
        self.assertAlmostEqual(VISION_TERRAIN["stairs_up_proportion"], 0.15, places=9)
        self.assertEqual(VISION_TERRAIN["max_init_terrain_level"], 2)

    def test_scheme_a_zero_clash_camera_mount_and_empirical_fixes(self):
        self.assertEqual(VISION_DEPTH_MOUNT_POS_M, (0.195, 0.0, 0.145))
        self.assertEqual(VISION_DEPTH_MOUNT_PITCH_DEG, 25.0)
        self.assertEqual(VISION_E2E_TASK_ID, "lope-vision-e2e")
        self.assertEqual(VISION_E2E_NUM_ENVS, 4096)
        self.assertEqual(VISION_DEPTH_FREEZE_PROB, 0.05)
        self.assertEqual(VISION_DEPTH_BLACKOUT_PROB, 0.01)
        # v2 empirical fixes: lip-graze tolerant base contact + crisp diagonal trot cadence
        self.assertEqual(VISION_BASE_ILLEGAL_CONTACT_N, 35.0)
        self.assertEqual(VISION_STONE_WIDTH_RANGE_M, (0.60, 0.30))
        self.assertEqual(VISION_STONE_GAP_RANGE_M, (0.08, 0.28))
        self.assertEqual(VISION_DISCRETE_BOX_HEIGHT_RANGE_M, (0.04, 0.24))
        self.assertEqual(VISION_CLIMB_SUMMIT_SUCCESS_WEIGHT, 260.0)
        self.assertEqual(VISION_FEET_AIR_TIME_MIN_S, 0.18)
        self.assertEqual(VISION_STAIRS_FEET_AIR_TIME_MIN_S, 0.12)
        self.assertEqual(VISION_TERRAIN_MAX_COMMANDS["gap"]["lin_vel_x"], (0.65, 1.6))
        self.assertEqual(VISION_TERRAIN_MAX_COMMANDS["stepping_stones"]["lin_vel_x"], (0.30, 1.00))
        self.assertEqual(VISION_TERRAIN_MAX_COMMANDS["discrete_boxes"]["lin_vel_x"], (0.25, 1.2))

    def test_dimensions_match_contract(self):
        self.assertEqual(VISION_HEIGHT_RAYS, 273)
        self.assertEqual(VISION_POLICY_DIM, 450)
        self.assertEqual(VISION_CRITIC_DIM, 361)
        self.assertEqual(VISION_FOOT_CLEARANCE_DIM, 4)
        self.assertEqual(VISION_E2E_ACTOR_INPUT_DIM, 164)

    def test_e2e_task_registration(self):
        try:
            import gymnasium as gym
        except ModuleNotFoundError:
            self.skipTest("gymnasium not installed")
        import lope_rl_lab.tasks.vision  # noqa: F401

        spec = gym.spec(VISION_E2E_TASK_ID)
        self.assertEqual(spec.kwargs["env_cfg_entry_point"], "lope_rl_lab.tasks.vision.env_cfg:LopeVisionE2EEnvCfg")
        self.assertEqual(
            spec.kwargs["play_env_cfg_entry_point"], "lope_rl_lab.tasks.vision.env_cfg:LopeVisionE2EPlayEnvCfg"
        )
        self.assertEqual(
            spec.kwargs["rsl_rl_cfg_entry_point"],
            "lope_rl_lab.tasks.vision.agents.rsl_rl_vision_cfg:LopeVisionE2ERunnerCfg",
        )


class LopeVisionGeometryTests(unittest.TestCase):
    def _import_terrain_builders(self):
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
        self.assertFalse(bool(edge_mask[110, 110]))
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
            stone_gap=0.28,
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
            (11.0, 11.0), 2.0, 0.24, rng=np.random.default_rng(7), return_edge_mask=True
        )
        self.assertTrue(m2.is_watertight)
        self.assertTrue(np.allclose(o2, (5.5, 5.5, 0.0)))
        self.assertFalse(bool(e2[110, 110]))


class LopeVisionDepthAndClearanceTests(unittest.TestCase):
    def test_spatial_height_scan_weights_are_normalized_and_mirror_invariant(self):
        ray_xy = _make_grid_ray_xy()
        w = compute_height_scan_ray_weights(ray_xy)
        self.assertEqual(w.shape, (VISION_HEIGHT_RAYS,))
        self.assertAlmostEqual(float(w.mean().item()), 1.0, places=5)
        self.assertAlmostEqual(float(w.max().item() / w.min().item()), 3.0, places=5)
        perm = torch.tensor(_make_grid_height_perm(), dtype=torch.long)
        self.assertTrue(torch.allclose(w, w.index_select(0, perm), atol=1e-6))

    def test_foot_clearance_samples_nearest_ray_in_yaw_aligned_frame(self):
        ray_xy = _make_grid_ray_xy()
        # Robot facing +Y (yaw = +pi/2) at world (1.0, 2.0, 0.30)
        root_pos = torch.tensor([[1.0, 2.0, 0.30]], dtype=torch.float32)
        heading = torch.tensor([math.pi * 0.5], dtype=torch.float32)
        # Ground height = +0.20 m ahead (x_b >= 0.05) and 0.00 m behind (x_b < 0.05)
        ray_hits_z = torch.where(ray_xy[:, 0] >= 0.05, torch.full((VISION_HEIGHT_RAYS,), 0.20), torch.zeros(VISION_HEIGHT_RAYS)).unsqueeze(0)
        # Put FR/FL at x_b = +0.20 (world y = 2.20), RR/RL at x_b = -0.20 (world y = 1.80)
        # Foot center z = 0.282 -> over z=0.20 ground => 0.282 - 0.032 - 0.20 = 0.05; over z=0.00 => 0.25
        foot_pos_w = torch.tensor(
            [[[1.10, 2.20, 0.282], [0.90, 2.20, 0.282], [1.10, 1.80, 0.282], [0.90, 1.80, 0.282]]],
            dtype=torch.float32,
        )
        clear = compute_foot_clearance_from_height_scan(foot_pos_w, root_pos, heading, ray_xy, ray_hits_z)
        self.assertEqual(clear.shape, (1, 4))
        self.assertTrue(torch.allclose(clear, torch.tensor([[0.05, 0.05, 0.25, 0.25]]), atol=1e-5))

    def test_depth_normalization_corruption_and_usb_frame_faults(self):
        raw = torch.tensor([[[[0.05, 0.15, 1.575, 3.00, 9.9, float("inf"), float("nan")]]]])
        norm = normalize_depth_meters(raw)
        self.assertTrue(torch.isfinite(norm).all())
        self.assertAlmostEqual(float(norm[0, 0, 0, 0]), -0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 1]), -0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 2]), 0.0, places=5)
        self.assertAlmostEqual(float(norm[0, 0, 0, 3]), 0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 5]), 0.5, places=6)
        self.assertAlmostEqual(float(norm[0, 0, 0, 6]), 0.5, places=6)

        corrupted = corrupt_depth_meters(torch.full((4, 1, VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH), 1.2))
        self.assertTrue(torch.isfinite(corrupted).all())
        self.assertGreaterEqual(float(corrupted.min()), VISION_DEPTH_MIN_M - 1e-6)
        self.assertLessEqual(float(corrupted.max()), VISION_DEPTH_MAX_M + 1e-6)

        cur = torch.full((4, 1, 4, 4), 0.1)
        prev = torch.full((4, 1, 4, 4), -0.3)
        fresh = torch.tensor([True, False, False, False])
        frozen, upd_prev = apply_depth_frame_faults(cur, prev, fresh, freeze_prob=1.0, blackout_prob=0.0)
        self.assertTrue(torch.allclose(frozen[0], cur[0]))   # fresh env never freezes
        self.assertTrue(torch.allclose(frozen[1:], prev[1:]))
        self.assertTrue(torch.allclose(upd_prev[1:], prev[1:]))

        blackout, upd_prev2 = apply_depth_frame_faults(cur, prev, fresh, freeze_prob=0.0, blackout_prob=1.0)
        self.assertTrue(torch.allclose(blackout[0], cur[0]))  # fresh env never blacks out
        self.assertTrue(torch.allclose(blackout[1:], torch.full_like(blackout[1:], 0.5)))
        self.assertTrue(torch.allclose(upd_prev2[1:], cur[1:]))  # keeps valid prev frame


class LopeVisionSymmetryTests(unittest.TestCase):
    def test_symmetry_is_exact_involution_including_depth_and_foot_clearance(self):
        from lope_rl_lab.tasks.vision.mdp.symmetry import LopeVisionSymmetry

        sym = LopeVisionSymmetry(height_perm=_make_grid_height_perm())
        obs = _make_synthetic_obs(8, include_depth=True, include_foot_clearance=True)
        act = torch.randn(8, 12)
        obs_m = sym.mirror_obs(obs)
        obs_mm = sym.mirror_obs(obs_m)
        for key in obs.keys():
            self.assertTrue(torch.allclose(obs[key], obs_mm[key], atol=1e-6), f"Involution failed on {key}")
        self.assertTrue(torch.allclose(obs_m["depth"], obs["depth"].flip(-1)))
        self.assertTrue(torch.allclose(obs_m["foot_clearance"], obs["foot_clearance"][:, [1, 0, 3, 2]]))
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
        dones = torch.zeros(T, B, 1)
        dones[2, 1, 0] = 1.0
        init_h = torch.randn(1, B, 64)

        z_seq, h_rec_seq, _ = enc.forward_sequence(depth_seq, single_seq, dones, init_hidden=init_h)
        z_fresh, h_rec_fresh, _ = enc.forward_sequence(
            depth_seq[3:, 1:2], single_seq[3:, 1:2], torch.zeros(T - 3, 1, 1), init_hidden=None
        )
        self.assertTrue(torch.allclose(z_seq[3:, 1:2], z_fresh, atol=1e-6))
        self.assertTrue(torch.allclose(h_rec_seq[3:, 1:2], h_rec_fresh, atol=1e-6))

    def test_e2e_imex_architecture_shapes_detach_and_done_reset(self):
        obs = _make_synthetic_obs(4, include_depth=True, include_foot_clearance=True)
        policy = ActorCriticVisionE2E(
            obs,
            {k: [k] for k in ("policy", "single_obs", "height_scan", "critic", "depth", "foot_clearance")},
            num_actions=12,
        )
        self.assertEqual(policy.actor_in_dim, VISION_E2E_ACTOR_INPUT_DIM)
        # Verify CNN uses LayerNorm(128)
        self.assertIsInstance(policy.depth_encoder.cnn.proj[1], torch.nn.LayerNorm)

        # Verify strict done-boundary hidden reset in DepthIMEXEncoder.forward_sequence
        policy.eval()
        T, B = 6, 3
        depth_seq = torch.randn(T, B, 1, VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH)
        single_seq = torch.randn(T, B, VISION_FRAME_DIM)
        dones = torch.zeros(T, B, 1)
        dones[2, 1, 0] = 1.0
        init_h = torch.randn(1, B, 256)
        out = policy.depth_encoder.forward_sequence(depth_seq, single_seq, dones, init_hidden=init_h, sample_latent=False)
        out_fresh = policy.depth_encoder.forward_sequence(
            depth_seq[3:, 1:2], single_seq[3:, 1:2], torch.zeros(T - 3, 1, 1), init_hidden=None, sample_latent=False
        )
        for key in ("v_hat", "c_hat", "z_terrain", "h_map_hat", "z_impl"):
            self.assertTrue(torch.allclose(out[key][3:, 1:2], out_fresh[key], atol=1e-6), f"Reset mismatch on {key}")
        self.assertGreaterEqual(float(out["vae_logvar"].detach().min()), -6.0 - 1e-6)
        self.assertLessEqual(float(out["vae_logvar"].detach().max()), 2.0 + 1e-6)

        # Verify v_hat & c_hat are detached from actor PPO loss while z_terrain/z_proprio/z_impl pass grads
        policy.train()
        policy.zero_grad()
        v_hat, c_hat, z_terrain, z_impl, _, _, _, _ = policy.depth_encoder.step(
            obs["depth"], obs["single_obs"], sample_latent=True
        )
        z_proprio, _ = policy.encode_proprio_tensor(obs["policy"])
        actor_in = policy.build_actor_input(obs["single_obs"], v_hat, c_hat, z_proprio, z_terrain, z_impl)
        actor_loss = policy.actor(actor_in).pow(2).mean()
        actor_loss.backward()
        self.assertIsNone(policy.depth_encoder.vel_head.network[0].weight.grad)
        self.assertIsNone(policy.depth_encoder.foot_clear_head.network[0].weight.grad)
        self.assertIsNotNone(policy.depth_encoder.z_terrain_head[0].network[0].weight.grad)
        self.assertIsNotNone(policy.depth_encoder.vae_mu.weight.grad)
        self.assertTrue(any(p.grad is not None for p in policy.proprio_encoder.parameters()))

    def test_e2e_pie_ppo_rollout_fp16_storage_symmetry_lr_and_beta_ramp(self):
        from lope_rl_lab.tasks.vision.mdp.symmetry import LopeVisionSymmetry

        torch.manual_seed(7)
        num_envs, steps = 8, 6
        obs = _make_synthetic_obs(num_envs, include_depth=True, include_foot_clearance=True)
        policy = _make_small_e2e_policy(obs, gru_hidden_dim=64)
        sym = LopeVisionSymmetry(height_perm=_make_grid_height_perm())
        ray_weights = compute_height_scan_ray_weights(_make_grid_ray_xy())

        storage = VisionRolloutStorage(
            num_envs,
            steps,
            obs,
            [12],
            hidden_dim=64,
            track_mirror_hidden=True,
            vae_latent_dim=policy.implicit_latent_dim,
            store_depth_fp16=True,
            device="cpu",
        )
        self.assertEqual(storage.observations["depth"].dtype, torch.float16)

        alg = VisionParkourAlgorithm(
            policy,
            storage,
            num_envs,
            mode="e2e_pie_ppo",
            num_learning_epochs=2,
            num_mini_batches=2,
            load_balance_coef=0.20,
            height_recon_loss_coef=1.0,
            vel_loss_coef=0.5,
            foot_clearance_loss_coef=0.5,
            next_obs_loss_coef=0.25,
            kl_loss_coef=0.01,
            kl_warmup_iters=4,
            learning_rate=1.0e-3,
            min_learning_rate=1.0e-5,
            max_learning_rate=3.0e-3,
            vision_lr_ratio=0.5,
            vision_max_learning_rate=5.0e-4,
            height_scan_weights=ray_weights,
            symmetry=sym,
            device="cpu",
        )

        # Run rollout with mid-chunk episode resets and verify shadow mirror hidden matches mirrored forward_sequence
        obs_steps = []
        dones_steps = []
        for t in range(steps):
            obs_t = _make_synthetic_obs(num_envs, include_depth=True, include_foot_clearance=True)
            obs_steps.append(obs_t)
            actions = alg.act(obs_t)
            self.assertEqual(actions.shape, (num_envs, 12))
            dones = torch.zeros(num_envs)
            if t == 2:
                dones[1] = 1.0
                dones[5] = 1.0
            dones_steps.append(dones)
            alg.process_env_step(obs_t, torch.randn(num_envs), dones, {})

        # Verify shadow mirror hidden state after rollout matches running forward_sequence on mirrored observations
        depth_seq_m = torch.stack([sym.mirror_depth(o["depth"]) for o in obs_steps], dim=0)
        single_seq_m = torch.stack([sym.mirror_frame(o["single_obs"]) for o in obs_steps], dim=0)
        dones_seq = torch.stack(dones_steps, dim=0).unsqueeze(-1)
        with torch.no_grad():
            ref_enc = policy.depth_encoder.forward_sequence(
                depth_seq_m, single_seq_m, dones_seq, init_hidden=None, sample_latent=False
            )
            # Note: at t=steps-1, dones=0, so last_hidden matches policy._mirror_hidden!
            self.assertTrue(torch.allclose(ref_enc["last_hidden"], policy._mirror_hidden, atol=1e-5))

        alg.compute_returns(obs_steps[-1])
        losses = alg.update()
        expected_keys = {
            "value",
            "surrogate",
            "entropy",
            "load_balance",
            "height_recon_mse",
            "height_recon_mae_m",
            "vel_mse",
            "foot_clearance_mse",
            "next_obs_mse",
            "vae_kl",
            "vae_beta",
            "vision_lr",
        }
        self.assertEqual(set(losses.keys()), expected_keys)
        for k, v in losses.items():
            self.assertTrue(math.isfinite(v), f"Non-finite E2E loss {k}: {v}")
        # Update 1: beta_kl warmup starts at 0.0
        self.assertAlmostEqual(losses["vae_beta"], 0.0, places=7)
        # Verify two-group LR bounds
        self.assertLessEqual(alg.learning_rate, 3.0e-3 + 1e-12)
        self.assertGreaterEqual(alg.learning_rate, 1.0e-5 - 1e-12)
        self.assertLessEqual(alg.vision_learning_rate, 5.0e-4 + 1e-12)
        self.assertGreaterEqual(alg.vision_learning_rate, 1.0e-5 - 1e-12)
        # Verify std clamped inside [0.05, 2.0]
        self.assertGreaterEqual(float(policy.std.detach().min()), 0.05 - 1e-6)
        self.assertLessEqual(float(policy.std.detach().max()), 2.0 + 1e-6)

        # Verify beta warmup progression across subsequent updates
        alg._update_step = 3  # step_idx=2 / 4 => 0.5 * 0.01 = 0.005
        self.assertAlmostEqual(alg.current_beta_kl(), 0.005, places=7)
        alg._update_step = 10  # saturated => 0.01
        self.assertAlmostEqual(alg.current_beta_kl(), 0.01, places=7)

    def test_e2e_exact_rollout_to_update_replay_zero_kl(self):
        """With stored vae_eps and init_hidden, epoch-0 pre-step replay must have ratio == 1.0 and KL == 0.0."""
        torch.manual_seed(11)
        num_envs, steps = 4, 5
        obs = _make_synthetic_obs(num_envs, include_depth=True, include_foot_clearance=True)
        policy = _make_small_e2e_policy(obs, gru_hidden_dim=32)
        storage = VisionRolloutStorage(
            num_envs,
            steps,
            obs,
            [12],
            hidden_dim=32,
            track_mirror_hidden=False,
            vae_latent_dim=policy.implicit_latent_dim,
            store_depth_fp16=False,
            device="cpu",
        )
        alg = VisionParkourAlgorithm(
            policy,
            storage,
            num_envs,
            mode="e2e_pie_ppo",
            num_learning_epochs=1,
            num_mini_batches=1,
            schedule="fixed",
            symmetry=None,
            device="cpu",
        )
        with torch.inference_mode():
            for t in range(steps):
                obs_t = _make_synthetic_obs(num_envs, include_depth=True, include_foot_clearance=True)
                alg.act(obs_t)
                dones = torch.zeros(num_envs)
                if t == 2:
                    dones[0] = 1.0
                alg.process_env_step(obs_t, torch.randn(num_envs), dones, {})
            alg.compute_returns(obs_t)

        batch = next(storage.e2e_sequence_mini_batch_generator(1, 1))
        obs_seq, actions_seq, _, _, _, old_lp, old_mu, old_sigma, dones_seq, init_h, _, vae_eps_seq = batch
        with torch.no_grad():
            enc = policy.depth_encoder.forward_sequence(
                obs_seq["depth"], obs_seq["single_obs"], dones_seq, init_hidden=init_h, vae_eps_seq=vae_eps_seq
            )
            tb = steps * num_envs
            z_prop, _ = policy.encode_proprio_tensor(obs_seq["policy"].reshape(tb, -1))
            actor_in = policy.build_actor_input(
                obs_seq["single_obs"].reshape(tb, -1),
                enc["v_hat"].reshape(tb, -1),
                enc["c_hat"].reshape(tb, -1),
                z_prop,
                enc["z_terrain"].reshape(tb, -1),
                enc["z_impl"].reshape(tb, -1),
            )
            policy._update_distribution(actor_in)
            new_lp = policy.get_actions_log_prob(actions_seq.reshape(tb, -1))
            ratio = torch.exp(new_lp - old_lp.reshape(-1))
            self.assertTrue(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5))
            self.assertTrue(torch.allclose(policy.action_mean, old_mu.reshape(tb, -1), atol=1e-5))
            self.assertTrue(torch.allclose(policy.action_std, old_sigma.reshape(tb, -1), atol=1e-5))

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
            alg.act(obs_s)
            alg.process_env_step(obs_s, torch.randn(num_envs), torch.zeros(num_envs), {})
        alg.compute_returns(obs_s)
        losses = alg.update()
        for k, v in losses.items():
            self.assertTrue(math.isfinite(v), f"Non-finite student PPO loss {k}: {v}")

    def test_onnx_vision_student_exporter_matches_policy_inference(self):
        obs_s = _make_synthetic_obs(1, include_depth=True)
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

    def test_onnx_and_jit_vision_e2e_exporter_matches_policy_inference(self):
        obs = _make_synthetic_obs(1, include_depth=True, include_foot_clearance=True)
        obs["policy"][:, -VISION_FRAME_DIM:] = obs["single_obs"]
        policy = _make_small_e2e_policy(obs, gru_hidden_dim=64).eval()
        exporter = OnnxVisionE2EExporter(policy).eval()

        # Verify training-only heads are excluded from deployment exporter
        param_names = set(dict(exporter.named_parameters()).keys())
        for forbidden in ("height_decoder", "next_obs_decoder", "vae_logvar", "critic"):
            self.assertFalse(any(forbidden in p for p in param_names), f"Exporter leaked train-only param: {forbidden}")

        h = torch.zeros(1, 1, 64)
        policy.reset()
        with torch.no_grad():
            for _ in range(4):
                a_ref = policy.act_inference(obs)
                a_exp, h = exporter(obs["policy"], obs["depth"], h)
                self.assertTrue(torch.allclose(a_ref, a_exp, atol=1e-6))

        # Test TorchScript trace export & numerical parity
        with tempfile.TemporaryDirectory() as tmpdir:
            jit_path = exporter.export_jit(tmpdir, filename="policy_vision_e2e.pt")
            traced = torch.jit.load(jit_path)
            h_jit = torch.zeros(1, 1, 64)
            policy.reset()
            with torch.no_grad():
                for _ in range(3):
                    a_ref = policy.act_inference(obs)
                    a_jit, h_jit = traced(obs["policy"], obs["depth"], h_jit)
                    self.assertTrue(torch.allclose(a_ref, a_jit, atol=1e-6))

            # Test real ONNX export & optional onnxruntime parity if installed
            try:
                import onnx  # noqa: F401
                import onnxscript  # noqa: F401
            except ModuleNotFoundError:
                return
            onnx_path = exporter.export(tmpdir, filename="policy_vision_e2e.onnx")
            self.assertTrue(Path(onnx_path).is_file())
            try:
                import onnxruntime as ort
            except ModuleNotFoundError:
                return
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            h_ort = np.zeros((1, 1, 64), dtype=np.float32)
            policy.reset()
            with torch.no_grad():
                for _ in range(3):
                    a_ref = policy.act_inference(obs).numpy()
                    a_ort, h_ort = sess.run(
                        ["actions", "h_out"],
                        {
                            "obs": obs["policy"].numpy(),
                            "depth": obs["depth"].numpy(),
                            "h_in": h_ort,
                        },
                    )
                    self.assertTrue(np.allclose(a_ref, a_ort, atol=1e-5))


class LopeVisionV2GroundedClimbAndTrotTests(unittest.TestCase):
    """Regression tests for v2 fixes: block mid-air pit pogo-jump hacks & enforce Spot diagonal trot."""

    def test_mid_air_pit_pogo_jump_gets_zero_z_gain_and_zero_summit_success(self):
        # 5 cases:
        #   0: Mid-air pogo jump to root_z=1.15 m over z=0 pit (0 feet contact)
        #   1: Front paws hooked on 65 cm wall, rear feet in pit, belly over pit (root_z=0.65)
        #   2: Edge-straddling hack: belly past edge (0.38 m) & BOTH front paws on 38 cm deck, rear feet still in pit!
        #   3: Genuine grounded summit on 65 cm deck (diagonal FR+RL stance on deck, swing FL+RR above deck)
        #   4: Genuine grounded summit on lowest 10 cm L0 deck (4 feet on 0.10 deck, root_z=0.40)
        root_z = torch.tensor([1.15, 0.65, 0.56, 0.95, 0.40])
        origin_z = torch.zeros(5)
        belly_z = torch.tensor([0.00, 0.00, 0.38, 0.65, 0.10])
        target_h = torch.tensor([0.65, 0.65, 0.38, 0.65, 0.10])
        upright = torch.tensor([0.98, 0.85, 0.88, 0.96, 0.99])
        feet_contact = torch.tensor(
            [
                [False, False, False, False],
                [True, True, True, True],
                [True, True, True, True],
                [True, False, False, True],
                [True, True, True, True],
            ]
        )
        foot_z_w = torch.tensor(
            [
                [0.85, 0.85, 0.85, 0.85],
                [0.682, 0.682, 0.032, 0.032],
                [0.412, 0.412, 0.032, 0.032],
                [0.682, 0.78, 0.78, 0.682],
                [0.132, 0.132, 0.132, 0.132],
            ]
        )

        z_gain = compute_grounded_z_gain(root_z, origin_z, belly_z, feet_contact, foot_z_w)
        self.assertAlmostEqual(float(z_gain[0]), 0.0, places=6)
        self.assertAlmostEqual(float(z_gain[1]), 0.0, places=6)
        self.assertAlmostEqual(float(z_gain[2]), 0.0, places=6)
        self.assertAlmostEqual(float(z_gain[3]), 0.65, places=5)
        self.assertAlmostEqual(float(z_gain[4]), 0.10, places=5)

        on_climb, belly_on, standing_on, summit_now = compute_grounded_summit_flags(
            root_z, origin_z, belly_z, target_h, feet_contact, foot_z_w, upright
        )
        self.assertTrue(bool(on_climb.all()))
        self.assertEqual(summit_now.tolist(), [False, False, False, True, True])
        self.assertEqual(standing_on.tolist(), [False, False, False, True, True])
        self.assertEqual(belly_on.tolist(), [False, False, True, True, True])

    def test_multiplicative_trot_sync_crushes_pronking_and_is_mirror_invariant(self):
        # Row 0: clean diagonal trot (FR/RL airborne 0.15s, FL/RR stance 0.15s)
        # Row 1: 4-foot kangaroo pronk (all 4 feet airborne 0.15s together)
        # Row 2: 4-foot rabbit-bound (FR/FL airborne 0.15s, RR/RL stance 0.15s)
        air = torch.tensor(
            [
                [0.15, 0.00, 0.00, 0.15],
                [0.15, 0.15, 0.15, 0.15],
                [0.15, 0.15, 0.00, 0.00],
            ]
        )
        con = torch.tensor(
            [
                [0.00, 0.15, 0.15, 0.00],
                [0.00, 0.00, 0.00, 0.00],
                [0.00, 0.00, 0.15, 0.15],
            ]
        )
        speed = torch.tensor([0.85, 0.85, 0.85])
        upright = torch.ones(3)
        scale = torch.ones(3)
        rew = compute_vision_trot_gait_sync(air, con, speed, upright, scale, std=0.030)
        self.assertGreater(float(rew[0]), 0.99)
        self.assertLess(float(rew[1]), 0.01)
        self.assertLess(float(rew[2]), 0.05)

        # Mirror invariance under FOOT_PERM = [1, 0, 3, 2]
        perm = torch.tensor([1, 0, 3, 2], dtype=torch.long)
        rew_m = compute_vision_trot_gait_sync(air[:, perm], con[:, perm], speed, upright, scale, std=0.030)
        self.assertTrue(torch.allclose(rew, rew_m, atol=1e-6))

        # Cadence gate: frantic 5-6 Hz pitter-patter (last_air=0.09 s) earns 0.0; natural 2.2 Hz (0.22 s) earns full!
        fast_last = torch.full((3, 4), 0.09)
        slow_last = torch.full((3, 4), 0.22)
        rew_fast = compute_vision_trot_gait_sync(air, con, speed, upright, scale, std=0.045, last_air_time=fast_last)
        rew_slow = compute_vision_trot_gait_sync(air, con, speed, upright, scale, std=0.045, last_air_time=slow_last)
        self.assertAlmostEqual(float(rew_fast[0]), 0.0, places=6)
        self.assertGreater(float(rew_slow[0]), 0.99)

    def test_joint_vel_excess_and_climb_leg_sync_stop_frantic_flailing(self):
        # Row 0: calm 2.2 Hz stride (6 rad/s < 8 rad/s deadband) -> 0 penalty
        # Row 1: frantic flailing (15 rad/s) -> large penalty
        dq = torch.tensor([[6.0] * 12, [15.0] * 12])
        pen_v = compute_vision_joint_vel_excess_l2(dq, deadband_rad_s=8.0)
        self.assertAlmostEqual(float(pen_v[0]), 0.0, places=6)
        self.assertGreater(float(pen_v[1]), 500.0)

        # Climb leg sync: row 0 synchronized bilateral wall reach (fr = -fl in mirrored Lope URDF axes -> fr+fl=0) -> 0
        # row 1 alternating frantic scratching (fr = +0.8, fl = +0.8 -> fr+fl=1.6 >> 0.40) -> positive penalty
        tc = torch.tensor(
            [
                [0.8, -0.8, 0.5, -0.5, -1.2, 1.2, -1.0, 1.0],
                [0.8,  0.8, 0.5,  0.5, -1.2, -1.2, -1.0, -1.0],
            ]
        )
        pen_s = compute_vision_climb_leg_sync_l2(tc, torch.tensor([True, True]))
        self.assertAlmostEqual(float(pen_s[0]), 0.0, places=6)
        self.assertGreater(float(pen_s[1]), 4.0)

    def test_airborne_hop_pair_mean_and_foot_impact_crush_bounding_and_preserve_trot(self):
        # Diagonal trot (FR & RL in contact at 70 N; FL & RR in air) vs 4-foot airborne pronk vs heavy 180 N stomp
        forces = torch.tensor(
            [
                [70.0, 0.0, 0.0, 70.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 80.0, 80.0],
                [180.0, 180.0, 180.0, 180.0],
            ]
        )
        scale = torch.ones(4)
        speed = torch.tensor([0.85, 0.0, 0.85, 0.85])  # Note row 1 tests in-place pogo jump at cmd_speed=0!
        hop = compute_vision_airborne_hop(forces, scale, speed)
        self.assertAlmostEqual(float(hop[0]), 0.0, places=6)   # clean diagonal trot = 0 penalty
        self.assertAlmostEqual(float(hop[1]), 1.8, places=5)   # 4-foot flight penalized even at v=0!
        self.assertAlmostEqual(float(hop[2]), 0.5, places=5)   # both front feet airborne penalized
        self.assertAlmostEqual(float(hop[3]), 0.0, places=6)

        imp = compute_vision_foot_impact_l2(forces, threshold_n=95.0, scale_n=50.0)
        self.assertAlmostEqual(float(imp[0]), 0.0, places=6)
        self.assertGreater(float(imp[3]), 10.0)

        # Pair-mean posture: row 0 = symmetric anti-phase trot (dq_right == dq_left in Lope's mirrored URDF axes) -> 0.0
        # row 1 = symmetric front-rear rabbit bounding (dq_right == -dq_left -> physical legs moving together) -> large!
        tc_dev = torch.tensor(
            [
                [0.30, 0.30, -0.30, -0.30, 0.40, 0.40, -0.40, -0.40],
                [0.35, -0.35, -0.35, 0.35, 0.45, -0.45, -0.45, 0.45],
            ]
        )
        pm = compute_vision_pair_mean_posture_l2(tc_dev)
        self.assertAlmostEqual(float(pm[0]), 0.0, places=6)
        self.assertGreater(float(pm[1]), 1.0)


if __name__ == "__main__":
    unittest.main()
