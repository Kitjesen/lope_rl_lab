"""Observations for Lope Vision Parkour: 273-D forward height scan, 361-D critic, and noisy D435i depth."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp.observations import foot_contact_force_norm
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import FOOT_BODIES, JOINT_NAMES
from lope_rl_lab.tasks.locomotion.mdp.observations import _command, _joint_ids, foot_indices, tensor
from lope_rl_lab.tasks.vision.config import (
    VISION_CRITIC_DIM,
    VISION_DEPTH_DROPOUT_PROB,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_HOLE_COUNT,
    VISION_DEPTH_HOLE_MAX_PX,
    VISION_DEPTH_LATENCY_STEPS,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MIN_M,
    VISION_DEPTH_NOISE_BASE_M,
    VISION_DEPTH_NOISE_QUAD_M,
    VISION_DEPTH_WIDTH,
    VISION_HEIGHT_CLAMP,
    VISION_HEIGHT_OFFSET_M,
    VISION_HEIGHT_RAYS,
)


def clamp_vision_height_scan(raw_scan: torch.Tensor) -> torch.Tensor:
    """Clamp forward height scan ``root_z - hit_z - 0.50`` to ``[-1.5, 1.5]`` (resolves walls AND chasms)."""
    lo, hi = VISION_HEIGHT_CLAMP
    return torch.nan_to_num(raw_scan, nan=hi, posinf=hi, neginf=lo).clamp(lo, hi)


def vision_height_scan(env) -> torch.Tensor:
    """273-D (21 x 13) forward-looking terrain height scan covering ``x in [-0.5, +1.5] m, y in [-0.6, +0.6] m``."""
    raw = ray_caster_height_scan(env, SceneEntityCfg("height_scanner"), offset=VISION_HEIGHT_OFFSET_M)
    result = clamp_vision_height_scan(raw)
    if result.shape != (env.num_envs, VISION_HEIGHT_RAYS):
        raise RuntimeError(f"Expected vision height_scan [N,{VISION_HEIGHT_RAYS}], got {tuple(result.shape)}")
    return result


def vision_critic_frame(env) -> torch.Tensor:
    """361-D privileged Critic observation (88-D privileged proprioception + 273-D forward height scan)."""
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_lope_foot_order"):
        env._lope_foot_order = foot_indices(sensor.body_names)
        if [sensor.body_names[i] for i in env._lope_foot_order] != list(FOOT_BODIES):
            raise RuntimeError("Foot contact order must be FR, FL, RR, RL")
    height = vision_height_scan(env)
    sensor_cfg = SceneEntityCfg("contact_forces")
    sensor_cfg.body_ids = list(env._lope_foot_order)
    foot_force = foot_contact_force_norm(env, sensor_cfg) * 1e-3
    cmd = _command(env)
    lin_vel_b = robot.data.root_lin_vel_b.torch
    proprio = torch.cat(
        (
            lin_vel_b * lin_vel_b.new_tensor((0.5, 1.0, 1.0)),
            robot.data.root_ang_vel_b.torch * 0.25,
            robot.data.projected_gravity_b.torch,
            cmd * cmd.new_tensor((0.5, 1.0, 1.0)),
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids] * 0.05,
            env.action_manager.action,
            robot.data.joint_acc.torch[:, ids] * 1e-4,
            robot.actuators.applied_effort.torch[:, ids] * 0.01,
            foot_force,
        ),
        dim=-1,
    ).clamp(-100.0, 100.0)
    result = torch.cat((proprio, height), dim=-1)
    if result.shape != (env.num_envs, VISION_CRITIC_DIM):
        raise RuntimeError(f"Expected vision critic [N,{VISION_CRITIC_DIM}], got {tuple(result.shape)}")
    if list(JOINT_NAMES) != [robot.joint_names[i] for i in ids]:
        raise RuntimeError("Vision critic joint order left canonical 12-DoF list")
    return result


def normalize_depth_meters(
    depth_m: torch.Tensor,
    min_depth_m: float = VISION_DEPTH_MIN_M,
    max_depth_m: float = VISION_DEPTH_MAX_M,
) -> torch.Tensor:
    """Clip pinhole depth in meters to ``[min_depth_m, max_depth_m]`` and map linearly to ``[-0.5, +0.5]``."""
    clean = torch.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m, neginf=min_depth_m)
    clipped = clean.clamp(min=float(min_depth_m), max=float(max_depth_m))
    span = max(1.0e-6, float(max_depth_m) - float(min_depth_m))
    return (clipped - float(min_depth_m)) / span - 0.5


def corrupt_depth_meters(
    depth_m: torch.Tensor,
    *,
    noise_base_m: float = VISION_DEPTH_NOISE_BASE_M,
    noise_quad_m: float = VISION_DEPTH_NOISE_QUAD_M,
    dropout_prob: float = VISION_DEPTH_DROPOUT_PROB,
    hole_count: int = VISION_DEPTH_HOLE_COUNT,
    hole_max_px: int = VISION_DEPTH_HOLE_MAX_PX,
    min_depth_m: float = VISION_DEPTH_MIN_M,
    max_depth_m: float = VISION_DEPTH_MAX_M,
) -> torch.Tensor:
    """Apply realistic RealSense D435i stereo depth noise, random pixel dropouts, and small occlusion patches."""
    d = torch.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m, neginf=min_depth_m).clamp(min_depth_m, max_depth_m)
    # Distance-dependent stereo triangulation Gaussian noise: sigma(d) = base + quad * d^2
    if noise_base_m > 0.0 or noise_quad_m > 0.0:
        sigma = float(noise_base_m) + float(noise_quad_m) * (d * d)
        d = d + torch.randn_like(d) * sigma
    # Random per-pixel stereo invalidation (clipped to max range)
    if dropout_prob > 0.0:
        drop_mask = torch.rand_like(d) < float(dropout_prob)
        d = torch.where(drop_mask, torch.full_like(d, max_depth_m), d)
    # Random small rectangular stereo holes (shared vectorized patches across batch)
    if hole_count > 0 and hole_max_px > 0 and d.ndim == 4:
        n, _, h, w = d.shape
        out = d.clone()
        for _ in range(int(hole_count)):
            apply_env = torch.rand(n, device=d.device) < 0.35
            if not bool(apply_env.any()):
                continue
            ph = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            pw = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            y0 = int(torch.randint(0, max(1, h - ph + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - pw + 1), (1,)).item())
            fill_val = float(max_depth_m) if bool(torch.rand(1).item() < 0.7) else float(min_depth_m)
            out[apply_env, :, y0 : y0 + ph, x0 : x0 + pw] = fill_val
        d = out
    return d.clamp(min_depth_m, max_depth_m)


class VisionDepthObservation(ManagerTermBase):
    """Stateful D435i depth observation with optional RealSense noise and 0..2 step pipeline latency."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor_name: str = str(cfg.params.get("sensor_name", "depth_camera"))
        self.enable_noise: bool = bool(cfg.params.get("enable_noise", True))
        self.min_depth_m: float = float(cfg.params.get("min_depth_m", VISION_DEPTH_MIN_M))
        self.max_depth_m: float = float(cfg.params.get("max_depth_m", VISION_DEPTH_MAX_M))
        lat_lo, lat_hi = cfg.params.get("latency_steps", VISION_DEPTH_LATENCY_STEPS)
        self.lat_lo = int(lat_lo)
        self.lat_hi = int(lat_hi)
        self.ring_len = max(1, self.lat_hi + 1)
        self._ring: torch.Tensor | None = None
        self._env_latency: torch.Tensor | None = None

    def _ensure_buffers(self, frame: torch.Tensor) -> None:
        if self._ring is not None and self._ring.shape[1:] == frame.shape:
            return
        n = frame.shape[0]
        self._ring = frame.unsqueeze(0).repeat(self.ring_len, 1, 1, 1, 1).clone()
        self._env_latency = torch.zeros(n, dtype=torch.long, device=frame.device)
        if self.enable_noise and self.lat_hi > self.lat_lo:
            self._env_latency.random_(self.lat_lo, self.lat_hi + 1)
        else:
            self._env_latency.fill_(self.lat_lo if self.enable_noise else 0)

    def reset(self, env_ids=None):
        if self._ring is None or self._env_latency is None:
            return
        if env_ids is None or isinstance(env_ids, slice):
            idx = slice(None)
            count = self._env_latency.shape[0]
        else:
            idx = env_ids
            count = len(env_ids)
        if count == 0:
            return
        if self.enable_noise and self.lat_hi > self.lat_lo:
            self._env_latency[idx] = torch.randint(
                self.lat_lo, self.lat_hi + 1, (count,), dtype=torch.long, device=self._env_latency.device
            )
        else:
            self._env_latency[idx] = self.lat_lo if self.enable_noise else 0
        # Zero ring entries for reset envs; next __call__ populates fresh frame cleanly
        self._ring[:, idx] = 0.0

    def __call__(
        self,
        env,
        sensor_name: str = "depth_camera",
        enable_noise: bool = True,
        min_depth_m: float = VISION_DEPTH_MIN_M,
        max_depth_m: float = VISION_DEPTH_MAX_M,
        latency_steps: tuple[int, int] = VISION_DEPTH_LATENCY_STEPS,
    ) -> torch.Tensor:
        cam = env.scene[sensor_name]
        raw = tensor(cam.data.output["distance_to_image_plane"])
        # Expected raw shape: (N, H, W, 1) -> (N, 1, H, W)
        if raw.ndim == 4 and raw.shape[-1] == 1:
            depth_m = raw.permute(0, 3, 1, 2).contiguous()
        elif raw.ndim == 3:
            depth_m = raw.unsqueeze(1).contiguous()
        elif raw.ndim == 4 and raw.shape[1] == 1:
            depth_m = raw.contiguous()
        else:
            raise RuntimeError(f"Unexpected depth_camera output shape {tuple(raw.shape)}")

        if depth_m.shape[-2:] != (VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH):
            raise RuntimeError(
                f"Expected depth spatial shape {(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH)}, got {tuple(depth_m.shape[-2:])}"
            )

        if enable_noise:
            depth_m = corrupt_depth_meters(
                depth_m,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
            )
        norm = normalize_depth_meters(depth_m, min_depth_m=min_depth_m, max_depth_m=max_depth_m)

        self._ensure_buffers(norm)
        assert self._ring is not None and self._env_latency is not None
        if self.ring_len > 1:
            self._ring = torch.roll(self._ring, shifts=1, dims=0)
        self._ring[0].copy_(norm)

        # On freshly reset envs (episode_length_buf == 0), fill entire ring with current frame so zero-padding never leaks
        fresh = env.episode_length_buf == 0
        if bool(fresh.any()):
            self._ring[:, fresh] = norm[fresh].unsqueeze(0)

        env_idx = torch.arange(norm.shape[0], device=norm.device)
        return self._ring[self._env_latency, env_idx]


__all__ = [
    "VisionDepthObservation",
    "clamp_vision_height_scan",
    "corrupt_depth_meters",
    "normalize_depth_meters",
    "vision_critic_frame",
    "vision_height_scan",
]
