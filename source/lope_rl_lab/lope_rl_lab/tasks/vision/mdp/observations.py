"""Observations for Lope Vision: 273-D height scan, 361-D critic, 4-D foot clearance, and noisy D435i depth."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp.observations import foot_contact_force_norm
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import FOOT_BODIES, FOOT_SPHERE_RADIUS_M, JOINT_NAMES
from lope_rl_lab.tasks.locomotion.mdp.observations import _command, _joint_ids, foot_indices, tensor
from lope_rl_lab.tasks.vision.config import (
    VISION_CRITIC_DIM,
    VISION_DEPTH_BLACKOUT_PROB,
    VISION_DEPTH_FREEZE_PROB,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_LATENCY_STEPS,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MIN_M,
    VISION_DEPTH_WIDTH,
    VISION_FOOT_CLEARANCE_DIM,
    VISION_HEIGHT_OFFSET_M,
    VISION_HEIGHT_RAYS,
)
from lope_rl_lab.tasks.vision.mdp.depth_utils import (
    apply_depth_frame_faults,
    clamp_vision_height_scan,
    compute_foot_clearance_from_height_scan,
    compute_height_scan_ray_weights,
    corrupt_depth_meters,
    normalize_depth_meters,
)


def height_scanner_base_xy(sensor) -> torch.Tensor:
    """Return ``(M, 2)`` ray XY coordinates in yaw-aligned ``base_link`` frame without double-adding sensor offset."""
    starts = tensor(sensor.ray_starts)
    if starts.ndim == 3:
        starts = starts[0]
    xy = starts[:, :2].clone()
    ox = float(sensor.cfg.offset.pos[0])
    oy = float(sensor.cfg.offset.pos[1])
    mean_x = float(xy[:, 0].mean().item())
    mean_y = float(xy[:, 1].mean().item())
    if abs(ox) > 1.0e-3 and abs(mean_x) < 0.5 * abs(ox):
        xy[:, 0] = xy[:, 0] + ox
    if abs(oy) > 1.0e-3 and abs(mean_y) < 0.5 * abs(oy):
        xy[:, 1] = xy[:, 1] + oy
    return xy


def vision_height_scan(env) -> torch.Tensor:
    """273-D (21 x 13) forward-looking terrain height scan covering ``x in [-0.5, +1.5] m, y in [-0.6, +0.6] m``."""
    raw = ray_caster_height_scan(env, SceneEntityCfg("height_scanner"), offset=VISION_HEIGHT_OFFSET_M)
    result = clamp_vision_height_scan(raw)
    if result.shape != (env.num_envs, VISION_HEIGHT_RAYS):
        raise RuntimeError(f"Expected vision height_scan [N,{VISION_HEIGHT_RAYS}], got {tuple(result.shape)}")
    return result


def vision_foot_clearance(env) -> torch.Tensor:
    """4-D privileged foot ground clearance ``(FR, FL, RR, RL)`` sampled from nearest ``height_scanner`` ray."""
    robot = env.scene["robot"]
    if not hasattr(env, "_lope_robot_foot_ids"):
        env._lope_robot_foot_ids = foot_indices(robot.body_names)
        if [robot.body_names[i] for i in env._lope_robot_foot_ids] != list(FOOT_BODIES):
            raise RuntimeError("Robot foot body order must be FR, FL, RR, RL")
    sensor = env.scene["height_scanner"]
    ray_xy = getattr(env, "_lope_vision_ray_xy_base", None)
    if ray_xy is None:
        ray_xy = height_scanner_base_xy(sensor)
        env._lope_vision_ray_xy_base = ray_xy

    foot_pos_w = tensor(robot.data.body_pos_w)[:, env._lope_robot_foot_ids, :]
    root_pos_w = tensor(robot.data.root_pos_w)
    heading_w = tensor(robot.data.heading_w)
    ray_hits_z = tensor(sensor.data.ray_hits_w)[..., 2]

    result = compute_foot_clearance_from_height_scan(
        foot_pos_w=foot_pos_w,
        root_pos_w=root_pos_w,
        heading_w=heading_w,
        ray_xy_base=ray_xy,
        ray_hits_z=ray_hits_z,
        foot_radius_m=FOOT_SPHERE_RADIUS_M,
    )
    if result.shape != (env.num_envs, VISION_FOOT_CLEARANCE_DIM):
        raise RuntimeError(f"Expected foot_clearance [N,{VISION_FOOT_CLEARANCE_DIM}], got {tuple(result.shape)}")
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


class VisionDepthObservation(ManagerTermBase):
    """Stateful D435i depth observation with stereo noise, 5% frame freeze, 1% blackout, and 0..2 step latency."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor_name: str = str(cfg.params.get("sensor_name", "depth_camera"))
        self.enable_noise: bool = bool(cfg.params.get("enable_noise", True))
        self.min_depth_m: float = float(cfg.params.get("min_depth_m", VISION_DEPTH_MIN_M))
        self.max_depth_m: float = float(cfg.params.get("max_depth_m", VISION_DEPTH_MAX_M))
        self.freeze_prob: float = float(cfg.params.get("freeze_prob", VISION_DEPTH_FREEZE_PROB))
        self.blackout_prob: float = float(cfg.params.get("blackout_prob", VISION_DEPTH_BLACKOUT_PROB))
        lat_lo, lat_hi = cfg.params.get("latency_steps", VISION_DEPTH_LATENCY_STEPS)
        self.lat_lo = int(lat_lo)
        self.lat_hi = int(lat_hi)
        self.ring_len = max(1, self.lat_hi + 1)
        self._ring: torch.Tensor | None = None
        self._prev_norm: torch.Tensor | None = None
        self._env_latency: torch.Tensor | None = None

    def _ensure_buffers(self, frame: torch.Tensor) -> None:
        if self._ring is not None and self._ring.shape[1:] == frame.shape:
            return
        n = frame.shape[0]
        self._ring = frame.unsqueeze(0).repeat(self.ring_len, 1, 1, 1, 1).clone()
        self._prev_norm = frame.clone()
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
        self._ring[:, idx] = 0.0
        if self._prev_norm is not None:
            self._prev_norm[idx] = 0.0

    def __call__(
        self,
        env,
        sensor_name: str = "depth_camera",
        enable_noise: bool = True,
        min_depth_m: float = VISION_DEPTH_MIN_M,
        max_depth_m: float = VISION_DEPTH_MAX_M,
        latency_steps: tuple[int, int] = VISION_DEPTH_LATENCY_STEPS,
        freeze_prob: float = VISION_DEPTH_FREEZE_PROB,
        blackout_prob: float = VISION_DEPTH_BLACKOUT_PROB,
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
        assert self._ring is not None and self._env_latency is not None and self._prev_norm is not None

        fresh = env.episode_length_buf == 0
        if enable_noise and (freeze_prob > 0.0 or blackout_prob > 0.0):
            norm, updated_prev = apply_depth_frame_faults(
                norm,
                self._prev_norm,
                fresh,
                freeze_prob=freeze_prob,
                blackout_prob=blackout_prob,
            )
            self._prev_norm.copy_(updated_prev)
        else:
            self._prev_norm.copy_(norm)

        if self.ring_len > 1:
            self._ring = torch.roll(self._ring, shifts=1, dims=0)
        self._ring[0].copy_(norm)

        # On freshly reset envs (episode_length_buf == 0), fill entire ring with current frame so zero-padding never leaks
        if bool(fresh.any()):
            self._ring[:, fresh] = norm[fresh].unsqueeze(0)

        env_idx = torch.arange(norm.shape[0], device=norm.device)
        return self._ring[self._env_latency, env_idx]


__all__ = [
    "VisionDepthObservation",
    "apply_depth_frame_faults",
    "clamp_vision_height_scan",
    "compute_foot_clearance_from_height_scan",
    "compute_height_scan_ray_weights",
    "corrupt_depth_meters",
    "height_scanner_base_xy",
    "normalize_depth_meters",
    "vision_critic_frame",
    "vision_foot_clearance",
    "vision_height_scan",
]
