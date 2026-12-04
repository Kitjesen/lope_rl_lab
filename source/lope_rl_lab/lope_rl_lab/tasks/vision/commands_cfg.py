"""Velocity command manager for Lope Vision All-Terrain & Parkour."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.utils import configclass

from lope_rl_lab.assets.lope_cfg import FOOT_BODIES, FOOT_SPHERE_RADIUS_M
from lope_rl_lab.tasks.climb.commands_cfg import apply_straight_command_snap
from lope_rl_lab.tasks.locomotion.commands_cfg import LopeVelCommand, LopeVelCommandCfg
from lope_rl_lab.tasks.locomotion.mdp.observations import foot_indices, tensor
from lope_rl_lab.tasks.vision.config import (
    VISION_CLIMB_CONTACT_THRESHOLD_N,
    VISION_COMMAND_RANGE_CURRICULUM,
    VISION_INITIAL_RANGES,
    VISION_RESAMPLING_TIME_S,
    VISION_STRAIGHT_COMMAND_PROB,
    VISION_TERRAIN_MAX_COMMANDS,
    VISION_ZERO_COMMAND_CURRICULUM,
)
from lope_rl_lab.tasks.vision.mdp.observations import height_scanner_base_xy
from lope_rl_lab.tasks.vision.mdp.reward_math import compute_grounded_z_gain


class LopeVisionVelCommand(LopeVelCommand):
    """Extends LopeVelCommand with elevation progress, summit milestone state, and desired heading."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_z_gain = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.z_ratchet_delta = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.desired_yaw = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.summit_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.wall_recoil_m = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.wall_base_pause_s = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

    def _resolve_env_ids(self, env_ids: Sequence[int] | slice | None):
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        return env_ids

    def _resample(self, env_ids: Sequence[int] | slice):
        resolved = self._resolve_env_ids(env_ids)
        super()._resample(env_ids)
        if len(resolved) > 0:
            prev_xy = self.velocity_command_b[resolved, :2].clone()
            snapped = apply_straight_command_snap(
                self.velocity_command_b[resolved],
                straight_prob=float(getattr(self.cfg, "straight_command_prob", VISION_STRAIGHT_COMMAND_PROB)),
            )
            self.velocity_command_b[resolved] = snapped
            self._requested_velocity_command_b[resolved] = snapped
            self.commands_xy_accumulation[resolved] += snapped[:, :2] - prev_xy
        if hasattr(self, "desired_yaw") and len(resolved) > 0:
            self.desired_yaw[resolved] = tensor(self.robot.data.heading_w)[resolved]

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        resolved = self._resolve_env_ids(env_ids)
        if hasattr(self, "max_z_gain"):
            self.max_z_gain[resolved] = 0.0
            self.z_ratchet_delta[resolved] = 0.0
            self.summit_reached[resolved] = False
            self.wall_recoil_m[resolved] = 0.0
            self.wall_base_pause_s[resolved] = 0.0
        result = super().reset(env_ids)
        if hasattr(self, "desired_yaw") and len(resolved) > 0:
            self.desired_yaw[resolved] = tensor(self.robot.data.heading_w)[resolved]
        return result

    def _update_command(self):
        super()._update_command()
        dt = float(self._env.step_dt)
        self.desired_yaw.add_(self.velocity_command_b[:, 2] * dt)
        root_z = self.robot.data.root_pos_w.torch[:, 2]
        origin_z = self._env.scene.env_origins[:, 2]

        # Strictly measure GROUNDED platform elevation gain (requires >=2 contacting feet on deck + belly over deck)
        # so mid-air pit pogo-jumps strictly produce 0.0 max_z_gain and cannot hack climb curriculum promotion.
        env = self._env
        sensor = env.scene["height_scanner"]
        belly_mask = getattr(env, "_lope_vision_cmd_belly_mask", None)
        if belly_mask is None:
            xy = height_scanner_base_xy(sensor)
            belly_mask = (xy[:, 0].abs() <= 0.16) & (xy[:, 1].abs() <= 0.12)
            env._lope_vision_cmd_belly_mask = belly_mask
        hits_z = tensor(sensor.data.ray_hits_w)[..., 2]
        valid_z = torch.nan_to_num(hits_z, nan=-2.0, posinf=-2.0, neginf=-2.0)
        belly_median_z = valid_z[:, belly_mask].median(dim=1).values

        contact_sensor = env.scene["contact_forces"]
        c_foot_ids = getattr(env, "_lope_vision_cmd_c_foot_ids", None)
        if c_foot_ids is None:
            c_foot_ids = foot_indices(contact_sensor.body_names)
            env._lope_vision_cmd_c_foot_ids = c_foot_ids
        r_foot_ids = getattr(env, "_lope_vision_cmd_r_foot_ids", None)
        if r_foot_ids is None:
            r_foot_ids = foot_indices(self.robot.body_names)
            if [self.robot.body_names[i] for i in r_foot_ids] != list(FOOT_BODIES):
                raise RuntimeError("Robot foot body order must match FOOT_BODIES")
            env._lope_vision_cmd_r_foot_ids = r_foot_ids

        forces = tensor(contact_sensor.data.net_forces_w_history)[:, :, c_foot_ids, :]
        feet_in_contact = forces.norm(dim=-1).max(dim=1)[0] > float(VISION_CLIMB_CONTACT_THRESHOLD_N)
        foot_z_w = tensor(self.robot.data.body_pos_w)[:, r_foot_ids, 2]

        z_gain = compute_grounded_z_gain(
            root_z=root_z,
            origin_z=origin_z,
            belly_median_z=belly_median_z,
            feet_in_contact=feet_in_contact,
            foot_z_w=foot_z_w,
            foot_radius_m=FOOT_SPHERE_RADIUS_M,
        )
        new_max = torch.maximum(self.max_z_gain, z_gain)
        self.z_ratchet_delta = torch.clamp(new_max - self.max_z_gain, min=0.0)
        self.max_z_gain = new_max


@configclass
class LopeVisionVelCommandCfg(LopeVelCommandCfg):
    class_type: type = LopeVisionVelCommand
    straight_command_prob: float = VISION_STRAIGHT_COMMAND_PROB


def lope_vision_velocity_command_cfg() -> LopeVisionVelCommandCfg:
    """Build per-terrain velocity command config without dynamic_resample saturation."""
    cfg = LopeVisionVelCommandCfg()
    cfg.dynamic_resample_commands = False
    cfg.straight_command_prob = VISION_STRAIGHT_COMMAND_PROB
    cfg.ranges.lin_vel_x = VISION_INITIAL_RANGES["lin_vel_x"]
    cfg.ranges.lin_vel_y = VISION_INITIAL_RANGES["lin_vel_y"]
    cfg.ranges.ang_vel_yaw = VISION_INITIAL_RANGES["ang_vel_yaw"]
    cfg.command_range_curriculum = [dict(stage) for stage in VISION_COMMAND_RANGE_CURRICULUM]
    cfg.limit_vel_curriculum = []
    cfg.limit_vel_prob = 0.0
    cfg.limit_vel_hold_prob = 0.0
    cfg.terrain_max_command_ranges = {name: dict(axes) for name, axes in VISION_TERRAIN_MAX_COMMANDS.items()}
    cfg.command_clip_rules = []
    cfg.zero_command_curriculum = dict(VISION_ZERO_COMMAND_CURRICULUM)
    cfg.resampling_time = VISION_RESAMPLING_TIME_S
    cfg.resampling_time_range = (VISION_RESAMPLING_TIME_S, VISION_RESAMPLING_TIME_S)
    return cfg


@configclass
class VisionCommandsCfg:
    base_velocity = lope_vision_velocity_command_cfg()


__all__ = ["LopeVisionVelCommand", "LopeVisionVelCommandCfg", "VisionCommandsCfg", "lope_vision_velocity_command_cfg"]
