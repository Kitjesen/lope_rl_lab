"""Climb-focused velocity command with peak elevation, summit completion, and desired-heading tracking."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.utils import configclass

from lope_rl_lab.assets.lope_cfg import STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.config import (
    CLIMB_COMMAND_RANGE_CURRICULUM,
    CLIMB_INITIAL_RANGES,
    CLIMB_RESAMPLING_TIME_S,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_ZERO_COMMAND_CURRICULUM,
)
from lope_rl_lab.tasks.locomotion.commands_cfg import LopeVelCommand, LopeVelCommandCfg
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor


class LopeClimbVelCommand(LopeVelCommand):
    """Extends LopeVelCommand with elevation progress, summit milestone state, and integrated desired yaw."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_z_gain = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.z_ratchet_delta = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.desired_yaw = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.summit_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resolve_env_ids(self, env_ids: Sequence[int] | slice | None):
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        return env_ids

    def _resample(self, env_ids: Sequence[int] | slice):
        resolved = self._resolve_env_ids(env_ids)
        super()._resample(env_ids)
        if hasattr(self, "desired_yaw") and len(resolved) > 0:
            self.desired_yaw[resolved] = tensor(self.robot.data.heading_w)[resolved]

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        resolved = self._resolve_env_ids(env_ids)
        if hasattr(self, "max_z_gain"):
            self.max_z_gain[resolved] = 0.0
            self.z_ratchet_delta[resolved] = 0.0
            self.summit_reached[resolved] = False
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
        z_gain = torch.clamp(root_z - (origin_z + STANDING_HEIGHT_M), min=0.0)
        new_max = torch.maximum(self.max_z_gain, z_gain)
        self.z_ratchet_delta = torch.clamp(new_max - self.max_z_gain, min=0.0)
        self.max_z_gain = new_max


@configclass
class LopeClimbVelCommandCfg(LopeVelCommandCfg):
    class_type: type = LopeClimbVelCommand


def lope_climb_velocity_command_cfg() -> LopeClimbVelCommandCfg:
    """Build velocity command config focused on forward wall approach and stable top-deck hold."""
    cfg = LopeClimbVelCommandCfg()
    cfg.ranges.lin_vel_x = CLIMB_INITIAL_RANGES["lin_vel_x"]
    cfg.ranges.lin_vel_y = CLIMB_INITIAL_RANGES["lin_vel_y"]
    cfg.ranges.ang_vel_yaw = CLIMB_INITIAL_RANGES["ang_vel_yaw"]
    cfg.command_range_curriculum = [dict(stage) for stage in CLIMB_COMMAND_RANGE_CURRICULUM]
    cfg.limit_vel_curriculum = []
    cfg.limit_vel_prob = 0.0
    cfg.limit_vel_hold_prob = 0.0
    cfg.terrain_max_command_ranges = {
        name: dict(axes) for name, axes in CLIMB_TERRAIN_MAX_COMMANDS.items()
    }
    cfg.command_clip_rules = []
    cfg.zero_command_curriculum = dict(CLIMB_ZERO_COMMAND_CURRICULUM)
    cfg.resampling_time = CLIMB_RESAMPLING_TIME_S
    cfg.resampling_time_range = (CLIMB_RESAMPLING_TIME_S, CLIMB_RESAMPLING_TIME_S)
    return cfg


@configclass
class ClimbCommandsCfg:
    base_velocity = lope_climb_velocity_command_cfg()
