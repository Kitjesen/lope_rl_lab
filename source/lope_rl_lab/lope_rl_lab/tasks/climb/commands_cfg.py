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
    CLIMB_STRAIGHT_COMMAND_PROB,
    CLIMB_TERRAIN_MAX_COMMANDS,
    CLIMB_ZERO_COMMAND_CURRICULUM,
)
from lope_rl_lab.tasks.locomotion.commands_cfg import LopeVelCommand, LopeVelCommandCfg
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor


def apply_straight_command_snap(
    commands: torch.Tensor,
    straight_prob: float = CLIMB_STRAIGHT_COMMAND_PROB,
    min_vx_mps: float = 0.20,
    rand_u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero lateral & yaw axes on a symmetric random subset of moving commands.

    Preserves E[vy] = 0 and E[yaw] = 0 strictly while ensuring pure straight-ahead
    (and straight-reverse on flat) commands are densely represented alongside
    diagonal and turning commands. Only snaps commands with ``|vx| > min_vx_mps``
    so zeroing ``vy`` never collapses a slow diagonal command into near-zero speed.
    """
    if straight_prob <= 0.0 or commands.shape[0] == 0:
        return commands
    if rand_u is None:
        rand_u = torch.rand(commands.shape[0], device=commands.device)
    snap = (commands[:, 0].abs() > min_vx_mps) & (rand_u < straight_prob)
    if bool(snap.any()):
        out = commands.clone()
        out[snap, 1] = 0.0
        out[snap, 2] = 0.0
        return out
    return commands


class LopeClimbVelCommand(LopeVelCommand):
    """Extends LopeVelCommand with elevation progress, summit milestone state, and integrated desired yaw."""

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
                straight_prob=float(getattr(self.cfg, "straight_command_prob", CLIMB_STRAIGHT_COMMAND_PROB)),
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
        z_gain = torch.clamp(root_z - (origin_z + STANDING_HEIGHT_M), min=0.0)
        new_max = torch.maximum(self.max_z_gain, z_gain)
        self.z_ratchet_delta = torch.clamp(new_max - self.max_z_gain, min=0.0)
        self.max_z_gain = new_max


@configclass
class LopeClimbVelCommandCfg(LopeVelCommandCfg):
    class_type: type = LopeClimbVelCommand
    straight_command_prob: float = CLIMB_STRAIGHT_COMMAND_PROB


def lope_climb_velocity_command_cfg() -> LopeClimbVelCommandCfg:
    """Build velocity command config with uniform symmetric sampling (no dynamic_resample lock)."""
    cfg = LopeClimbVelCommandCfg()
    # Disable upstream RLGymVelCommand dynamic_resample_commands: on timeout resets
    # episode_length_buf == max_episode_length yields limit_bound = 250 m/s, causing
    # _sample_disjoint_intervals to collapse 100% of commands to (+cfg_max_x, +cfg_max_y)
    # (permanent left-crabbing (+1.00, +0.30), starving straight/right commands & skewing gait).
    cfg.dynamic_resample_commands = False
    cfg.straight_command_prob = CLIMB_STRAIGHT_COMMAND_PROB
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
