"""Official RLGym velocity command with smooth linear range interpolation and progress tracking.

Ranges, curricula milestones, clip rules, and the iteration-25000 limit stage keep
the go2_rl_lab mixed-task numbers. Instead of abrupt step jumps at 5k/15k/25k/35k/45k,
LopeVelCommand linearly interpolates command ranges across milestones to avoid sudden
curriculum shocks. Terrain caps omit wheels because Lope has none.
"""
from collections.abc import Sequence
from copy import deepcopy

import torch
from go2_rl_lab.cmd_utils.rl_gym_cmd import RLGymVelCommand, RLGymVelCommandCfg
from isaaclab.utils import configclass

from lope_rl_lab.tasks.locomotion.config import (
    LOPE_CLIP_RULES,
    LOPE_COMMAND_RANGE_CURRICULUM,
    LOPE_INITIAL_RANGES,
    LOPE_TERRAIN_MAX_COMMANDS,
    OFFICIAL_LIMIT_VEL_CURRICULUM,
    RESAMPLING_TIME_S,
    ZERO_COMMAND_CURRICULUM,
)

_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")


def interpolate_command_ranges(
    current_iteration: float,
    initial_ranges: dict[str, tuple[float, float]],
    stages: Sequence[dict],
) -> dict[str, tuple[float, float]]:
    """Linearly interpolate velocity command bounds across curriculum milestone iterations."""
    knots = [{"iter": 0, **{axis: tuple(initial_ranges[axis]) for axis in _AXES}}]
    for stage in sorted(stages, key=lambda item: float(item["iter"])):
        prev = knots[-1]
        entry = {"iter": float(stage["iter"])}
        for axis in _AXES:
            entry[axis] = tuple(stage.get(axis, prev[axis]))
        if entry["iter"] == prev["iter"]:
            knots[-1] = entry
        else:
            knots.append(entry)

    it = float(current_iteration)
    if it <= knots[0]["iter"]:
        return {axis: (float(knots[0][axis][0]), float(knots[0][axis][1])) for axis in _AXES}
    if it >= knots[-1]["iter"]:
        return {axis: (float(knots[-1][axis][0]), float(knots[-1][axis][1])) for axis in _AXES}

    for left, right in zip(knots[:-1], knots[1:]):
        if left["iter"] <= it <= right["iter"]:
            span = max(right["iter"] - left["iter"], 1.0e-9)
            alpha = (it - left["iter"]) / span
            return {
                axis: (
                    float(left[axis][0] + alpha * (right[axis][0] - left[axis][0])),
                    float(left[axis][1] + alpha * (right[axis][1] - left[axis][1])),
                )
                for axis in _AXES
            }
    return {axis: (float(knots[-1][axis][0]), float(knots[-1][axis][1])) for axis in _AXES}


class LopeVelCommand(RLGymVelCommand):
    """RLGymVelCommand with smooth linear speed curriculum and yaw-invariant progress tracking."""

    def __init__(self, cfg, env):
        self._initial_command_ranges = {
            axis: tuple(getattr(cfg.ranges, axis)) for axis in _AXES
        }
        self._curriculum_stages = [dict(stage) for stage in cfg.command_range_curriculum]
        super().__init__(cfg, env)
        self.projected_move_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.commanded_move_distance = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

    def _update_command_range_curriculum(self):
        current_iteration = self._env.common_step_counter / float(self.cfg.num_steps_per_iter)
        self.command_ranges = interpolate_command_ranges(
            current_iteration,
            self._initial_command_ranges,
            self._curriculum_stages,
        )
        self.max_lin_vel = self._get_max_lin_vel()

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        if env_ids is None or isinstance(env_ids, slice):
            resolved = torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        else:
            resolved = env_ids
        self.projected_move_distance[resolved] = 0.0
        self.commanded_move_distance[resolved] = 0.0
        return super().reset(env_ids)

    def _update_command(self):
        if self._curriculum_stages:
            self._update_command_range_curriculum()
        super()._update_command()
        cmd_xy = self.velocity_command_b[:, :2]
        cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
        valid_cmd = cmd_speed > 0.1
        cmd_dir = torch.where(
            valid_cmd.unsqueeze(1),
            cmd_xy / cmd_speed.clamp(min=1.0e-6).unsqueeze(1),
            torch.zeros_like(cmd_xy),
        )
        vel_xy = self.robot.data.root_lin_vel_b.torch[:, :2]
        progress_speed = torch.clamp(torch.sum(vel_xy * cmd_dir, dim=1), min=0.0)
        dt = float(self._env.step_dt)
        zeros = torch.zeros_like(progress_speed)
        self.projected_move_distance.add_(torch.where(valid_cmd, progress_speed * dt, zeros))
        self.commanded_move_distance.add_(torch.where(valid_cmd, cmd_speed * dt, zeros))


@configclass
class LopeVelCommandCfg(RLGymVelCommandCfg):
    class_type: type = LopeVelCommand


def lope_velocity_command_cfg():
    """Return one command config. Copies official lists before replacing them."""
    cfg = LopeVelCommandCfg()
    cfg.ranges.lin_vel_x = LOPE_INITIAL_RANGES["lin_vel_x"]
    cfg.ranges.lin_vel_y = LOPE_INITIAL_RANGES["lin_vel_y"]
    cfg.ranges.ang_vel_yaw = LOPE_INITIAL_RANGES["ang_vel_yaw"]
    cfg.command_range_curriculum = [dict(stage) for stage in LOPE_COMMAND_RANGE_CURRICULUM]
    cfg.limit_vel_curriculum = deepcopy(list(OFFICIAL_LIMIT_VEL_CURRICULUM))
    cfg.terrain_max_command_ranges = {
        name: dict(axes) for name, axes in LOPE_TERRAIN_MAX_COMMANDS.items()
    }
    cfg.command_clip_rules = [dict(rule) for rule in LOPE_CLIP_RULES]
    for rule in cfg.command_clip_rules:
        rule["clip"] = dict(rule["clip"])
    cfg.zero_command_curriculum = dict(ZERO_COMMAND_CURRICULUM)
    cfg.resampling_time = RESAMPLING_TIME_S
    cfg.resampling_time_range = (RESAMPLING_TIME_S, RESAMPLING_TIME_S)
    return cfg


@configclass
class CommandsCfg:
    base_velocity = lope_velocity_command_cfg()
