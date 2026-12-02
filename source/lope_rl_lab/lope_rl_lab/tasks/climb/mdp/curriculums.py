"""Elevation-based curriculum for Lope high-platform climbing (10 cm -> 70 cm) & GB stairs (5 cm -> 25 cm)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym

from lope_rl_lab.tasks.climb.config import (
    CLIMB_DEMOTE_HEIGHT_RATIO,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_PROMOTE_HEIGHT_RATIO,
    CLIMB_STAIRS_PROMOTE_DISTANCE_M,
)
from lope_rl_lab.tasks.climb.mdp.rewards import env_is_stairs, env_target_climb_height
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.mdp.curriculums import compute_terrain_level_updates

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def compute_climb_level_updates(
    max_z_gain,
    target_height,
    is_climb_tile,
    terminated,
    maximum_distance,
    terrain_length: float,
    projected_move_distance,
    commanded_move_distance,
    promote_ratio: float = CLIMB_PROMOTE_HEIGHT_RATIO,
    demote_ratio: float = CLIMB_DEMOTE_HEIGHT_RATIO,
    min_commanded_distance: float = 1.0,
    is_stairs_tile=None,
    stairs_promote_distance: float = CLIMB_STAIRS_PROMOTE_DISTANCE_M,
):
    """Promote climb tiles on >=85% H ascent, stairs on >3.6 m (~10 steps), and flat on >half-tile."""
    flat_up, flat_down = compute_terrain_level_updates(
        maximum_distance=maximum_distance,
        terrain_length=terrain_length,
        terminated=terminated,
        projected_move_distance=projected_move_distance,
        commanded_move_distance=commanded_move_distance,
        min_commanded_distance=min_commanded_distance,
    )
    climb_up = (max_z_gain >= target_height * promote_ratio) & (~terminated)
    stalled_low = (commanded_move_distance >= min_commanded_distance) & (
        max_z_gain < target_height * demote_ratio
    )
    climb_down = (terminated | stalled_low) & (~climb_up)

    if is_stairs_tile is not None:
        stair_up, stair_down = compute_terrain_level_updates(
            maximum_distance=maximum_distance,
            terrain_length=2.0 * float(stairs_promote_distance),
            terminated=terminated,
            projected_move_distance=projected_move_distance,
            commanded_move_distance=commanded_move_distance,
            min_commanded_distance=min_commanded_distance,
        )
        non_climb_stairs = is_stairs_tile & (~is_climb_tile)
        non_climb_flat = (~is_climb_tile) & (~is_stairs_tile)
        move_up = (is_climb_tile & climb_up) | (non_climb_stairs & stair_up) | (non_climb_flat & flat_up)
        move_down = (is_climb_tile & climb_down) | (non_climb_stairs & stair_down) | (non_climb_flat & flat_down)
    else:
        move_up = (is_climb_tile & climb_up) | ((~is_climb_tile) & flat_up)
        move_down = (is_climb_tile & climb_down) | ((~is_climb_tile) & flat_down)
    return move_up, move_down


class LopeClimbCurriculum(TerrainLevelsVelGym):
    """Elevation & stair curriculum logging level, climbed height (cm), H40+/H50+/H60+, and up/down rates."""

    def __init__(self, cfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
    ) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        terrain_generator = terrain.cfg.terrain_generator
        if terrain_generator is None:
            return {"mean_level": torch.tensor(0.0, device=env.device)}

        sub_terrain_border_width = getattr(terrain_generator, "sub_terrain_border_width", 0.0) or 0.0
        terrain_length = max(0.0, terrain_generator.size[0] - 2.0 * sub_terrain_border_width)

        terminated_buf = getattr(env, "reset_terminated", None)
        if terminated_buf is None:
            terminated_buf = env.termination_manager.terminated
        terminated = terminated_buf[env_ids].bool()

        target_h = env_target_climb_height(env)[env_ids]
        is_climb = target_h > 0.05
        is_stairs = env_is_stairs(env)[env_ids]

        move_up, move_down = compute_climb_level_updates(
            max_z_gain=command.max_z_gain[env_ids],
            target_height=target_h,
            is_climb_tile=is_climb,
            terminated=terminated,
            maximum_distance=command.max_move_distance[env_ids],
            terrain_length=terrain_length,
            projected_move_distance=command.projected_move_distance[env_ids],
            commanded_move_distance=command.commanded_move_distance[env_ids],
            is_stairs_tile=is_stairs,
        )
        terrain.update_env_origins(env_ids, move_up, move_down)

        if isinstance(env_ids, slice):
            resolved_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        else:
            resolved_ids = env_ids
        active_episode = env.episode_length_buf[resolved_ids] > 0

        levels = terrain.terrain_levels.float()
        num_rows = int(terrain_generator.num_rows)
        max_level = float(max(0, num_rows - 1))
        h_min, h_max = CLIMB_HEIGHT_RANGE_M
        heights_cm = (h_min + (levels / max(1.0, max_level)) * (h_max - h_min)) * 100.0

        statistics = {
            "mean_level": torch.mean(levels),
            "mean_height_cm": torch.mean(heights_cm),
        }
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            terrain_mask = self._terrain_masks[terrain_name]
            if self._terrain_has_envs[terrain_name]:
                t_levels = levels[terrain_mask]
                t_heights_cm = heights_cm[terrain_mask]
                mean_level = torch.mean(t_levels)
                mean_h_cm = torch.mean(t_heights_cm)
                current_max_level = torch.max(t_levels)
                self._max_levels_reached[terrain_index] = torch.maximum(
                    self._max_levels_reached[terrain_index], current_max_level
                )
                max_h_cm = torch.tensor(
                    climb_level_height_m(int(self._max_levels_reached[terrain_index].item()), num_rows) * 100.0,
                    device=env.device,
                )
                h40_plus_ratio = torch.mean((t_heights_cm >= 39.5).float())
                h50_plus_ratio = torch.mean((t_heights_cm >= 49.5).float())
                h60_plus_ratio = torch.mean((t_heights_cm >= 59.5).float())
                h70_plus_ratio = torch.mean((t_heights_cm >= 69.5).float())
                h80_plus_ratio = torch.mean((t_heights_cm >= 79.5).float())
                h90_plus_ratio = torch.mean((t_heights_cm >= 89.5).float())
                reset_mask = terrain_mask[resolved_ids] & active_episode
                if bool(reset_mask.any()):
                    batch_up = move_up[reset_mask].float().mean()
                    batch_down = move_down[reset_mask].float().mean()
                    if not bool(self._rate_seen[terrain_index]):
                        self._up_rate[terrain_index] = batch_up
                        self._down_rate[terrain_index] = batch_down
                        self._rate_seen[terrain_index] = True
                    else:
                        self._up_rate[terrain_index] = 0.9 * self._up_rate[terrain_index] + 0.1 * batch_up
                        self._down_rate[terrain_index] = 0.9 * self._down_rate[terrain_index] + 0.1 * batch_down
            else:
                mean_level = torch.tensor(-1.0, device=env.device)
                mean_h_cm = torch.tensor(0.0, device=env.device)
                max_h_cm = torch.tensor(0.0, device=env.device)
                h40_plus_ratio = torch.tensor(0.0, device=env.device)
                h50_plus_ratio = torch.tensor(0.0, device=env.device)
                h60_plus_ratio = torch.tensor(0.0, device=env.device)
                h70_plus_ratio = torch.tensor(0.0, device=env.device)
                h80_plus_ratio = torch.tensor(0.0, device=env.device)
                h90_plus_ratio = torch.tensor(0.0, device=env.device)

            statistics[f"{terrain_name}/mean_level"] = mean_level
            statistics[f"{terrain_name}/mean_height_cm"] = mean_h_cm
            statistics[f"{terrain_name}/max_level_reached"] = self._max_levels_reached[terrain_index]
            statistics[f"{terrain_name}/max_height_cm_reached"] = max_h_cm
            statistics[f"{terrain_name}/h40_plus_ratio"] = h40_plus_ratio
            statistics[f"{terrain_name}/h50_plus_ratio"] = h50_plus_ratio
            statistics[f"{terrain_name}/h60_plus_ratio"] = h60_plus_ratio
            statistics[f"{terrain_name}/h70_plus_ratio"] = h70_plus_ratio
            statistics[f"{terrain_name}/h80_plus_ratio"] = h80_plus_ratio
            statistics[f"{terrain_name}/h90_plus_ratio"] = h90_plus_ratio
            statistics[f"{terrain_name}/up_rate"] = self._up_rate[terrain_index]
            statistics[f"{terrain_name}/down_rate"] = self._down_rate[terrain_index]
        return statistics


__all__ = ["LopeClimbCurriculum", "compute_climb_level_updates"]
