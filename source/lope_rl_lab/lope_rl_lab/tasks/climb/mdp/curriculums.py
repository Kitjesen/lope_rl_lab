"""Elevation-based curriculum for Lope high-platform climbing (10 cm -> 100 cm) with anti-forgetting anchors."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym

from lope_rl_lab.tasks.climb.config import (
    CLIMB_ANCHOR_COL_COUNT,
    CLIMB_ANCHOR_MAX_HEIGHT_M,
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
    """Promote climb tiles on >=85% H ascent, demote below 65% H or fall, stairs on >3.6 m, flat on >half-tile."""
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


def select_anchor_columns(
    sub_terrain_names: Sequence[str],
    proportions: Sequence[float],
    num_cols: int,
    target_name: str = "box_ring_up",
    anchor_count: int = CLIMB_ANCHOR_COL_COUNT,
) -> list[int]:
    """Deterministically pick the first ``anchor_count`` columns belonging to ``target_name`` as anti-forgetting anchors."""
    if int(anchor_count) <= 0 or int(num_cols) <= 0 or not sub_terrain_names:
        return []
    total = max(1.0e-9, sum(float(p) for p in proportions))
    cum = []
    running = 0.0
    for p in proportions:
        running += float(p) / total
        cum.append(running)
    matched: list[int] = []
    for col in range(int(num_cols)):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = 0
        while sub_idx < len(cum) - 1 and edge > cum[sub_idx]:
            sub_idx += 1
        if sub_terrain_names[sub_idx] == target_name:
            matched.append(col)
    if len(matched) <= 1:
        return []
    return matched[: min(int(anchor_count), len(matched) - 1)]


def compute_anchor_level_override(
    current_levels: torch.Tensor,
    is_anchor: torch.Tensor,
    rand_levels: torch.Tensor,
    max_anchor_row: int,
) -> torch.Tensor:
    """Replace anchor-env terrain levels with uniform [0, max_anchor_row] samples while leaving frontier envs untouched."""
    clamped = torch.clamp(rand_levels.to(dtype=current_levels.dtype, device=current_levels.device), 0, int(max_anchor_row))
    return torch.where(is_anchor, clamped, current_levels)


class LopeClimbCurriculum(TerrainLevelsVelGym):
    """Elevation curriculum with anti-jam 65% demotion, 33% uniform 10-80 cm anti-forgetting anchors, and frontier stats."""

    def __init__(self, cfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)

        terrain = env.scene.terrain
        gen_cfg = terrain.cfg.terrain_generator
        self._anchor_env_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._anchor_max_row = 0
        self._anchor_min_upper_row = 0
        self._box_terrain_index = (
            self._terrain_names.index("box_ring_up") if "box_ring_up" in self._terrain_names else -1
        )
        if gen_cfg is not None:
            names = list(gen_cfg.sub_terrains.keys())
            props = [float(gen_cfg.sub_terrains[k].proportion) for k in names]
            anchor_cols = select_anchor_columns(
                names, props, int(gen_cfg.num_cols), target_name="box_ring_up", anchor_count=CLIMB_ANCHOR_COL_COUNT
            )
            if anchor_cols:
                anchor_col_t = torch.tensor(anchor_cols, dtype=terrain.terrain_types.dtype, device=env.device)
                self._anchor_env_mask = torch.isin(terrain.terrain_types, anchor_col_t)
            num_rows = int(gen_cfg.num_rows)
            h_min, h_max = CLIMB_HEIGHT_RANGE_M
            span = max(1.0e-6, float(h_max - h_min))
            self._anchor_max_row = min(
                num_rows - 1,
                max(0, int(round((float(CLIMB_ANCHOR_MAX_HEIGHT_M) - float(h_min)) / span * max(1, num_rows - 1)))),
            )
            self._anchor_min_upper_row = min(
                self._anchor_max_row,
                max(0, int(round((0.70 - float(h_min)) / span * max(1, num_rows - 1)))),
            )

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

        # Refresh anti-forgetting anchor columns uniformly across [10 cm, min(80 cm, current frontier)]
        if bool(self._anchor_env_mask.any()) and len(resolved_ids) > 0:
            is_anchor_reset = self._anchor_env_mask[resolved_ids]
            if bool(is_anchor_reset.any()):
                box_max = (
                    int(self._max_levels_reached[self._box_terrain_index].item())
                    if self._box_terrain_index >= 0
                    else self._anchor_max_row
                )
                upper_row = min(self._anchor_max_row, max(self._anchor_min_upper_row, box_max))
                rand_lvls = torch.randint(
                    0,
                    upper_row + 1,
                    (len(resolved_ids),),
                    device=env.device,
                    dtype=terrain.terrain_levels.dtype,
                )
                overridden = compute_anchor_level_override(
                    terrain.terrain_levels[resolved_ids],
                    is_anchor_reset,
                    rand_lvls,
                    max_anchor_row=upper_row,
                )
                terrain.terrain_levels[resolved_ids] = overridden
                anchor_ids = resolved_ids[is_anchor_reset]
                terrain.env_origins[anchor_ids] = terrain.terrain_origins[
                    terrain.terrain_levels[anchor_ids], terrain.terrain_types[anchor_ids]
                ]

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
                frontier_mask = terrain_mask & (~self._anchor_env_mask)
                if terrain_name == "box_ring_up" and bool(frontier_mask.any()):
                    f_heights_cm = heights_cm[frontier_mask]
                    statistics[f"{terrain_name}/frontier_mean_height_cm"] = torch.mean(f_heights_cm)
                    statistics[f"{terrain_name}/frontier_h80_plus_ratio"] = torch.mean((f_heights_cm >= 79.5).float())
                    statistics[f"{terrain_name}/frontier_h90_plus_ratio"] = torch.mean((f_heights_cm >= 89.5).float())
                    reset_mask = frontier_mask[resolved_ids] & active_episode
                else:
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


__all__ = [
    "LopeClimbCurriculum",
    "compute_anchor_level_override",
    "compute_climb_level_updates",
    "select_anchor_columns",
]
