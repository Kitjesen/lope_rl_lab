"""Per-terrain vision parkour curriculum with anti-forgetting anchor columns and clean mastery telemetry."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from go2_rl_lab.tasks.mixed.mdp.curriculums import TerrainLevelsVelGym

from lope_rl_lab.tasks.climb.mdp.curriculums import select_anchor_columns
from lope_rl_lab.tasks.vision.config import (
    VISION_ANCHOR_TERRAINS,
    VISION_CLIMB_DEMOTE_RATIO,
    VISION_CLIMB_PROMOTE_RATIO,
    VISION_STALL_DEMOTE_RATIO,
    VISION_TRAVERSE_PROMOTE_DIST_M,
)
from lope_rl_lab.tasks.vision.mdp.rewards import env_target_climb_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def compute_vision_level_updates(
    *,
    max_z_gain: torch.Tensor,
    target_climb_height: torch.Tensor,
    maximum_distance: torch.Tensor,
    terminated: torch.Tensor,
    projected_move_distance: torch.Tensor,
    commanded_move_distance: torch.Tensor,
    climb_promote_ratio: float = VISION_CLIMB_PROMOTE_RATIO,
    climb_demote_ratio: float = VISION_CLIMB_DEMOTE_RATIO,
    traverse_promote_dist: float = VISION_TRAVERSE_PROMOTE_DIST_M,
    stall_demote_ratio: float = VISION_STALL_DEMOTE_RATIO,
    min_commanded_distance: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(move_up, move_down)`` masks across climb tiles (elevation) and traversal tiles (distance)."""
    is_climb = target_climb_height > 0.05

    climb_up = (max_z_gain >= target_climb_height * climb_promote_ratio) & (~terminated)
    climb_stalled = (commanded_move_distance >= min_commanded_distance) & (
        max_z_gain < target_climb_height * climb_demote_ratio
    )
    climb_down = (terminated | climb_stalled) & (~climb_up)

    trav_up = (maximum_distance > float(traverse_promote_dist)) & (~terminated)
    trav_stalled = (commanded_move_distance >= min_commanded_distance) & (
        projected_move_distance < commanded_move_distance * float(stall_demote_ratio)
    )
    trav_down = (terminated | trav_stalled) & (~trav_up)

    move_up = torch.where(is_climb, climb_up, trav_up)
    move_down = torch.where(is_climb, climb_down, trav_down)
    return move_up, move_down


class LopeVisionCurriculum(TerrainLevelsVelGym):
    """Multi-terrain vision parkour curriculum with per-terrain anchor columns and mastery telemetry."""

    def __init__(self, cfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        n_terrains = len(self._terrain_names)
        self._up_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._down_rate = torch.zeros(n_terrains, dtype=torch.float, device=env.device)
        self._rate_seen = torch.zeros(n_terrains, dtype=torch.bool, device=env.device)

        terrain = env.scene.terrain
        gen_cfg = terrain.cfg.terrain_generator
        self._anchor_masks: dict[str, torch.Tensor] = {}
        if gen_cfg is not None:
            names = list(gen_cfg.sub_terrains.keys())
            props = [float(gen_cfg.sub_terrains[k].proportion) for k in names]
            num_cols = int(gen_cfg.num_cols)
            for tname in VISION_ANCHOR_TERRAINS:
                if tname not in names:
                    continue
                cols = select_anchor_columns(names, props, num_cols, target_name=tname, anchor_count=1)
                if cols:
                    col_t = torch.tensor(cols, dtype=terrain.terrain_types.dtype, device=env.device)
                    self._anchor_masks[tname] = torch.isin(terrain.terrain_types, col_t)

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        gen_cfg = terrain.cfg.terrain_generator
        if gen_cfg is None:
            return {"mean_level": torch.tensor(0.0, device=env.device)}

        terminated_buf = getattr(env, "reset_terminated", None)
        if terminated_buf is None:
            terminated_buf = env.termination_manager.terminated
        terminated = terminated_buf[env_ids].bool()
        target_h = env_target_climb_height(env)[env_ids]

        move_up, move_down = compute_vision_level_updates(
            max_z_gain=command.max_z_gain[env_ids],
            target_climb_height=target_h,
            maximum_distance=command.max_move_distance[env_ids],
            terminated=terminated,
            projected_move_distance=command.projected_move_distance[env_ids],
            commanded_move_distance=command.commanded_move_distance[env_ids],
        )
        terrain.update_env_origins(env_ids, move_up, move_down)

        if isinstance(env_ids, slice):
            resolved_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        else:
            resolved_ids = env_ids
        active_episode = env.episode_length_buf[resolved_ids] > 0

        # Refresh anti-forgetting anchor columns uniformly across [0, max(2, frontier)]
        if len(resolved_ids) > 0:
            for tname, anchor_mask in self._anchor_masks.items():
                is_anchor_reset = anchor_mask[resolved_ids]
                if not bool(is_anchor_reset.any()):
                    continue
                tmask = self._terrain_masks[tname]
                frontier_mask = tmask & (~anchor_mask)
                if bool(frontier_mask.any()):
                    frontier_max = int(terrain.terrain_levels[frontier_mask].max().item())
                else:
                    frontier_max = int(gen_cfg.num_rows - 1)
                upper = max(2, min(int(gen_cfg.num_rows - 1), frontier_max))
                anchor_env_ids = resolved_ids[is_anchor_reset]
                sampled = torch.randint(0, upper + 1, (len(anchor_env_ids),), dtype=terrain.terrain_levels.dtype, device=env.device)
                terrain.terrain_levels[anchor_env_ids] = sampled
                terrain.env_origins[anchor_env_ids] = terrain.terrain_origins[
                    terrain.terrain_levels[anchor_env_ids], terrain.terrain_types[anchor_env_ids]
                ]

        levels = terrain.terrain_levels.float()
        max_level = float(max(1, gen_cfg.num_rows - 1))
        stats: dict[str, torch.Tensor] = {"mean_level": torch.mean(levels)}
        for idx, tname in enumerate(self._terrain_names):
            tmask = self._terrain_masks[tname]
            if self._terrain_has_envs[tname]:
                anchor_mask = self._anchor_masks.get(tname)
                eval_mask = (tmask & (~anchor_mask)) if (anchor_mask is not None and bool((tmask & (~anchor_mask)).any())) else tmask
                t_levels = levels[eval_mask]
                mean_lv = torch.mean(t_levels)
                cur_max = torch.max(t_levels)
                self._max_levels_reached[idx] = torch.maximum(self._max_levels_reached[idx], cur_max)
                top_ratio = torch.mean((t_levels >= max_level - 1.5).float())

                reset_mask = eval_mask[resolved_ids] & active_episode
                if bool(reset_mask.any()):
                    b_up = move_up[reset_mask].float().mean()
                    b_down = move_down[reset_mask].float().mean()
                    if not bool(self._rate_seen[idx]):
                        self._up_rate[idx] = b_up
                        self._down_rate[idx] = b_down
                        self._rate_seen[idx] = True
                    else:
                        self._up_rate[idx] = 0.9 * self._up_rate[idx] + 0.1 * b_up
                        self._down_rate[idx] = 0.9 * self._down_rate[idx] + 0.1 * b_down
            else:
                mean_lv = torch.tensor(-1.0, device=env.device)
                top_ratio = torch.tensor(0.0, device=env.device)

            stats[f"{tname}/mean_level"] = mean_lv
            stats[f"{tname}/max_level"] = self._max_levels_reached[idx]
            stats[f"{tname}/top_ratio"] = top_ratio
            stats[f"{tname}/up_rate"] = self._up_rate[idx]
            stats[f"{tname}/down_rate"] = self._down_rate[idx]
        return stats


__all__ = ["LopeVisionCurriculum", "compute_vision_level_updates"]
