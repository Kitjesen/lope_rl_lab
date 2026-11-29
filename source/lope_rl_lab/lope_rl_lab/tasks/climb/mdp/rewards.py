"""Posture-first regularization terms for blind high-platform climbing (zero climb-hacking rewards)."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards

from lope_rl_lab.tasks.climb.config import (
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_SUMMIT_CLEARANCE_M,
)
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor

_CLIMB_SUB_TERRAINS = ("box_ring_up", "stepped_high_platform")


def _build_climb_tile_lookup(env):
    """Cache per-row target heights and per-column high-platform mask on ``env``."""
    cache = getattr(env, "_lope_climb_lookup", None)
    if cache is not None:
        return cache

    terrain = env.scene.terrain
    gen_cfg = terrain.cfg.terrain_generator
    num_rows = int(gen_cfg.num_rows)
    num_cols = int(gen_cfg.num_cols)
    row_heights = torch.tensor(
        [climb_level_height_m(r, num_rows, CLIMB_HEIGHT_RANGE_M) for r in range(num_rows)],
        dtype=torch.float32,
        device=env.device,
    )

    sub_terrains = gen_cfg.sub_terrains
    names = list(sub_terrains.keys())
    props = torch.tensor([float(sub_terrains[k].proportion) for k in names], dtype=torch.float64)
    props = props / torch.clamp(props.sum(), min=1.0e-9)
    cum = torch.cumsum(props, dim=0)
    col_is_climb = torch.zeros(num_cols, dtype=torch.bool, device=env.device)
    for col in range(num_cols):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = int(torch.searchsorted(cum, torch.tensor(edge, dtype=torch.float64)).item())
        sub_idx = min(sub_idx, len(names) - 1)
        col_is_climb[col] = names[sub_idx] in _CLIMB_SUB_TERRAINS

    cache = (row_heights, col_is_climb)
    env._lope_climb_lookup = cache
    return cache


def env_target_climb_height(env) -> torch.Tensor:
    """Return per-env target wall height ``H`` in meters (``0.0`` on flat/stairs tiles)."""
    row_heights, col_is_climb = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    levels = terrain.terrain_levels.long().clamp(0, len(row_heights) - 1)
    types = terrain.terrain_types.long().clamp(0, len(col_is_climb) - 1)
    heights = row_heights[levels]
    return torch.where(col_is_climb[types], heights, torch.zeros_like(heights))


def body_roll_l2(env, asset_cfg) -> torch.Tensor:
    """Penalize lateral body roll (``g_y^2``) everywhere while leaving sagittal pitch free for climbing."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    return torch.square(g_b[:, 1])


def flat_or_summit_orientation_l2(env, asset_cfg) -> torch.Tensor:
    """Keep torso level (``g_x^2 + g_y^2``) on flat/stairs tiles and once standing on top of a platform."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    tilt = torch.sum(torch.square(g_b[:, :2]), dim=1)
    target_h = env_target_climb_height(env)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    on_non_climb = target_h <= 0.05
    on_summit = (target_h > 0.05) & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    return torch.where(on_non_climb | on_summit, tilt, torch.zeros_like(tilt))


def flat_or_summit_base_height_l2(
    env,
    target_height: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
) -> torch.Tensor:
    """Apply nominal base height regularization on flat/stairs or after landing on the summit."""
    penalty = go2_rewards.base_height_l2(
        env,
        target_height=target_height,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        x_range=x_range,
        y_range=y_range,
    )
    target_h = env_target_climb_height(env)
    root_z = tensor(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    on_non_climb = target_h <= 0.05
    on_summit = (target_h > 0.05) & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    return torch.where(on_non_climb | on_summit, penalty, torch.zeros_like(penalty))


def compute_bilateral_symmetry_penalty(joint_pos_12, projected_gravity_b, is_climb_tile):
    """Pure tensor/array helper for bilateral thigh/calf mirror symmetry during pitched climbs.

    Expects canonical ``JOINT_NAMES`` order:
    ``(fr_hip, fr_thigh, fr_calf, fl_hip, fl_thigh, fl_calf, rr_hip, rr_thigh, rr_calf, rl_hip, rl_thigh, rl_calf)``.
    Because left thigh/calf axes are negated in Lope's URDF, exact mirror symmetry satisfies
    ``q_right + q_left == 0``. Active only when pitched up on climb tiles so flat/stair trotting is untouched.
    """
    pitch_mag = torch.abs(projected_gravity_b[:, 0])
    gate = torch.clamp((pitch_mag - 0.25) / 0.25, min=0.0, max=1.0)
    front_thigh = joint_pos_12[:, 1] + joint_pos_12[:, 4]
    front_calf = joint_pos_12[:, 2] + joint_pos_12[:, 5]
    rear_thigh = joint_pos_12[:, 7] + joint_pos_12[:, 10]
    rear_calf = joint_pos_12[:, 8] + joint_pos_12[:, 11]
    asym = front_thigh.square() + front_calf.square() + rear_thigh.square() + rear_calf.square()
    return torch.where(is_climb_tile, gate * asym, torch.zeros_like(asym))


def climb_bilateral_symmetry_l2(env, asset_cfg) -> torch.Tensor:
    """Encourage symmetric front-pair and rear-pair leg drive when rearing/vaulting a platform."""
    robot = env.scene[asset_cfg.name]
    q = tensor(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    g_b = tensor(robot.data.projected_gravity_b)
    is_climb = env_target_climb_height(env) > 0.05
    return compute_bilateral_symmetry_penalty(q, g_b, is_climb)


__all__ = [
    "body_roll_l2",
    "climb_bilateral_symmetry_l2",
    "compute_bilateral_symmetry_penalty",
    "env_target_climb_height",
    "flat_or_summit_base_height_l2",
    "flat_or_summit_orientation_l2",
]
