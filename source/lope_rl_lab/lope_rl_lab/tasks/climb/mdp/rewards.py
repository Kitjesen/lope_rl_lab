"""Blind-climb guidance, summit completion, anti-dodge velocity tracking, and posture guardrails."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards

from lope_rl_lab.assets.lope_cfg import BASE_HEIGHT_TARGET_M, STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.config import (
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_ON_SUMMIT_HEIGHT_STD,
    CLIMB_ON_SUMMIT_TILT_STD,
    CLIMB_SUMMIT_CLEARANCE_M,
    CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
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


def compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, desired_yaw, is_climb, std: float):
    """Pure tensor helper: world-heading-aligned velocity tracking on climb tiles, body-frame elsewhere.

    When commanded straight forward into a vertical wall, turning 90 deg to run parallel along
    the wall produces ~0.01 reward instead of full +1.0, closing the wall-dodging exploit while
    leaving flat/stairs tracking and commanded yaw turns completely unchanged.
    """
    err_body = torch.sum(torch.square(cmd_xy - lin_vel_b[:, :2]), dim=1)
    cy = torch.cos(desired_yaw)
    sy = torch.sin(desired_yaw)
    des_vx_w = cy * cmd_xy[:, 0] - sy * cmd_xy[:, 1]
    des_vy_w = sy * cmd_xy[:, 0] + cy * cmd_xy[:, 1]
    err_world = torch.square(des_vx_w - lin_vel_w[:, 0]) + torch.square(des_vy_w - lin_vel_w[:, 1])
    error = torch.where(is_climb, err_world, err_body)
    return torch.exp(-error / (float(std) ** 2))


def track_lin_vel_xy_anti_dodge(env, std: float, command_name: str, asset_cfg) -> torch.Tensor:
    """Velocity tracking that blocks 90-degree wall dodging on climb tiles."""
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_b = tensor(robot.data.root_lin_vel_b)
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    return compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, cmd.desired_yaw, is_climb, std)


def compute_absolute_height_progress(dz, target_h, is_climb, upright, ref_m: float = CLIMB_HEIGHT_PROGRESS_REF_M):
    """Pure tensor helper: absolute elevation ``min(clamp(dz, 0), target_h) / ref_m`` on climb tiles.

    Strictly capped at ``target_h`` (no overshoot leaping bonus) while scaling linearly with
    true climbed height so 60-70 cm platforms outscore 35 cm platforms.
    """
    clamped = torch.minimum(torch.clamp(dz, min=0.0), torch.clamp(target_h, min=0.0))
    score = clamped / float(ref_m)
    return torch.where(is_climb & upright, score, torch.zeros_like(score))


def climb_height_progress(env) -> torch.Tensor:
    """Absolute elevation progress ``min(clamp(dz, 0), H) / 0.50`` on climb tiles (capped at H)."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    dz = tensor(robot.data.root_pos_w)[:, 2] - (env.scene.env_origins[:, 2] + STANDING_HEIGHT_M)
    upright = (-tensor(robot.data.projected_gravity_b)[:, 2]) > 0.0
    return compute_absolute_height_progress(dz, target_h, is_climb, upright)


def compute_summit_success_pulse(
    root_z,
    origin_z,
    target_h,
    is_climb,
    gravity_b,
    already_reached,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    min_upright: float = CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
):
    """Pure tensor helper: one-time milestone pulse on first upright summit completion per episode."""
    upright = (-gravity_b[:, 2]) >= float(min_upright)
    on_summit_now = is_climb & upright & (root_z >= origin_z + target_h + float(clearance_m))
    just_reached = on_summit_now & (~already_reached)
    updated_reached = already_reached | on_summit_now
    return just_reached.float(), updated_reached


def climb_summit_success(env, command_name: str = "base_velocity") -> torch.Tensor:
    """One-time upright summit completion reward (fires at most once per episode)."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    gravity_b = tensor(robot.data.projected_gravity_b)
    cmd = env.command_manager.get_term(command_name)
    pulse, updated = compute_summit_success_pulse(
        root_z=root_z,
        origin_z=origin_z,
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=gravity_b,
        already_reached=cmd.summit_reached,
    )
    cmd.summit_reached.copy_(updated)
    return pulse


def compute_on_summit_clean(
    root_z,
    origin_z,
    target_h,
    is_climb,
    gravity_b,
    target_height: float = BASE_HEIGHT_TARGET_M,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    tilt_std: float = CLIMB_ON_SUMMIT_TILT_STD,
    height_std: float = CLIMB_ON_SUMMIT_HEIGHT_STD,
):
    """Pure tensor helper: posture-gated summit hold reward (full score only when level & nominal height)."""
    on_summit = is_climb & (root_z >= origin_z + target_h + float(clearance_m)) & ((-gravity_b[:, 2]) > 0.5)
    tilt_sq = torch.sum(torch.square(gravity_b[:, :2]), dim=1)
    rel_height = root_z - (origin_z + target_h)
    height_err_sq = torch.square(rel_height - float(target_height))
    posture_gate = torch.exp(-tilt_sq / (float(tilt_std) ** 2)) * torch.exp(
        -height_err_sq / (float(height_std) ** 2)
    )
    return torch.where(on_summit, posture_gate, torch.zeros_like(posture_gate))


def on_summit_clean(env, asset_cfg, target_height: float = BASE_HEIGHT_TARGET_M) -> torch.Tensor:
    """Reward standing/trotting cleanly on top of the climbed platform in nominal dog posture."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene[asset_cfg.name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    gravity_b = tensor(robot.data.projected_gravity_b)
    return compute_on_summit_clean(
        root_z=root_z,
        origin_z=origin_z,
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=gravity_b,
        target_height=target_height,
    )


def climb_aware_undesired_contacts(
    env,
    sensor_cfg,
    normal_threshold: float,
    climb_threshold: float,
    climb_scale: float = 0.5,
) -> torch.Tensor:
    """Strict contact penalty on flat/stairs/summit; allow light tactile probing during vertical ascent."""
    normal_pen = go2_rewards.undesired_contacts(env, threshold=normal_threshold, sensor_cfg=sensor_cfg)
    climb_pen = go2_rewards.undesired_contacts(env, threshold=climb_threshold, sensor_cfg=sensor_cfg)
    target_h = env_target_climb_height(env)
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    in_ascent = (target_h > 0.05) & (root_z < origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    return torch.where(in_ascent, climb_pen * float(climb_scale), normal_pen)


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


__all__ = [
    "body_roll_l2",
    "climb_aware_undesired_contacts",
    "climb_height_progress",
    "climb_summit_success",
    "compute_absolute_height_progress",
    "compute_anti_dodge_lin_vel_exp",
    "compute_on_summit_clean",
    "compute_summit_success_pulse",
    "env_target_climb_height",
    "flat_or_summit_base_height_l2",
    "flat_or_summit_orientation_l2",
    "on_summit_clean",
    "track_lin_vel_xy_anti_dodge",
]
