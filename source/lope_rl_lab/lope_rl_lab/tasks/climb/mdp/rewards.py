"""Dense tactile-rearing and elevation-progress rewards for blind high-platform climbing."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards

from lope_rl_lab.assets.lope_cfg import STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.config import (
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_SUMMIT_CLEARANCE_M,
    CLIMB_SUMMIT_MIN_UPRIGHT,
    CLIMB_TERRAIN,
)
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor


def _build_climb_tile_lookup(env):
    """Cache per-row target heights and per-column climb mask on ``env``."""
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
        col_is_climb[col] = names[sub_idx] != "flat"

    cache = (row_heights, col_is_climb)
    env._lope_climb_lookup = cache
    return cache


def env_target_climb_height(env) -> torch.Tensor:
    """Return per-env target wall height ``H`` in meters (``0.0`` on flat tiles)."""
    row_heights, col_is_climb = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    levels = terrain.terrain_levels.long().clamp(0, len(row_heights) - 1)
    types = terrain.terrain_types.long().clamp(0, len(col_is_climb) - 1)
    heights = row_heights[levels]
    return torch.where(col_is_climb[types], heights, torch.zeros_like(heights))


def climb_height_progress(env) -> torch.Tensor:
    """Dense elevation progress ``clamp(dz / H, 0, 1.15)`` on climb tiles while not flipped upside down."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    dz = tensor(robot.data.root_pos_w)[:, 2] - (env.scene.env_origins[:, 2] + STANDING_HEIGHT_M)
    not_inverted = (-tensor(robot.data.projected_gravity_b)[:, 2]) > -0.25
    frac = torch.clamp(dz / torch.clamp(target_h, min=0.10), min=0.0, max=1.15)
    return torch.where(is_climb & not_inverted, frac, torch.zeros_like(frac))


def climb_ratchet_progress(env) -> torch.Tensor:
    """APEX-style ratchet reward: rewards only strictly new personal-best elevation gains per episode."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    not_inverted = (-tensor(robot.data.projected_gravity_b)[:, 2]) > -0.25
    cmd = env.command_manager.get_term("base_velocity")
    delta_z = torch.clamp(cmd.z_ratchet_delta, min=0.0, max=0.15)
    frac_delta = delta_z / torch.clamp(target_h, min=0.10)
    return torch.where(is_climb & not_inverted, frac_delta, torch.zeros_like(frac_delta))


def on_high_platform_bonus(
    env,
    height_margin: float = CLIMB_SUMMIT_CLEARANCE_M,
    min_upright: float = CLIMB_SUMMIT_MIN_UPRIGHT,
) -> torch.Tensor:
    """Strong steady attractor once the robot stands upright on top of the target platform."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    upright = (-tensor(robot.data.projected_gravity_b)[:, 2]) >= min_upright
    on_top = is_climb & (root_z >= origin_z + target_h + height_margin) & upright
    return on_top.to(root_z.dtype)


def wall_climb_front_reach(env, asset_cfg, stall_speed_ratio: float = 0.35) -> torch.Tensor:
    """Tactile rearing catalyst: when commanded forward yet blocked by a wall, reward lifting front feet."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    not_on_top = root_z < (origin_z + target_h + 0.10)

    cmd = tensor(env.command_manager.get_command("base_velocity"))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd, dim=-1)
    moving_cmd = cmd_speed > 0.15
    cmd_dir = torch.where(
        moving_cmd.unsqueeze(-1),
        cmd / torch.clamp(cmd_speed, min=1.0e-6).unsqueeze(-1),
        torch.zeros_like(cmd),
    )
    vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
    proj_speed = torch.sum(vel_xy * cmd_dir, dim=-1)
    stalled_at_wall = moving_cmd & (proj_speed < stall_speed_ratio * cmd_speed)

    front_z = tensor(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2].mean(dim=-1)
    reach_frac = torch.clamp((front_z - origin_z) / torch.clamp(target_h, min=0.15), min=0.0, max=1.05)
    active = is_climb & not_on_top & stalled_at_wall
    return torch.where(active, reach_frac, torch.zeros_like(reach_frac))


def flat_or_summit_base_height_l2(
    env,
    target_height: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
) -> torch.Tensor:
    """Apply nominal base height regularization on flat ground or after landing on the summit."""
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
    on_flat = target_h <= 0.05
    on_summit = (target_h > 0.05) & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    return torch.where(on_flat | on_summit, penalty, torch.zeros_like(penalty))


def hard_impact_contacts(env, threshold: float, sensor_cfg) -> torch.Tensor:
    """Count bodies exceeding a high impact force threshold (allows gentle wall-brushing)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    peak_force = torch.linalg.norm(forces, dim=-1).max(dim=1)[0]
    return torch.sum((peak_force > threshold).to(peak_force.dtype), dim=1)


__all__ = [
    "climb_height_progress",
    "climb_ratchet_progress",
    "env_target_climb_height",
    "flat_or_summit_base_height_l2",
    "hard_impact_contacts",
    "on_high_platform_bonus",
    "wall_climb_front_reach",
]
