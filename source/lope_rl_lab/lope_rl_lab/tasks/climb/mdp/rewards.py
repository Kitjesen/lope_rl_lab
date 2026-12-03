"""Pure-blind asymmetric climb guidance, level-torso rhythmic trot on 20 cm stairs (fwd & rev), silky 70 cm ascent."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.config import (
    CLIMB_ACTIVE_ZONE_DZ_M,
    CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_Y_M,
    CLIMB_ACTIVE_ZONE_SPAN_M,
    CLIMB_BASE_HEIGHT_TARGET_M,
    CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S,
    CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S,
    CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N,
    CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N,
    CLIMB_FRONT_SYNC_DEADBAND_RAD,
    CLIMB_FRONT_SYNC_MIN_DZ_M,
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_ON_SUMMIT_HEIGHT_STD,
    CLIMB_ON_SUMMIT_TILT_STD,
    CLIMB_REAR_SYNC_SCALE,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_REBOUND_L1_WEIGHT,
    CLIMB_REBOUND_L2_WEIGHT,
    CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO,
    CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N,
    CLIMB_STAIR_STALL_MIN_VX_MPS,
    CLIMB_STAIRS_BASE_HEIGHT_SCALE,
    CLIMB_STAIRS_BASE_HEIGHT_TARGET_M,
    CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE,
    CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT,
    CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT,
    CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N,
    CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE,
    CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE,
    CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT,
    CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE,
    CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N,
    CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE,
    CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN,
    CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE,
    CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
    CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
    CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    CLIMB_STAIRS_FEET_AIR_TIME_MAX_S,
    CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S,
    CLIMB_STAIRS_FEET_REGULATION_SCALE,
    CLIMB_STAIRS_PROGRESS_MAX_M,
    CLIMB_STAIRS_PROGRESS_SCALE,
    CLIMB_STAIRS_TROT_GAIT_SYNC_STD,
    CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE,
    CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE,
    CLIMB_STAIRS_UP_PAIR_MEAN_SCALE,
    CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
    CLIMB_STAIRS_UP_PITCH_SCALE,
    CLIMB_STAIRS_UP_TROT_GAIT_SCALE,
    CLIMB_SUMMIT_CLEARANCE_M,
    CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
    CLIMB_SUMMIT_PAUSE_DECAY_S,
    CLIMB_SUMMIT_PAUSE_GRACE_S,
    CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    CLIMB_SUMMIT_PAUSE_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_DECAY_M,
    CLIMB_SUMMIT_RECOIL_MIN_SCALE,
    CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS,
    CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    CLIMB_TALL_WALL_REBOUND_SCALE,
    CLIMB_TALL_WALL_RECOIL_DECAY_M,
    CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    CLIMB_TALL_WALL_THRESHOLD_M,
    CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
    CLIMB_TROT_GAIT_SYNC_STD,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
    CLIMB_WALL_STALL_TOP_MARGIN_M,
    CLIMB_WALL_STALL_VZ_SCALE,
)
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.config import TRACK_LIN_STD
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor

_CLIMB_SUB_TERRAINS = ("box_ring_up", "stepped_high_platform")
_STAIRS_UP_SUB_TERRAINS = ("stairs_up",)
_STAIRS_DOWN_SUB_TERRAINS = ("stairs_down",)
_STAIRS_SUB_TERRAINS = ("stairs_up", "stairs_down")
_HEADING_LOCKED_SUB_TERRAINS = ("box_ring_up", "stepped_high_platform", "stairs_up", "stairs_down")
_HEIGHT_SENSOR_CFG = SceneEntityCfg("height_scanner")


def _build_climb_tile_lookup(env):
    """Cache per-row target heights and per-column climb / stairs_up / stairs_down / heading-locked masks."""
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
    col_is_stairs_up = torch.zeros(num_cols, dtype=torch.bool, device=env.device)
    col_is_stairs_down = torch.zeros(num_cols, dtype=torch.bool, device=env.device)
    col_is_heading_locked = torch.zeros(num_cols, dtype=torch.bool, device=env.device)
    for col in range(num_cols):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = int(torch.searchsorted(cum, torch.tensor(edge, dtype=torch.float64)).item())
        sub_idx = min(sub_idx, len(names) - 1)
        col_is_climb[col] = names[sub_idx] in _CLIMB_SUB_TERRAINS
        col_is_stairs_up[col] = names[sub_idx] in _STAIRS_UP_SUB_TERRAINS
        col_is_stairs_down[col] = names[sub_idx] in _STAIRS_DOWN_SUB_TERRAINS
        col_is_heading_locked[col] = names[sub_idx] in _HEADING_LOCKED_SUB_TERRAINS

    cache = (row_heights, col_is_climb, col_is_stairs_up, col_is_stairs_down, col_is_heading_locked)
    env._lope_climb_lookup = cache
    return cache


def env_target_climb_height(env) -> torch.Tensor:
    """Return per-env target wall height ``H`` in meters (``0.0`` on flat/stairs tiles)."""
    row_heights, col_is_climb, _, _, _ = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    levels = terrain.terrain_levels.long().clamp(0, len(row_heights) - 1)
    types = terrain.terrain_types.long().clamp(0, len(col_is_climb) - 1)
    heights = row_heights[levels]
    return torch.where(col_is_climb[types], heights, torch.zeros_like(heights))


def env_is_stairs_up(env) -> torch.Tensor:
    """Return True on ascending ``stairs_up`` tiles."""
    _, _, col_is_stairs_up, _, _ = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    types = terrain.terrain_types.long().clamp(0, len(col_is_stairs_up) - 1)
    return col_is_stairs_up[types]


def env_is_stairs_down(env) -> torch.Tensor:
    """Return True on descending ``stairs_down`` tiles."""
    _, _, _, col_is_stairs_down, _ = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    types = terrain.terrain_types.long().clamp(0, len(col_is_stairs_down) - 1)
    return col_is_stairs_down[types]


def env_is_stairs(env) -> torch.Tensor:
    """Return True on either ``stairs_up`` or ``stairs_down`` tiles."""
    return env_is_stairs_up(env) | env_is_stairs_down(env)


def env_is_heading_locked(env) -> torch.Tensor:
    """Return True on high-platform AND stairs tiles so uncommanded sideways/180-deg dodging is blocked."""
    _, _, _, _, col_is_heading_locked = _build_climb_tile_lookup(env)
    terrain = env.scene.terrain
    types = terrain.terrain_types.long().clamp(0, len(col_is_heading_locked) - 1)
    return col_is_heading_locked[types]


def compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, desired_yaw, is_heading_locked, std: float):
    """Pure tensor helper: world-heading-aligned velocity tracking on climb/stairs tiles, body-frame on flat."""
    err_body = torch.sum(torch.square(cmd_xy - lin_vel_b[:, :2]), dim=1)
    cy = torch.cos(desired_yaw)
    sy = torch.sin(desired_yaw)
    des_vx_w = cy * cmd_xy[:, 0] - sy * cmd_xy[:, 1]
    des_vy_w = sy * cmd_xy[:, 0] + cy * cmd_xy[:, 1]
    err_world = torch.square(des_vx_w - lin_vel_w[:, 0]) + torch.square(des_vy_w - lin_vel_w[:, 1])
    error = torch.where(is_heading_locked, err_world, err_body)
    return torch.exp(-error / (float(std) ** 2))


def track_lin_vel_xy_anti_dodge(env, std: float, command_name: str, asset_cfg) -> torch.Tensor:
    """Velocity tracking that blocks uncommanded sideways/180-deg dodging on climb walls and stairs."""
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_b = tensor(robot.data.root_lin_vel_b)
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    heading_locked = env_is_heading_locked(env)
    return compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, cmd.desired_yaw, heading_locked, std)


def compute_active_climb_zone(
    is_climb,
    on_summit,
    dz,
    local_terrain_span,
    span_threshold: float = CLIMB_ACTIVE_ZONE_SPAN_M,
    dz_threshold: float = CLIMB_ACTIVE_ZONE_DZ_M,
):
    """Pure tensor helper: True only when actively near/climbing a vertical wall, False on flat approach/stairs/summit."""
    near_wall_or_lifting = (local_terrain_span >= float(span_threshold)) | (dz >= float(dz_threshold))
    return is_climb & (~on_summit) & near_wall_or_lifting


def _active_climb_zone_mask(env, asset_cfg=None, sensor_cfg=None) -> torch.Tensor:
    """Detect envs actively within Teacher's forward [-0.30, +0.80] m wall horizon or lifting up a wall."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    on_summit = is_climb & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    dz = root_z - (origin_z + STANDING_HEIGHT_M)

    scfg = sensor_cfg if sensor_cfg is not None else _HEIGHT_SENSOR_CFG
    sensor = env.scene[scfg.name]
    near_idx = getattr(env, "_lope_climb_near_ray_idx", None)
    if near_idx is None:
        starts = tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        near_mask = (
            (starts[:, 0] >= -CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M - 1.0e-5)
            & (starts[:, 0] <= CLIMB_ACTIVE_ZONE_SCAN_X_M + 1.0e-5)
            & (torch.abs(starts[:, 1]) <= CLIMB_ACTIVE_ZONE_SCAN_Y_M + 1.0e-5)
        )
        near_idx = torch.nonzero(near_mask, as_tuple=False).reshape(-1)
        env._lope_climb_near_ray_idx = near_idx

    scan = ray_caster_height_scan(env, scfg, offset=0.0)
    scan_near = scan[:, near_idx] if near_idx.numel() > 0 else scan
    finite = torch.isfinite(scan_near)
    high_vals = torch.where(finite, scan_near, torch.full_like(scan_near, -1.0e4))
    low_vals = torch.where(finite, scan_near, torch.full_like(scan_near, 1.0e4))
    span = torch.clamp(high_vals.max(dim=1).values - low_vals.min(dim=1).values, min=0.0)
    span = torch.where(finite.any(dim=1), span, torch.zeros_like(span))
    return compute_active_climb_zone(is_climb, on_summit, dz, span)


def _active_wall_ascent_mask(env, asset_cfg=None, min_dz_m: float = CLIMB_FRONT_SYNC_MIN_DZ_M) -> torch.Tensor:
    """True strictly while lifting up a vertical climb wall (dz >= min_dz_m, not yet on summit)."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    on_summit = is_climb & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    return is_climb & (~on_summit) & (dz >= float(min_dz_m))


def compute_commanded_uphill_mask(
    ray_xy,
    terrain_z_rel,
    cmd_xy,
    uphill_delta_m: float = CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
    min_cmd_mps: float = 0.10,
):
    """Pure tensor helper: True when terrain ahead along body-frame commanded direction is higher than under belly."""
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    safe_speed = torch.clamp(cmd_speed, min=1.0e-6)
    ux = (cmd_xy[:, 0] / safe_speed).unsqueeze(1)
    uy = (cmd_xy[:, 1] / safe_speed).unsqueeze(1)

    rx = ray_xy[:, 0].unsqueeze(0)
    ry = ray_xy[:, 1].unsqueeze(0)
    proj_along = rx * ux + ry * uy
    proj_perp = torch.abs(-rx * uy + ry * ux)

    finite = torch.isfinite(terrain_z_rel)
    safe_z = torch.where(finite, terrain_z_rel, torch.zeros_like(terrain_z_rel))

    ahead_mask = finite & (proj_along >= 0.30) & (proj_along <= 0.80) & (proj_perp <= 0.30)
    under_mask = finite & (torch.abs(rx) <= 0.20) & (torch.abs(ry) <= 0.20)

    ahead_count = ahead_mask.sum(dim=1)
    under_count = under_mask.sum(dim=1)
    z_ahead = (safe_z * ahead_mask.to(safe_z.dtype)).sum(dim=1) / torch.clamp(ahead_count, min=1).to(safe_z.dtype)
    z_under = (safe_z * under_mask.to(safe_z.dtype)).sum(dim=1) / torch.clamp(under_count, min=1).to(safe_z.dtype)

    valid = (cmd_speed > float(min_cmd_mps)) & (ahead_count > 0) & (under_count > 0)
    return valid & ((z_ahead - z_under) >= float(uphill_delta_m))


def _is_commanded_uphill(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    uphill_delta_m: float = CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
) -> torch.Tensor:
    """Detect envs commanded uphill (e.g. reversing back up stairs_down) from yaw-aligned height scan."""
    scfg = sensor_cfg if sensor_cfg is not None else _HEIGHT_SENSOR_CFG
    sensor = env.scene[scfg.name]
    ray_xy = getattr(env, "_lope_climb_ray_xy", None)
    if ray_xy is None:
        starts = tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        ray_xy = starts[:, :2].clone()
        env._lope_climb_ray_xy = ray_xy
    terrain_z_rel = -ray_caster_height_scan(env, scfg, offset=0.0)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    return compute_commanded_uphill_mask(ray_xy, terrain_z_rel, cmd_xy, uphill_delta_m=uphill_delta_m)


def _stairs_ascent_descent_masks(
    env,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    uphill_delta_m: float = CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split stair tiles into effective ascending (stairs_up OR uphill reverse on stairs_down) vs downhill descent."""
    is_su = env_is_stairs_up(env)
    is_sd = env_is_stairs_down(env)
    is_uphill_sd = is_sd & _is_commanded_uphill(
        env, command_name=command_name, sensor_cfg=sensor_cfg, uphill_delta_m=uphill_delta_m
    )
    eff_up = is_su | is_uphill_sd
    eff_down = is_sd & (~is_uphill_sd)
    return eff_up, eff_down


def _summit_velocity_gate(env, command_name: str = "base_velocity", std: float = TRACK_LIN_STD, asset_cfg=None) -> torch.Tensor:
    """Return 1.0 on zero-velocity commands; anti-dodge velocity tracking on active move commands."""
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    lin_vel_b = tensor(robot.data.root_lin_vel_b)
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    heading_locked = env_is_heading_locked(env)
    vel_track = compute_anti_dodge_lin_vel_exp(lin_vel_b, lin_vel_w, cmd_xy, cmd.desired_yaw, heading_locked, std)
    return torch.where(cmd_speed > 0.10, vel_track, torch.ones_like(vel_track))


def compute_absolute_height_progress(
    dz,
    target_h,
    is_climb,
    upright,
    ref_m: float = CLIMB_HEIGHT_PROGRESS_REF_M,
    on_summit=None,
    vel_gate=None,
    summit_vel_floor: float = CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
    is_stairs=None,
    stairs_scale: float = CLIMB_STAIRS_PROGRESS_SCALE,
    stairs_max_m: float = CLIMB_STAIRS_PROGRESS_MAX_M,
):
    """Pure tensor helper: convex pre-summit elevation progress (kills dz=30 cm wall-leaning farming) + velocity-gated summit/stairs."""
    pos_h = torch.clamp(target_h, min=0.0)
    clamped = torch.minimum(torch.clamp(dz, min=0.0), pos_h)
    linear_score = clamped / float(ref_m)
    ascent_frac = torch.clamp(clamped / torch.clamp(pos_h, min=0.05), min=0.0, max=1.0)
    ascent_score = linear_score * ascent_frac
    if on_summit is not None:
        if vel_gate is not None:
            floor = float(summit_vel_floor)
            summit_scale = floor + (1.0 - floor) * vel_gate
            summit_score = linear_score * summit_scale
        else:
            summit_score = linear_score
        score = torch.where(on_summit, summit_score, ascent_score)
    else:
        score = ascent_score
    climb_score = torch.where(is_climb & upright, score, torch.zeros_like(score))
    if is_stairs is not None and float(stairs_scale) > 0.0:
        stair_dz = torch.clamp(dz, min=0.0, max=float(stairs_max_m))
        stair_score = (stair_dz / float(ref_m)) * float(stairs_scale)
        if vel_gate is not None:
            stair_score = stair_score * vel_gate
        climb_score = torch.where(is_stairs & upright, stair_score, climb_score)
    return climb_score


def climb_height_progress(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Absolute elevation progress on climb walls + velocity-gated lightweight ascent on stairs_up."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    is_stairs_up = env_is_stairs_up(env)
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    upright = (-tensor(robot.data.projected_gravity_b)[:, 2]) > 0.0
    on_summit = is_climb & (root_z >= origin_z + target_h + CLIMB_SUMMIT_CLEARANCE_M)
    vel_gate = _summit_velocity_gate(env, command_name=command_name)
    return compute_absolute_height_progress(
        dz, target_h, is_climb, upright, on_summit=on_summit, vel_gate=vel_gate, is_stairs=is_stairs_up
    )


def compute_summit_success_pulse(
    root_z,
    origin_z,
    target_h,
    is_climb,
    gravity_b,
    already_reached,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    min_upright: float = CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    wall_recoil_m=None,
    recoil_decay_m: float | torch.Tensor = CLIMB_SUMMIT_RECOIL_DECAY_M,
    recoil_min_scale: float | torch.Tensor = CLIMB_SUMMIT_RECOIL_MIN_SCALE,
    height_bonus_slope: float = 0.0,
    wall_pause_s=None,
    pause_grace_s: float = CLIMB_SUMMIT_PAUSE_GRACE_S,
    pause_decay_s: float = CLIMB_SUMMIT_PAUSE_DECAY_S,
    pause_min_scale: float = CLIMB_SUMMIT_PAUSE_MIN_SCALE,
):
    """Pure tensor helper: one-time milestone pulse on first upright summit completion, discounted by recoil & wall-base pause.

    Supports scalar or per-env tensor ``recoil_decay_m`` & ``recoil_min_scale`` (crisp zero-recoil on <=82.5 cm,
    gently relaxed on 85-100 cm walls), height-scaled summit jackpot, and wall-base pause gating (only penalizing
    motionless hesitation on all 4 feet before rearing beyond a 0.12 s compression grace).
    """
    upright = (-gravity_b[:, 2]) >= float(min_upright)
    on_summit_now = is_climb & upright & (root_z >= origin_z + target_h + float(clearance_m))
    just_reached = on_summit_now & (~already_reached)
    updated_reached = already_reached | on_summit_now
    pulse = just_reached.float()
    if float(height_bonus_slope) > 0.0:
        height_scale = 1.0 + float(height_bonus_slope) * torch.clamp((target_h - 0.50) / 0.50, min=0.0)
        pulse = pulse * height_scale
    if wall_recoil_m is not None:
        decay = recoil_decay_m if isinstance(recoil_decay_m, torch.Tensor) else torch.full_like(pulse, float(recoil_decay_m))
        min_sc = recoil_min_scale if isinstance(recoil_min_scale, torch.Tensor) else torch.full_like(pulse, float(recoil_min_scale))
        safe_decay = torch.clamp(decay, min=1.0e-6)
        raw_scale = torch.exp(-torch.clamp(wall_recoil_m, min=0.0) / safe_decay)
        clean_scale = torch.where(decay > 0.0, torch.maximum(raw_scale, min_sc), torch.ones_like(pulse))
        pulse = pulse * clean_scale
    if wall_pause_s is not None and float(pause_decay_s) > 0.0:
        excess_pause = torch.clamp(wall_pause_s - float(pause_grace_s), min=0.0)
        pause_scale = torch.clamp(
            torch.exp(-excess_pause / float(pause_decay_s)),
            min=float(pause_min_scale),
        )
        pulse = pulse * pause_scale
    return pulse, updated_reached


def climb_summit_success(
    env,
    command_name: str = "base_velocity",
    height_bonus_slope: float = CLIMB_SUMMIT_HEIGHT_BONUS_SLOPE,
    tall_wall_threshold_m: float = CLIMB_TALL_WALL_THRESHOLD_M,
    tall_recoil_decay_m: float = CLIMB_TALL_WALL_RECOIL_DECAY_M,
    tall_recoil_min_scale: float = CLIMB_TALL_WALL_RECOIL_MIN_SCALE,
    pause_max_dz_m: float = CLIMB_SUMMIT_PAUSE_MAX_DZ_M,
    pause_max_vx_mps: float = CLIMB_SUMMIT_PAUSE_MAX_VX_MPS,
    pause_max_vz_mps: float = CLIMB_SUMMIT_PAUSE_MAX_VZ_MPS,
    pause_grace_s: float = CLIMB_SUMMIT_PAUSE_GRACE_S,
    pause_decay_s: float = CLIMB_SUMMIT_PAUSE_DECAY_S,
    pause_min_scale: float = CLIMB_SUMMIT_PAUSE_MIN_SCALE,
) -> torch.Tensor:
    """One-time upright summit completion reward with height-aware recoil gating & wall-base pause gating."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    tall_wall = target_h > float(tall_wall_threshold_m)
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    gravity_b = tensor(robot.data.projected_gravity_b)
    cmd = env.command_manager.get_term(command_name)
    in_climb_zone = _active_climb_zone_mask(env)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, cmd.desired_yaw)
    recoil_vel = torch.clamp(-v_along - float(CLIMB_SUMMIT_RECOIL_VEL_DEADBAND_MPS), min=0.0)
    accum_mask = in_climb_zone & (~cmd.summit_reached) & (cmd_speed > 0.20)
    cmd.wall_recoil_m.add_(torch.where(accum_mask, recoil_vel * float(env.step_dt), torch.zeros_like(recoil_vel)))
    eff_pause_vx = torch.clamp(0.45 * cmd_speed, max=float(pause_max_vx_mps))
    pausing_at_base = (
        accum_mask
        & (dz < float(pause_max_dz_m))
        & (v_along < eff_pause_vx)
        & (lin_vel_w[:, 2] < float(pause_max_vz_mps))
    )
    cmd.wall_base_pause_s.add_(
        torch.where(pausing_at_base, torch.full_like(dz, float(env.step_dt)), torch.zeros_like(dz))
    )
    decay_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_recoil_decay_m)),
        torch.full_like(target_h, float(CLIMB_SUMMIT_RECOIL_DECAY_M)),
    )
    min_sc_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_recoil_min_scale)),
        torch.full_like(target_h, float(CLIMB_SUMMIT_RECOIL_MIN_SCALE)),
    )
    pulse, updated = compute_summit_success_pulse(
        root_z=root_z,
        origin_z=origin_z,
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=gravity_b,
        already_reached=cmd.summit_reached,
        wall_recoil_m=cmd.wall_recoil_m,
        recoil_decay_m=decay_vec,
        recoil_min_scale=min_sc_vec,
        height_bonus_slope=height_bonus_slope,
        wall_pause_s=cmd.wall_base_pause_s,
        pause_grace_s=pause_grace_s,
        pause_decay_s=pause_decay_s,
        pause_min_scale=pause_min_scale,
    )
    cmd.summit_reached.copy_(updated)
    return pulse


def compute_on_summit_clean(
    root_z,
    origin_z,
    target_h,
    is_climb,
    gravity_b,
    target_height: float = CLIMB_BASE_HEIGHT_TARGET_M,
    clearance_m: float = CLIMB_SUMMIT_CLEARANCE_M,
    tilt_std: float = CLIMB_ON_SUMMIT_TILT_STD,
    height_std: float = CLIMB_ON_SUMMIT_HEIGHT_STD,
    vel_gate=None,
):
    """Pure tensor helper: posture- and velocity-gated summit reward (requires proud dog trot when moving)."""
    on_summit = is_climb & (root_z >= origin_z + target_h + float(clearance_m)) & ((-gravity_b[:, 2]) > 0.5)
    tilt_sq = torch.sum(torch.square(gravity_b[:, :2]), dim=1)
    rel_height = root_z - (origin_z + target_h)
    height_err_sq = torch.square(rel_height - float(target_height))
    posture_gate = torch.exp(-tilt_sq / (float(tilt_std) ** 2)) * torch.exp(
        -height_err_sq / (float(height_std) ** 2)
    )
    if vel_gate is not None:
        posture_gate = posture_gate * vel_gate
    return torch.where(on_summit, posture_gate, torch.zeros_like(posture_gate))


def on_summit_clean(
    env,
    asset_cfg,
    target_height: float = CLIMB_BASE_HEIGHT_TARGET_M,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Reward trotting cleanly on top of the climbed platform in proud dog posture (blocks freezing)."""
    target_h = env_target_climb_height(env)
    is_climb = target_h > 0.05
    robot = env.scene[asset_cfg.name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    gravity_b = tensor(robot.data.projected_gravity_b)
    vel_gate = _summit_velocity_gate(env, command_name=command_name, asset_cfg=asset_cfg)
    return compute_on_summit_clean(
        root_z=root_z,
        origin_z=origin_z,
        target_h=target_h,
        is_climb=is_climb,
        gravity_b=gravity_b,
        target_height=target_height,
        vel_gate=vel_gate,
    )


def climb_aware_undesired_contacts(
    env,
    sensor_cfg,
    normal_threshold: float,
    climb_threshold: float,
    climb_scale: float = 0.5,
    stair_threshold: float | None = None,
    stair_scale: float | None = None,
) -> torch.Tensor:
    """Strict contact penalty on flat/approach/summit; relax in climb zone and optionally on stairs risers."""
    normal_pen = go2_rewards.undesired_contacts(env, threshold=normal_threshold, sensor_cfg=sensor_cfg)
    climb_pen = go2_rewards.undesired_contacts(env, threshold=climb_threshold, sensor_cfg=sensor_cfg)
    in_climb_zone = _active_climb_zone_mask(env)
    result = normal_pen
    if stair_threshold is not None and stair_scale is not None:
        stair_pen = go2_rewards.undesired_contacts(env, threshold=stair_threshold, sensor_cfg=sensor_cfg)
        result = torch.where(env_is_stairs(env), stair_pen * float(stair_scale), result)
    return torch.where(in_climb_zone, climb_pen * float(climb_scale), result)


def body_roll_l2(env, asset_cfg) -> torch.Tensor:
    """Penalize lateral body roll (``g_y^2``) everywhere while leaving sagittal pitch free for climbing."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    return torch.square(g_b[:, 1])


def flat_or_summit_orientation_l2(env, asset_cfg) -> torch.Tensor:
    """Keep torso dead-level on flat, flat approach floor, and summit; exempt active wall climbing and stairs pitch."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    tilt = torch.sum(torch.square(g_b[:, :2]), dim=1)
    exempt = _active_climb_zone_mask(env, asset_cfg=asset_cfg) | env_is_stairs(env)
    return torch.where(exempt, torch.zeros_like(tilt), tilt)


def compute_stairs_pitch_l2(
    gravity_b,
    is_eff_up,
    is_eff_down,
    up_deadband_sin: float = CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
    down_deadband_sin: float = CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN,
    up_scale: float = CLIMB_STAIRS_UP_PITCH_SCALE,
):
    """Pure tensor helper: deadband sagittal pitch guardrail on stairs (kills 35-41 deg nose-dive on stairs_down).

    Strictly sagittal-mirror and forward/reverse symmetric (depends only on ``|g_x|``).
    Returns 0.0 on flat/summit and vertical climb walls.
    """
    abs_gx = torch.abs(gravity_b[:, 0])
    ex_down = torch.clamp(abs_gx - float(down_deadband_sin), min=0.0)
    ex_up = torch.clamp(abs_gx - float(up_deadband_sin), min=0.0)
    pen = torch.where(is_eff_down, torch.square(ex_down), torch.zeros_like(abs_gx))
    pen = torch.where(is_eff_up, float(up_scale) * torch.square(ex_up), pen)
    return pen


def stairs_pitch_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    up_deadband_sin: float = CLIMB_STAIRS_UP_PITCH_DEADBAND_SIN,
    down_deadband_sin: float = CLIMB_STAIRS_DOWN_PITCH_DEADBAND_SIN,
    up_scale: float = CLIMB_STAIRS_UP_PITCH_SCALE,
) -> torch.Tensor:
    """Keep torso calm & level (~14 deg deadband) on stairs_down while leaving stairs_up free to 22 deg; 0 on walls."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=sensor_cfg)
    return compute_stairs_pitch_l2(
        gravity_b=g_b,
        is_eff_up=eff_up,
        is_eff_down=eff_down,
        up_deadband_sin=up_deadband_sin,
        down_deadband_sin=down_deadband_sin,
        up_scale=up_scale,
    )


def flat_or_summit_base_height_l2(
    env,
    target_height: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
    stair_target_height: float | None = CLIMB_STAIRS_BASE_HEIGHT_TARGET_M,
    stair_up_scale: float = CLIMB_STAIRS_BASE_HEIGHT_SCALE,
    stair_down_scale: float = CLIMB_STAIRS_DOWN_BASE_HEIGHT_SCALE,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Strict 0.325 m height on flat/summit, 0.295 m target on stairs (0.45x down / 0.30x up for leg reach), 0 in wall zone."""
    pen_flat = go2_rewards.base_height_l2(
        env,
        target_height=target_height,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        x_range=x_range,
        y_range=y_range,
    )
    if stair_target_height is not None and abs(float(stair_target_height) - float(target_height)) > 1.0e-6:
        pen_stair = go2_rewards.base_height_l2(
            env,
            target_height=float(stair_target_height),
            asset_cfg=asset_cfg,
            sensor_cfg=sensor_cfg,
            x_range=x_range,
            y_range=y_range,
        )
    else:
        pen_stair = pen_flat
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=sensor_cfg)
    scaled = torch.where(eff_up, pen_stair * float(stair_up_scale), pen_flat)
    scaled = torch.where(eff_down, pen_stair * float(stair_down_scale), scaled)
    return torch.where(in_climb_zone, torch.zeros_like(scaled), scaled)


def flat_or_summit_feet_regulation(
    env,
    base_height_target: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
    stair_up_scale: float = CLIMB_STAIRS_FEET_REGULATION_SCALE,
    stair_down_scale: float = CLIMB_STAIRS_DOWN_FEET_REGULATION_SCALE,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Enforce clean foot clearance on flat/summit, firmer on downhill stairs (0.60x), relaxed on uphill stairs (0.20x)."""
    penalty = go2_rewards.feet_regulation(
        env,
        base_height_target=base_height_target,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        x_range=x_range,
        y_range=y_range,
    )
    in_climb_zone = _active_climb_zone_mask(env, sensor_cfg=sensor_cfg)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=sensor_cfg)
    scaled = torch.where(eff_up, penalty * float(stair_up_scale), penalty)
    scaled = torch.where(eff_down, penalty * float(stair_down_scale), scaled)
    return torch.where(in_climb_zone, torch.zeros_like(scaled), scaled)


def compute_flat_or_summit_feet_air_time(
    first_contact,
    last_air_time,
    cmd_speed,
    upright_scale,
    active_mask,
    threshold_s: float | torch.Tensor = CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S,
    max_air_time_s: float | torch.Tensor = CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S,
    min_cmd_mps: float = 0.15,
):
    """Pure tensor helper: clamped feet air-time reward (supports per-env flat vs stair threshold/max)."""
    thresh = threshold_s.unsqueeze(-1) if isinstance(threshold_s, torch.Tensor) else float(threshold_s)
    max_at = max_air_time_s.unsqueeze(-1) if isinstance(max_air_time_s, torch.Tensor) else float(max_air_time_s)
    clamped_air = torch.minimum(torch.clamp(last_air_time, min=0.0), torch.as_tensor(max_at, dtype=last_air_time.dtype, device=last_air_time.device))
    reward = torch.sum((clamped_air - thresh) * first_contact.to(clamped_air.dtype), dim=1)
    active = active_mask & (cmd_speed > float(min_cmd_mps))
    return torch.where(active, reward * upright_scale, torch.zeros_like(reward))


def flat_or_summit_feet_air_time(
    env,
    command_name: str,
    sensor_cfg,
    asset_cfg=None,
    height_sensor_cfg=None,
    threshold_s: float = CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_THRESHOLD_S,
    max_air_time_s: float = CLIMB_FLAT_OR_SUMMIT_FEET_AIR_TIME_MAX_S,
    stair_threshold_s: float = CLIMB_STAIRS_FEET_AIR_TIME_THRESHOLD_S,
    stair_max_air_time_s: float = CLIMB_STAIRS_FEET_AIR_TIME_MAX_S,
    stairs_down_scale: float = CLIMB_STAIRS_DOWN_FEET_AIR_TIME_SCALE,
    stairs_up_scale: float = CLIMB_STAIRS_UP_FEET_AIR_TIME_SCALE,
) -> torch.Tensor:
    """Long-stride air-time (0.20-0.28s) on flat/summit & brisk stair cadence (0.12-0.22s) on stairs; 0 on walls."""
    sensor = env.scene[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids]
    last_air_time = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    gravity_b = tensor(env.scene[robot_name].data.projected_gravity_b)
    upright_scale = torch.clamp(-gravity_b[:, 2], min=0.0, max=0.7) / 0.7
    in_climb = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=height_sensor_cfg)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=height_sensor_cfg)
    on_stairs = eff_up | eff_down
    thresh = torch.full((env.num_envs,), float(threshold_s), dtype=last_air_time.dtype, device=last_air_time.device)
    max_at = torch.full((env.num_envs,), float(max_air_time_s), dtype=last_air_time.dtype, device=last_air_time.device)
    thresh = torch.where(on_stairs, torch.full_like(thresh, float(stair_threshold_s)), thresh)
    max_at = torch.where(on_stairs, torch.full_like(max_at, float(stair_max_air_time_s)), max_at)
    active_mask = ~in_climb
    rew = compute_flat_or_summit_feet_air_time(
        first_contact=first_contact,
        last_air_time=last_air_time,
        cmd_speed=cmd_speed,
        upright_scale=upright_scale,
        active_mask=active_mask,
        threshold_s=thresh,
        max_air_time_s=max_at,
    )
    rew = torch.where(eff_down, rew * float(stairs_down_scale), rew)
    return torch.where(eff_up, rew * float(stairs_up_scale), rew)


def compute_trot_gait_sync(
    current_air_time,
    current_contact_time,
    cmd_speed,
    upright_scale,
    active_mask,
    std: float | torch.Tensor = CLIMB_TROT_GAIT_SYNC_STD,
    max_err_s: float = CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
    min_cmd_mps: float = 0.15,
):
    """Pure tensor helper: sharpened Spot-style diagonal trot timing reward (sync FR/RL & FL/RR, async adjacent).

    Columns must follow ``FOOT_BODIES`` order ``[FR=0, FL=1, RR=2, RL=3]``. Strictly sagittal-mirror invariant.
    Supports scalar or per-env tensor ``std`` (e.g. 0.030 flat vs 0.045 on 20 cm stairs).
    """
    max_err_sq = float(max_err_s) ** 2
    std_t = std if isinstance(std, torch.Tensor) else float(std)

    def _sync(a: int, b: int):
        se_a = torch.clamp(torch.square(current_air_time[:, a] - current_air_time[:, b]), max=max_err_sq)
        se_c = torch.clamp(torch.square(current_contact_time[:, a] - current_contact_time[:, b]), max=max_err_sq)
        return torch.exp(-(se_a + se_c) / std_t)

    def _async(a: int, b: int):
        se_0 = torch.clamp(torch.square(current_air_time[:, a] - current_contact_time[:, b]), max=max_err_sq)
        se_1 = torch.clamp(torch.square(current_contact_time[:, a] - current_air_time[:, b]), max=max_err_sq)
        return torch.exp(-(se_0 + se_1) / std_t)

    sync_r = _sync(0, 3) * _sync(1, 2)
    async_r = _async(0, 1) * _async(2, 3) * _async(0, 2) * _async(1, 3)
    rew = sync_r * async_r * upright_scale
    active = active_mask & (cmd_speed > float(min_cmd_mps))
    return torch.where(active, rew, torch.zeros_like(rew))


def flat_or_stairs_down_trot_gait_reward(
    env,
    command_name: str,
    sensor_cfg,
    asset_cfg=None,
    height_sensor_cfg=None,
    std: float = CLIMB_TROT_GAIT_SYNC_STD,
    stair_std: float = CLIMB_STAIRS_TROT_GAIT_SYNC_STD,
    max_err_s: float = CLIMB_TROT_GAIT_SYNC_MAX_ERR_S,
    stairs_down_scale: float = CLIMB_STAIRS_DOWN_TROT_GAIT_SCALE,
    stairs_up_scale: float = CLIMB_STAIRS_UP_TROT_GAIT_SCALE,
) -> torch.Tensor:
    """Enforce sharp rhythmic diagonal trot across flat, summit, stairs_down (1.5x), AND stairs_up (0.8x); 0 on walls."""
    sensor = env.scene[sensor_cfg.name]
    cur_air = tensor(sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    cur_con = tensor(sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    gravity_b = tensor(env.scene[robot_name].data.projected_gravity_b)
    upright_scale = torch.clamp(-gravity_b[:, 2], min=0.0, max=0.7) / 0.7
    in_climb = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=height_sensor_cfg)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=height_sensor_cfg)
    on_stairs = eff_up | eff_down
    std_vec = torch.full((env.num_envs,), float(std), dtype=cur_air.dtype, device=cur_air.device)
    std_vec = torch.where(on_stairs, torch.full_like(std_vec, float(stair_std)), std_vec)
    rew = compute_trot_gait_sync(
        current_air_time=cur_air,
        current_contact_time=cur_con,
        cmd_speed=cmd_speed,
        upright_scale=upright_scale,
        active_mask=~in_climb,
        std=std_vec,
        max_err_s=max_err_s,
    )
    rew = torch.where(eff_down, rew * float(stairs_down_scale), rew)
    return torch.where(eff_up, rew * float(stairs_up_scale), rew)


def compute_climb_aware_feet_stumble(
    foot_forces_w_hist,
    active_mask,
    force_ratio: float = CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO,
    min_xy_force: float = CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N,
):
    """Pure tensor helper: count feet striking vertical stair risers (|F_xy| > ratio*|F_z| & > min_xy), 0 on climb walls."""
    f_xy = torch.linalg.vector_norm(foot_forces_w_hist[..., :2], dim=-1).max(dim=1).values
    f_z = torch.abs(foot_forces_w_hist[..., 2]).max(dim=1).values
    stumble = (f_xy > float(force_ratio) * f_z) & (f_xy > float(min_xy_force))
    count = torch.sum(stumble.to(f_xy.dtype), dim=1)
    return torch.where(active_mask, count, torch.zeros_like(count))


def climb_aware_feet_stumble(
    env,
    sensor_cfg,
    asset_cfg=None,
    height_sensor_cfg=None,
    force_ratio: float = CLIMB_STAIR_FEET_STUMBLE_FORCE_RATIO,
    min_xy_force: float = CLIMB_STAIR_FEET_STUMBLE_MIN_XY_N,
) -> torch.Tensor:
    """Penalize horizontal foot strikes against stair risers (fwd & rev) while staying strictly 0 in vertical wall climb zone."""
    sensor = env.scene[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    in_climb = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=height_sensor_cfg)
    return compute_climb_aware_feet_stumble(
        foot_forces_w_hist=forces,
        active_mask=~in_climb,
        force_ratio=force_ratio,
        min_xy_force=min_xy_force,
    )


def compute_flat_or_summit_foot_impact_l2(
    foot_contact_forces_norm,
    active_mask,
    threshold_n: float | torch.Tensor = CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N,
    scale_n: float = CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N,
):
    """Pure tensor helper: quadratic excess foot-force penalty above soft-landing threshold (supports per-env thresholds)."""
    thresh = threshold_n.unsqueeze(-1) if isinstance(threshold_n, torch.Tensor) else float(threshold_n)
    excess = torch.clamp((foot_contact_forces_norm - thresh) / float(scale_n), min=0.0)
    pen = torch.sum(torch.square(excess), dim=1)
    return torch.where(active_mask, pen, torch.zeros_like(pen))


def flat_or_summit_foot_impact_l2(
    env,
    sensor_cfg,
    asset_cfg=None,
    command_name: str = "base_velocity",
    height_sensor_cfg=None,
    threshold_n: float = CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_THRESHOLD_N,
    stairs_down_threshold_n: float = CLIMB_STAIRS_DOWN_FOOT_IMPACT_THRESHOLD_N,
    stairs_down_scale: float = CLIMB_STAIRS_DOWN_FOOT_IMPACT_SCALE,
    scale_n: float = CLIMB_FLAT_OR_SUMMIT_FOOT_IMPACT_SCALE_N,
) -> torch.Tensor:
    """Penalize heavy foot stomping (> 95 N flat/summit, > 135 N at 0.6x on downhill stairs_down); 0 on walls & uphill stairs."""
    sensor = env.scene[sensor_cfg.name]
    f_norm = torch.linalg.vector_norm(tensor(sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :], dim=-1)
    in_climb = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=height_sensor_cfg)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=height_sensor_cfg)
    active_mask = (~in_climb) & (~eff_up)
    thresh = torch.full((env.num_envs,), float(threshold_n), dtype=f_norm.dtype, device=f_norm.device)
    thresh = torch.where(eff_down, torch.full_like(thresh, float(stairs_down_threshold_n)), thresh)
    pen = compute_flat_or_summit_foot_impact_l2(f_norm, active_mask, threshold_n=thresh, scale_n=scale_n)
    return torch.where(eff_down, pen * float(stairs_down_scale), pen)


def compute_flat_or_summit_lin_vel_z_l2(lin_vel_z, active_mask):
    """Pure tensor helper: gentle vertical torso velocity penalty strictly on flat/approach/summit."""
    pen = torch.square(lin_vel_z)
    return torch.where(active_mask, pen, torch.zeros_like(pen))


def flat_or_summit_lin_vel_z_l2(env, asset_cfg) -> torch.Tensor:
    """Keep the torso gliding smoothly without vertical bobbing on flat/summit; strictly 0.0 on walls & stairs."""
    robot = env.scene[asset_cfg.name]
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    active_mask = (~_active_climb_zone_mask(env, asset_cfg=asset_cfg)) & (~env_is_stairs(env))
    return compute_flat_or_summit_lin_vel_z_l2(lin_vel_z, active_mask)


def compute_pair_mean_posture_l2(tc_pair_dev):
    """Pure tensor helper: stride-amplitude-invariant pair-mean static posture lock.

    ``tc_pair_dev`` has 8 columns in exact order:
    ``[fr_thigh, fl_thigh, rr_thigh, rl_thigh, fr_calf, fl_calf, rr_calf, rl_calf]``
    relative to ``default_joint_pos``. Because Lope's left thigh/calf URDF axes are negated
    relative to right axes:
    - Physical pair-mean offset is ``0.5 * (dq_right - dq_left)``.
    - During ANY symmetric anti-phase diagonal trot (``dq_right == dq_left == +/-A`` in URDF coords),
      the physical pair-mean is IDENTICALLY ``0.0`` regardless of stride amplitude ``A``.
    - Static front-vs-rear skew, hunched rear calves, and paired rabbit-bounding all yield large
      positive penalties while uniform 4-leg height extension (``m_fc == m_rc``) stays free.
    """
    m_ft = 0.5 * (tc_pair_dev[:, 0] - tc_pair_dev[:, 1])
    m_rt = 0.5 * (tc_pair_dev[:, 2] - tc_pair_dev[:, 3])
    m_fc = 0.5 * (tc_pair_dev[:, 4] - tc_pair_dev[:, 5])
    m_rc = 0.5 * (tc_pair_dev[:, 6] - tc_pair_dev[:, 7])
    return (
        torch.square(m_ft - m_rt)
        + torch.square(m_fc - m_rc)
        + 0.5 * (torch.square(m_ft) + torch.square(m_rt))
    )


def flat_or_summit_pair_mean_posture_l2(
    env,
    asset_cfg,
    stair_up_scale: float = CLIMB_STAIRS_UP_PAIR_MEAN_SCALE,
    stair_down_scale: float = CLIMB_STAIRS_DOWN_PAIR_MEAN_SCALE,
    command_name: str = "base_velocity",
    sensor_cfg=None,
) -> torch.Tensor:
    """Lock symmetric front/rear leg geometry & anti-phase trot without shrinking stride amplitude."""
    robot = env.scene[asset_cfg.name]
    tc_dev = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, asset_cfg.joint_ids]
    penalty = compute_pair_mean_posture_l2(tc_dev)
    eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=sensor_cfg)
    scaled = torch.where(eff_up, penalty * float(stair_up_scale), penalty)
    scaled = torch.where(eff_down, penalty * float(stair_down_scale), scaled)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    return torch.where(in_climb_zone, torch.zeros_like(scaled), scaled)


def compute_deadband_joint_deviation_l2(joint_dev, deadband_rad: float = 0.0):
    """Pure tensor helper: sum of squared joint deviation beyond a symmetric trotting deadband."""
    if isinstance(deadband_rad, torch.Tensor):
        excess = torch.clamp(torch.abs(joint_dev) - deadband_rad.unsqueeze(-1), min=0.0)
    elif float(deadband_rad) > 0.0:
        excess = torch.clamp(torch.abs(joint_dev) - float(deadband_rad), min=0.0)
    else:
        excess = joint_dev
    return torch.sum(torch.square(excess), dim=1)


def flat_or_summit_joint_deviation_l2(
    env,
    asset_cfg,
    deadband_rad: float = 0.0,
    stair_up_deadband_rad: float | None = None,
    stair_down_deadband_rad: float | None = None,
    stair_scale: float | None = None,
    command_name: str = "base_velocity",
    sensor_cfg=None,
) -> torch.Tensor:
    """Guardrail extreme joint deviations on flat/approach/summit & stairs (uphill-aware), 0 in active wall zone."""
    robot = env.scene[asset_cfg.name]
    joint_dev = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, asset_cfg.joint_ids]
    if stair_up_deadband_rad is not None or stair_down_deadband_rad is not None:
        eff_up, eff_down = _stairs_ascent_descent_masks(env, command_name=command_name, sensor_cfg=sensor_cfg)
        db = torch.full((env.num_envs,), float(deadband_rad), dtype=joint_dev.dtype, device=joint_dev.device)
        if stair_up_deadband_rad is not None:
            db = torch.where(eff_up, torch.full_like(db, float(stair_up_deadband_rad)), db)
        if stair_down_deadband_rad is not None:
            db = torch.where(eff_down, torch.full_like(db, float(stair_down_deadband_rad)), db)
        penalty = compute_deadband_joint_deviation_l2(joint_dev, deadband_rad=db)
    else:
        penalty = compute_deadband_joint_deviation_l2(joint_dev, deadband_rad=deadband_rad)
    if stair_scale is not None:
        penalty = torch.where(env_is_stairs(env), penalty * float(stair_scale), penalty)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    return torch.where(in_climb_zone, torch.zeros_like(penalty), penalty)


def _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw):
    """Project world XY velocity onto the commanded world motion unit direction and its perpendicular."""
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    safe_speed = torch.clamp(cmd_speed, min=1.0e-6)
    ux_b = cmd_xy[:, 0] / safe_speed
    uy_b = cmd_xy[:, 1] / safe_speed
    cy = torch.cos(desired_yaw)
    sy = torch.sin(desired_yaw)
    ux_w = cy * ux_b - sy * uy_b
    uy_w = sy * ux_b + cy * uy_b
    v_along = lin_vel_w[:, 0] * ux_w + lin_vel_w[:, 1] * uy_w
    v_perp = -lin_vel_w[:, 0] * uy_w + lin_vel_w[:, 1] * ux_w
    return v_along, v_perp, cmd_speed


def compute_climb_rebound_l2(
    lin_vel_w,
    cmd_xy,
    desired_yaw,
    in_climb_zone,
    deadband_mps: float | torch.Tensor = CLIMB_REBOUND_DEADBAND_MPS,
    min_cmd_mps: float = 0.20,
    wall_base_mask=None,
    wall_base_scale: float | torch.Tensor = 1.0,
    l1_weight: float = CLIMB_REBOUND_L1_WEIGHT,
    l2_weight: float = CLIMB_REBOUND_L2_WEIGHT,
):
    """Pure tensor helper: L1+L2 backward recoil penalty against commanded direction, supporting height-aware deadband/scale."""
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    db = deadband_mps if isinstance(deadband_mps, torch.Tensor) else float(deadband_mps)
    rebound = torch.clamp(-v_along - db, min=0.0)
    raw = float(l1_weight) * rebound + float(l2_weight) * torch.square(rebound)
    active = in_climb_zone & (cmd_speed > float(min_cmd_mps))
    pen = torch.where(active, raw, torch.zeros_like(rebound))
    if wall_base_mask is not None:
        if isinstance(wall_base_scale, torch.Tensor):
            pen = torch.where(wall_base_mask, pen * wall_base_scale, pen)
        elif float(wall_base_scale) != 1.0:
            pen = torch.where(wall_base_mask, pen * float(wall_base_scale), pen)
    return pen


def climb_rebound_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_mps: float = CLIMB_REBOUND_DEADBAND_MPS,
    tall_deadband_mps: float = CLIMB_TALL_WALL_REBOUND_DEADBAND_MPS,
    active_zone_scale: float = CLIMB_ACTIVE_ZONE_REBOUND_SCALE,
    tall_active_zone_scale: float = CLIMB_TALL_WALL_REBOUND_SCALE,
    tall_wall_threshold_m: float = CLIMB_TALL_WALL_THRESHOLD_M,
    l1_weight: float = CLIMB_REBOUND_L1_WEIGHT,
    l2_weight: float = CLIMB_REBOUND_L2_WEIGHT,
) -> torch.Tensor:
    """Penalize reversing against command (8.0x @ 0.08 m/s on <=70 cm walls; 2.0x @ 0.25 m/s on 75-100 cm tall walls)."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    heading_locked = env_is_heading_locked(env)
    active_climb_mask = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    target_h = env_target_climb_height(env)
    tall_wall = target_h > float(tall_wall_threshold_m)
    db_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_deadband_mps)),
        torch.full_like(target_h, float(deadband_mps)),
    )
    sc_vec = torch.where(
        tall_wall,
        torch.full_like(target_h, float(tall_active_zone_scale)),
        torch.full_like(target_h, float(active_zone_scale)),
    )
    return compute_climb_rebound_l2(
        lin_vel_w,
        cmd_xy,
        cmd.desired_yaw,
        heading_locked,
        deadband_mps=db_vec,
        wall_base_mask=active_climb_mask,
        wall_base_scale=sc_vec,
        l1_weight=l1_weight,
        l2_weight=l2_weight,
    )


def compute_climb_front_leg_sync_l2(
    tc_pos,
    actively_lifting,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
    rear_scale: float = CLIMB_REAR_SYNC_SCALE,
):
    """Pure tensor helper: bilateral front & rear leg thigh/calf sync penalty strictly during upward wall lift.

    Accepts either 4 columns ``[fr_t, fl_t, fr_c, fl_c]`` (front only) or 8 columns
    ``[fr_t, fl_t, rr_t, rl_t, fr_c, fl_c, rr_c, rl_c]`` (front 1.0x + rear ``rear_scale``).
    """
    if tc_pos.shape[1] == 8:
        ex_ft = torch.clamp(torch.abs(tc_pos[:, 0] + tc_pos[:, 1]) - float(deadband_rad), min=0.0)
        ex_rt = torch.clamp(torch.abs(tc_pos[:, 2] + tc_pos[:, 3]) - float(deadband_rad), min=0.0)
        ex_fc = torch.clamp(torch.abs(tc_pos[:, 4] + tc_pos[:, 5]) - float(deadband_rad), min=0.0)
        ex_rc = torch.clamp(torch.abs(tc_pos[:, 6] + tc_pos[:, 7]) - float(deadband_rad), min=0.0)
        pen = (
            torch.square(ex_ft)
            + torch.square(ex_fc)
            + float(rear_scale) * (torch.square(ex_rt) + torch.square(ex_rc))
        )
    else:
        ex_thigh = torch.clamp(torch.abs(tc_pos[:, 0] + tc_pos[:, 1]) - float(deadband_rad), min=0.0)
        ex_calf = torch.clamp(torch.abs(tc_pos[:, 2] + tc_pos[:, 3]) - float(deadband_rad), min=0.0)
        pen = torch.square(ex_thigh) + torch.square(ex_calf)
    return torch.where(actively_lifting, pen, torch.zeros_like(pen))


def climb_front_leg_sync_l2(
    env,
    asset_cfg,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
    min_dz_m: float = CLIMB_FRONT_SYNC_MIN_DZ_M,
    rear_scale: float = CLIMB_REAR_SYNC_SCALE,
) -> torch.Tensor:
    """Curb front & rear leg scissoring/flailing strictly while lifting up a wall (dz >= min_dz_m); 0 on flat/stairs."""
    robot = env.scene[asset_cfg.name]
    tc_q = tensor(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    actively_lifting = _active_wall_ascent_mask(env, asset_cfg=asset_cfg, min_dz_m=min_dz_m)
    return compute_climb_front_leg_sync_l2(
        tc_q, actively_lifting, deadband_rad=deadband_rad, rear_scale=rear_scale
    )


def compute_climb_joint_vel_excess_l2(
    joint_vel,
    in_climb_zone,
    deadband_rad_s: float = CLIMB_JOINT_VEL_DEADBAND_RAD_S,
):
    """Pure tensor helper: deadband squared joint velocity penalty in active wall zone (kills air-whipping)."""
    excess = torch.clamp(torch.abs(joint_vel) - float(deadband_rad_s), min=0.0)
    pen = torch.sum(torch.square(excess), dim=1)
    return torch.where(in_climb_zone, pen, torch.zeros_like(pen))


def climb_joint_vel_excess_l2(
    env,
    asset_cfg,
    deadband_rad_s: float = CLIMB_JOINT_VEL_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Penalize frantic high-speed leg whipping (> 9 rad/s) in active wall zone without slowing crisp lifts."""
    robot = env.scene[asset_cfg.name]
    dq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_joint_vel_excess_l2(dq, in_climb_zone, deadband_rad_s=deadband_rad_s)


def compute_stairs_down_lin_vel_z_l2(
    lin_vel_z,
    is_stairs_down,
    is_uphill,
    up_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    down_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
):
    """Pure tensor helper: damp vertical hopping & hard drops on stairs_down descent; 0 on flat/summit/walls/uphill."""
    excess = torch.clamp(lin_vel_z - float(up_deadband_mps), min=0.0) + torch.clamp(
        -float(down_deadband_mps) - lin_vel_z, min=0.0
    )
    pen = torch.square(excess)
    active = is_stairs_down & (~is_uphill)
    return torch.where(active, pen, torch.zeros_like(pen))


def stairs_down_lin_vel_z_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    sensor_cfg=None,
    up_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    down_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
    uphill_delta_m: float = CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
) -> torch.Tensor:
    """Smooth vertical descent velocity on stairs_down; exempt flat/summit/walls/stairs_up and uphill reversing."""
    robot = env.scene[asset_cfg.name]
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    is_uphill = _is_commanded_uphill(
        env, command_name=command_name, sensor_cfg=sensor_cfg, uphill_delta_m=uphill_delta_m
    )
    return compute_stairs_down_lin_vel_z_l2(
        lin_vel_z,
        is_stairs_down=env_is_stairs_down(env),
        is_uphill=is_uphill,
        up_deadband_mps=up_deadband_mps,
        down_deadband_mps=down_deadband_mps,
    )


def compute_stairs_down_airborne_hop(
    foot_contact_forces_norm,
    is_stairs_down,
    is_uphill,
    cmd_speed,
    contact_threshold_n: float = CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N,
    flight0_weight: float = CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT,
    both_front_weight: float = CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT,
    both_rear_weight: float = CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT,
    min_cmd_mps: float = 0.10,
    is_stairs_up=None,
    stairs_up_scale: float = 0.0,
):
    """Pure tensor helper: penalize paired rabbit-bounding & airborne drops on stairs (1.0x down, optional gentle scale up)."""
    on_ground = foot_contact_forces_norm > float(contact_threshold_n)
    dtype = foot_contact_forces_norm.dtype
    flight0 = (~on_ground.any(dim=1)).to(dtype)
    both_front_air = ((~on_ground[:, 0]) & (~on_ground[:, 1])).to(dtype)
    both_rear_air = ((~on_ground[:, 2]) & (~on_ground[:, 3])).to(dtype)
    pen = (
        float(flight0_weight) * flight0
        + float(both_front_weight) * both_front_air
        + float(both_rear_weight) * both_rear_air
    )
    moving = cmd_speed > float(min_cmd_mps)
    active_down = is_stairs_down & (~is_uphill) & moving
    scale = torch.where(active_down, torch.ones_like(pen), torch.zeros_like(pen))
    if float(stairs_up_scale) > 0.0:
        eff_up = (is_stairs_down & is_uphill) if is_stairs_up is None else (is_stairs_up | (is_stairs_down & is_uphill))
        active_up = eff_up & (~active_down) & moving
        scale = torch.where(active_up, torch.full_like(scale, float(stairs_up_scale)), scale)
    return pen * scale


def stairs_down_airborne_hop_penalty(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    height_sensor_cfg=None,
    contact_threshold_n: float = CLIMB_STAIRS_DOWN_CONTACT_THRESHOLD_N,
    flight0_weight: float = CLIMB_STAIRS_DOWN_FLIGHT0_WEIGHT,
    both_front_weight: float = CLIMB_STAIRS_DOWN_BOTH_FRONT_AIR_WEIGHT,
    both_rear_weight: float = CLIMB_STAIRS_DOWN_BOTH_REAR_AIR_WEIGHT,
    uphill_delta_m: float = CLIMB_STAIRS_DOWN_UPHILL_DELTA_M,
    stairs_up_scale: float = CLIMB_STAIRS_UP_AIRBORNE_HOP_SCALE,
) -> torch.Tensor:
    """Eliminate paired left-right hopping on stairs_down (1.0x) and gently curb double-leg hopping on stairs_up (0.35x)."""
    sensor = env.scene[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    foot_forces_norm = torch.linalg.vector_norm(forces, dim=-1).max(dim=1).values
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    eff_up, eff_down = _stairs_ascent_descent_masks(
        env, command_name=command_name, sensor_cfg=height_sensor_cfg, uphill_delta_m=uphill_delta_m
    )
    return compute_stairs_down_airborne_hop(
        foot_contact_forces_norm=foot_forces_norm,
        is_stairs_down=eff_down,
        is_uphill=torch.zeros_like(eff_down),
        cmd_speed=cmd_speed,
        contact_threshold_n=contact_threshold_n,
        flight0_weight=flight0_weight,
        both_front_weight=both_front_weight,
        both_rear_weight=both_rear_weight,
        is_stairs_up=eff_up,
        stairs_up_scale=stairs_up_scale,
    )


def compute_climb_lateral_dodge_l2(
    lin_vel_w,
    cmd_xy,
    desired_yaw,
    is_heading_locked,
    deadband_mps: float = CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    min_cmd_mps: float = 0.20,
):
    """Pure tensor helper: squared uncommanded perpendicular strafing speed on climb/stairs tiles."""
    _, v_perp, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    excess = torch.clamp(torch.abs(v_perp) - float(deadband_mps), min=0.0)
    active = is_heading_locked & (cmd_speed > float(min_cmd_mps))
    return torch.where(active, torch.square(excess), torch.zeros_like(excess))


def climb_lateral_dodge_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_mps: float = CLIMB_LATERAL_DODGE_DEADBAND_MPS,
) -> torch.Tensor:
    """Penalize sideways crab-strafing along walls/stairs instead of climbing along commanded direction."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    heading_locked = env_is_heading_locked(env)
    return compute_climb_lateral_dodge_l2(lin_vel_w, cmd_xy, cmd.desired_yaw, heading_locked, deadband_mps=deadband_mps)


def compute_climb_wall_stall(
    lin_vel_w,
    cmd_xy,
    desired_yaw,
    dz,
    in_climb_zone,
    min_dz_m: float = CLIMB_WALL_STALL_MIN_DZ_M,
    min_vx_mps: float = CLIMB_WALL_STALL_MIN_VX_MPS,
    min_cmd_mps: float = 0.20,
    lin_vel_z=None,
    target_h=None,
    top_margin_m: float = CLIMB_WALL_STALL_TOP_MARGIN_M,
    vz_scale: float = CLIMB_WALL_STALL_VZ_SCALE,
):
    """Pure tensor helper: smooth [0, 1] penalty for stalling at wall base OR pausing mid-wall without rising/pulling."""
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    v_eff = torch.clamp(v_along, min=0.0)
    if lin_vel_z is not None:
        v_eff = v_eff + float(vz_scale) * torch.clamp(lin_vel_z, min=0.0)
    elif lin_vel_w.shape[1] >= 3:
        v_eff = v_eff + float(vz_scale) * torch.clamp(lin_vel_w[:, 2], min=0.0)
    eff_min_v = torch.clamp(0.5 * cmd_speed, max=float(min_vx_mps)).clamp(min=1.0e-6)
    if target_h is not None:
        max_stall_dz = torch.clamp(target_h - float(top_margin_m), min=float(min_dz_m))
        not_at_top = dz < max_stall_dz
    else:
        not_at_top = dz < float(min_dz_m)
    stalled = in_climb_zone & (cmd_speed > float(min_cmd_mps)) & not_at_top
    deficit = torch.clamp((eff_min_v - v_eff) / eff_min_v, min=0.0, max=1.0)
    return torch.where(stalled, deficit, torch.zeros_like(deficit))


def climb_wall_stall_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    min_dz_m: float = CLIMB_WALL_STALL_MIN_DZ_M,
    min_vx_mps: float = CLIMB_WALL_STALL_MIN_VX_MPS,
    top_margin_m: float = CLIMB_WALL_STALL_TOP_MARGIN_M,
    vz_scale: float = CLIMB_WALL_STALL_VZ_SCALE,
) -> torch.Tensor:
    """Penalize hesitating at wall base OR hanging motionless on the wall edge instead of pulling smoothly over."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    target_h = env_target_climb_height(env)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_wall_stall(
        lin_vel_w,
        cmd_xy,
        cmd.desired_yaw,
        dz,
        in_climb_zone,
        min_dz_m=min_dz_m,
        min_vx_mps=min_vx_mps,
        lin_vel_z=lin_vel_w[:, 2],
        target_h=target_h,
        top_margin_m=top_margin_m,
        vz_scale=vz_scale,
    )


def compute_stair_stall(
    lin_vel_w,
    cmd_xy,
    desired_yaw,
    is_stairs,
    min_vx_mps: float = CLIMB_STAIR_STALL_MIN_VX_MPS,
    min_cmd_mps: float = 0.20,
):
    """Pure tensor helper: smooth [0, 1] penalty for freezing on stairs under active forward or reverse commands."""
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    eff_min_vx = torch.clamp(0.5 * cmd_speed, max=float(min_vx_mps)).clamp(min=1.0e-6)
    deficit = torch.clamp((eff_min_vx - v_along) / eff_min_vx, min=0.0, max=1.0)
    active = is_stairs & (cmd_speed > float(min_cmd_mps))
    return torch.where(active, deficit, torch.zeros_like(deficit))


def stair_stall_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    min_vx_mps: float = CLIMB_STAIR_STALL_MIN_VX_MPS,
) -> torch.Tensor:
    """Break safe-freeze local minimum on stairs_up & stairs_down under reverse (-0.70) and forward commands."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    return compute_stair_stall(
        lin_vel_w, cmd_xy, cmd.desired_yaw, env_is_stairs(env), min_vx_mps=min_vx_mps
    )


__all__ = [
    "body_roll_l2",
    "climb_aware_feet_stumble",
    "climb_aware_undesired_contacts",
    "climb_front_leg_sync_l2",
    "climb_height_progress",
    "climb_joint_vel_excess_l2",
    "climb_lateral_dodge_penalty",
    "climb_rebound_penalty",
    "climb_summit_success",
    "climb_wall_stall_penalty",
    "compute_absolute_height_progress",
    "compute_active_climb_zone",
    "compute_anti_dodge_lin_vel_exp",
    "compute_climb_aware_feet_stumble",
    "compute_climb_front_leg_sync_l2",
    "compute_climb_joint_vel_excess_l2",
    "compute_climb_lateral_dodge_l2",
    "compute_climb_rebound_l2",
    "compute_climb_wall_stall",
    "compute_commanded_uphill_mask",
    "compute_deadband_joint_deviation_l2",
    "compute_flat_or_summit_feet_air_time",
    "compute_flat_or_summit_foot_impact_l2",
    "compute_flat_or_summit_lin_vel_z_l2",
    "compute_on_summit_clean",
    "compute_pair_mean_posture_l2",
    "compute_stair_stall",
    "compute_stairs_down_airborne_hop",
    "compute_stairs_down_lin_vel_z_l2",
    "compute_stairs_pitch_l2",
    "compute_summit_success_pulse",
    "compute_trot_gait_sync",
    "env_is_heading_locked",
    "env_is_stairs",
    "env_is_stairs_down",
    "env_is_stairs_up",
    "env_target_climb_height",
    "flat_or_stairs_down_trot_gait_reward",
    "flat_or_summit_base_height_l2",
    "flat_or_summit_feet_air_time",
    "flat_or_summit_feet_regulation",
    "flat_or_summit_foot_impact_l2",
    "flat_or_summit_joint_deviation_l2",
    "flat_or_summit_lin_vel_z_l2",
    "flat_or_summit_orientation_l2",
    "flat_or_summit_pair_mean_posture_l2",
    "on_summit_clean",
    "stair_stall_penalty",
    "stairs_down_airborne_hop_penalty",
    "stairs_down_lin_vel_z_l2",
    "stairs_pitch_l2",
    "track_lin_vel_xy_anti_dodge",
]
