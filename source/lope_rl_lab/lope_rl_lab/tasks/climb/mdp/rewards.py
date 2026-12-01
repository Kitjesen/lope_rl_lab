"""Blind-climb guidance, velocity-gated summit rewards, anti-dodge tracking, and clean approach gait."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp import rewards as go2_rewards
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import BASE_HEIGHT_TARGET_M, STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.config import (
    CLIMB_ACTIVE_ZONE_DZ_M,
    CLIMB_ACTIVE_ZONE_SCAN_REAR_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_X_M,
    CLIMB_ACTIVE_ZONE_SCAN_Y_M,
    CLIMB_ACTIVE_ZONE_SPAN_M,
    CLIMB_FRONT_SYNC_DEADBAND_RAD,
    CLIMB_HEIGHT_PROGRESS_REF_M,
    CLIMB_HEIGHT_RANGE_M,
    CLIMB_JOINT_VEL_DEADBAND_RAD_S,
    CLIMB_LATERAL_DODGE_DEADBAND_MPS,
    CLIMB_ON_SUMMIT_HEIGHT_STD,
    CLIMB_ON_SUMMIT_TILT_STD,
    CLIMB_REBOUND_DEADBAND_MPS,
    CLIMB_STAIRS_BASE_HEIGHT_SCALE,
    CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
    CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    CLIMB_STAIRS_FEET_REGULATION_SCALE,
    CLIMB_STAIRS_PROGRESS_MAX_M,
    CLIMB_STAIRS_PROGRESS_SCALE,
    CLIMB_SUMMIT_CLEARANCE_M,
    CLIMB_SUMMIT_HEIGHT_VEL_FLOOR,
    CLIMB_SUMMIT_SUCCESS_MIN_UPRIGHT,
    CLIMB_WALL_BASE_REBOUND_MAX_DZ_M,
    CLIMB_WALL_BASE_REBOUND_SCALE,
    CLIMB_WALL_STALL_MIN_DZ_M,
    CLIMB_WALL_STALL_MIN_VX_MPS,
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
    """Pure tensor helper: world-heading-aligned velocity tracking on climb/stairs tiles, body-frame on flat.

    When commanded straight forward into a vertical wall or steep stairs, turning sideways or 180 deg
    to dodge along/away from the obstacle collapses velocity reward instead of farming body-frame vx.
    """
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
    """Detect envs actively within Teacher's forward [-0.30, +0.80] m wall horizon or lifting up a wall.

    Asymmetric X bounds keep rear pit walls from falsely unlocking flat-approach posture guardrails
    for blind Student while giving visual Teacher full +0.80 m forward pre-lift clearance.
    """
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
    """Pure tensor helper: capped elevation progress on climb walls plus velocity-gated stair ascent.

    Strictly capped at ``target_h`` on climb walls (velocity-gated once on summit). On ``stairs_up``,
    applies a lightweight velocity-gated progress score (capped at ``stairs_max_m``) so visual Teacher
    has positive ascent incentive without any intermediate-step freezing exploit.
    """
    clamped = torch.minimum(torch.clamp(dz, min=0.0), torch.clamp(target_h, min=0.0))
    score = clamped / float(ref_m)
    if on_summit is not None and vel_gate is not None:
        floor = float(summit_vel_floor)
        summit_scale = floor + (1.0 - floor) * vel_gate
        score = torch.where(on_summit, score * summit_scale, score)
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
    vel_gate=None,
):
    """Pure tensor helper: posture- and velocity-gated summit reward (requires clean dog trot when moving)."""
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
    target_height: float = BASE_HEIGHT_TARGET_M,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Reward trotting cleanly on top of the climbed platform in nominal dog posture (blocks freezing)."""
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
    """Keep torso level on flat, flat approach floor, and summit; exempt active wall climbing and stairs pitch."""
    robot = env.scene[asset_cfg.name]
    g_b = tensor(robot.data.projected_gravity_b)
    tilt = torch.sum(torch.square(g_b[:, :2]), dim=1)
    exempt = _active_climb_zone_mask(env, asset_cfg=asset_cfg) | env_is_stairs(env)
    return torch.where(exempt, torch.zeros_like(tilt), tilt)


def flat_or_summit_base_height_l2(
    env,
    target_height: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
    stair_scale: float = CLIMB_STAIRS_BASE_HEIGHT_SCALE,
) -> torch.Tensor:
    """Apply strict base height regularization on flat/approach/summit, softened on 90-deg stairs, 0 in wall zone."""
    penalty = go2_rewards.base_height_l2(
        env,
        target_height=target_height,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        x_range=x_range,
        y_range=y_range,
    )
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    scaled = torch.where(env_is_stairs(env), penalty * float(stair_scale), penalty)
    return torch.where(in_climb_zone, torch.zeros_like(scaled), scaled)


def flat_or_summit_feet_regulation(
    env,
    base_height_target: float,
    asset_cfg,
    sensor_cfg,
    x_range,
    y_range,
    stair_scale: float = CLIMB_STAIRS_FEET_REGULATION_SCALE,
) -> torch.Tensor:
    """Enforce symmetric foot clearance on flat/approach/summit, scaled to locomotion level on stairs."""
    penalty = go2_rewards.feet_regulation(
        env,
        base_height_target=base_height_target,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        x_range=x_range,
        y_range=y_range,
    )
    in_climb_zone = _active_climb_zone_mask(env, sensor_cfg=sensor_cfg)
    on_stairs = env_is_stairs(env)
    scaled = torch.where(on_stairs, penalty * float(stair_scale), penalty)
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
    stair_deadband_rad: float | None = None,
) -> torch.Tensor:
    """Lock clean dog leg posture on flat/approach/summit (optional wider deadband on stairs), 0 in wall zone."""
    robot = env.scene[asset_cfg.name]
    joint_dev = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, asset_cfg.joint_ids]
    if stair_deadband_rad is not None:
        db = torch.where(
            env_is_stairs(env),
            torch.full((env.num_envs,), float(stair_deadband_rad), dtype=joint_dev.dtype, device=joint_dev.device),
            torch.full((env.num_envs,), float(deadband_rad), dtype=joint_dev.dtype, device=joint_dev.device),
        )
        penalty = compute_deadband_joint_deviation_l2(joint_dev, deadband_rad=db)
    else:
        penalty = compute_deadband_joint_deviation_l2(joint_dev, deadband_rad=deadband_rad)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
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
    deadband_mps: float = CLIMB_REBOUND_DEADBAND_MPS,
    min_cmd_mps: float = 0.20,
    wall_base_mask=None,
    wall_base_scale: float = 1.0,
):
    """Pure tensor helper: squared backward recoil speed against commanded direction, boosted at wall base."""
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    rebound = torch.clamp(-v_along - float(deadband_mps), min=0.0)
    active = in_climb_zone & (cmd_speed > float(min_cmd_mps))
    pen = torch.where(active, torch.square(rebound), torch.zeros_like(rebound))
    if wall_base_mask is not None and float(wall_base_scale) != 1.0:
        pen = torch.where(wall_base_mask, pen * float(wall_base_scale), pen)
    return pen


def climb_rebound_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    deadband_mps: float = CLIMB_REBOUND_DEADBAND_MPS,
    wall_base_scale: float = CLIMB_WALL_BASE_REBOUND_SCALE,
    wall_base_max_dz_m: float = CLIMB_WALL_BASE_REBOUND_MAX_DZ_M,
) -> torch.Tensor:
    """Penalize reversing against command on climb/stairs tiles, boosted 4.5x right at wall base pre-lift."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    heading_locked = env_is_heading_locked(env)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    wall_base_mask = _active_climb_zone_mask(env, asset_cfg=asset_cfg) & (dz < float(wall_base_max_dz_m))
    return compute_climb_rebound_l2(
        lin_vel_w,
        cmd_xy,
        cmd.desired_yaw,
        heading_locked,
        deadband_mps=deadband_mps,
        wall_base_mask=wall_base_mask,
        wall_base_scale=wall_base_scale,
    )


def compute_climb_front_leg_sync_l2(
    front_tc_pos,
    in_climb_zone,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
):
    """Pure tensor helper: bilateral front-leg thigh/calf sync penalty in active wall zone.

    ``front_tc_pos`` has columns ``[fr_thigh, fl_thigh, fr_calf, fl_calf]``. Because Lope's
    left/right URDF pitch axes have opposite signs, synchronized front-leg reach satisfies
    ``q_fr + q_fl == 0``. Strictly 0.0 outside the active wall zone so flat trotting is untouched.
    """
    diff_thigh = torch.abs(front_tc_pos[:, 0] + front_tc_pos[:, 1])
    diff_calf = torch.abs(front_tc_pos[:, 2] + front_tc_pos[:, 3])
    ex_thigh = torch.clamp(diff_thigh - float(deadband_rad), min=0.0)
    ex_calf = torch.clamp(diff_calf - float(deadband_rad), min=0.0)
    pen = torch.square(ex_thigh) + torch.square(ex_calf)
    return torch.where(in_climb_zone, pen, torch.zeros_like(pen))


def climb_front_leg_sync_l2(
    env,
    asset_cfg,
    deadband_rad: float = CLIMB_FRONT_SYNC_DEADBAND_RAD,
) -> torch.Tensor:
    """Curb single-arm windmill flailing during active wall ascent while leaving flat/stairs trot untouched."""
    robot = env.scene[asset_cfg.name]
    front_q = tensor(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_front_leg_sync_l2(front_q, in_climb_zone, deadband_rad=deadband_rad)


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
    """Penalize frantic high-speed leg whipping (> 6 rad/s) in active wall zone without slowing smooth lift."""
    robot = env.scene[asset_cfg.name]
    dq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_joint_vel_excess_l2(dq, in_climb_zone, deadband_rad_s=deadband_rad_s)


def compute_non_climb_lin_vel_z_l2(
    lin_vel_z,
    in_climb_zone,
    is_stairs_up,
    is_stairs_down,
    up_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    down_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
):
    """Pure tensor helper: damp vertical hopping on flat/summit and stairs_down; 0 in wall zone & stairs_up."""
    flat_pen = torch.square(lin_vel_z)
    down_excess = torch.clamp(lin_vel_z - float(up_deadband_mps), min=0.0) + torch.clamp(
        -float(down_deadband_mps) - lin_vel_z, min=0.0
    )
    down_pen = torch.square(down_excess)
    pen = torch.where(is_stairs_down, down_pen, flat_pen)
    exempt = in_climb_zone | is_stairs_up
    return torch.where(exempt, torch.zeros_like(pen), pen)


def flat_or_stairs_down_lin_vel_z_l2(
    env,
    asset_cfg,
    up_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_UP_DEADBAND_MPS,
    down_deadband_mps: float = CLIMB_STAIRS_DOWN_VZ_DOWN_DEADBAND_MPS,
) -> torch.Tensor:
    """Eliminate rabbit-hopping down stairs and vertical bobbing on flat/summit while keeping wall/stairs_up free."""
    robot = env.scene[asset_cfg.name]
    lin_vel_z = tensor(robot.data.root_lin_vel_w)[:, 2]
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_non_climb_lin_vel_z_l2(
        lin_vel_z,
        in_climb_zone=in_climb_zone,
        is_stairs_up=env_is_stairs_up(env),
        is_stairs_down=env_is_stairs_down(env),
        up_deadband_mps=up_deadband_mps,
        down_deadband_mps=down_deadband_mps,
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
):
    """Pure tensor helper: smooth [0, 1] penalty for stalling at the base of a wall without lifting."""
    v_along, _, cmd_speed = _commanded_frame_speeds_w(lin_vel_w, cmd_xy, desired_yaw)
    eff_min_vx = torch.clamp(0.5 * cmd_speed, max=float(min_vx_mps)).clamp(min=1.0e-6)
    stalled = in_climb_zone & (cmd_speed > float(min_cmd_mps)) & (dz < float(min_dz_m))
    deficit = torch.clamp((eff_min_vx - v_along) / eff_min_vx, min=0.0, max=1.0)
    return torch.where(stalled, deficit, torch.zeros_like(deficit))


def climb_wall_stall_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg=None,
    min_dz_m: float = CLIMB_WALL_STALL_MIN_DZ_M,
    min_vx_mps: float = CLIMB_WALL_STALL_MIN_VX_MPS,
) -> torch.Tensor:
    """Penalize hesitating at wall base after tactile contact instead of lifting immediately."""
    robot_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[robot_name]
    cmd = env.command_manager.get_term(command_name)
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    lin_vel_w = tensor(robot.data.root_lin_vel_w)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    in_climb_zone = _active_climb_zone_mask(env, asset_cfg=asset_cfg)
    return compute_climb_wall_stall(
        lin_vel_w, cmd_xy, cmd.desired_yaw, dz, in_climb_zone, min_dz_m=min_dz_m, min_vx_mps=min_vx_mps
    )


__all__ = [
    "body_roll_l2",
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
    "compute_climb_front_leg_sync_l2",
    "compute_climb_joint_vel_excess_l2",
    "compute_climb_lateral_dodge_l2",
    "compute_climb_rebound_l2",
    "compute_climb_wall_stall",
    "compute_deadband_joint_deviation_l2",
    "compute_non_climb_lin_vel_z_l2",
    "compute_on_summit_clean",
    "compute_summit_success_pulse",
    "env_is_heading_locked",
    "env_is_stairs",
    "env_is_stairs_down",
    "env_is_stairs_up",
    "env_target_climb_height",
    "flat_or_stairs_down_lin_vel_z_l2",
    "flat_or_summit_base_height_l2",
    "flat_or_summit_feet_regulation",
    "flat_or_summit_joint_deviation_l2",
    "flat_or_summit_orientation_l2",
    "on_summit_clean",
    "track_lin_vel_xy_anti_dodge",
]
