"""Context-gated all-terrain & parkour rewards for Lope Vision (flat/slopes/stairs/high-platform/gaps/stones)."""
from __future__ import annotations

import torch
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.config import TRACK_LIN_STD
from lope_rl_lab.tasks.locomotion.mdp.observations import tensor
from lope_rl_lab.tasks.vision.config import (
    VISION_BASE_HEIGHT_TARGET_M,
    VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
    VISION_EDGE_GRID_RES_M,
    VISION_FEET_AIR_TIME_MAX_S,
    VISION_FEET_AIR_TIME_MIN_S,
    VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
    VISION_STAIRS_BASE_HEIGHT_TARGET_M,
    VISION_STAIRS_FEET_AIR_TIME_MIN_S,
)
from lope_rl_lab.tasks.vision.mdp.observations import height_scanner_base_xy

_CLIMB_NAMES = ("high_platform", "box_up_down")
_PIT_NAMES = ("gap", "stepping_stones")
_EDGE_PENALTY_NAMES = ("gap", "stepping_stones", "discrete_boxes")
_STAIRS_UP_NAMES = ("stairs_up",)
_STAIRS_DOWN_NAMES = ("stairs_down",)
_HEADING_LOCKED_NAMES = ("high_platform", "box_up_down", "gap", "stepping_stones", "stairs_up", "stairs_down")
_FLAT_GAIT_NAMES = ("flat", "rough_slope", "stairs_up", "stairs_down", "high_platform", "box_up_down")


def _build_vision_tile_lookup(env):
    """Cache per-column terrain-type masks and per-row high-platform target heights on GPU."""
    cache = getattr(env, "_lope_vision_lookup", None)
    if cache is not None:
        return cache

    terrain = env.scene.terrain
    gen_cfg = terrain.cfg.terrain_generator
    num_rows = int(gen_cfg.num_rows)
    num_cols = int(gen_cfg.num_cols)
    names = list(gen_cfg.sub_terrains.keys())
    props = torch.tensor([float(gen_cfg.sub_terrains[k].proportion) for k in names], dtype=torch.float64)
    props = props / torch.clamp(props.sum(), min=1.0e-9)
    cum = torch.cumsum(props, dim=0)

    col_names: list[str] = []
    for col in range(num_cols):
        edge = (col + 0.5) / float(num_cols)
        sub_idx = int(torch.searchsorted(cum, torch.tensor(edge, dtype=torch.float64)).item())
        sub_idx = min(sub_idx, len(names) - 1)
        col_names.append(names[sub_idx])

    def _col_mask(allowed: tuple[str, ...]) -> torch.Tensor:
        return torch.tensor([n in allowed for n in col_names], dtype=torch.bool, device=env.device)

    # Target wall height per (row, col)
    row_col_height = torch.zeros((num_rows, num_cols), dtype=torch.float32, device=env.device)
    for col, name in enumerate(col_names):
        if name == "high_platform":
            for r in range(num_rows):
                row_col_height[r, col] = climb_level_height_m(r, num_rows, VISION_HIGH_PLATFORM_HEIGHT_RANGE_M)
        elif name == "box_up_down":
            for r in range(num_rows):
                row_col_height[r, col] = climb_level_height_m(r, num_rows, VISION_BOX_UP_DOWN_HEIGHT_RANGE_M)

    cache = {
        "row_col_height": row_col_height,
        "col_is_climb": _col_mask(_CLIMB_NAMES),
        "col_is_pit": _col_mask(_PIT_NAMES),
        "col_is_edge": _col_mask(_EDGE_PENALTY_NAMES),
        "col_is_gap": _col_mask(("gap",)),
        "col_is_stones": _col_mask(("stepping_stones",)),
        "col_is_stairs_up": _col_mask(_STAIRS_UP_NAMES),
        "col_is_stairs_down": _col_mask(_STAIRS_DOWN_NAMES),
        "col_is_slope": _col_mask(("rough_slope",)),
        "col_is_discrete": _col_mask(("discrete_boxes",)),
        "col_is_heading_locked": _col_mask(_HEADING_LOCKED_NAMES),
        "col_is_flat_gait": _col_mask(_FLAT_GAIT_NAMES),
    }
    env._lope_vision_lookup = cache
    return cache


def _env_types(env) -> torch.Tensor:
    terrain = env.scene.terrain
    num_cols = int(terrain.cfg.terrain_generator.num_cols)
    return terrain.terrain_types.long().clamp(0, num_cols - 1)


def env_is_climb_terrain(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_climb"][_env_types(env)]


def env_is_pit_terrain(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_pit"][_env_types(env)]


def env_is_edge_terrain(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_edge"][_env_types(env)]


def env_is_gap_terrain(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_gap"][_env_types(env)]


def env_is_stones_terrain(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_stones"][_env_types(env)]


def env_is_stairs_up(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_stairs_up"][_env_types(env)]


def env_is_stairs_down(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_stairs_down"][_env_types(env)]


def env_is_stairs(env) -> torch.Tensor:
    return env_is_stairs_up(env) | env_is_stairs_down(env)


def env_is_slope(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_slope"][_env_types(env)]


def env_is_discrete(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_discrete"][_env_types(env)]


def env_is_heading_locked(env) -> torch.Tensor:
    return _build_vision_tile_lookup(env)["col_is_heading_locked"][_env_types(env)]


def env_target_climb_height(env) -> torch.Tensor:
    lut = _build_vision_tile_lookup(env)["row_col_height"]
    terrain = env.scene.terrain
    levels = terrain.terrain_levels.long().clamp(0, lut.shape[0] - 1)
    types = _env_types(env)
    return lut[levels, types]


def _scan_body_and_forward_terrain(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(local_ground_z, forward_max_rise_m)`` from the 21x13 forward height_scanner."""
    sensor = env.scene["height_scanner"]
    hits_z = tensor(sensor.data.ray_hits_w)[..., 2]
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    # Replace missed rays with root_z - 1.5
    valid_z = torch.nan_to_num(hits_z, nan=-2.0, posinf=-2.0, neginf=-2.0)

    cache_key = "_lope_vision_scan_masks"
    masks = getattr(env, cache_key, None)
    if masks is None:
        xy = height_scanner_base_xy(sensor)
        xs = xy[:, 0]
        ys = xy[:, 1]
        under_body = (xs >= -0.22) & (xs <= 0.22) & (ys.abs() <= 0.16)
        forward_wall = (xs >= -0.25) & (xs <= 0.90) & (ys.abs() <= 0.35)
        masks = (under_body, forward_wall)
        setattr(env, cache_key, masks)
    under_body, forward_wall = masks

    # Use max under-body z (safe over narrow gaps/stones so body height doesn't plummet when straddling a gap)
    local_z = valid_z[:, under_body].max(dim=1).values
    fwd_z = valid_z[:, forward_wall]
    fwd_max_rise = fwd_z.max(dim=1).values - local_z
    return local_z, fwd_max_rise


def is_active_climb_zone(env) -> torch.Tensor:
    """True when robot on a high-platform tile is approaching/ascending a vertical wall before reaching summit."""
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    _, fwd_rise = _scan_body_and_forward_terrain(env)
    not_yet_summit = dz < (target_h - 0.08)
    near_or_climbing = (fwd_rise > 0.14) | (dz > 0.08)
    return on_climb & not_yet_summit & near_or_climbing


def vision_track_lin_vel_xy(
    env,
    command_name: str = "base_velocity",
    std: float = TRACK_LIN_STD,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Anti-dodge velocity tracking along desired_yaw on parkour/stairs tiles, body-frame on free tiles."""
    robot = env.scene[asset_cfg.name]
    cmd_term = env.command_manager.get_term(command_name)
    cmd_xy = tensor(cmd_term.command)[:, :2]
    vel_b = tensor(robot.data.root_lin_vel_b)[:, :2]

    # Standard body-frame tracking error
    err_body = torch.sum(torch.square(cmd_xy - vel_b), dim=1)

    # Desired-heading tracking error on heading-locked tiles (prevents spinning away from walls/gaps/stones)
    desired_yaw = cmd_term.desired_yaw
    cy, sy = torch.cos(desired_yaw), torch.sin(desired_yaw)
    vel_w = tensor(robot.data.root_lin_vel_w)[:, :2]
    v_along = vel_w[:, 0] * cy + vel_w[:, 1] * sy
    v_lat = -vel_w[:, 0] * sy + vel_w[:, 1] * cy
    err_locked = torch.square(cmd_xy[:, 0] - v_along) + torch.square(cmd_xy[:, 1] - v_lat)

    locked = env_is_heading_locked(env)
    err = torch.where(locked, err_locked, err_body)
    return torch.exp(-err / (float(std) ** 2))


def vision_climb_height_progress(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Convex pre-summit elevation progress on high_platform / box_up_down tiles + velocity-gated summit sustain."""
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term(command_name)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = torch.clamp(root_z - (origin_z + STANDING_HEIGHT_M), min=0.0)
    safe_h = target_h.clamp(min=0.10)
    dz_clamped = torch.minimum(dz, safe_h)

    # Convex pre-summit progress prevents wall-leaning reward farming at 30% H
    pre_summit = (dz_clamped / 0.50) * (dz_clamped / safe_h)

    # Once on summit (>= H - 0.08), require active commanded movement to keep full sustain reward
    on_summit = dz >= (safe_h - 0.08)
    cmd_xy = tensor(cmd_term.command)[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
    vel_along = torch.clamp(torch.sum(vel_xy * cmd_xy, dim=1) / cmd_speed.clamp(min=0.15), min=0.0)
    vel_gate = torch.where(cmd_speed > 0.15, torch.clamp(vel_along / cmd_speed.clamp(min=0.15), 0.0, 1.0), torch.ones_like(cmd_speed))
    summit_val = (safe_h / 0.50) * (0.20 + 0.80 * vel_gate)

    val = torch.where(on_summit, summit_val, pre_summit)
    return torch.where(on_climb, val, torch.zeros_like(val))


def vision_climb_summit_success(env, command_name: str = "base_velocity") -> torch.Tensor:
    """One-shot height-scaled summit jackpot on high_platform / box_up_down with wall-base pause & recoil gating."""
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term(command_name)
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    upright = -tensor(robot.data.projected_gravity_b)[:, 2]

    # Track pre-wall hesitation pause & recoil on active climb approach
    active = is_active_climb_zone(env)
    desired_yaw = cmd_term.desired_yaw
    vel_w = tensor(robot.data.root_lin_vel_w)
    v_along = vel_w[:, 0] * torch.cos(desired_yaw) + vel_w[:, 1] * torch.sin(desired_yaw)
    vz = vel_w[:, 2]
    dt = float(env.step_dt)

    recoil_step = torch.where(active & (v_along < -0.10), (-v_along - 0.10) * dt, torch.zeros_like(v_along))
    cmd_term.wall_recoil_m.add_(recoil_step)

    pausing = active & (dz < 0.12) & (v_along < 0.25) & (vz < 0.25)
    cmd_term.wall_base_pause_s.add_(torch.where(pausing, torch.full_like(v_along, dt), torch.zeros_like(v_along)))

    already = cmd_term.summit_reached
    just_reached = on_climb & (~already) & (dz >= target_h - 0.06) & (upright >= 0.80)
    if bool(just_reached.any()):
        cmd_term.summit_reached[just_reached] = True

    height_scale = 1.0 + 0.50 * torch.clamp((target_h - 0.45) / 0.40, 0.0, 1.0)
    recoil_scale = torch.clamp(torch.exp(-cmd_term.wall_recoil_m / 0.08), min=0.35)
    pause_excess = torch.clamp(cmd_term.wall_base_pause_s - 0.12, min=0.0)
    pause_scale = torch.clamp(torch.exp(-pause_excess / 0.30), min=0.35)

    return torch.where(just_reached, height_scale * recoil_scale * pause_scale, torch.zeros_like(dz))


def vision_on_summit_clean(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Reward crisp level-torso recovery after reaching a high platform summit."""
    cmd_term = env.command_manager.get_term(command_name)
    on_summit = env_is_climb_terrain(env) & cmd_term.summit_reached
    if not bool(on_summit.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    robot = env.scene["robot"]
    grav = tensor(robot.data.projected_gravity_b)
    tilt_sq = grav[:, 0].pow(2) + grav[:, 1].pow(2)
    return torch.where(on_summit, torch.exp(-tilt_sq / (0.35**2)), torch.zeros_like(tilt_sq))


def vision_feet_edge_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    contact_threshold_n: float = 5.0,
) -> torch.Tensor:
    """Penalize contacting feet placed within 5 cm of a >12 cm cliff edge on gaps, stepping stones & boxes."""
    active_tile = env_is_edge_terrain(env)
    if not bool(active_tile.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    # Lazily upload precomputed 5 cm tile_edge_masks (num_rows, num_cols, nx, ny) to GPU once (~19 MB)
    edge_tensor = getattr(env, "_lope_vision_edge_mask_gpu", None)
    if edge_tensor is None:
        raw_masks = getattr(env.scene.terrain, "vision_tile_edge_masks", None)
        if raw_masks is None:
            gen = getattr(env.scene.terrain, "terrain_generator", None)
            raw_masks = getattr(gen, "tile_edge_masks", None)
        if raw_masks is None:
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        edge_tensor = torch.as_tensor(raw_masks, dtype=torch.bool, device=env.device)
        env._lope_vision_edge_mask_gpu = edge_tensor

    terrain = env.scene.terrain
    gen_cfg = terrain.cfg.terrain_generator
    sx, sy = float(gen_cfg.size[0]), float(gen_cfg.size[1])
    res = float(VISION_EDGE_GRID_RES_M)
    nx, ny = edge_tensor.shape[2], edge_tensor.shape[3]

    # Foot world XY relative to tile lower-left corner: local = (foot_xy - origin_xy) + 0.5 * tile_size
    foot_pos_w = tensor(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, :2]  # (N, 4, 2)
    origin_xy = env.scene.env_origins[:, None, :2]
    local_x = foot_pos_w[..., 0] - origin_xy[..., 0] + 0.5 * sx
    local_y = foot_pos_w[..., 1] - origin_xy[..., 1] + 0.5 * sy

    ix = torch.floor(local_x / res).long().clamp(0, nx - 1)
    iy = torch.floor(local_y / res).long().clamp(0, ny - 1)
    levels = terrain.terrain_levels.long().clamp(0, edge_tensor.shape[0] - 1).unsqueeze(1).expand_as(ix)
    types = terrain.terrain_types.long().clamp(0, edge_tensor.shape[1] - 1).unsqueeze(1).expand_as(ix)

    on_edge = edge_tensor[levels, types, ix, iy]

    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).max(dim=1)[0] > float(contact_threshold_n)

    count = (on_edge & in_contact).float().sum(dim=1)
    return torch.where(active_tile, count, torch.zeros_like(count))


def vision_base_height_l2(env) -> torch.Tensor:
    """Context-gated base height regulation: full on flat/summit, relaxed on stairs/boxes, 0 on active climb & gap leaps."""
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    local_z, _ = _scan_body_and_forward_terrain(env)

    is_stairs = env_is_stairs(env)
    target_h = torch.where(
        is_stairs,
        torch.full_like(root_z, VISION_STAIRS_BASE_HEIGHT_TARGET_M),
        torch.full_like(root_z, VISION_BASE_HEIGHT_TARGET_M),
    )
    err = torch.square((root_z - local_z) - target_h)

    scale = torch.ones_like(err)
    scale = torch.where(is_stairs, torch.full_like(scale, 0.35), scale)
    scale = torch.where(env_is_discrete(env) | env_is_slope(env), torch.full_like(scale, 0.50), scale)
    scale = torch.where(env_is_gap_terrain(env) | env_is_stones_terrain(env), torch.full_like(scale, 0.20), scale)
    scale = torch.where(is_active_climb_zone(env), torch.zeros_like(scale), scale)
    return err * scale


def vision_orientation_l2(env) -> torch.Tensor:
    """Level-torso penalty: strict on flat/summit, pitch-deadband on slopes/stairs, 0 during vertical wall rearing."""
    grav = tensor(env.scene["robot"].data.projected_gravity_b)
    gx, gy = grav[:, 0], grav[:, 1]
    full_tilt = gx.pow(2) + gy.pow(2)

    # On slopes and stairs, allow natural terrain pitch up to ~20 deg (sin ~ 0.34)
    pitch_excess = torch.clamp(gx.abs() - 0.34, min=0.0).pow(2) + gy.pow(2)
    on_incline = env_is_slope(env) | env_is_stairs(env) | env_is_discrete(env)
    val = torch.where(on_incline, pitch_excess, full_tilt)

    # Relax pitch during gap leaps (allow pitch-up takeoff) and zero during vertical wall climbing
    gap_tilt = torch.clamp(gx.abs() - 0.35, min=0.0).pow(2) + gy.pow(2)
    val = torch.where(env_is_gap_terrain(env), gap_tilt, val)
    return torch.where(is_active_climb_zone(env), torch.zeros_like(val), val)


def vision_body_roll_l2(env) -> torch.Tensor:
    """Keep chassis roll level across all terrains (prevents sideways barrel-rolling during leaps & climbs)."""
    grav = tensor(env.scene["robot"].data.projected_gravity_b)
    return grav[:, 1].pow(2)


def vision_lin_vel_z_l2(env) -> torch.Tensor:
    """Gentle vertical bobbing damping strictly on flat/summit (0.0 on walls, gaps, stairs, slopes, boxes)."""
    vz = tensor(env.scene["robot"].data.root_lin_vel_b)[:, 2]
    is_quiet = (~is_active_climb_zone(env)) & (~env_is_pit_terrain(env)) & (~env_is_stairs(env)) & (~env_is_slope(env)) & (~env_is_discrete(env))
    return torch.where(is_quiet, vz.pow(2), torch.zeros_like(vz))


def vision_feet_air_time(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Band-limited athletic swing air-time reward on flat/slope/summit/stairs (0 on walls/gaps/stones)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids]
    air_t = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    is_stairs = env_is_stairs(env)
    min_air = torch.where(
        is_stairs.unsqueeze(1),
        torch.full_like(air_t, VISION_STAIRS_FEET_AIR_TIME_MIN_S),
        torch.full_like(air_t, VISION_FEET_AIR_TIME_MIN_S),
    )
    capped = torch.minimum(air_t, torch.full_like(air_t, VISION_FEET_AIR_TIME_MAX_S))
    rew = torch.sum((capped - min_air) * first, dim=1)

    cmd = tensor(env.command_manager.get_command(command_name))
    moving = torch.linalg.vector_norm(cmd, dim=1) > 0.12
    allowed = moving & (~is_active_climb_zone(env)) & (~env_is_pit_terrain(env))
    scale = torch.where(is_stairs, torch.full_like(rew, 0.35), torch.ones_like(rew))
    return torch.where(allowed, rew * scale, torch.zeros_like(rew))


def vision_trot_gait_sync(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Spot-style diagonal trot phase sync on flat/slope/summit/stairs (0 on walls/gaps/stepping stones)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_t = tensor(sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    contact_t = tensor(sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    # Canonical foot order: 0=FR, 1=FL, 2=RR, 3=RL -> diagonals (0, 3) and (1, 2)
    diag1_air = (air_t[:, 0] - air_t[:, 3]).pow(2) + (contact_t[:, 0] - contact_t[:, 3]).pow(2)
    diag2_air = (air_t[:, 1] - air_t[:, 2]).pow(2) + (contact_t[:, 1] - contact_t[:, 2]).pow(2)
    anti1 = (air_t[:, 0] - contact_t[:, 1]).pow(2) + (contact_t[:, 0] - air_t[:, 1]).pow(2)
    anti2 = (air_t[:, 3] - contact_t[:, 2]).pow(2) + (contact_t[:, 3] - air_t[:, 2]).pow(2)

    std = 0.045
    r_sync = torch.exp(-(diag1_air + diag2_air).clamp(max=0.20) / (std**2))
    r_anti = torch.exp(-(anti1 + anti2).clamp(max=0.20) / (std**2))
    rew = 0.5 * (r_sync + r_anti)

    cmd = tensor(env.command_manager.get_command(command_name))
    moving = torch.linalg.vector_norm(cmd[:, :2], dim=1) > 0.15
    allowed = moving & (~is_active_climb_zone(env)) & (~env_is_pit_terrain(env)) & (~env_is_discrete(env))
    return torch.where(allowed, rew, torch.zeros_like(rew))


def vision_feet_stumble(
    env,
    sensor_cfg: SceneEntityCfg,
    force_ratio: float = 3.5,
    min_xy_force: float = 5.0,
) -> torch.Tensor:
    """Penalize horizontal foot impacts against vertical edges/risers (exempt inside active climb zone)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    f_xy = torch.linalg.norm(forces[..., :2], dim=-1).max(dim=1)[0]
    f_z = torch.abs(forces[..., 2]).max(dim=1)[0]
    stumble = ((f_xy > force_ratio * f_z) & (f_xy > min_xy_force)).float().sum(dim=1)
    return torch.where(is_active_climb_zone(env), torch.zeros_like(stumble), stumble)


def vision_undesired_contacts(
    env,
    sensor_cfg: SceneEntityCfg,
    normal_threshold_n: float = 15.0,
    ascent_threshold_n: float = 80.0,
    ascent_scale: float = 0.15,
) -> torch.Tensor:
    """Penalize thigh/calf/base collisions everywhere, scaled gently during active vertical wall climbing."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    peak = forces.norm(dim=-1).max(dim=1)[0]
    active = is_active_climb_zone(env)
    normal_cnt = (peak > float(normal_threshold_n)).float().sum(dim=1)
    ascent_cnt = (peak > float(ascent_threshold_n)).float().sum(dim=1) * float(ascent_scale)
    return torch.where(active, ascent_cnt, normal_cnt)


def vision_parkour_stall_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Penalize stalling/freezing in front of walls, gaps, stepping stones, or stairs when commanded forward."""
    locked = env_is_heading_locked(env)
    if not bool(locked.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    cmd_vx = tensor(cmd_term.command)[:, 0]
    desired_yaw = cmd_term.desired_yaw
    vel_w = tensor(env.scene["robot"].data.root_lin_vel_w)
    v_along = vel_w[:, 0] * torch.cos(desired_yaw) + vel_w[:, 1] * torch.sin(desired_yaw)
    vz = torch.clamp(vel_w[:, 2], min=0.0)
    # Effective progress allows upward motion during wall climbs or gap takeoff
    flow = v_along + 0.7 * vz
    req = torch.clamp(cmd_vx * 0.45, min=0.22, max=0.45)
    deficit = torch.clamp(req - flow, min=0.0)
    return torch.where(locked & (cmd_vx > 0.20), deficit, torch.zeros_like(deficit))


def vision_parkour_rebound_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Penalize backing up away from walls, gaps, or stepping stones when commanded forward."""
    locked = env_is_heading_locked(env)
    if not bool(locked.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    cmd_vx = tensor(cmd_term.command)[:, 0]
    desired_yaw = cmd_term.desired_yaw
    vel_w = tensor(env.scene["robot"].data.root_lin_vel_w)
    v_along = vel_w[:, 0] * torch.cos(desired_yaw) + vel_w[:, 1] * torch.sin(desired_yaw)
    back = torch.clamp(-v_along - 0.08, min=0.0)
    pen = back + 2.0 * back.pow(2)
    scale = torch.where(is_active_climb_zone(env), torch.full_like(pen, 3.0), torch.ones_like(pen))
    return torch.where(locked & (cmd_vx > 0.20), pen * scale, torch.zeros_like(pen))


def vision_lateral_dodge_penalty(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Penalize uncommanded sideways dodging on heading-locked parkour & stair tiles."""
    locked = env_is_heading_locked(env)
    if not bool(locked.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    cmd_vy = tensor(cmd_term.command)[:, 1]
    desired_yaw = cmd_term.desired_yaw
    vel_w = tensor(env.scene["robot"].data.root_lin_vel_w)[:, :2]
    v_lat = -vel_w[:, 0] * torch.sin(desired_yaw) + vel_w[:, 1] * torch.cos(desired_yaw)
    excess = torch.clamp((v_lat - cmd_vy).abs() - 0.18, min=0.0)
    return torch.where(locked, excess.pow(2), torch.zeros_like(excess))


def vision_hip_pos_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Keep hip abduction clean on non-climb flat/approach/gap states."""
    robot = env.scene[asset_cfg.name]
    diff = robot.data.joint_pos.torch[:, asset_cfg.joint_ids] - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    l2 = torch.sum(diff.pow(2), dim=1)
    scale = torch.where(is_active_climb_zone(env) | env_is_stones_terrain(env), torch.full_like(l2, 0.25), torch.ones_like(l2))
    return l2 * scale


__all__ = [
    "env_is_climb_terrain",
    "env_is_discrete",
    "env_is_edge_terrain",
    "env_is_gap_terrain",
    "env_is_heading_locked",
    "env_is_pit_terrain",
    "env_is_slope",
    "env_is_stairs",
    "env_is_stairs_down",
    "env_is_stairs_up",
    "env_is_stones_terrain",
    "env_target_climb_height",
    "is_active_climb_zone",
    "vision_base_height_l2",
    "vision_body_roll_l2",
    "vision_climb_height_progress",
    "vision_climb_summit_success",
    "vision_feet_air_time",
    "vision_feet_edge_penalty",
    "vision_feet_stumble",
    "vision_hip_pos_l2",
    "vision_lateral_dodge_penalty",
    "vision_lin_vel_z_l2",
    "vision_on_summit_clean",
    "vision_orientation_l2",
    "vision_parkour_rebound_penalty",
    "vision_parkour_stall_penalty",
    "vision_track_lin_vel_xy",
    "vision_trot_gait_sync",
    "vision_undesired_contacts",
]
