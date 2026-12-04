"""Context-gated all-terrain & parkour rewards for Lope Vision v2 (Spot diagonal trot + grounded wall climb)."""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import FOOT_BODIES, FOOT_SPHERE_RADIUS_M, STANDING_HEIGHT_M
from lope_rl_lab.tasks.climb.terrain_cfg import climb_level_height_m
from lope_rl_lab.tasks.locomotion.config import TRACK_LIN_STD
from lope_rl_lab.tasks.locomotion.mdp.observations import foot_indices, tensor
from lope_rl_lab.tasks.vision.config import (
    VISION_BASE_HEIGHT_TARGET_M,
    VISION_BOX_DROP_ZONE_M,
    VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
    VISION_CLIMB_CONTACT_THRESHOLD_N,
    VISION_CLIMB_DECK_MARGIN_M,
    VISION_CLIMB_FRONT_SYNC_DEADBAND_RAD,
    VISION_CLIMB_MIN_DECK_Z_M,
    VISION_CLIMB_MIN_FEET_CONTACT,
    VISION_CLIMB_REAR_SYNC_SCALE,
    VISION_CLIMB_SUMMIT_CLEARANCE_M,
    VISION_EDGE_GRID_RES_M,
    VISION_FEET_AIR_TIME_MAX_S,
    VISION_FEET_AIR_TIME_MIN_S,
    VISION_FOOT_IMPACT_SCALE_N,
    VISION_FOOT_IMPACT_THRESHOLD_FLAT_N,
    VISION_FOOT_IMPACT_THRESHOLD_STAIRS_N,
    VISION_GAP_NEAR_CHASM_DROP_M,
    VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
    VISION_JOINT_EXCESS_DEADBAND_FLAT_RAD,
    VISION_JOINT_EXCESS_DEADBAND_STAIRS_RAD,
    VISION_JOINT_VEL_DEADBAND_CLIMB_RAD_S,
    VISION_STAIRS_BASE_HEIGHT_TARGET_M,
    VISION_STAIRS_FEET_AIR_TIME_MAX_S,
    VISION_STAIRS_FEET_AIR_TIME_MIN_S,
    VISION_TROT_FULL_SWING_S,
    VISION_TROT_GAIT_SYNC_MAX_ERR_S,
    VISION_TROT_GAIT_SYNC_STD_BOXES,
    VISION_TROT_GAIT_SYNC_STD_FLAT,
    VISION_TROT_GAIT_SYNC_STD_STAIRS,
    VISION_TROT_MIN_SWING_S,
)
from lope_rl_lab.tasks.vision.mdp.observations import height_scanner_base_xy
from lope_rl_lab.tasks.vision.mdp.reward_math import (
    compute_grounded_summit_flags,
    compute_vision_airborne_hop,
    compute_vision_climb_leg_sync_l2,
    compute_vision_foot_impact_l2,
    compute_vision_joint_vel_excess_l2,
    compute_vision_pair_mean_posture_l2,
    compute_vision_trot_gait_sync,
)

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


def _foot_contact_and_z(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(feet_in_contact [N,4], foot_forces_norm [N,4], foot_z_w [N,4])`` in canonical FR/FL/RR/RL order."""
    robot = env.scene["robot"]
    contact_sensor = env.scene["contact_forces"]
    c_ids = getattr(env, "_lope_vision_rew_c_foot_ids", None)
    if c_ids is None:
        c_ids = foot_indices(contact_sensor.body_names)
        env._lope_vision_rew_c_foot_ids = c_ids
    r_ids = getattr(env, "_lope_vision_rew_r_foot_ids", None)
    if r_ids is None:
        r_ids = foot_indices(robot.body_names)
        if [robot.body_names[i] for i in r_ids] != list(FOOT_BODIES):
            raise RuntimeError("Robot foot body order must match FOOT_BODIES")
        env._lope_vision_rew_r_foot_ids = r_ids

    forces = tensor(contact_sensor.data.net_forces_w_history)[:, :, c_ids, :]
    forces_norm = forces.norm(dim=-1).max(dim=1)[0]
    feet_in_contact = forces_norm > float(VISION_CLIMB_CONTACT_THRESHOLD_N)
    foot_z_w = tensor(robot.data.body_pos_w)[:, r_ids, 2]
    return feet_in_contact, forces_norm, foot_z_w


def _scan_body_and_forward_terrain(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(local_z_max, belly_median_z, fwd_max_rise, fwd_min_drop)`` from the 21x13 forward height_scanner."""
    sensor = env.scene["height_scanner"]
    hits_z = tensor(sensor.data.ray_hits_w)[..., 2]
    valid_z = torch.nan_to_num(hits_z, nan=-2.0, posinf=-2.0, neginf=-2.0)

    cache_key = "_lope_vision_scan_masks_v2"
    masks = getattr(env, cache_key, None)
    if masks is None:
        xy = height_scanner_base_xy(sensor)
        xs = xy[:, 0]
        ys = xy[:, 1]
        under_body = (xs >= -0.22) & (xs <= 0.22) & (ys.abs() <= 0.16)
        belly_core = (xs.abs() <= 0.16) & (ys.abs() <= 0.12)
        forward_wall = (xs >= -0.30) & (xs <= 0.80) & (ys.abs() <= 0.35)
        forward_drop = (xs >= -0.30) & (xs <= 0.85) & (ys.abs() <= 0.35)
        masks = (under_body, belly_core, forward_wall, forward_drop)
        setattr(env, cache_key, masks)
    under_body, belly_core, forward_wall, forward_drop = masks

    local_z_max = valid_z[:, under_body].max(dim=1).values
    belly_median_z = valid_z[:, belly_core].median(dim=1).values
    fwd_max_rise = valid_z[:, forward_wall].max(dim=1).values - belly_median_z
    fwd_min_drop = local_z_max - valid_z[:, forward_drop].min(dim=1).values
    return local_z_max, belly_median_z, fwd_max_rise, fwd_min_drop


def _grounded_climb_state(env, command_name: str = "base_velocity"):
    """Compute grounded high-platform summit flags & terrain scan stats."""
    target_h = env_target_climb_height(env)
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    upright = -tensor(robot.data.projected_gravity_b)[:, 2]
    local_z_max, belly_median_z, fwd_rise, fwd_drop = _scan_body_and_forward_terrain(env)
    feet_in_contact, _, foot_z_w = _foot_contact_and_z(env)

    on_climb, belly_on_deck, standing_on_deck, summit_now = compute_grounded_summit_flags(
        root_z=root_z,
        origin_z=origin_z,
        belly_median_z=belly_median_z,
        target_h=target_h,
        feet_in_contact=feet_in_contact,
        foot_z_w=foot_z_w,
        upright=upright,
        foot_radius_m=FOOT_SPHERE_RADIUS_M,
        deck_margin_m=VISION_CLIMB_DECK_MARGIN_M,
        min_deck_z_m=VISION_CLIMB_MIN_DECK_Z_M,
        clearance_m=VISION_CLIMB_SUMMIT_CLEARANCE_M,
        min_feet_contact=VISION_CLIMB_MIN_FEET_CONTACT,
    )
    return (
        target_h,
        root_z,
        origin_z,
        upright,
        local_z_max,
        belly_median_z,
        fwd_rise,
        fwd_drop,
        feet_in_contact,
        on_climb,
        belly_on_deck,
        standing_on_deck,
        summit_now,
    )


def is_active_climb_zone(env) -> torch.Tensor:
    """True strictly when physically near/ascending a vertical climb wall before grounded summit landing.

    Never unlocked by mid-pit vertical hopping (purely gated on wall/deck terrain proximity).
    """
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    cmd_term = env.command_manager.get_term("base_velocity")
    _, _, origin_z, _, _, belly_median_z, fwd_rise, _, _, _, _, standing_on_deck, _ = _grounded_climb_state(env)
    not_yet_summit = (~cmd_term.summit_reached) & (~standing_on_deck)
    near_wall = (fwd_rise > 0.08) | ((belly_median_z - origin_z) > float(VISION_CLIMB_MIN_DECK_Z_M))
    return on_climb & not_yet_summit & near_wall


def is_drop_zone(env) -> torch.Tensor:
    """True strictly when stepping/dropping down the outer ledge of ``box_up_down`` after reaching summit."""
    on_climb = env_is_climb_terrain(env)
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    cmd_term = env.command_manager.get_term("base_velocity")
    _, _, _, fwd_drop = _scan_body_and_forward_terrain(env)
    return on_climb & cmd_term.summit_reached & (fwd_drop > float(VISION_BOX_DROP_ZONE_M))


def is_near_chasm(env) -> torch.Tensor:
    """True strictly on ``gap`` tiles when a deep chasm (>25 cm drop) lies within [-0.30, +0.85] m of the robot."""
    is_gap = env_is_gap_terrain(env)
    if not bool(is_gap.any()):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    _, _, _, fwd_drop = _scan_body_and_forward_terrain(env)
    return is_gap & (fwd_drop > float(VISION_GAP_NEAR_CHASM_DROP_M))


def _unobstructed_parkour_mask(env) -> torch.Tensor:
    """Envs currently performing vertical wall climb, gap chasm leap, or box drop-off (exempt from flat trot locks)."""
    return is_active_climb_zone(env) | is_near_chasm(env) | is_drop_zone(env)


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

    err_body = torch.sum(torch.square(cmd_xy - vel_b), dim=1)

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
    """Wall-proximal elevation shaping (zero for mid-pit pogoing) + velocity-gated grounded summit sustain."""
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term(command_name)
    (
        _,
        root_z,
        origin_z,
        upright,
        _,
        belly_median_z,
        _,
        _,
        feet_in_contact,
        _,
        belly_on_deck,
        standing_on_deck,
        _,
    ) = _grounded_climb_state(env, command_name=command_name)

    dz = torch.clamp(root_z - (origin_z + STANDING_HEIGHT_M), min=0.0)
    safe_h = target_h.clamp(min=0.10)
    dz_clamped = torch.minimum(dz, safe_h)

    # Pre-deck shaping: strictly requires proximity to wall (is_active_climb_zone) so mid-pit pogoing gets 0,
    # while leaving the dynamic 50-85 cm wall-launch heave uncapped (no 60% H ceiling or liftoff dropout!).
    pre_summit = (dz_clamped / 0.50) * (dz_clamped / safe_h)
    active_climb = is_active_climb_zone(env) & (upright > 0.0)
    pre_summit = torch.where(active_climb, pre_summit, torch.zeros_like(pre_summit))

    # Grounded summit sustain (requires body genuinely on the raised deck + active commanded movement)
    on_deck_now = standing_on_deck | (cmd_term.summit_reached & belly_on_deck)
    cmd_xy = tensor(cmd_term.command)[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    vel_xy = tensor(robot.data.root_lin_vel_b)[:, :2]
    vel_along = torch.clamp(torch.sum(vel_xy * cmd_xy, dim=1) / cmd_speed.clamp(min=0.15), min=0.0)
    vel_gate = torch.where(
        cmd_speed > 0.15,
        torch.clamp(vel_along / cmd_speed.clamp(min=0.15), 0.0, 1.0),
        torch.ones_like(cmd_speed),
    )
    summit_val = (safe_h / 0.50) * (0.20 + 0.80 * vel_gate)

    val = torch.where(on_deck_now, summit_val, pre_summit)
    return torch.where(on_climb, val, torch.zeros_like(val))


def vision_climb_summit_success(env, command_name: str = "base_velocity") -> torch.Tensor:
    """One-shot grounded summit jackpot on high_platform / box_up_down (impossible to trigger via mid-air jump)."""
    target_h = env_target_climb_height(env)
    on_climb = target_h > 0.05
    if not bool(on_climb.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term(command_name)
    _, root_z, origin_z, _, _, _, _, _, _, _, _, _, summit_now = _grounded_climb_state(env, command_name=command_name)
    dz = root_z - (origin_z + STANDING_HEIGHT_M)

    # Track pre-wall hesitation pause & recoil strictly inside active climb zone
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
    just_reached = (~already) & summit_now
    if bool(just_reached.any()):
        cmd_term.summit_reached[just_reached] = True

    height_scale = 1.0 + 0.50 * torch.clamp((target_h - 0.45) / 0.40, 0.0, 1.0)
    recoil_scale = torch.clamp(torch.exp(-cmd_term.wall_recoil_m / 0.08), min=0.35)
    pause_excess = torch.clamp(cmd_term.wall_base_pause_s - 0.12, min=0.0)
    pause_scale = torch.clamp(torch.exp(-pause_excess / 0.30), min=0.35)

    return torch.where(just_reached, height_scale * recoil_scale * pause_scale, torch.zeros_like(dz))


def vision_on_summit_clean(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Reward crisp level-torso recovery after reaching a grounded high platform summit."""
    cmd_term = env.command_manager.get_term(command_name)
    on_summit = env_is_climb_terrain(env) & cmd_term.summit_reached & (~is_drop_zone(env))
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

    foot_pos_w = tensor(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, :2]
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
    """Context-gated base height regulation: strict on flat/approach/summit, relaxed on stairs/boxes, 0 in climb/chasm/drop."""
    robot = env.scene["robot"]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    local_z, _, _, _ = _scan_body_and_forward_terrain(env)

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
    scale = torch.where(env_is_stones_terrain(env), torch.full_like(scale, 0.25), scale)
    scale = torch.where(_unobstructed_parkour_mask(env), torch.zeros_like(scale), scale)
    return err * scale


def vision_orientation_l2(env) -> torch.Tensor:
    """Level-torso penalty: strict on flat/approach/summit, pitch-deadband on slopes/stairs/chasm, 0 on wall climb."""
    grav = tensor(env.scene["robot"].data.projected_gravity_b)
    gx, gy = grav[:, 0], grav[:, 1]
    full_tilt = gx.pow(2) + gy.pow(2)

    pitch_excess = torch.clamp(gx.abs() - 0.34, min=0.0).pow(2) + gy.pow(2)
    on_incline = env_is_slope(env) | env_is_stairs(env) | env_is_discrete(env)
    val = torch.where(on_incline, pitch_excess, full_tilt)

    gap_tilt = torch.clamp(gx.abs() - 0.35, min=0.0).pow(2) + gy.pow(2)
    val = torch.where(is_near_chasm(env) | is_drop_zone(env), gap_tilt, val)
    return torch.where(is_active_climb_zone(env), torch.zeros_like(val), val)


def vision_body_roll_l2(env) -> torch.Tensor:
    """Keep chassis roll level across all terrains (prevents sideways barrel-rolling during leaps & climbs)."""
    grav = tensor(env.scene["robot"].data.projected_gravity_b)
    return grav[:, 1].pow(2)


def vision_lin_vel_z_l2(env) -> torch.Tensor:
    """Eliminate vertical bobbing/pogoing on flat/approach/summit (1.0x) and excess bouncing on slopes/stairs/boxes."""
    vz_w = tensor(env.scene["robot"].data.root_lin_vel_w)[:, 2]
    pen = vz_w.pow(2)

    # Downhill stairs: allow brisk downward descent (-0.95 m/s) while curbing upward hopping (+0.15 m/s)
    sd_ex = torch.clamp(vz_w - 0.15, min=0.0) + torch.clamp(-0.95 - vz_w, min=0.0)
    pen = torch.where(env_is_stairs_down(env), 0.80 * sd_ex.pow(2), pen)

    # Slopes, stairs_up, discrete_boxes: allow natural terrain-following |vz| <= 0.45 m/s, damp kangaroo hops
    inc_ex = torch.clamp(vz_w.abs() - 0.45, min=0.0)
    on_inc = env_is_slope(env) | env_is_stairs_up(env) | env_is_discrete(env)
    pen = torch.where(on_inc, 0.60 * inc_ex.pow(2), pen)

    exempt = _unobstructed_parkour_mask(env) | env_is_stones_terrain(env)
    return torch.where(exempt, torch.zeros_like(pen), pen)


def vision_feet_air_time(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Band-limited athletic swing air-time reward for diagonal trot (0 on pronk landings & active climb/chasm)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids]
    air_t = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    is_stairs = env_is_stairs(env)
    is_disc = env_is_discrete(env)

    min_air = torch.full((env.num_envs,), float(VISION_FEET_AIR_TIME_MIN_S), dtype=air_t.dtype, device=air_t.device)
    max_air = torch.full((env.num_envs,), float(VISION_FEET_AIR_TIME_MAX_S), dtype=air_t.dtype, device=air_t.device)
    min_air = torch.where(is_stairs, torch.full_like(min_air, float(VISION_STAIRS_FEET_AIR_TIME_MIN_S)), min_air)
    max_air = torch.where(is_stairs, torch.full_like(max_air, float(VISION_STAIRS_FEET_AIR_TIME_MAX_S)), max_air)
    min_air = torch.where(is_disc, torch.full_like(min_air, 0.14), min_air)
    max_air = torch.where(is_disc, torch.full_like(max_air, 0.25), max_air)

    capped = torch.minimum(torch.clamp(air_t, min=0.0), max_air.unsqueeze(1))
    rew = torch.sum((capped - min_air.unsqueeze(1)) * first.to(air_t.dtype), dim=1)

    # Zero reward on simultaneous 3- or 4-foot pronk slams (diagonal trot lands 1-2 feet per step)
    not_pronk_slam = first.to(air_t.dtype).sum(dim=1) <= 2.0
    gravity_b = tensor(env.scene["robot"].data.projected_gravity_b)
    upright_scale = torch.clamp(-gravity_b[:, 2], min=0.0, max=0.7) / 0.7

    cmd = tensor(env.command_manager.get_command(command_name))
    moving = torch.linalg.vector_norm(cmd[:, :2], dim=1) > 0.15
    exempt = _unobstructed_parkour_mask(env) | env_is_stones_terrain(env)
    allowed = moving & not_pronk_slam & (~exempt)

    scale = torch.ones_like(rew)
    scale = torch.where(env_is_stairs_down(env), torch.full_like(scale, 0.45), scale)
    scale = torch.where(env_is_stairs_up(env), torch.full_like(scale, 0.30), scale)
    scale = torch.where(is_disc, torch.full_like(scale, 0.50), scale)
    return torch.where(allowed, rew * scale * upright_scale, torch.zeros_like(rew))


def vision_trot_gait_sync(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Gentle cadence-gated diagonal trot phase sync (0 for <0.13 s frantic pitter-patter & parkour zones)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    cur_air = tensor(sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    cur_con = tensor(sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    gravity_b = tensor(env.scene["robot"].data.projected_gravity_b)
    upright_scale = torch.clamp(-gravity_b[:, 2], min=0.0, max=0.7) / 0.7

    is_sd = env_is_stairs_down(env)
    is_su = env_is_stairs_up(env)
    is_disc = env_is_discrete(env)

    std_vec = torch.full((env.num_envs,), float(VISION_TROT_GAIT_SYNC_STD_FLAT), dtype=cur_air.dtype, device=cur_air.device)
    std_vec = torch.where(is_sd | is_su, torch.full_like(std_vec, float(VISION_TROT_GAIT_SYNC_STD_STAIRS)), std_vec)
    std_vec = torch.where(is_disc, torch.full_like(std_vec, float(VISION_TROT_GAIT_SYNC_STD_BOXES)), std_vec)

    scale = torch.ones_like(std_vec)
    scale = torch.where(is_sd, torch.full_like(scale, 1.20), scale)
    scale = torch.where(is_su, torch.full_like(scale, 0.50), scale)
    scale = torch.where(is_disc, torch.full_like(scale, 0.40), scale)
    scale = torch.where(env_is_stones_terrain(env) | _unobstructed_parkour_mask(env), torch.zeros_like(scale), scale)

    return compute_vision_trot_gait_sync(
        current_air_time=cur_air,
        current_contact_time=cur_con,
        cmd_speed=cmd_speed,
        upright_scale=upright_scale,
        active_scale=scale,
        std=std_vec,
        last_air_time=last_air,
        min_swing_s=VISION_TROT_MIN_SWING_S,
        full_swing_s=VISION_TROT_FULL_SWING_S,
        max_err_s=VISION_TROT_GAIT_SYNC_MAX_ERR_S,
    )


def vision_airborne_hop_penalty(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Soft anti-pronk guard: full on stairs_down (1.0x), light on stairs_up (0.25x), flight0-only (0.4x) on flat/boxes."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    foot_forces_norm = torch.linalg.vector_norm(forces, dim=-1).max(dim=1).values
    cmd_xy = tensor(env.command_manager.get_command(command_name))[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)

    is_sd = env_is_stairs_down(env)
    is_su = env_is_stairs_up(env)
    # On non-stair terrains only penalize full 4-foot flight0 so natural long-stride transitions never get choked
    flight0_only = ~(is_sd | is_su)
    scale = torch.full_like(cmd_speed, 0.40)
    scale = torch.where(is_sd, torch.ones_like(scale), scale)
    scale = torch.where(is_su, torch.full_like(scale, 0.25), scale)
    scale = torch.where(_unobstructed_parkour_mask(env), torch.zeros_like(scale), scale)

    return compute_vision_airborne_hop(
        foot_forces_norm=foot_forces_norm,
        active_scale=scale,
        cmd_speed=cmd_speed,
        flight0_only_mask=flight0_only,
    )


def vision_joint_excess_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Prevent low-rider crouching on flat/decks (0.42 rad deadband, 0.75 rad on stairs, 0 in climb/chasm/drop)."""
    robot = env.scene[asset_cfg.name]
    j_dev = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, asset_cfg.joint_ids]
    db = torch.full((env.num_envs,), float(VISION_JOINT_EXCESS_DEADBAND_FLAT_RAD), dtype=j_dev.dtype, device=j_dev.device)
    db = torch.where(
        env_is_stairs(env) | env_is_discrete(env) | env_is_slope(env) | env_is_stones_terrain(env),
        torch.full_like(db, float(VISION_JOINT_EXCESS_DEADBAND_STAIRS_RAD)),
        db,
    )
    excess = torch.clamp(torch.abs(j_dev) - db.unsqueeze(-1), min=0.0)
    pen = torch.sum(torch.square(excess), dim=1)
    return torch.where(_unobstructed_parkour_mask(env), torch.zeros_like(pen), pen)


def vision_joint_vel_excess_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Climb-zone-only anti-air-whip guard (>12 rad/s inside active climb zone; 0.0 on flat/stairs/gaps)."""
    active = is_active_climb_zone(env)
    if not bool(active.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    robot = env.scene[asset_cfg.name]
    dq = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    pen = compute_vision_joint_vel_excess_l2(dq, deadband_rad_s=VISION_JOINT_VEL_DEADBAND_CLIMB_RAD_S)
    return torch.where(active, pen, torch.zeros_like(pen))


def vision_climb_front_leg_sync_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Stop frantic alternating paw-scratching during vertical wall climbs; strictly 0 outside active climb zones."""
    active = is_active_climb_zone(env)
    if not bool(active.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    robot = env.scene[asset_cfg.name]
    root_z = tensor(robot.data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    dz = root_z - (origin_z + STANDING_HEIGHT_M)
    tc_q = tensor(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    return compute_vision_climb_leg_sync_l2(
        tc_q,
        active & (dz >= 0.04),
        deadband_rad=VISION_CLIMB_FRONT_SYNC_DEADBAND_RAD,
        rear_scale=VISION_CLIMB_REAR_SYNC_SCALE,
    )


def vision_pair_mean_posture_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Stride-invariant anti-bounding posture lock (0.0 on anti-phase diagonal trot; crushes symmetric rabbit-hopping)."""
    robot = env.scene[asset_cfg.name]
    tc_dev = (tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos))[:, asset_cfg.joint_ids]
    pen = compute_vision_pair_mean_posture_l2(tc_dev)

    scale = torch.ones_like(pen)
    scale = torch.where(env_is_discrete(env), torch.full_like(scale, 0.40), scale)
    exempt = _unobstructed_parkour_mask(env) | env_is_stairs(env) | env_is_stones_terrain(env)
    scale = torch.where(exempt, torch.zeros_like(scale), scale)
    return pen * scale


def vision_foot_impact_l2(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Soft-landing foot impact cap (>95 N flat/slope/summit, >135 N at 0.5x on stairs_down; 0 on climb/chasm/drop)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    f_norm = torch.linalg.vector_norm(tensor(sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :], dim=-1)
    is_sd = env_is_stairs_down(env)

    thresh = torch.full((env.num_envs,), float(VISION_FOOT_IMPACT_THRESHOLD_FLAT_N), dtype=f_norm.dtype, device=f_norm.device)
    thresh = torch.where(is_sd, torch.full_like(thresh, float(VISION_FOOT_IMPACT_THRESHOLD_STAIRS_N)), thresh)
    pen = compute_vision_foot_impact_l2(f_norm, thresh, scale_n=VISION_FOOT_IMPACT_SCALE_N)

    scale = torch.ones_like(pen)
    scale = torch.where(is_sd, torch.full_like(scale, 0.50), scale)
    exempt = _unobstructed_parkour_mask(env) | env_is_stairs_up(env) | env_is_discrete(env) | env_is_stones_terrain(env)
    scale = torch.where(exempt, torch.zeros_like(scale), scale)
    return pen * scale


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
    active = is_active_climb_zone(env) | is_drop_zone(env)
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
    # Upward velocity counts as forward progress ONLY during active wall climb or chasm leap (never flat/pit bobbing)
    in_climb = is_active_climb_zone(env)
    allow_vz = in_climb | is_near_chasm(env)
    flow = v_along + torch.where(allow_vz, 0.8 * vz, torch.zeros_like(vz))
    req = torch.clamp(cmd_vx * 0.45, min=0.22, max=0.45)
    # Normalized [0, 1] deficit with 1.8x boost in active climb zone kills wall-base freezing on 50-85 cm walls
    deficit = torch.clamp((req - flow) / req.clamp(min=1.0e-3), min=0.0, max=1.0)
    scale = torch.where(in_climb, torch.full_like(deficit, 1.8), torch.ones_like(deficit))
    return torch.where(locked & (cmd_vx > 0.20), deficit * scale, torch.zeros_like(deficit))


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
    "is_drop_zone",
    "is_near_chasm",
    "vision_airborne_hop_penalty",
    "vision_base_height_l2",
    "vision_body_roll_l2",
    "vision_climb_front_leg_sync_l2",
    "vision_climb_height_progress",
    "vision_climb_summit_success",
    "vision_feet_air_time",
    "vision_feet_edge_penalty",
    "vision_feet_stumble",
    "vision_foot_impact_l2",
    "vision_hip_pos_l2",
    "vision_joint_excess_l2",
    "vision_joint_vel_excess_l2",
    "vision_lateral_dodge_penalty",
    "vision_lin_vel_z_l2",
    "vision_on_summit_clean",
    "vision_orientation_l2",
    "vision_pair_mean_posture_l2",
    "vision_parkour_rebound_penalty",
    "vision_parkour_stall_penalty",
    "vision_track_lin_vel_xy",
    "vision_trot_gait_sync",
    "vision_undesired_contacts",
]
