"""Lope locomotion helpers that the pinned Go2 module does not provide."""
import torch

from lope_rl_lab.tasks.locomotion.mdp.observations import tensor


def feet_air_time(env, command_name, threshold, sensor_cfg):
    """Lope step air-time reward, reading Lab 3 tensors explicitly."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first = sensor.compute_first_contact(env.step_dt)
    first = tensor(first)[:, sensor_cfg.body_ids]
    last_air_time = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first, dim=1)
    command = tensor(env.command_manager.get_command(command_name))
    reward = reward * (torch.linalg.vector_norm(command, dim=1) > 0.1)
    gravity = tensor(env.scene["robot"].data.projected_gravity_b)
    return reward * torch.clamp(-gravity[:, 2], 0, 0.7) / 0.7


def feet_slide(env, sensor_cfg, asset_cfg, threshold=1.0):
    """Penalize horizontal foot slip while the foot is in ground contact."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).max(dim=1)[0] > threshold
    foot_vel_xy = tensor(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    return torch.sum(foot_vel_xy.norm(dim=-1) * in_contact.to(foot_vel_xy.dtype), dim=1)


def feet_stumble(env, sensor_cfg, force_ratio=4.0, min_xy_force=5.0):
    """Penalize feet striking vertical stair risers (|F_xy| > ratio * |F_z| and > min_xy_force)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    f_xy = torch.linalg.norm(forces[..., :2], dim=-1).max(dim=1)[0]
    f_z = torch.abs(forces[..., 2]).max(dim=1)[0]
    stumble = (f_xy > force_ratio * f_z) & (f_xy > min_xy_force)
    return torch.sum(stumble.to(f_xy.dtype), dim=1)


def terrain_out_of_bounds(env, distance_buffer=3.0):
    generator = env.scene.terrain.cfg.terrain_generator
    position = tensor(env.scene["robot"].data.root_pos_w)[:, :2]
    extent = torch.tensor(
        [generator.num_rows * generator.size[0], generator.num_cols * generator.size[1]],
        device=env.device,
    ) / 2 + generator.border_width - distance_buffer
    return (position.abs() > extent).any(1)


def terrain_tile_exit(env):
    """End the episode at the assigned tile edge so the grade stays on one terrain."""
    size = torch.tensor(env.scene.terrain.cfg.terrain_generator.size, device=env.device)
    offset = tensor(env.scene["robot"].data.root_pos_w)[:, :2] - env.scene.env_origins[:, :2]
    return (offset.abs() > size / 2).any(1)
