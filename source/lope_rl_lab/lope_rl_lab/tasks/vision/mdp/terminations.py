"""Termination terms for Lope Vision All-Terrain & Parkour."""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.tasks.locomotion.mdp.observations import tensor
from lope_rl_lab.tasks.vision.config import VISION_BASE_ILLEGAL_CONTACT_N, VISION_PIT_FALL_DEPTH_M


def vision_pit_fall(env, depth_threshold: float = VISION_PIT_FALL_DEPTH_M) -> torch.Tensor:
    """Terminate immediately when the robot drops into a gap or stepping-stone chasm."""
    from lope_rl_lab.tasks.vision.mdp.rewards import env_is_pit_terrain

    is_pit = env_is_pit_terrain(env)
    root_z = tensor(env.scene["robot"].data.root_pos_w)[:, 2]
    origin_z = env.scene.env_origins[:, 2]
    return is_pit & (root_z < origin_z - float(depth_threshold))


def vision_non_climb_base_contact(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = VISION_BASE_ILLEGAL_CONTACT_N,
) -> torch.Tensor:
    """Terminate on hard base_link impact EXCEPT on high-platform climb & discrete_boxes tiles."""
    from lope_rl_lab.tasks.vision.mdp.rewards import env_is_climb_terrain, env_is_discrete

    is_exempt = env_is_climb_terrain(env) | env_is_discrete(env)
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = tensor(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    contact = torch.any(torch.max(torch.norm(forces, dim=-1), dim=1)[0] > float(threshold), dim=1)
    return contact & (~is_exempt)


__all__ = ["vision_non_climb_base_contact", "vision_pit_fall"]
