"""Climb-specific privileged 275-D critic frame resolving 10-132 cm walls without 82 cm saturation."""
from __future__ import annotations

import torch
from go2_rl_lab.tasks.mixed.mdp.observations import foot_contact_force_norm
from go2_rl_lab.utils.height_scan import ray_caster_height_scan
from isaaclab.managers import SceneEntityCfg

from lope_rl_lab.assets.lope_cfg import FOOT_BODIES, JOINT_NAMES
from lope_rl_lab.tasks.climb.config import CLIMB_CRITIC_HEIGHT_CLAMP
from lope_rl_lab.tasks.locomotion.config import CRITIC_DIM
from lope_rl_lab.tasks.locomotion.mdp.observations import _command, _joint_ids, foot_indices


def clamp_climb_height_scan(
    raw_scan: torch.Tensor,
    clamp_range: tuple[float, float] = CLIMB_CRITIC_HEIGHT_CLAMP,
    scale: float = 2.5,
) -> torch.Tensor:
    """Scale ray-caster height scan with wider lower bound (-1.5 -> 132 cm) while staying bit-exact <= 82 cm."""
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    return raw_scan.clamp(lo, hi) * float(scale)


def climb_critic_frame(env) -> torch.Tensor:
    """275-D privileged Critic observation identical to locomotion <= 82 cm, resolving tall 82-132 cm walls."""
    robot = env.scene["robot"]
    ids = _joint_ids(env)
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "_lope_foot_order"):
        env._lope_foot_order = foot_indices(sensor.body_names)
        if [sensor.body_names[index] for index in env._lope_foot_order] != list(FOOT_BODIES):
            raise RuntimeError("Foot contact order must be FR, FL, RR, RL")
    raw_height = ray_caster_height_scan(env, SceneEntityCfg("height_scanner"), offset=0.5)
    height = clamp_climb_height_scan(raw_height, clamp_range=CLIMB_CRITIC_HEIGHT_CLAMP, scale=2.5)
    sensor_cfg = SceneEntityCfg("contact_forces")
    sensor_cfg.body_ids = list(env._lope_foot_order)
    foot_force = foot_contact_force_norm(env, sensor_cfg) * 1e-3
    proprioception = torch.cat(
        (
            robot.data.root_lin_vel_b.torch * robot.data.root_lin_vel_b.torch.new_tensor((0.5, 1.0, 1.0)),
            robot.data.root_ang_vel_b.torch * 0.25,
            robot.data.projected_gravity_b.torch,
            _command(env) * _command(env).new_tensor((0.5, 1.0, 1.0)),
            (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, ids],
            (robot.data.joint_vel.torch - robot.data.default_joint_vel.torch)[:, ids] * 0.05,
            env.action_manager.action,
            robot.data.joint_acc.torch[:, ids] * 1e-4,
            robot.actuators.applied_effort.torch[:, ids] * 0.01,
            foot_force,
        ),
        dim=-1,
    ).clamp(-100, 100)
    result = torch.cat((proprioception, height), dim=-1)
    if result.shape != (env.num_envs, CRITIC_DIM):
        raise RuntimeError(f"Expected Lope climb critic observations [N,{CRITIC_DIM}], got {tuple(result.shape)}")
    if list(JOINT_NAMES) != [robot.joint_names[index] for index in ids]:
        raise RuntimeError("Climb critic joint order left the canonical 12-DoF list")
    return result


__all__ = ["clamp_climb_height_scan", "climb_critic_frame"]
