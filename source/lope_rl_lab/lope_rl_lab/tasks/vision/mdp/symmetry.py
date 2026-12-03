"""Exact sagittal left-right symmetry for Lope Vision (proprio + 273-D height scan + depth flip + foot clearance)."""
from __future__ import annotations

import torch
from tensordict import TensorDict

from lope_rl_lab.assets.lope_cfg import FOOT_PERM, JOINT_NAMES, JOINT_PERM, JOINT_SIGN, STANDING_POSE
from lope_rl_lab.tasks.vision.config import (
    VISION_CRITIC_DIM,
    VISION_CRITIC_PROPRIO_DIM,
    VISION_FOOT_CLEARANCE_DIM,
    VISION_FRAME_DIM,
    VISION_HEIGHT_RAYS,
    VISION_HISTORY_LENGTH,
    VISION_POLICY_DIM,
)
from lope_rl_lab.utils.symmetry import mirror_joints, reflected_ray_indices


def _as_tensor(value) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else value.torch


class LopeVisionSymmetry:
    """Mirror Lope observations (including 273-D height scan, front depth image & 4-D foot clearance) and 12-DoF actions."""

    def __init__(self, env=None, height_perm: list[int] | None = None) -> None:
        if height_perm is not None:
            self.height_perm = list(height_perm)
            return
        if env is None:
            raise ValueError("LopeVisionSymmetry requires either env or explicit height_perm.")
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        defaults = _as_tensor(robot.data.default_joint_pos)[0]
        pose = [float(defaults[robot.joint_names.index(name)]) for name in JOINT_NAMES]
        expected = [STANDING_POSE[name] for name in JOINT_NAMES]
        if not torch.allclose(torch.tensor(mirror_joints(pose)), torch.tensor(expected), atol=1e-6, rtol=0.0):
            raise ValueError("Lope vision symmetry must fix the standing pose")
        sensor = base.scene["height_scanner"]
        starts = _as_tensor(sensor.ray_starts)
        if starts.ndim == 3:
            starts = starts[0]
        if len(starts) != VISION_HEIGHT_RAYS:
            raise ValueError(f"Expected {VISION_HEIGHT_RAYS} vision height_scanner rays, got {len(starts)}")
        points = [tuple(float(p) for p in row) for row in starts.detach().cpu().tolist()]
        self.height_perm = reflected_ray_indices(points)

    @staticmethod
    def mirror_actions(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 12:
            raise ValueError(f"Expected 12-DoF Lope actions, got {value.shape[-1]}")
        order = torch.tensor(JOINT_PERM, device=value.device)
        return value.index_select(-1, order) * value.new_tensor(JOINT_SIGN)

    @staticmethod
    def permute_actions(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 12:
            raise ValueError(f"Expected 12-DoF action stds, got {value.shape[-1]}")
        return value.index_select(-1, torch.tensor(JOINT_PERM, device=value.device))

    @staticmethod
    def mirror_foot_clearance(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != VISION_FOOT_CLEARANCE_DIM:
            raise ValueError(f"Expected {VISION_FOOT_CLEARANCE_DIM}-D foot_clearance, got {value.shape[-1]}")
        feet = torch.tensor(FOOT_PERM, device=value.device)
        return value.index_select(-1, feet)

    def mirror_frame(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != VISION_FRAME_DIM:
            raise ValueError(f"Expected {VISION_FRAME_DIM}-D Lope frame, got {value.shape[-1]}")
        return torch.cat(
            (
                value[..., 0:3] * value.new_tensor([-1.0, 1.0, -1.0]),
                value[..., 3:6] * value.new_tensor([1.0, -1.0, 1.0]),
                value[..., 6:9] * value.new_tensor([1.0, -1.0, -1.0]),
                self.mirror_actions(value[..., 9:21]),
                self.mirror_actions(value[..., 21:33]),
                self.mirror_actions(value[..., 33:45]),
            ),
            dim=-1,
        )

    def mirror_height_scan(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != VISION_HEIGHT_RAYS:
            raise ValueError(f"Expected {VISION_HEIGHT_RAYS}-D height scan, got {value.shape[-1]}")
        perm = torch.tensor(self.height_perm, device=value.device)
        return value.index_select(-1, perm)

    def mirror_critic(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != VISION_CRITIC_DIM:
            raise ValueError(f"Expected {VISION_CRITIC_DIM}-D vision critic, got {value.shape[-1]}")
        feet = torch.tensor(FOOT_PERM, device=value.device)
        foot_start = VISION_CRITIC_PROPRIO_DIM - 16
        foot_groups = tuple(
            value[..., foot_start + 4 * g : foot_start + 4 * (g + 1)].index_select(-1, feet) for g in range(4)
        )
        return torch.cat(
            (
                value[..., 0:3] * value.new_tensor([1.0, -1.0, 1.0]),
                value[..., 3:6] * value.new_tensor([-1.0, 1.0, -1.0]),
                value[..., 6:9] * value.new_tensor([1.0, -1.0, 1.0]),
                value[..., 9:12] * value.new_tensor([1.0, -1.0, -1.0]),
                self.mirror_actions(value[..., 12:24]),
                self.mirror_actions(value[..., 24:36]),
                self.mirror_actions(value[..., 36:48]),
                self.mirror_actions(value[..., 48:60]),
                self.mirror_actions(value[..., 60:72]),
                *foot_groups,
                self.mirror_height_scan(value[..., VISION_CRITIC_PROPRIO_DIM:]),
            ),
            dim=-1,
        )

    @staticmethod
    def mirror_depth(value: torch.Tensor) -> torch.Tensor:
        """Exact left-right reflection of front-facing pinhole depth image (flips width axis -1)."""
        return value.flip(-1)

    def mirror_obs(self, obs: TensorDict) -> TensorDict:
        out = obs.clone()
        for key, val in obs.items():
            if key == "policy":
                if val.shape[-1] != VISION_POLICY_DIM:
                    raise ValueError(f"Expected {VISION_POLICY_DIM}-D policy history, got {val.shape[-1]}")
                frames = val.reshape(*val.shape[:-1], VISION_HISTORY_LENGTH, VISION_FRAME_DIM)
                out[key] = self.mirror_frame(frames).reshape_as(val)
            elif key == "single_obs":
                out[key] = self.mirror_frame(val)
            elif key == "height_scan":
                out[key] = self.mirror_height_scan(val)
            elif key == "critic":
                out[key] = self.mirror_critic(val)
            elif key == "depth":
                out[key] = self.mirror_depth(val)
            elif key == "foot_clearance":
                out[key] = self.mirror_foot_clearance(val)
            else:
                raise ValueError(f"Unknown Lope vision observation group: {key!r}")
        return out

    def mirror_obs_sequence(self, obs_seq: TensorDict) -> TensorDict:
        """Mirror a ``(T, B, ...)`` sequence TensorDict cleanly."""
        return self.mirror_obs(obs_seq)

    def augment_flat_batch(self, obs: TensorDict, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor]:
        return torch.cat([obs, self.mirror_obs(obs)], dim=0), torch.cat([actions, self.mirror_actions(actions)], dim=0)


__all__ = ["LopeVisionSymmetry"]
