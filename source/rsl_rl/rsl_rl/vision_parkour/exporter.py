"""Stateless ONNX / TorchScript deployment exporters for Lope Vision Parkour (DepthCNN + GRU Student)."""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn


class OnnxVisionStudentExporter(nn.Module):
    """Export stateless Depth+GRU Student inference: ``(obs_history[1,450], depth[1,1,H,W], h_in[1,1,256]) -> (actions[1,12], h_out[1,1,256])``."""

    def __init__(self, policy) -> None:
        super().__init__()
        if getattr(policy, "depth_encoder", None) is None:
            raise ValueError("OnnxVisionStudentExporter requires policy.use_vision_student=True.")
        self.policy_obs_normalizer = copy.deepcopy(policy.policy_obs_normalizer)
        self.single_obs_normalizer = copy.deepcopy(policy.single_obs_normalizer)
        self.proprio_encoder = copy.deepcopy(policy.proprio_encoder)
        self.depth_cnn = copy.deepcopy(policy.depth_encoder.cnn)
        self.depth_gru = copy.deepcopy(policy.depth_encoder.gru)
        self.z_terrain_head = copy.deepcopy(policy.depth_encoder.z_terrain_head)
        self.actor = copy.deepcopy(policy.actor)
        self.state_dependent_std = bool(policy.state_dependent_std)
        self.num_policy_obs = int(policy.num_policy_obs)
        self.num_single_obs = int(policy.num_single_obs)
        self.image_shape = tuple(policy.depth_encoder.image_shape)
        self.gru_hidden_dim = int(policy.depth_encoder.gru_hidden_dim)

    def forward(
        self,
        obs_history: torch.Tensor,
        depth: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Frame-major current-last layout: current single_obs is the trailing slice of obs_history
        single_obs = self.single_obs_normalizer(obs_history[:, -self.num_single_obs :])
        policy_obs = self.policy_obs_normalizer(obs_history)
        z_priv, _ = self.proprio_encoder(policy_obs)
        depth_feat = self.depth_cnn(depth)
        gru_in = torch.cat([depth_feat, single_obs], dim=-1).unsqueeze(0)
        gru_out, h_out = self.depth_gru(gru_in, h_in)
        z_terrain = self.z_terrain_head(gru_out.squeeze(0))
        actor_out = self.actor(torch.cat([single_obs, z_priv, z_terrain], dim=-1))
        actions = actor_out[..., 0, :] if self.state_dependent_std else actor_out
        return actions, h_out

    def export(self, path: str, filename: str = "policy_vision.onnx") -> str:
        import onnx

        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, filename)
        self.eval().to("cpu")
        dummy_obs = torch.zeros(1, self.num_policy_obs, dtype=torch.float32)
        dummy_depth = torch.zeros(1, 1, self.image_shape[0], self.image_shape[1], dtype=torch.float32)
        dummy_h = torch.zeros(1, 1, self.gru_hidden_dim, dtype=torch.float32)
        prog = torch.onnx.export(
            self,
            (dummy_obs, dummy_depth, dummy_h),
            f=None,
            dynamo=True,
            export_params=True,
            external_data=False,
            opset_version=18,
            input_names=["obs", "depth", "h_in"],
            output_names=["actions", "h_out"],
        )
        if prog is None:
            raise RuntimeError("ONNX export did not produce an ONNXProgram.")
        prog.model.ir_version = 9
        onnx.checker.check_model(prog.model_proto)
        prog.save(out_path, external_data=False)
        data_file = f"{out_path}.data"
        if os.path.isfile(data_file):
            os.remove(data_file)
        return out_path


__all__ = ["OnnxVisionStudentExporter"]
