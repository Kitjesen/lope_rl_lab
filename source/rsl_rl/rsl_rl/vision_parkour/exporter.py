"""Stateless ONNX / TorchScript deployment exporters for Lope Vision (Student & PIE-START E2E)."""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class _OnnxSingleStepGRU(nn.Module):
    """Exact 1-step PyTorch GRU unrolled into standard Linear/Sigmoid/Tanh ops.

    Avoids PyTorch dynamo ``_flat_weights`` warnings and ONNX/RKNN/TensorRT ``GRU`` operator
    gate-order / ``linear_before_reset`` incompatibilities while matching ``nn.GRU`` to ``< 1e-6``.
    """

    def __init__(self, gru: nn.GRU) -> None:
        super().__init__()
        if gru.num_layers != 1 or gru.bidirectional:
            raise ValueError("Stateless ONNX export supports 1-layer unidirectional nn.GRU only.")
        self.register_buffer("weight_ih", gru.weight_ih_l0.detach().clone())
        self.register_buffer("weight_hh", gru.weight_hh_l0.detach().clone())
        self.register_buffer("bias_ih", gru.bias_ih_l0.detach().clone())
        self.register_buffer("bias_hh", gru.bias_hh_l0.detach().clone())

    def forward(self, x: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev = h_in.squeeze(0)
        gi = F.linear(x, self.weight_ih, self.bias_ih)
        gh = F.linear(h_prev, self.weight_hh, self.bias_hh)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1.0 - z) * n + z * h_prev
        return h_new, h_new.unsqueeze(0)


def _export_stateless_onnx(
    module: nn.Module,
    num_policy_obs: int,
    image_shape: tuple[int, int],
    gru_hidden_dim: int,
    path: str,
    filename: str,
) -> str:
    import onnx

    os.makedirs(path, exist_ok=True)
    out_path = os.path.join(path, filename)
    module.eval().to("cpu")
    dummy_obs = torch.zeros(1, num_policy_obs, dtype=torch.float32)
    dummy_depth = torch.zeros(1, 1, image_shape[0], image_shape[1], dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, gru_hidden_dim, dtype=torch.float32)
    prog = torch.onnx.export(
        module,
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


def _export_stateless_jit(
    module: nn.Module,
    num_policy_obs: int,
    image_shape: tuple[int, int],
    gru_hidden_dim: int,
    path: str,
    filename: str,
) -> str:
    os.makedirs(path, exist_ok=True)
    out_path = os.path.join(path, filename)
    module.eval().to("cpu")
    dummy_obs = torch.zeros(1, num_policy_obs, dtype=torch.float32)
    dummy_depth = torch.zeros(1, 1, image_shape[0], image_shape[1], dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, gru_hidden_dim, dtype=torch.float32)
    traced = torch.jit.trace(module, (dummy_obs, dummy_depth, dummy_h))
    traced.save(out_path)
    return out_path


class OnnxVisionStudentExporter(nn.Module):
    """Export stateless Depth+GRU Student: ``(obs[1,450], depth[1,1,H,W], h_in[1,1,256]) -> (actions[1,12], h_out[1,1,256])``."""

    def __init__(self, policy) -> None:
        super().__init__()
        if getattr(policy, "depth_encoder", None) is None:
            raise ValueError("OnnxVisionStudentExporter requires policy.use_vision_student=True.")
        self.policy_obs_normalizer = copy.deepcopy(policy.policy_obs_normalizer)
        self.single_obs_normalizer = copy.deepcopy(policy.single_obs_normalizer)
        self.proprio_encoder = copy.deepcopy(policy.proprio_encoder)
        self.depth_cnn = copy.deepcopy(policy.depth_encoder.cnn)
        self.depth_gru = _OnnxSingleStepGRU(policy.depth_encoder.gru)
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
        gru_in = torch.cat([depth_feat, single_obs], dim=-1)
        h_t, h_out = self.depth_gru(gru_in, h_in)
        z_terrain = self.z_terrain_head(h_t)
        actor_out = self.actor(torch.cat([single_obs, z_priv, z_terrain], dim=-1))
        actions = actor_out[..., 0, :] if self.state_dependent_std else actor_out
        return actions, h_out

    def export(self, path: str, filename: str = "policy_vision.onnx") -> str:
        return _export_stateless_onnx(
            self,
            self.num_policy_obs,
            self.image_shape,
            self.gru_hidden_dim,
            path,
            filename,
        )

    def export_jit(self, path: str, filename: str = "policy_vision.pt") -> str:
        return _export_stateless_jit(
            self,
            self.num_policy_obs,
            self.image_shape,
            self.gru_hidden_dim,
            path,
            filename,
        )


class OnnxVisionE2EExporter(nn.Module):
    """Export stateless PIE-START E2E Vision Policy (drops train-only decoders, vae_logvar, and critic).

    Contract:
        ``(obs[1,450], depth[1,1,36,64], h_in[1,1,256]) -> (actions[1,12], h_out[1,1,256])``
    Uses deterministic ``z_impl = vae_mu(h_t)`` for zero-variance deployment inference.
    """

    def __init__(self, policy) -> None:
        super().__init__()
        enc = getattr(policy, "depth_encoder", None)
        if enc is None or not hasattr(enc, "vae_mu"):
            raise ValueError("OnnxVisionE2EExporter requires an ActorCriticVisionE2E policy.")
        self.policy_obs_normalizer = copy.deepcopy(policy.policy_obs_normalizer)
        self.single_obs_normalizer = copy.deepcopy(policy.single_obs_normalizer)
        self.proprio_encoder = copy.deepcopy(policy.proprio_encoder)
        self.depth_cnn = copy.deepcopy(enc.cnn)
        self.depth_gru = _OnnxSingleStepGRU(enc.gru)
        self.vel_head = copy.deepcopy(enc.vel_head)
        self.foot_clear_head = copy.deepcopy(enc.foot_clear_head)
        self.z_terrain_head = copy.deepcopy(enc.z_terrain_head)
        self.vae_mu = copy.deepcopy(enc.vae_mu)
        self.actor = copy.deepcopy(policy.actor)
        self.state_dependent_std = bool(policy.state_dependent_std)
        self.num_policy_obs = int(policy.num_policy_obs)
        self.num_single_obs = int(policy.num_single_obs)
        self.image_shape = tuple(enc.image_shape)
        self.gru_hidden_dim = int(enc.gru_hidden_dim)

    def forward(
        self,
        obs_history: torch.Tensor,
        depth: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single_obs = self.single_obs_normalizer(obs_history[:, -self.num_single_obs :])
        policy_obs = self.policy_obs_normalizer(obs_history)
        z_proprio, _ = self.proprio_encoder(policy_obs)
        depth_feat = self.depth_cnn(depth)
        gru_in = torch.cat([depth_feat, single_obs], dim=-1)
        h_t, h_out = self.depth_gru(gru_in, h_in)
        v_hat = self.vel_head(h_t)
        c_hat = self.foot_clear_head(h_t)
        z_terrain = self.z_terrain_head(h_t)
        z_impl = self.vae_mu(h_t)
        actor_in = torch.cat([single_obs, v_hat, c_hat, z_proprio, z_terrain, z_impl], dim=-1)
        actor_out = self.actor(actor_in)
        actions = actor_out[..., 0, :] if self.state_dependent_std else actor_out
        return actions, h_out

    def export(self, path: str, filename: str = "policy_vision_e2e.onnx") -> str:
        return _export_stateless_onnx(
            self,
            self.num_policy_obs,
            self.image_shape,
            self.gru_hidden_dim,
            path,
            filename,
        )

    def export_jit(self, path: str, filename: str = "policy_vision_e2e.pt") -> str:
        return _export_stateless_jit(
            self,
            self.num_policy_obs,
            self.image_shape,
            self.gru_hidden_dim,
            path,
            filename,
        )


__all__ = ["OnnxVisionE2EExporter", "OnnxVisionStudentExporter"]
