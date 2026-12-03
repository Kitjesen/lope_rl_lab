"""Factorized Vision Parkour Actor-Critic with privileged Teacher and Depth+GRU Student."""

from __future__ import annotations

from typing import Any, NoReturn

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.base.networks import EmpiricalNormalization
from rsl_rl.moe_cts.modules.actor_critic import StudentMoEEncoder, _make_latent_normalizer
from rsl_rl.moe_cts.modules.moe import MLP


class DepthConvBackbone(nn.Module):
    """Compact 4-stage strided Conv2D encoder for single-channel front depth images."""

    def __init__(
        self,
        image_shape: tuple[int, int] = (36, 64),
        feature_dim: int = 128,
        activation: str = "elu",
        use_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.feature_dim = int(feature_dim)
        self.use_layernorm = bool(use_layernorm)
        act_cls = nn.ELU if activation.lower() == "elu" else nn.ReLU
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            act_cls(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            act_cls(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            act_cls(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            act_cls(),
            nn.Flatten(start_dim=1),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.image_shape[0], self.image_shape[1])
            flat_dim = int(self.conv(dummy).shape[-1])
        proj_layers: list[nn.Module] = [nn.Linear(flat_dim, self.feature_dim)]
        if self.use_layernorm:
            proj_layers.append(nn.LayerNorm(self.feature_dim))
        proj_layers.append(act_cls())
        self.proj = nn.Sequential(*proj_layers)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        if depth.ndim != 4 or depth.shape[1] != 1:
            raise ValueError(f"Expected depth tensor (B, 1, H, W) or (B, H, W), got {tuple(depth.shape)}.")
        return self.proj(self.conv(depth))


class VisionDepthRecurrentEncoder(nn.Module):
    """DepthConvBackbone + GRU memory predicting terrain latent + auxiliary local height map."""

    def __init__(
        self,
        image_shape: tuple[int, int] = (36, 64),
        single_obs_dim: int = 45,
        depth_feature_dim: int = 128,
        gru_hidden_dim: int = 256,
        terrain_latent_dim: int = 64,
        height_recon_dim: int = 273,
        activation: str = "elu",
        norm_type: str = "l2norm",
    ) -> None:
        super().__init__()
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.single_obs_dim = int(single_obs_dim)
        self.depth_feature_dim = int(depth_feature_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.terrain_latent_dim = int(terrain_latent_dim)
        self.height_recon_dim = int(height_recon_dim)

        self.cnn = DepthConvBackbone(image_shape=self.image_shape, feature_dim=self.depth_feature_dim, activation=activation)
        self.gru = nn.GRU(
            input_size=self.depth_feature_dim + self.single_obs_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=False,
        )
        self.z_terrain_head = nn.Sequential(
            MLP(self.gru_hidden_dim, self.terrain_latent_dim, (128,), activation=activation),
            _make_latent_normalizer(norm_type),
        )
        self.height_recon_head = MLP(
            self.gru_hidden_dim,
            self.height_recon_dim,
            (256,),
            activation=activation,
        )

    def init_hidden(self, batch_size: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(1, int(batch_size), self.gru_hidden_dim, device=device, dtype=dtype)

    def step(
        self,
        depth: torch.Tensor,
        single_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward for rollout/inference: returns ``(z_terrain, height_recon, next_hidden)``."""
        batch_size = single_obs.shape[0]
        if hidden is None:
            hidden = self.init_hidden(batch_size, single_obs.device, single_obs.dtype)
        feat = self.cnn(depth)
        gru_in = torch.cat([feat, single_obs], dim=-1).unsqueeze(0)
        gru_out, next_hidden = self.gru(gru_in, hidden)
        h_out = gru_out.squeeze(0)
        z_terrain = self.z_terrain_head(h_out)
        height_recon = self.height_recon_head(h_out)
        return z_terrain, height_recon, next_hidden

    def forward_sequence(
        self,
        depth_seq: torch.Tensor,
        single_obs_seq: torch.Tensor,
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """BPTT sequence forward over ``(T, B, ...)`` chunks with exact hidden reset on episode ``dones``.

        ``dones_seq[t]`` marks terminal steps AT the end of step ``t``, so hidden state entering
        step ``t + 1`` is multiplied by ``(1 - dones_seq[t])``.
        """
        seq_len, batch_size = single_obs_seq.shape[0], single_obs_seq.shape[1]
        if depth_seq.ndim == 4:
            depth_flat = depth_seq.reshape(seq_len * batch_size, 1, depth_seq.shape[-2], depth_seq.shape[-1])
        elif depth_seq.ndim == 5:
            depth_flat = depth_seq.reshape(seq_len * batch_size, depth_seq.shape[2], depth_seq.shape[3], depth_seq.shape[4])
        else:
            raise ValueError(f"Expected depth_seq (T, B, [1], H, W), got {tuple(depth_seq.shape)}.")

        feat_seq = self.cnn(depth_flat).reshape(seq_len, batch_size, self.depth_feature_dim)
        gru_in_seq = torch.cat([feat_seq, single_obs_seq], dim=-1)

        if init_hidden is None:
            h = self.init_hidden(batch_size, single_obs_seq.device, single_obs_seq.dtype)
        else:
            h = init_hidden

        dones_mask = dones_seq.reshape(seq_len, batch_size).to(dtype=single_obs_seq.dtype)
        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            if t > 0:
                keep = (1.0 - dones_mask[t - 1]).view(1, batch_size, 1)
                h = h * keep
            out_t, h = self.gru(gru_in_seq[t : t + 1], h)
            outputs.append(out_t.squeeze(0))

        h_seq = torch.stack(outputs, dim=0)  # (T, B, H)
        flat_h = h_seq.reshape(seq_len * batch_size, self.gru_hidden_dim)
        z_terrain_seq = self.z_terrain_head(flat_h).reshape(seq_len, batch_size, self.terrain_latent_dim)
        height_recon_seq = self.height_recon_head(flat_h).reshape(seq_len, batch_size, self.height_recon_dim)
        return z_terrain_seq, height_recon_seq, h


class ActorCriticVisionParkour(nn.Module):
    """Factorized Actor-Critic separating proprioceptive dynamics from 3D terrain geometry.

    Stage 1 (Teacher PPO):
        z_priv    = proprio_encoder(policy_history_450)       [32-D, real-robot proprioception]
        z_terrain = terrain_encoder(height_scan_273)          [64-D, privileged 3D geometry]
        actions   = actor(cat[single_obs_45, z_priv, z_terrain])
        value     = critic(critic_361)

    Stage 2 (Depth+GRU Vision Student DAgger / Vision PPO):
        z_priv    = proprio_encoder(policy_history_450)       [reused from Stage 1]
        z_terrain = depth_encoder(depth_36x64, single_obs, h) [64-D, end-to-end depth + GRU]
        actions   = actor(cat[single_obs_45, z_priv, z_terrain])
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        proprio_encoder_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 256),
        terrain_encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        expert_num: int = 8,
        proprio_latent_dim: int = 32,
        terrain_latent_dim: int = 64,
        activation: str = "elu",
        norm_type: str = "l2norm",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        use_vision_student: bool = False,
        depth_shape: tuple[int, int] = (36, 64),
        depth_feature_dim: int = 128,
        gru_hidden_dim: int = 256,
        height_recon_dim: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected ActorCriticVisionParkour arguments: {sorted(kwargs)}")
        required = {"policy", "single_obs", "height_scan", "critic"}
        missing = required.difference(obs.keys())
        if missing:
            raise ValueError(f"ActorCriticVisionParkour missing required obs groups: {sorted(missing)}")

        self.num_actions = int(num_actions)
        self.obs_groups = obs_groups
        self.num_policy_obs = int(obs["policy"].shape[-1])
        self.num_single_obs = int(obs["single_obs"].shape[-1])
        self.num_height_scan = int(obs["height_scan"].shape[-1])
        self.num_critic_obs = int(obs["critic"].shape[-1])
        self.proprio_latent_dim = int(proprio_latent_dim)
        self.terrain_latent_dim = int(terrain_latent_dim)
        self.use_vision_student = bool(use_vision_student)
        self.state_dependent_std = bool(state_dependent_std)
        self.noise_std_type = str(noise_std_type)

        self.proprio_encoder = StudentMoEEncoder(
            expert_num=expert_num,
            input_dim=self.num_policy_obs,
            hidden_dims=proprio_encoder_hidden_dims,
            output_dim=self.proprio_latent_dim,
            activation=activation,
            norm_type=norm_type,
        )
        self.terrain_encoder = nn.Sequential(
            MLP(self.num_height_scan, self.terrain_latent_dim, terrain_encoder_hidden_dims, activation=activation),
            _make_latent_normalizer(norm_type),
        )

        actor_in_dim = self.num_single_obs + self.proprio_latent_dim + self.terrain_latent_dim
        actor_out_dim: int | list[int] = [2, self.num_actions] if self.state_dependent_std else self.num_actions
        self.actor = MLP(actor_in_dim, actor_out_dim, actor_hidden_dims, activation=activation)
        self.critic = MLP(self.num_critic_obs, 1, critic_hidden_dims, activation=activation)

        self.depth_encoder: VisionDepthRecurrentEncoder | None = None
        if self.use_vision_student:
            if "depth" not in obs.keys():
                raise ValueError("ActorCriticVisionParkour with use_vision_student=True requires 'depth' in obs.")
            recon_dim = self.num_height_scan if height_recon_dim is None else int(height_recon_dim)
            inferred_shape = (int(obs["depth"].shape[-2]), int(obs["depth"].shape[-1]))
            if tuple(depth_shape) != inferred_shape:
                raise ValueError(f"depth_shape {tuple(depth_shape)} != obs['depth'] spatial shape {inferred_shape}.")
            self.depth_encoder = VisionDepthRecurrentEncoder(
                image_shape=inferred_shape,
                single_obs_dim=self.num_single_obs,
                depth_feature_dim=depth_feature_dim,
                gru_hidden_dim=gru_hidden_dim,
                terrain_latent_dim=self.terrain_latent_dim,
                height_recon_dim=recon_dim,
                activation=activation,
                norm_type=norm_type,
            )

        self.actor_obs_normalization = bool(actor_obs_normalization)
        self.critic_obs_normalization = bool(critic_obs_normalization)
        self.policy_obs_normalizer: nn.Module = (
            EmpiricalNormalization(self.num_policy_obs) if self.actor_obs_normalization else nn.Identity()
        )
        self.single_obs_normalizer: nn.Module = (
            EmpiricalNormalization(self.num_single_obs) if self.actor_obs_normalization else nn.Identity()
        )
        self.critic_obs_normalizer: nn.Module = (
            EmpiricalNormalization(self.num_critic_obs) if self.critic_obs_normalization else nn.Identity()
        )

        if self.state_dependent_std:
            output_layer = self.actor.network[-2]
            if not isinstance(output_layer, nn.Linear):
                raise TypeError("State-dependent std requires a linear actor output layer.")
            nn.init.zeros_(output_layer.weight[self.num_actions :])
            if self.noise_std_type == "scalar":
                nn.init.constant_(output_layer.bias[self.num_actions :], init_noise_std)
            elif self.noise_std_type == "log":
                nn.init.constant_(output_layer.bias[self.num_actions :], torch.log(torch.tensor(init_noise_std + 1e-7)))
            else:
                raise ValueError(f"Unsupported noise_std_type {self.noise_std_type!r}.")
        elif self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(self.num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.num_actions)))
        else:
            raise ValueError(f"Unsupported noise_std_type {self.noise_std_type!r}.")

        self.distribution: Normal | None = None
        self._last_gating_weights: torch.Tensor | None = None
        self._student_hidden: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    def forward(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("Use act(), act_teacher(), act_student(), act_inference(), or evaluate().")

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if self._student_hidden is None:
            return
        if dones is None:
            self._student_hidden.zero_()
            return
        done_mask = dones.reshape(-1).bool()
        if done_mask.shape[0] != self._student_hidden.shape[1]:
            self._student_hidden = None
            return
        if bool(done_mask.any()):
            self._student_hidden[:, done_mask, :] = 0.0

    def get_student_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        if self.depth_encoder is None:
            raise RuntimeError("Student hidden state requested without depth_encoder.")
        if self._student_hidden is None or self._student_hidden.shape[1] != batch_size:
            self._student_hidden = self.depth_encoder.init_hidden(batch_size, device=device)
        return self._student_hidden

    @property
    def action_mean(self) -> torch.Tensor:
        return self._distribution().mean

    @property
    def action_std(self) -> torch.Tensor:
        return self._distribution().stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self._distribution().entropy().sum(dim=-1)

    def _distribution(self) -> Normal:
        if self.distribution is None:
            raise RuntimeError("Action distribution not initialized; call act() first.")
        return self.distribution

    def _update_distribution(self, actor_in: torch.Tensor) -> None:
        if self.state_dependent_std:
            out = self.actor(actor_in)
            if self.noise_std_type == "scalar":
                mean, std = torch.unbind(out, dim=-2)
            else:
                mean, log_std = torch.unbind(out, dim=-2)
                std = torch.exp(log_std)
        else:
            mean = self.actor(actor_in)
            if self.noise_std_type == "scalar":
                std = self.std.clamp(min=1e-4).expand_as(mean)
            else:
                std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def encode_proprio(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single_obs = self.single_obs_normalizer(obs["single_obs"])
        policy_obs = self.policy_obs_normalizer(obs["policy"])
        z_priv, gating_weights = self.proprio_encoder(policy_obs)
        self._last_gating_weights = gating_weights
        return single_obs, z_priv, gating_weights

    def act_teacher_mean(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic teacher action mean + ``(z_terrain, z_priv)``."""
        single_obs, z_priv, _ = self.encode_proprio(obs)
        z_terrain = self.terrain_encoder(obs["height_scan"])
        actor_in = torch.cat([single_obs, z_priv, z_terrain], dim=-1)
        out = self.actor(actor_in)
        mean = out[..., 0, :] if self.state_dependent_std else out
        return mean, z_terrain, z_priv

    def act_teacher(self, obs: TensorDict) -> torch.Tensor:
        single_obs, z_priv, _ = self.encode_proprio(obs)
        z_terrain = self.terrain_encoder(obs["height_scan"])
        self._update_distribution(torch.cat([single_obs, z_priv, z_terrain], dim=-1))
        return self._distribution().sample()

    def act_student_step(
        self,
        obs: TensorDict,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stateful single-step Depth+GRU student action, updating internal hidden state."""
        if self.depth_encoder is None:
            raise RuntimeError("act_student_step requires use_vision_student=True.")
        single_obs, z_priv, _ = self.encode_proprio(obs)
        hidden = self.get_student_hidden(single_obs.shape[0], single_obs.device)
        z_terrain, height_recon, next_hidden = self.depth_encoder.step(obs["depth"], single_obs, hidden)
        self._student_hidden = next_hidden.detach()
        actor_in = torch.cat([single_obs, z_priv, z_terrain], dim=-1)
        self._update_distribution(actor_in)
        action = self.action_mean if deterministic else self._distribution().sample()
        return action, z_terrain, height_recon

    def act(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        if self.use_vision_student:
            action, _, _ = self.act_student_step(obs, deterministic=False)
            return action
        return self.act_teacher(obs)

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        if self.use_vision_student:
            action, _, _ = self.act_student_step(obs, deterministic=True)
            return action
        mean, _, _ = self.act_teacher_mean(obs)
        return mean

    def evaluate(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        critic_obs = self.critic_obs_normalizer(obs["critic"])
        return self.critic(critic_obs)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self._distribution().log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            self.policy_obs_normalizer.update(obs["policy"])  # type: ignore[attr-defined]
            self.single_obs_normalizer.update(obs["single_obs"])  # type: ignore[attr-defined]
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(obs["critic"])  # type: ignore[attr-defined]

    def load_teacher_weights(self, teacher_state_dict: dict[str, torch.Tensor]) -> None:
        """Load Stage 1 Teacher parameters into a Stage 2 Vision Student (leaving depth_encoder fresh)."""
        current = self.state_dict()
        loaded = 0
        for key, value in teacher_state_dict.items():
            if key.startswith("depth_encoder."):
                continue
            if key not in current:
                raise KeyError(f"Unexpected teacher parameter {key!r} not in student model.")
            if current[key].shape != value.shape:
                raise ValueError(
                    f"Shape mismatch loading teacher key {key!r}: {tuple(value.shape)} != {tuple(current[key].shape)}"
                )
            current[key].copy_(value)
            loaded += 1
        if loaded == 0:
            raise RuntimeError("No teacher weights were loaded.")


__all__ = [
    "ActorCriticVisionParkour",
    "DepthConvBackbone",
    "VisionDepthRecurrentEncoder",
]
