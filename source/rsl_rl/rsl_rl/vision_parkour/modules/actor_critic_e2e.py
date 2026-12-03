"""Single-stage PIE-START Asymmetric Depth+GRU Actor-Critic with Implicit-Explicit estimation."""

from __future__ import annotations

from typing import Any, NoReturn

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.base.networks import EmpiricalNormalization
from rsl_rl.moe_cts.modules.actor_critic import StudentMoEEncoder, _make_latent_normalizer
from rsl_rl.moe_cts.modules.moe import MLP

from .actor_critic import DepthConvBackbone


class DepthIMEXEncoder(nn.Module):
    """Visual-Temporal Implicit-Explicit (PIE-START) estimator over front D435i depth + proprioception.

    Architecture (all deployable heads run on ``h_t``; decoders are training-only):
        - ``cnn``: 4-stage strided Conv2D (1->32->64->64->64) -> Linear(768, 128) -> LayerNorm(128) -> ELU
        - ``gru``: 1-layer GRU(128 + 45 = 173, 256) with strict episode ``dones`` reset
        - Explicit heads:
            * ``vel_head``: MLP(256 -> 64 -> 3) -> ``v_hat``
            * ``foot_clear_head``: MLP(256 -> 64 -> 4) -> ``c_hat``
            * ``z_terrain_head``: MLP(256 -> 128 -> 64) + L2Norm -> ``z_terrain`` (bottleneck)
            * ``height_decoder`` *(train-only)*: MLP(64 -> 256 -> 273) on ``z_terrain`` -> ``h_map_hat``
        - Implicit beta-VAE head:
            * ``vae_mu`` / ``vae_logvar``: Linear(256, 16) (logvar clamped ``[-6.0, 2.0]``)
            * ``next_obs_decoder`` *(train-only)*: MLP(16 + 3 + 45 + 12 = 76 -> 128 -> 45) -> ``o_next_hat``
    """

    def __init__(
        self,
        image_shape: tuple[int, int] = (36, 64),
        single_obs_dim: int = 45,
        num_actions: int = 12,
        depth_feature_dim: int = 128,
        gru_hidden_dim: int = 256,
        explicit_vel_dim: int = 3,
        foot_clearance_dim: int = 4,
        terrain_latent_dim: int = 64,
        implicit_latent_dim: int = 16,
        height_recon_dim: int = 273,
        activation: str = "elu",
        norm_type: str = "l2norm",
        vae_logvar_clamp: tuple[float, float] = (-6.0, 2.0),
        vae_init_logvar: float = -2.0,
    ) -> None:
        super().__init__()
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.single_obs_dim = int(single_obs_dim)
        self.num_actions = int(num_actions)
        self.depth_feature_dim = int(depth_feature_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.explicit_vel_dim = int(explicit_vel_dim)
        self.foot_clearance_dim = int(foot_clearance_dim)
        self.terrain_latent_dim = int(terrain_latent_dim)
        self.implicit_latent_dim = int(implicit_latent_dim)
        self.height_recon_dim = int(height_recon_dim)
        self.vae_logvar_min = float(vae_logvar_clamp[0])
        self.vae_logvar_max = float(vae_logvar_clamp[1])

        self.cnn = DepthConvBackbone(
            image_shape=self.image_shape,
            feature_dim=self.depth_feature_dim,
            activation=activation,
            use_layernorm=True,
        )
        self.gru = nn.GRU(
            input_size=self.depth_feature_dim + self.single_obs_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=False,
        )

        # Explicit estimation heads
        self.vel_head = MLP(self.gru_hidden_dim, self.explicit_vel_dim, (64,), activation=activation)
        self.foot_clear_head = MLP(self.gru_hidden_dim, self.foot_clearance_dim, (64,), activation=activation)
        self.z_terrain_head = nn.Sequential(
            MLP(self.gru_hidden_dim, self.terrain_latent_dim, (128,), activation=activation),
            _make_latent_normalizer(norm_type),
        )
        # Bottleneck decoder strictly consumes z_terrain (forces z_terrain to encode blind under-body + forward geometry)
        self.height_decoder = MLP(
            self.terrain_latent_dim,
            self.height_recon_dim,
            (256,),
            activation=activation,
        )

        # Implicit beta-VAE head + successor-state dynamics decoder (train-only)
        self.vae_mu = nn.Linear(self.gru_hidden_dim, self.implicit_latent_dim)
        self.vae_logvar = nn.Linear(self.gru_hidden_dim, self.implicit_latent_dim)
        nn.init.constant_(self.vae_logvar.bias, float(vae_init_logvar))
        next_obs_in_dim = (
            self.implicit_latent_dim + self.explicit_vel_dim + self.single_obs_dim + self.num_actions
        )
        self.next_obs_decoder = MLP(next_obs_in_dim, self.single_obs_dim, (128,), activation=activation)

    def init_hidden(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros(1, int(batch_size), self.gru_hidden_dim, device=device, dtype=dtype)

    def _decode_heads(
        self,
        h_flat: torch.Tensor,
        *,
        sample_latent: bool,
        vae_eps: torch.Tensor | None = None,
        decode_height: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        v_hat = self.vel_head(h_flat)
        c_hat = self.foot_clear_head(h_flat)
        z_terrain = self.z_terrain_head(h_flat)
        h_map_hat = self.height_decoder(z_terrain) if decode_height else None
        mu = self.vae_mu(h_flat)
        logvar = self.vae_logvar(h_flat).clamp(self.vae_logvar_min, self.vae_logvar_max)
        if sample_latent:
            eps = torch.randn_like(mu) if vae_eps is None else vae_eps
            z_impl = mu + torch.exp(0.5 * logvar) * eps
        else:
            eps = torch.zeros_like(mu)
            z_impl = mu
        return v_hat, c_hat, z_terrain, h_map_hat, z_impl, mu, logvar, eps

    def step_gru_only(
        self,
        depth: torch.Tensor,
        single_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance only CNN + GRU hidden state (lightweight shadow mirror tracking during rollout)."""
        batch_size = single_obs.shape[0]
        if hidden is None:
            hidden = self.init_hidden(batch_size, single_obs.device, single_obs.dtype)
        feat = self.cnn(depth)
        gru_in = torch.cat([feat, single_obs], dim=-1).unsqueeze(0)
        _, next_hidden = self.gru(gru_in, hidden)
        return next_hidden

    def step(
        self,
        depth: torch.Tensor,
        single_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        *,
        sample_latent: bool = False,
        vae_eps: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single-step forward for rollout/inference.

        Returns ``(v_hat, c_hat, z_terrain, z_impl, vae_mu, vae_logvar, vae_eps_used, next_hidden)``.
        """
        batch_size = single_obs.shape[0]
        if hidden is None:
            hidden = self.init_hidden(batch_size, single_obs.device, single_obs.dtype)
        feat = self.cnn(depth)
        gru_in = torch.cat([feat, single_obs], dim=-1).unsqueeze(0)
        gru_out, next_hidden = self.gru(gru_in, hidden)
        h_out = gru_out.squeeze(0)
        v_hat, c_hat, z_terrain, _, z_impl, mu, logvar, eps_used = self._decode_heads(
            h_out,
            sample_latent=sample_latent,
            vae_eps=vae_eps,
            decode_height=False,
        )
        return v_hat, c_hat, z_terrain, z_impl, mu, logvar, eps_used, next_hidden

    def forward_sequence(
        self,
        depth_seq: torch.Tensor,
        single_obs_seq: torch.Tensor,
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor | None = None,
        *,
        sample_latent: bool = True,
        vae_eps_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """BPTT sequence forward over ``(T, B, ...)`` chunks with strict hidden reset at ``dones``.

        ``dones_seq[t]`` marks terminal transitions AT the end of step ``t``, so hidden state
        entering step ``t + 1`` is multiplied by ``(1 - dones_seq[t])``.
        """
        seq_len, batch_size = single_obs_seq.shape[0], single_obs_seq.shape[1]
        if depth_seq.ndim == 4:
            depth_flat = depth_seq.reshape(seq_len * batch_size, 1, depth_seq.shape[-2], depth_seq.shape[-1])
        elif depth_seq.ndim == 5:
            depth_flat = depth_seq.reshape(
                seq_len * batch_size, depth_seq.shape[2], depth_seq.shape[3], depth_seq.shape[4]
            )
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
        flat_eps = None if vae_eps_seq is None else vae_eps_seq.reshape(seq_len * batch_size, self.implicit_latent_dim)
        v_hat, c_hat, z_terrain, h_map_hat, z_impl, mu, logvar, _ = self._decode_heads(
            flat_h,
            sample_latent=sample_latent,
            vae_eps=flat_eps,
            decode_height=True,
        )
        assert h_map_hat is not None
        return {
            "v_hat": v_hat.reshape(seq_len, batch_size, self.explicit_vel_dim),
            "c_hat": c_hat.reshape(seq_len, batch_size, self.foot_clearance_dim),
            "z_terrain": z_terrain.reshape(seq_len, batch_size, self.terrain_latent_dim),
            "h_map_hat": h_map_hat.reshape(seq_len, batch_size, self.height_recon_dim),
            "z_impl": z_impl.reshape(seq_len, batch_size, self.implicit_latent_dim),
            "vae_mu": mu.reshape(seq_len, batch_size, self.implicit_latent_dim),
            "vae_logvar": logvar.reshape(seq_len, batch_size, self.implicit_latent_dim),
            "last_hidden": h,
        }

    def predict_next_obs(
        self,
        z_impl_seq: torch.Tensor,
        v_hat_seq: torch.Tensor,
        single_obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next-step single_obs ``o_{t+1}`` for ``t = 0 .. T-2`` from ``[z_impl, v_hat.detach(), o_t, a_t]``."""
        seq_len, batch_size = single_obs_seq.shape[0], single_obs_seq.shape[1]
        if seq_len < 2:
            return single_obs_seq.new_zeros((0, batch_size, self.single_obs_dim))
        dec_in = torch.cat(
            [
                z_impl_seq[:-1],
                v_hat_seq[:-1].detach(),
                single_obs_seq[:-1],
                actions_seq[:-1],
            ],
            dim=-1,
        )
        flat_in = dec_in.reshape((seq_len - 1) * batch_size, -1)
        return self.next_obs_decoder(flat_in).reshape(seq_len - 1, batch_size, self.single_obs_dim)


class ActorCriticVisionE2E(nn.Module):
    """Single-stage PIE-START Asymmetric Depth+GRU Actor-Critic for Lope (`lope-vision-e2e`).

    Deployable Actor inputs (`164-D`):
        ``cat([single_obs(45), v_hat.detach()(3), c_hat.detach()(4), z_proprio(32), z_terrain(64), z_impl(16)])``
    Privileged Critic inputs (`361-D`):
        ``obs["critic"]`` (88-D privileged proprioception + 273-D forward height scan)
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
        expert_num: int = 8,
        proprio_latent_dim: int = 32,
        terrain_latent_dim: int = 64,
        implicit_latent_dim: int = 16,
        explicit_vel_dim: int = 3,
        foot_clearance_dim: int = 4,
        depth_shape: tuple[int, int] = (36, 64),
        depth_feature_dim: int = 128,
        gru_hidden_dim: int = 256,
        height_recon_dim: int | None = None,
        activation: str = "elu",
        norm_type: str = "l2norm",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        min_noise_std: float = 0.05,
        max_noise_std: float = 2.0,
        vae_logvar_clamp: tuple[float, float] = (-6.0, 2.0),
        vae_init_logvar: float = -2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected ActorCriticVisionE2E arguments: {sorted(kwargs)}")
        required = {"policy", "single_obs", "height_scan", "critic", "depth", "foot_clearance"}
        missing = required.difference(obs.keys())
        if missing:
            raise ValueError(f"ActorCriticVisionE2E missing required obs groups: {sorted(missing)}")

        self.num_actions = int(num_actions)
        self.obs_groups = obs_groups
        self.num_policy_obs = int(obs["policy"].shape[-1])
        self.num_single_obs = int(obs["single_obs"].shape[-1])
        self.num_height_scan = int(obs["height_scan"].shape[-1])
        self.num_critic_obs = int(obs["critic"].shape[-1])
        self.num_foot_clearance = int(obs["foot_clearance"].shape[-1])
        self.proprio_latent_dim = int(proprio_latent_dim)
        self.terrain_latent_dim = int(terrain_latent_dim)
        self.implicit_latent_dim = int(implicit_latent_dim)
        self.explicit_vel_dim = int(explicit_vel_dim)
        self.foot_clearance_dim = int(foot_clearance_dim)
        if self.num_foot_clearance != self.foot_clearance_dim:
            raise ValueError(
                f"foot_clearance_dim {self.foot_clearance_dim} != obs['foot_clearance'] dim {self.num_foot_clearance}."
            )

        inferred_shape = (int(obs["depth"].shape[-2]), int(obs["depth"].shape[-1]))
        if tuple(depth_shape) != inferred_shape:
            raise ValueError(f"depth_shape {tuple(depth_shape)} != obs['depth'] spatial shape {inferred_shape}.")
        recon_dim = self.num_height_scan if height_recon_dim is None else int(height_recon_dim)
        if recon_dim != self.num_height_scan:
            raise ValueError(f"height_recon_dim {recon_dim} != obs['height_scan'] dim {self.num_height_scan}.")

        self.state_dependent_std = bool(state_dependent_std)
        self.noise_std_type = str(noise_std_type)
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)
        # Compatibility flag used by checkpoints & exporters
        self.use_vision_student = True

        self.proprio_encoder = StudentMoEEncoder(
            expert_num=expert_num,
            input_dim=self.num_policy_obs,
            hidden_dims=proprio_encoder_hidden_dims,
            output_dim=self.proprio_latent_dim,
            activation=activation,
            norm_type=norm_type,
        )
        self.depth_encoder = DepthIMEXEncoder(
            image_shape=inferred_shape,
            single_obs_dim=self.num_single_obs,
            num_actions=self.num_actions,
            depth_feature_dim=depth_feature_dim,
            gru_hidden_dim=gru_hidden_dim,
            explicit_vel_dim=self.explicit_vel_dim,
            foot_clearance_dim=self.foot_clearance_dim,
            terrain_latent_dim=self.terrain_latent_dim,
            implicit_latent_dim=self.implicit_latent_dim,
            height_recon_dim=recon_dim,
            activation=activation,
            norm_type=norm_type,
            vae_logvar_clamp=vae_logvar_clamp,
            vae_init_logvar=vae_init_logvar,
        )

        self.actor_in_dim = (
            self.num_single_obs
            + self.explicit_vel_dim
            + self.foot_clearance_dim
            + self.proprio_latent_dim
            + self.terrain_latent_dim
            + self.implicit_latent_dim
        )
        actor_out_dim: int | list[int] = [2, self.num_actions] if self.state_dependent_std else self.num_actions
        self.actor = MLP(self.actor_in_dim, actor_out_dim, actor_hidden_dims, activation=activation)
        self.critic = MLP(self.num_critic_obs, 1, critic_hidden_dims, activation=activation)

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
        self._mirror_hidden: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    def forward(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("Use act(), act_e2e_step(), act_inference(), or evaluate().")

    def reset(self, dones: torch.Tensor | None = None) -> None:
        for attr in ("_student_hidden", "_mirror_hidden"):
            h = getattr(self, attr)
            if h is None:
                continue
            if dones is None:
                h.zero_()
                continue
            done_mask = dones.reshape(-1).bool()
            if done_mask.shape[0] != h.shape[1]:
                setattr(self, attr, None)
                continue
            if bool(done_mask.any()):
                h[:, done_mask, :] = 0.0

    def get_student_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        if self._student_hidden is None or self._student_hidden.shape[1] != batch_size:
            self._student_hidden = self.depth_encoder.init_hidden(batch_size, device=device)
        return self._student_hidden

    def get_mirror_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        if self._mirror_hidden is None or self._mirror_hidden.shape[1] != batch_size:
            self._mirror_hidden = self.depth_encoder.init_hidden(batch_size, device=device)
        return self._mirror_hidden

    def step_mirror_hidden(self, mirrored_depth: torch.Tensor, mirrored_single_obs: torch.Tensor) -> None:
        """Advance shadow mirror GRU hidden state during rollout for exact recurrent symmetry."""
        single_obs = self.single_obs_normalizer(mirrored_single_obs)
        h_mirror = self.get_mirror_hidden(single_obs.shape[0], single_obs.device)
        next_h = self.depth_encoder.step_gru_only(mirrored_depth.float(), single_obs, h_mirror)
        self._mirror_hidden = next_h.detach()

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
                std = std.clamp(min=self.min_noise_std, max=self.max_noise_std)
            else:
                mean, log_std = torch.unbind(out, dim=-2)
                std = torch.exp(log_std).clamp(min=self.min_noise_std, max=self.max_noise_std)
        else:
            mean = self.actor(actor_in)
            if self.noise_std_type == "scalar":
                std = self.std.clamp(min=self.min_noise_std, max=self.max_noise_std).expand_as(mean)
            else:
                std = torch.exp(self.log_std).clamp(min=self.min_noise_std, max=self.max_noise_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def clamp_std_param_(self) -> None:
        """Clamp learnable noise parameter in-place to ``[min_noise_std, max_noise_std]``."""
        with torch.no_grad():
            if hasattr(self, "std") and isinstance(self.std, nn.Parameter):
                self.std.data.clamp_(self.min_noise_std, self.max_noise_std)
            elif hasattr(self, "log_std") and isinstance(self.log_std, nn.Parameter):
                lo = float(torch.log(torch.tensor(self.min_noise_std)).item())
                hi = float(torch.log(torch.tensor(self.max_noise_std)).item())
                self.log_std.data.clamp_(lo, hi)

    def encode_proprio_tensor(self, policy_obs_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        policy_obs = self.policy_obs_normalizer(policy_obs_raw)
        z_proprio, gating_weights = self.proprio_encoder(policy_obs)
        self._last_gating_weights = gating_weights
        return z_proprio, gating_weights

    def encode_proprio(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single_obs = self.single_obs_normalizer(obs["single_obs"])
        z_proprio, gating_weights = self.encode_proprio_tensor(obs["policy"])
        return single_obs, z_proprio, gating_weights

    def build_actor_input(
        self,
        single_obs: torch.Tensor,
        v_hat: torch.Tensor,
        c_hat: torch.Tensor,
        z_proprio: torch.Tensor,
        z_terrain: torch.Tensor,
        z_impl: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the 164-D deployable actor input (explicit physical heads detached from PPO grads)."""
        return torch.cat(
            [single_obs, v_hat.detach(), c_hat.detach(), z_proprio, z_terrain, z_impl],
            dim=-1,
        )

    def act_e2e_step(
        self,
        obs: TensorDict,
        *,
        deterministic: bool = False,
        vae_eps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateful single-step PIE-START forward; returns ``(action, vae_eps_used)``."""
        single_obs, z_proprio, _ = self.encode_proprio(obs)
        hidden = self.get_student_hidden(single_obs.shape[0], single_obs.device)
        v_hat, c_hat, z_terrain, z_impl, _, _, eps_used, next_hidden = self.depth_encoder.step(
            obs["depth"].float(),
            single_obs,
            hidden,
            sample_latent=not deterministic,
            vae_eps=vae_eps,
        )
        self._student_hidden = next_hidden.detach()
        actor_in = self.build_actor_input(single_obs, v_hat, c_hat, z_proprio, z_terrain, z_impl)
        self._update_distribution(actor_in)
        action = self.action_mean if deterministic else self._distribution().sample()
        return action, eps_used

    def act(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        action, _ = self.act_e2e_step(obs, deterministic=False)
        return action

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        action, _ = self.act_e2e_step(obs, deterministic=True)
        return action

    def evaluate_critic_tensor(self, critic_obs_raw: torch.Tensor) -> torch.Tensor:
        critic_obs = self.critic_obs_normalizer(critic_obs_raw)
        return self.critic(critic_obs)

    def evaluate(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        return self.evaluate_critic_tensor(obs["critic"])

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self._distribution().log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            self.policy_obs_normalizer.update(obs["policy"])  # type: ignore[attr-defined]
            self.single_obs_normalizer.update(obs["single_obs"])  # type: ignore[attr-defined]
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(obs["critic"])  # type: ignore[attr-defined]

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True) -> bool:  # type: ignore[override]
        super().load_state_dict(state_dict, strict=strict)
        return True


__all__ = ["ActorCriticVisionE2E", "DepthIMEXEncoder"]
