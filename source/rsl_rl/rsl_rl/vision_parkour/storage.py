"""Rollout storage supporting flat PPO, recurrent BPTT chunks, fp16 depth storage, and exact shadow symmetry."""

from __future__ import annotations

from collections.abc import Generator

import torch
from tensordict import TensorDict

from rsl_rl.base.storage import RolloutStorage


class VisionRolloutStorage(RolloutStorage):
    """Stores on-policy rollouts with recurrent hidden states, optional fp16 depth, and VAE noise replay."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.values: torch.Tensor | None = None
            self.actions_log_prob: torch.Tensor | None = None
            self.action_mean: torch.Tensor | None = None
            self.action_sigma: torch.Tensor | None = None
            self.vae_eps: torch.Tensor | None = None

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        *,
        hidden_dim: int | None = None,
        track_mirror_hidden: bool = False,
        vae_latent_dim: int | None = None,
        store_depth_fp16: bool = False,
        device: str = "cpu",
    ) -> None:
        self.store_depth_fp16 = bool(store_depth_fp16) and ("depth" in obs.keys())
        if self.store_depth_fp16:
            non_depth_obs = TensorDict(
                {k: v for k, v in obs.items() if k != "depth"},
                batch_size=obs.batch_size,
                device=obs.device,
            )
            super().__init__(num_envs, num_transitions_per_env, non_depth_obs, actions_shape, device)
            depth_shape = obs["depth"].shape
            self.observations["depth"] = torch.zeros(
                num_transitions_per_env,
                *depth_shape,
                dtype=torch.float16,
                device=self.device,
            )
        else:
            super().__init__(num_envs, num_transitions_per_env, obs, actions_shape, device)

        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.init_hidden: torch.Tensor | None = (
            torch.zeros(1, num_envs, int(hidden_dim), device=self.device) if hidden_dim is not None else None
        )
        self.init_hidden_mirror: torch.Tensor | None = (
            torch.zeros(1, num_envs, int(hidden_dim), device=self.device)
            if (hidden_dim is not None and track_mirror_hidden)
            else None
        )
        self.vae_eps: torch.Tensor | None = (
            torch.zeros(num_transitions_per_env, num_envs, int(vae_latent_dim), device=self.device)
            if vae_latent_dim is not None
            else None
        )

    def set_init_hidden(self, hidden: torch.Tensor) -> None:
        if self.init_hidden is None:
            self.init_hidden = hidden.detach().clone()
        else:
            self.init_hidden.copy_(hidden.detach())

    def set_init_hidden_mirror(self, hidden: torch.Tensor) -> None:
        if self.init_hidden_mirror is None:
            self.init_hidden_mirror = hidden.detach().clone()
        else:
            self.init_hidden_mirror.copy_(hidden.detach())

    def _add_algorithm_transition(self, transition: RolloutStorage.Transition) -> None:
        if not isinstance(transition, self.Transition):
            raise TypeError(f"Expected {self.Transition.__name__}, got {type(transition).__name__}.")
        if transition.values is not None:
            self.values[self.step].copy_(transition.values)
        if transition.actions_log_prob is not None:
            self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        if transition.action_mean is not None:
            self.mu[self.step].copy_(transition.action_mean)
        if transition.action_sigma is not None:
            self.sigma[self.step].copy_(transition.action_sigma)
        if transition.vae_eps is not None and self.vae_eps is not None:
            self.vae_eps[self.step].copy_(transition.vae_eps)

    def _slice_obs_seq(self, idx: torch.Tensor) -> TensorDict:
        obs_seq = self.observations[:, idx].detach()
        if self.store_depth_fp16 and "depth" in obs_seq.keys():
            obs_seq = obs_seq.clone(recurse=False)
            obs_seq["depth"] = obs_seq["depth"].float()
        return obs_seq

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 5) -> Generator:
        """Shuffled flat mini-batches for feed-forward Stage 1 Teacher PPO."""
        total_samples = self.num_envs * self.num_transitions_per_env
        if total_samples % num_mini_batches != 0:
            raise ValueError(f"Total samples {total_samples} not divisible by num_mini_batches {num_mini_batches}.")
        mini_batch_size = total_samples // num_mini_batches

        observations = self.observations.transpose(0, 1).flatten(0, 1)
        actions = self.actions.transpose(0, 1).flatten(0, 1)
        values = self.values.transpose(0, 1).flatten(0, 1)
        advantages = self.advantages.transpose(0, 1).flatten(0, 1)
        returns = self.returns.transpose(0, 1).flatten(0, 1)
        old_log_prob = self.actions_log_prob.transpose(0, 1).flatten(0, 1)
        old_mu = self.mu.transpose(0, 1).flatten(0, 1)
        old_sigma = self.sigma.transpose(0, 1).flatten(0, 1)

        for _ in range(num_epochs):
            indices = torch.randperm(total_samples, device=self.device)
            for i in range(num_mini_batches):
                idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
                obs_b = observations[idx].detach()
                if self.store_depth_fp16 and "depth" in obs_b.keys():
                    obs_b = obs_b.clone(recurse=False)
                    obs_b["depth"] = obs_b["depth"].float()
                yield (
                    obs_b,
                    actions[idx].detach(),
                    values[idx].detach(),
                    advantages[idx].detach(),
                    returns[idx].detach(),
                    old_log_prob[idx].detach(),
                    old_mu[idx].detach(),
                    old_sigma[idx].detach(),
                )

    def sequence_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 4) -> Generator:
        """Env-sharded contiguous ``(T, B_env, ...)`` rollout chunks for Depth+GRU BPTT."""
        if self.num_envs % num_mini_batches != 0:
            raise ValueError(f"num_envs {self.num_envs} must be divisible by num_mini_batches {num_mini_batches}.")
        envs_per_batch = self.num_envs // num_mini_batches

        for _ in range(num_epochs):
            env_perm = torch.randperm(self.num_envs, device=self.device)
            for i in range(num_mini_batches):
                idx = env_perm[i * envs_per_batch : (i + 1) * envs_per_batch]
                obs_seq = self._slice_obs_seq(idx)
                dones_seq = self.dones[:, idx].detach()
                init_h = None if self.init_hidden is None else self.init_hidden[:, idx, :].detach()
                yield (
                    obs_seq,
                    self.actions[:, idx].detach(),
                    self.values[:, idx].detach(),
                    self.advantages[:, idx].detach(),
                    self.returns[:, idx].detach(),
                    self.actions_log_prob[:, idx].detach(),
                    self.mu[:, idx].detach(),
                    self.sigma[:, idx].detach(),
                    dones_seq,
                    init_h,
                )

    def e2e_sequence_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 4) -> Generator:
        """Env-sharded contiguous ``(T, B_env, ...)`` chunks including shadow mirror hidden & VAE eps."""
        if self.num_envs % num_mini_batches != 0:
            raise ValueError(f"num_envs {self.num_envs} must be divisible by num_mini_batches {num_mini_batches}.")
        envs_per_batch = self.num_envs // num_mini_batches

        for _ in range(num_epochs):
            env_perm = torch.randperm(self.num_envs, device=self.device)
            for i in range(num_mini_batches):
                idx = env_perm[i * envs_per_batch : (i + 1) * envs_per_batch]
                obs_seq = self._slice_obs_seq(idx)
                dones_seq = self.dones[:, idx].detach()
                init_h = None if self.init_hidden is None else self.init_hidden[:, idx, :].detach()
                init_h_mirror = (
                    None if self.init_hidden_mirror is None else self.init_hidden_mirror[:, idx, :].detach()
                )
                vae_eps_seq = None if self.vae_eps is None else self.vae_eps[:, idx, :].detach()
                yield (
                    obs_seq,
                    self.actions[:, idx].detach(),
                    self.values[:, idx].detach(),
                    self.advantages[:, idx].detach(),
                    self.returns[:, idx].detach(),
                    self.actions_log_prob[:, idx].detach(),
                    self.mu[:, idx].detach(),
                    self.sigma[:, idx].detach(),
                    dones_seq,
                    init_h,
                    init_h_mirror,
                    vae_eps_seq,
                )


__all__ = ["VisionRolloutStorage"]
