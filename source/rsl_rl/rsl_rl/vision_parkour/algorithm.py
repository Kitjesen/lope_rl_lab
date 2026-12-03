"""Unified Vision Parkour algorithm: Stage 1 Teacher PPO, Stage 2 Online Recurrent DAgger, Stage 2b Vision PPO."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.base.base_algorithm import BaseAlgorithm

from .modules import ActorCriticVisionParkour
from .storage import VisionRolloutStorage


class VisionParkourAlgorithm(BaseAlgorithm):
    """Handles Stage 1 Teacher PPO, Stage 2 Depth+GRU DAgger, and Stage 2b Recurrent Vision PPO."""

    policy: ActorCriticVisionParkour

    def __init__(
        self,
        policy: ActorCriticVisionParkour,
        storage: VisionRolloutStorage,
        num_envs: int,
        mode: str = "teacher_ppo",
        # PPO hyperparameters
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.004,
        load_balance_coef: float = 0.01,
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        # Student DAgger hyperparameters
        student_learning_rate: float = 1.0e-3,
        student_num_epochs: int = 4,
        student_num_mini_batches: int = 4,
        action_loss_coef: float = 1.0,
        latent_loss_coef: float = 1.0,
        height_recon_loss_coef: float = 0.5,
        dagger_finetune_actor: bool = False,
        dagger_teacher_blend_iters: int = 50,
        device: str = "cpu",
        symmetry: Any | None = None,
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(policy, ActorCriticVisionParkour):
            raise TypeError(f"VisionParkourAlgorithm requires ActorCriticVisionParkour, got {type(policy).__name__}.")
        if mode not in {"teacher_ppo", "student_dagger", "student_ppo"}:
            raise ValueError(f"Unsupported vision parkour mode {mode!r}.")
        if mode in {"student_dagger", "student_ppo"} and policy.depth_encoder is None:
            raise ValueError(f"Mode {mode!r} requires policy.use_vision_student=True.")

        super().__init__(policy, learning_rate, device, multi_gpu_cfg)
        self.mode = mode
        self.storage = storage
        self.transition = VisionRolloutStorage.Transition()
        self.num_envs = int(num_envs)
        self.symmetry = symmetry

        self.clip_param = float(clip_param)
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.load_balance_coef = float(load_balance_coef)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.max_grad_norm = float(max_grad_norm)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.desired_kl = desired_kl
        self.schedule = str(schedule)
        self.normalize_advantage_per_mini_batch = bool(normalize_advantage_per_mini_batch)

        self.student_learning_rate = float(student_learning_rate)
        self.student_num_epochs = int(student_num_epochs)
        self.student_num_mini_batches = int(student_num_mini_batches)
        self.action_loss_coef = float(action_loss_coef)
        self.latent_loss_coef = float(latent_loss_coef)
        self.height_recon_loss_coef = float(height_recon_loss_coef)
        self.dagger_finetune_actor = bool(dagger_finetune_actor)
        self.dagger_teacher_blend_iters = int(dagger_teacher_blend_iters)
        self._update_step = 0

        if self.mode == "teacher_ppo":
            opt_params: list[dict[str, Any]] = [
                {"params": list(self.policy.proprio_encoder.parameters())},
                {"params": list(self.policy.terrain_encoder.parameters())},
                {"params": list(self.policy.actor.parameters())},
                {"params": list(self.policy.critic.parameters())},
            ]
            if hasattr(self.policy, "std"):
                opt_params.append({"params": [self.policy.std]})
            elif hasattr(self.policy, "log_std"):
                opt_params.append({"params": [self.policy.log_std]})
            self.optimizer = optim.Adam(opt_params, lr=learning_rate, betas=betas, weight_decay=weight_decay)
        elif self.mode == "student_dagger":
            assert self.policy.depth_encoder is not None
            # Freeze Oracle Teacher terrain encoder (and proprio/critic; actor optionally frozen or fine-tuned)
            for p in self.policy.terrain_encoder.parameters():
                p.requires_grad_(False)
            for p in self.policy.critic.parameters():
                p.requires_grad_(False)
            for p in self.policy.proprio_encoder.parameters():
                p.requires_grad_(False)
            if not self.dagger_finetune_actor:
                for p in self.policy.actor.parameters():
                    p.requires_grad_(False)
            opt_params = [{"params": list(self.policy.depth_encoder.parameters())}]
            if self.dagger_finetune_actor:
                opt_params.append({"params": list(self.policy.actor.parameters()), "lr": student_learning_rate * 0.25})
            self.learning_rate = student_learning_rate
            self.optimizer = optim.Adam(opt_params, lr=student_learning_rate, betas=betas, weight_decay=weight_decay)
        else:  # student_ppo
            assert self.policy.depth_encoder is not None
            for p in self.policy.terrain_encoder.parameters():
                p.requires_grad_(False)
            opt_params = [
                {"params": list(self.policy.depth_encoder.parameters())},
                {"params": list(self.policy.proprio_encoder.parameters())},
                {"params": list(self.policy.actor.parameters())},
                {"params": list(self.policy.critic.parameters())},
            ]
            if hasattr(self.policy, "std"):
                opt_params.append({"params": [self.policy.std]})
            elif hasattr(self.policy, "log_std"):
                opt_params.append({"params": [self.policy.log_std]})
            self.optimizer = optim.Adam(opt_params, lr=learning_rate, betas=betas, weight_decay=weight_decay)

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.mode in {"student_dagger", "student_ppo"} and self.storage.step == 0:
            init_h = self.policy.get_student_hidden(self.num_envs, self.device)
            self.storage.set_init_hidden(init_h)

        if self.mode == "teacher_ppo":
            actions = self.policy.act_teacher(obs).detach()
            self.transition.actions = actions
            self.transition.values = self.policy.evaluate(obs).detach()
            self.transition.actions_log_prob = self.policy.get_actions_log_prob(actions).detach()
            self.transition.action_mean = self.policy.action_mean.detach()
            self.transition.action_sigma = self.policy.action_std.detach()
            self.transition.observations = obs
            return actions

        if self.mode == "student_dagger":
            # Always run student step to keep GRU hidden state synchronized!
            student_actions, _, _ = self.policy.act_student_step(obs, deterministic=True)
            if self.dagger_teacher_blend_iters > 0 and self._update_step < self.dagger_teacher_blend_iters:
                teacher_prob = max(0.0, 1.0 - float(self._update_step) / float(self.dagger_teacher_blend_iters))
                teacher_actions, _, _ = self.policy.act_teacher_mean(obs)
                use_teacher = (torch.rand(self.num_envs, 1, device=self.device) < teacher_prob)
                actions = torch.where(use_teacher, teacher_actions, student_actions).detach()
            else:
                actions = student_actions.detach()
            self.transition.actions = actions
            self.transition.observations = obs
            return actions

        # student_ppo
        actions, _, _ = self.policy.act_student_step(obs, deterministic=False)
        actions = actions.detach()
        self.transition.actions = actions
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        return actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        if self.mode != "student_dagger":
            self.policy.update_normalization(obs)
        rewards = rewards.clone()
        self.transition.rewards = rewards
        self.transition.dones = dones
        if self.mode != "student_dagger" and "time_outs" in extras:
            time_outs = extras["time_outs"].to(self.device)
            assert self.transition.values is not None
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * time_outs.unsqueeze(1), 1)
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        if self.mode == "student_dagger":
            return
        storage = self.storage
        last_values = self.policy.evaluate(obs).detach()
        advantage: torch.Tensor | float = 0.0
        for step in reversed(range(storage.num_transitions_per_env)):
            next_values = last_values if step == storage.num_transitions_per_env - 1 else storage.values[step + 1]
            next_is_not_terminal = 1.0 - storage.dones[step].float()
            delta = storage.rewards[step] + next_is_not_terminal * self.gamma * next_values - storage.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            storage.returns[step] = advantage + storage.values[step]
        storage.advantages = storage.returns - storage.values
        if not self.normalize_advantage_per_mini_batch:
            storage.advantages = (storage.advantages - storage.advantages.mean()) / (storage.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        self._update_step += 1
        if self.mode == "teacher_ppo":
            return self._update_teacher_ppo()
        if self.mode == "student_dagger":
            return self._update_student_dagger()
        return self._update_student_ppo()

    def _update_teacher_ppo(self) -> dict[str, float]:
        totals = {"value": 0.0, "surrogate": 0.0, "entropy": 0.0, "load_balance": 0.0}
        num_updates = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            (
                obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
            ) = batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            orig_n = actions_batch.shape[0]
            if self.symmetry is not None:
                obs_batch, actions_batch = self.symmetry.augment_flat_batch(obs_batch, actions_batch)
                target_values_batch = torch.cat([target_values_batch, target_values_batch], dim=0)
                advantages_batch = torch.cat([advantages_batch, advantages_batch], dim=0)
                returns_batch = torch.cat([returns_batch, returns_batch], dim=0)
                old_log_prob_batch = torch.cat([old_log_prob_batch, old_log_prob_batch], dim=0)
                old_mu_batch = torch.cat([old_mu_batch, self.symmetry.mirror_actions(old_mu_batch)], dim=0)
                old_sigma_batch = torch.cat([old_sigma_batch, self.symmetry.permute_actions(old_sigma_batch)], dim=0)
                original_mask = torch.zeros(actions_batch.shape[0], dtype=torch.bool, device=self.device)
                original_mask[:orig_n] = True
            else:
                original_mask = torch.ones(orig_n, dtype=torch.bool, device=self.device)

            self.policy.act_teacher(obs_batch)
            log_prob = self.policy.get_actions_log_prob(actions_batch)
            values = self.policy.evaluate(obs_batch)
            mu = self.policy.action_mean
            sigma = self.policy.action_std
            entropy = self.policy.entropy

            self._adapt_learning_rate(mu, sigma, old_mu_batch, old_sigma_batch, original_mask)

            ratio = torch.exp(log_prob - torch.squeeze(old_log_prob_batch))
            surr1 = -torch.squeeze(advantages_batch) * ratio
            surr2 = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surr1, surr2).mean()

            if self.use_clipped_value_loss:
                v_clip = target_values_batch + (values - target_values_batch).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.max((values - returns_batch).pow(2), (v_clip - returns_batch).pow(2)).mean()
            else:
                value_loss = (returns_batch - values).pow(2).mean()

            gating = self.policy._last_gating_weights
            if gating is not None:
                mean_u = gating.mean(dim=0)
                lb_loss = (mean_u - torch.full_like(mean_u, 1.0 / gating.shape[1])).pow(2).mean()
            else:
                lb_loss = torch.zeros((), device=self.device)

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy[original_mask].mean()
                + self.load_balance_coef * lb_loss
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            params = [p for group in self.optimizer.param_groups for p in group["params"]]
            nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()

            totals["value"] += float(value_loss.item())
            totals["surrogate"] += float(surrogate_loss.item())
            totals["entropy"] += float(entropy[original_mask].mean().item())
            totals["load_balance"] += float(lb_loss.item())
            num_updates += 1

        self.storage.clear()
        return {k: v / max(1, num_updates) for k, v in totals.items()}

    def _update_student_dagger(self) -> dict[str, float]:
        assert self.policy.depth_encoder is not None
        totals = {
            "dagger_action_mse": 0.0,
            "dagger_latent_mse": 0.0,
            "dagger_height_mse": 0.0,
            "height_recon_mae_m": 0.0,
        }
        num_updates = 0
        for batch in self.storage.sequence_mini_batch_generator(
            self.student_num_mini_batches, self.student_num_epochs
        ):
            obs_seq, _, _, _, _, _, _, _, dones_seq, init_h = batch
            # Optionally double batch along env axis via exact horizontal-flip symmetry!
            # Note: init_h is zeroed on mirrored branch (safe approximation over 24-step chunks)
            # or skip symmetry on init_h!=0? Better: apply symmetry cleanly by mirroring obs_seq
            # only when starting fresh or compute mirrored branch with zero init_h only for t>=4.
            # Actually: running BOTH original (with exact init_h) AND horizontally flipped
            # (after first 4 warmup steps masked out, or full sequence) doubles depth diversity!
            # For clean exact hidden continuity, compute loss on original sequence, plus optional
            # mirrored sequence with masked warmup steps.
            loss_a, loss_z, loss_h, mae_m = self._dagger_sequence_losses(obs_seq, dones_seq, init_h, warmup_steps=0)
            if self.symmetry is not None:
                mirrored_obs_seq = self.symmetry.mirror_obs_sequence(obs_seq)
                m_a, m_z, m_h, m_mae = self._dagger_sequence_losses(
                    mirrored_obs_seq, dones_seq, init_h=None, warmup_steps=4
                )
                loss_a = 0.5 * (loss_a + m_a)
                loss_z = 0.5 * (loss_z + m_z)
                loss_h = 0.5 * (loss_h + m_h)
                mae_m = 0.5 * (mae_m + m_mae)

            loss = (
                self.action_loss_coef * loss_a
                + self.latent_loss_coef * loss_z
                + self.height_recon_loss_coef * loss_h
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            params = [p for group in self.optimizer.param_groups for p in group["params"] if p.requires_grad]
            nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()

            totals["dagger_action_mse"] += float(loss_a.item())
            totals["dagger_latent_mse"] += float(loss_z.item())
            totals["dagger_height_mse"] += float(loss_h.item())
            totals["height_recon_mae_m"] += float(mae_m.item())
            num_updates += 1

        self.storage.clear()
        return {k: v / max(1, num_updates) for k, v in totals.items()}

    def _dagger_sequence_losses(
        self,
        obs_seq: TensorDict,
        dones_seq: torch.Tensor,
        init_h: torch.Tensor | None,
        *,
        warmup_steps: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.policy.depth_encoder is not None
        seq_len, batch_size = obs_seq["single_obs"].shape[0], obs_seq["single_obs"].shape[1]
        single_obs_seq = self.policy.single_obs_normalizer(obs_seq["single_obs"])
        z_terrain_hat, height_recon_hat, _ = self.policy.depth_encoder.forward_sequence(
            obs_seq["depth"],
            single_obs_seq,
            dones_seq,
            init_hidden=init_h,
        )

        # Compute frozen teacher targets across flattened (T*B)
        flat_obs = obs_seq.reshape(seq_len * batch_size)
        with torch.no_grad():
            teacher_actions_flat, teacher_z_terrain_flat, z_priv_flat = self.policy.act_teacher_mean(flat_obs)
            teacher_actions = teacher_actions_flat.reshape(seq_len, batch_size, self.policy.num_actions)
            teacher_z_terrain = teacher_z_terrain_flat.reshape(seq_len, batch_size, self.policy.terrain_latent_dim)
            z_priv_seq = z_priv_flat.reshape(seq_len, batch_size, self.policy.proprio_latent_dim)
            height_gt = obs_seq["height_scan"]

        actor_in = torch.cat([single_obs_seq, z_priv_seq, z_terrain_hat], dim=-1).reshape(seq_len * batch_size, -1)
        student_out = self.policy.actor(actor_in)
        student_actions = (
            student_out[..., 0, :] if self.policy.state_dependent_std else student_out
        ).reshape(seq_len, batch_size, self.policy.num_actions)

        sl = slice(warmup_steps, None) if warmup_steps > 0 and warmup_steps < seq_len else slice(None)
        loss_a = (student_actions[sl] - teacher_actions[sl]).pow(2).mean()
        loss_z = (z_terrain_hat[sl] - teacher_z_terrain[sl]).pow(2).mean()
        loss_h = (height_recon_hat[sl] - height_gt[sl]).pow(2).mean()
        mae_m = (height_recon_hat[sl] - height_gt[sl]).abs().mean()
        return loss_a, loss_z, loss_h, mae_m

    def _update_student_ppo(self) -> dict[str, float]:
        assert self.policy.depth_encoder is not None
        totals = {"value": 0.0, "surrogate": 0.0, "entropy": 0.0, "height_recon_mse": 0.0}
        num_updates = 0
        for batch in self.storage.sequence_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            (
                obs_seq,
                actions_seq,
                target_values_seq,
                advantages_seq,
                returns_seq,
                old_log_prob_seq,
                old_mu_seq,
                old_sigma_seq,
                dones_seq,
                init_h,
            ) = batch
            seq_len, batch_size = obs_seq["single_obs"].shape[0], obs_seq["single_obs"].shape[1]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_seq = (advantages_seq - advantages_seq.mean()) / (advantages_seq.std() + 1e-8)

            single_obs_seq = self.policy.single_obs_normalizer(obs_seq["single_obs"])
            z_terrain_seq, height_recon_seq, _ = self.policy.depth_encoder.forward_sequence(
                obs_seq["depth"], single_obs_seq, dones_seq, init_hidden=init_h
            )
            flat_obs = obs_seq.reshape(seq_len * batch_size)
            _, z_priv_flat, _ = self.policy.encode_proprio(flat_obs)
            actor_in = torch.cat(
                [
                    single_obs_seq.reshape(seq_len * batch_size, -1),
                    z_priv_flat,
                    z_terrain_seq.reshape(seq_len * batch_size, -1),
                ],
                dim=-1,
            )
            self.policy._update_distribution(actor_in)

            actions_flat = actions_seq.reshape(seq_len * batch_size, -1)
            log_prob = self.policy.get_actions_log_prob(actions_flat)
            values = self.policy.evaluate(flat_obs)
            mu = self.policy.action_mean
            sigma = self.policy.action_std
            entropy = self.policy.entropy

            old_mu_flat = old_mu_seq.reshape(seq_len * batch_size, -1)
            old_sigma_flat = old_sigma_seq.reshape(seq_len * batch_size, -1)
            all_mask = torch.ones(seq_len * batch_size, dtype=torch.bool, device=self.device)
            self._adapt_learning_rate(mu, sigma, old_mu_flat, old_sigma_flat, all_mask)

            adv_flat = advantages_seq.reshape(-1)
            old_lp_flat = old_log_prob_seq.reshape(-1)
            ret_flat = returns_seq.reshape(-1, 1)
            tv_flat = target_values_seq.reshape(-1, 1)

            ratio = torch.exp(log_prob - old_lp_flat)
            surr1 = -adv_flat * ratio
            surr2 = -adv_flat * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surr1, surr2).mean()

            if self.use_clipped_value_loss:
                v_clip = tv_flat + (values - tv_flat).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.max((values - ret_flat).pow(2), (v_clip - ret_flat).pow(2)).mean()
            else:
                value_loss = (ret_flat - values).pow(2).mean()

            recon_loss = (height_recon_seq - obs_seq["height_scan"]).pow(2).mean()
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + self.height_recon_loss_coef * recon_loss
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            params = [p for group in self.optimizer.param_groups for p in group["params"] if p.requires_grad]
            nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()

            totals["value"] += float(value_loss.item())
            totals["surrogate"] += float(surrogate_loss.item())
            totals["entropy"] += float(entropy.mean().item())
            totals["height_recon_mse"] += float(recon_loss.item())
            num_updates += 1

        self.storage.clear()
        return {k: v / max(1, num_updates) for k, v in totals.items()}

    def _adapt_learning_rate(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma[mask] / old_sigma[mask] + 1.0e-5)
                + (torch.square(old_sigma[mask]) + torch.square(old_mu[mask] - mu[mask]))
                / (2.0 * torch.square(sigma[mask]))
                - 0.5,
                dim=-1,
            )
            kl_mean = torch.mean(kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
            if self.gpu_global_rank == 0:
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                elif 0.0 < kl_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                lr_t = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(lr_t, src=0)
                self.learning_rate = lr_t.item()
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate


__all__ = ["VisionParkourAlgorithm"]
