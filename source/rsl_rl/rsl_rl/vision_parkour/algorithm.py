"""Unified Vision Parkour algorithm: Teacher PPO, Student DAgger/PPO, and Single-Stage PIE-START E2E PPO."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.base.base_algorithm import BaseAlgorithm

from .modules import ActorCriticVisionE2E, ActorCriticVisionParkour
from .storage import VisionRolloutStorage


class VisionParkourAlgorithm(BaseAlgorithm):
    """Handles Teacher PPO, Student DAgger/PPO, and Single-Stage PIE-START E2E Depth+GRU PPO."""

    policy: ActorCriticVisionParkour | ActorCriticVisionE2E

    def __init__(
        self,
        policy: ActorCriticVisionParkour | ActorCriticVisionE2E,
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
        min_learning_rate: float = 1.0e-5,
        max_learning_rate: float = 3.0e-3,
        vision_lr_ratio: float = 0.5,
        vision_max_learning_rate: float = 5.0e-4,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        # Auxiliary PIE-START losses
        height_recon_loss_coef: float = 0.5,
        vel_loss_coef: float = 0.5,
        foot_clearance_loss_coef: float = 0.5,
        next_obs_loss_coef: float = 0.25,
        kl_loss_coef: float = 0.01,
        kl_warmup_iters: int = 200,
        height_scan_weights: torch.Tensor | None = None,
        # Student DAgger hyperparameters
        student_learning_rate: float = 1.0e-3,
        student_num_epochs: int = 4,
        student_num_mini_batches: int = 4,
        action_loss_coef: float = 1.0,
        latent_loss_coef: float = 1.0,
        dagger_finetune_actor: bool = False,
        dagger_teacher_blend_iters: int = 50,
        device: str = "cpu",
        symmetry: Any | None = None,
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if mode not in {"teacher_ppo", "student_dagger", "student_ppo", "e2e_pie_ppo"}:
            raise ValueError(f"Unsupported vision parkour mode {mode!r}.")
        if mode == "e2e_pie_ppo":
            if not isinstance(policy, ActorCriticVisionE2E):
                raise TypeError(
                    f"Mode 'e2e_pie_ppo' requires ActorCriticVisionE2E, got {type(policy).__name__}."
                )
        else:
            if not isinstance(policy, ActorCriticVisionParkour):
                raise TypeError(
                    f"Mode {mode!r} requires ActorCriticVisionParkour, got {type(policy).__name__}."
                )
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
        self.min_learning_rate = float(min_learning_rate)
        self.max_learning_rate = float(max_learning_rate)
        self.vision_lr_ratio = float(vision_lr_ratio)
        self.vision_max_learning_rate = float(vision_max_learning_rate)

        self.height_recon_loss_coef = float(height_recon_loss_coef)
        self.vel_loss_coef = float(vel_loss_coef)
        self.foot_clearance_loss_coef = float(foot_clearance_loss_coef)
        self.next_obs_loss_coef = float(next_obs_loss_coef)
        self.kl_loss_coef = float(kl_loss_coef)
        self.kl_warmup_iters = int(kl_warmup_iters)

        if height_scan_weights is not None:
            w = torch.as_tensor(height_scan_weights, dtype=torch.float32, device=self.device).reshape(-1)
            if w.shape[0] != int(policy.num_height_scan):
                raise ValueError(
                    f"height_scan_weights length {w.shape[0]} != num_height_scan {policy.num_height_scan}."
                )
            self.height_scan_weights = w / w.mean().clamp(min=1.0e-6)
        else:
            self.height_scan_weights = torch.ones(int(policy.num_height_scan), dtype=torch.float32, device=self.device)

        self.student_learning_rate = float(student_learning_rate)
        self.student_num_epochs = int(student_num_epochs)
        self.student_num_mini_batches = int(student_num_mini_batches)
        self.action_loss_coef = float(action_loss_coef)
        self.latent_loss_coef = float(latent_loss_coef)
        self.dagger_finetune_actor = bool(dagger_finetune_actor)
        self.dagger_teacher_blend_iters = int(dagger_teacher_blend_iters)
        self._update_step = 0

        if self.mode == "e2e_pie_ppo":
            assert isinstance(self.policy, ActorCriticVisionE2E)
            core_params: list[nn.Parameter] = [
                *self.policy.proprio_encoder.parameters(),
                *self.policy.actor.parameters(),
                *self.policy.critic.parameters(),
            ]
            if hasattr(self.policy, "std"):
                core_params.append(self.policy.std)
            elif hasattr(self.policy, "log_std"):
                core_params.append(self.policy.log_std)
            vision_params = list(self.policy.depth_encoder.parameters())
            self.vision_learning_rate = self._compute_vision_lr(self.learning_rate)
            opt_params: list[dict[str, Any]] = [
                {"params": core_params, "lr": self.learning_rate, "group_name": "core_ppo"},
                {"params": vision_params, "lr": self.vision_learning_rate, "group_name": "vision_encoder"},
            ]
            self.optimizer = optim.Adam(opt_params, lr=self.learning_rate, betas=betas, weight_decay=weight_decay)
        elif self.mode == "teacher_ppo":
            assert isinstance(self.policy, ActorCriticVisionParkour)
            opt_params = [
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
            assert isinstance(self.policy, ActorCriticVisionParkour)
            assert self.policy.depth_encoder is not None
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
            assert isinstance(self.policy, ActorCriticVisionParkour)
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

    def _compute_vision_lr(self, ppo_lr: float) -> float:
        return max(self.min_learning_rate, min(self.vision_max_learning_rate, self.vision_lr_ratio * float(ppo_lr)))

    def current_beta_kl(self) -> float:
        """Linearly warm up beta-VAE KL weight from 0.0 -> kl_loss_coef over kl_warmup_iters."""
        if self.kl_loss_coef <= 0.0:
            return 0.0
        if self.kl_warmup_iters <= 0:
            return self.kl_loss_coef
        step_idx = max(0, self._update_step - 1)
        frac = min(1.0, float(step_idx) / float(self.kl_warmup_iters))
        return self.kl_loss_coef * frac

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.mode == "e2e_pie_ppo":
            assert isinstance(self.policy, ActorCriticVisionE2E)
            if self.storage.step == 0:
                self.storage.set_init_hidden(self.policy.get_student_hidden(self.num_envs, self.device))
                if self.symmetry is not None:
                    self.storage.set_init_hidden_mirror(self.policy.get_mirror_hidden(self.num_envs, self.device))
            actions, vae_eps = self.policy.act_e2e_step(obs, deterministic=False)
            actions = actions.detach()
            if self.symmetry is not None:
                mirrored_depth = self.symmetry.mirror_depth(obs["depth"])
                mirrored_single_obs = self.symmetry.mirror_frame(obs["single_obs"])
                self.policy.step_mirror_hidden(mirrored_depth, mirrored_single_obs)
            self.transition.actions = actions
            self.transition.values = self.policy.evaluate(obs).detach()
            self.transition.actions_log_prob = self.policy.get_actions_log_prob(actions).detach()
            self.transition.action_mean = self.policy.action_mean.detach()
            self.transition.action_sigma = self.policy.action_std.detach()
            self.transition.vae_eps = vae_eps.detach()
            self.transition.observations = obs
            return actions

        assert isinstance(self.policy, ActorCriticVisionParkour)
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
                use_teacher = torch.rand(self.num_envs, 1, device=self.device) < teacher_prob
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
        if self.mode == "e2e_pie_ppo":
            return self._update_e2e_pie_ppo()
        if self.mode == "teacher_ppo":
            return self._update_teacher_ppo()
        if self.mode == "student_dagger":
            return self._update_student_dagger()
        return self._update_student_ppo()

    def _e2e_sequence_forward(
        self,
        obs_seq: TensorDict,
        actions_seq: torch.Tensor,
        target_values_seq: torch.Tensor,
        advantages_seq: torch.Tensor,
        returns_seq: torch.Tensor,
        old_log_prob_seq: torch.Tensor,
        old_mu_seq: torch.Tensor,
        old_sigma_seq: torch.Tensor,
        dones_seq: torch.Tensor,
        init_h: torch.Tensor | None,
        vae_eps_seq: torch.Tensor | None,
        *,
        is_original: bool,
        beta_kl: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        assert isinstance(self.policy, ActorCriticVisionE2E)
        seq_len, batch_size = obs_seq["single_obs"].shape[0], obs_seq["single_obs"].shape[1]
        tb = seq_len * batch_size

        single_obs_seq = self.policy.single_obs_normalizer(obs_seq["single_obs"])
        depth_seq = obs_seq["depth"].float()
        enc = self.policy.depth_encoder.forward_sequence(
            depth_seq,
            single_obs_seq,
            dones_seq,
            init_hidden=init_h,
            sample_latent=True,
            vae_eps_seq=vae_eps_seq,
        )
        v_hat_seq = enc["v_hat"]
        c_hat_seq = enc["c_hat"]
        z_terrain_seq = enc["z_terrain"]
        h_map_hat_seq = enc["h_map_hat"]
        z_impl_seq = enc["z_impl"]
        vae_mu_seq = enc["vae_mu"]
        vae_logvar_seq = enc["vae_logvar"]

        # Proprio MoE + Actor + Privileged Critic over flattened (T * B)
        policy_flat = obs_seq["policy"].reshape(tb, -1)
        critic_flat = obs_seq["critic"].reshape(tb, -1)
        z_proprio_flat, gating_flat = self.policy.encode_proprio_tensor(policy_flat)

        actor_in = self.policy.build_actor_input(
            single_obs_seq.reshape(tb, -1),
            v_hat_seq.reshape(tb, -1),
            c_hat_seq.reshape(tb, -1),
            z_proprio_flat,
            z_terrain_seq.reshape(tb, -1),
            z_impl_seq.reshape(tb, -1),
        )
        self.policy._update_distribution(actor_in)

        actions_flat = actions_seq.reshape(tb, -1)
        log_prob = self.policy.get_actions_log_prob(actions_flat)
        values = self.policy.evaluate_critic_tensor(critic_flat)
        mu = self.policy.action_mean
        sigma = self.policy.action_std
        entropy = self.policy.entropy

        if is_original:
            old_mu_flat = old_mu_seq.reshape(tb, -1)
            old_sigma_flat = old_sigma_seq.reshape(tb, -1)
            all_mask = torch.ones(tb, dtype=torch.bool, device=self.device)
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

        # MoE load balancing across 8 proprio experts
        mean_u = gating_flat.mean(dim=0)
        lb_loss = (mean_u - torch.full_like(mean_u, 1.0 / gating_flat.shape[1])).pow(2).mean()

        # Explicit estimation losses: spatially weighted 273-D elevation + base lin vel + foot clearance
        height_gt = obs_seq["height_scan"]
        sq_h = (h_map_hat_seq - height_gt).pow(2)
        hmap_loss = (sq_h * self.height_scan_weights.view(1, 1, -1)).mean()
        with torch.no_grad():
            hmap_mae_m = (h_map_hat_seq - height_gt).abs().mean()

        vel_gt = obs_seq["critic"][..., 0 : self.policy.explicit_vel_dim]
        vel_loss = (v_hat_seq - vel_gt).pow(2).mean()

        clear_gt = obs_seq["foot_clearance"]
        clear_loss = (c_hat_seq - clear_gt).pow(2).mean()

        # Implicit beta-VAE dynamics: masked next-step single_obs prediction (t = 0..T-2, zero leak across dones)
        if seq_len >= 2:
            o_next_hat = self.policy.depth_encoder.predict_next_obs(
                z_impl_seq, v_hat_seq, single_obs_seq, actions_seq
            )
            o_next_gt = single_obs_seq[1:].detach()
            valid_mask = 1.0 - dones_seq[:-1].reshape(seq_len - 1, batch_size).to(dtype=single_obs_seq.dtype)
            per_step_mse = (o_next_hat - o_next_gt).pow(2).mean(dim=-1)
            ot1_loss = (per_step_mse * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
        else:
            ot1_loss = torch.zeros((), device=self.device, dtype=single_obs_seq.dtype)

        kl_loss = -0.5 * torch.mean(1.0 + vae_logvar_seq - vae_mu_seq.pow(2) - torch.exp(vae_logvar_seq))

        shared_loss = (
            surrogate_loss
            + self.value_loss_coef * value_loss
            + self.load_balance_coef * lb_loss
            + self.height_recon_loss_coef * hmap_loss
            + self.vel_loss_coef * vel_loss
            + self.foot_clearance_loss_coef * clear_loss
            + self.next_obs_loss_coef * ot1_loss
            + beta_kl * kl_loss
        )
        entropy_mean = entropy.mean()
        metrics = {
            "value": float(value_loss.item()),
            "surrogate": float(surrogate_loss.item()),
            "entropy": float(entropy_mean.item()),
            "load_balance": float(lb_loss.item()),
            "height_recon_mse": float(hmap_loss.item()),
            "height_recon_mae_m": float(hmap_mae_m.item()),
            "vel_mse": float(vel_loss.item()),
            "foot_clearance_mse": float(clear_loss.item()),
            "next_obs_mse": float(ot1_loss.item()),
            "vae_kl": float(kl_loss.item()),
        }
        return shared_loss, entropy_mean, metrics

    def _update_e2e_pie_ppo(self) -> dict[str, float]:
        assert isinstance(self.policy, ActorCriticVisionE2E)
        beta_kl = self.current_beta_kl()
        totals = {
            "value": 0.0,
            "surrogate": 0.0,
            "entropy": 0.0,
            "load_balance": 0.0,
            "height_recon_mse": 0.0,
            "height_recon_mae_m": 0.0,
            "vel_mse": 0.0,
            "foot_clearance_mse": 0.0,
            "next_obs_mse": 0.0,
            "vae_kl": 0.0,
            "vae_beta": 0.0,
            "vision_lr": 0.0,
        }
        num_updates = 0

        for batch in self.storage.e2e_sequence_mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        ):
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
                init_h_mirror,
                vae_eps_seq,
            ) = batch

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_seq = (advantages_seq - advantages_seq.mean()) / (advantages_seq.std() + 1e-8)

            self.optimizer.zero_grad(set_to_none=True)

            # Pass 1: Original trajectory (KL adaptation + entropy strictly on original samples)
            shared_orig, entropy_orig, metrics_orig = self._e2e_sequence_forward(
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
                vae_eps_seq,
                is_original=True,
                beta_kl=beta_kl,
            )

            if self.symmetry is not None:
                # Sequential gradient accumulation keeps peak activation VRAM strictly 1.0x!
                loss_pass1 = 0.5 * shared_orig - self.entropy_coef * entropy_orig
                loss_pass1.backward()

                # Pass 2: Sagittal-mirrored trajectory with exact shadow mirror init_hidden
                obs_seq_m = self.symmetry.mirror_obs_sequence(obs_seq)
                actions_seq_m = self.symmetry.mirror_actions(actions_seq)
                old_mu_seq_m = self.symmetry.mirror_actions(old_mu_seq)
                old_sigma_seq_m = self.symmetry.permute_actions(old_sigma_seq)
                shared_mir, _, metrics_mir = self._e2e_sequence_forward(
                    obs_seq_m,
                    actions_seq_m,
                    target_values_seq,
                    advantages_seq,
                    returns_seq,
                    old_log_prob_seq,
                    old_mu_seq_m,
                    old_sigma_seq_m,
                    dones_seq,
                    init_h_mirror,
                    vae_eps_seq=None,
                    is_original=False,
                    beta_kl=beta_kl,
                )
                loss_pass2 = 0.5 * shared_mir
                loss_pass2.backward()

                for k in (
                    "value",
                    "surrogate",
                    "load_balance",
                    "height_recon_mse",
                    "height_recon_mae_m",
                    "vel_mse",
                    "foot_clearance_mse",
                    "next_obs_mse",
                    "vae_kl",
                ):
                    totals[k] += 0.5 * (metrics_orig[k] + metrics_mir[k])
                totals["entropy"] += metrics_orig["entropy"]
            else:
                loss = shared_orig - self.entropy_coef * entropy_orig
                loss.backward()
                for k, v in metrics_orig.items():
                    totals[k] += v

            if self.is_multi_gpu:
                self.reduce_parameters()
            params = [p for group in self.optimizer.param_groups for p in group["params"] if p.requires_grad]
            nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()
            self.policy.clamp_std_param_()

            totals["vae_beta"] += beta_kl
            totals["vision_lr"] += self.vision_learning_rate
            num_updates += 1

        self.storage.clear()
        return {k: v / max(1, num_updates) for k, v in totals.items()}

    def _update_teacher_ppo(self) -> dict[str, float]:
        assert isinstance(self.policy, ActorCriticVisionParkour)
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
        assert isinstance(self.policy, ActorCriticVisionParkour)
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
        assert isinstance(self.policy, ActorCriticVisionParkour)
        assert self.policy.depth_encoder is not None
        seq_len, batch_size = obs_seq["single_obs"].shape[0], obs_seq["single_obs"].shape[1]
        single_obs_seq = self.policy.single_obs_normalizer(obs_seq["single_obs"])
        z_terrain_hat, height_recon_hat, _ = self.policy.depth_encoder.forward_sequence(
            obs_seq["depth"],
            single_obs_seq,
            dones_seq,
            init_hidden=init_h,
        )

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
        assert isinstance(self.policy, ActorCriticVisionParkour)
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
                    self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                elif 0.0 < kl_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                lr_t = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(lr_t, src=0)
                self.learning_rate = lr_t.item()

            if self.mode == "e2e_pie_ppo":
                self.vision_learning_rate = self._compute_vision_lr(self.learning_rate)
                for param_group in self.optimizer.param_groups:
                    if param_group.get("group_name") == "vision_encoder":
                        param_group["lr"] = self.vision_learning_rate
                    else:
                        param_group["lr"] = self.learning_rate
            else:
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate


__all__ = ["VisionParkourAlgorithm"]
