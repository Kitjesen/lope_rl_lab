"""Configuration dataclasses for Vision Parkour RL (Teacher/Student & Single-Stage PIE-START E2E)."""

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from rsl_rl.base.base_runner_config import RslRlBaseRunnerCfg


@configclass
class VisionSymmetryCfg:
    """Sagittal left-right symmetry augmentation configuration."""

    use_symmetric_augmentation: bool = True
    symmetry_class: str = MISSING  # type: ignore[assignment]


@configclass
class RslRlVisionParkourActorCriticCfg:
    """Factorized Teacher/Student Vision Parkour network configuration."""

    class_name: str = "rsl_rl.vision_parkour.modules:ActorCriticVisionParkour"
    init_noise_std: float = 1.0
    noise_std_type: Literal["scalar", "log"] = "scalar"
    state_dependent_std: bool = False
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    critic_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    proprio_encoder_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    terrain_encoder_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    expert_num: int = 8
    proprio_latent_dim: int = 32
    terrain_latent_dim: int = 64
    activation: str = "elu"
    norm_type: Literal["l2norm", "simnorm"] = "l2norm"
    # Stage 2 vision student fields (ignored when use_vision_student=False)
    use_vision_student: bool = False
    depth_shape: tuple[int, int] = (36, 64)
    depth_feature_dim: int = 128
    gru_hidden_dim: int = 256
    height_recon_dim: int = 273


@configclass
class RslRlVisionE2EActorCriticCfg:
    """Single-stage PIE-START Asymmetric Depth+GRU Actor-Critic network configuration."""

    class_name: str = "rsl_rl.vision_parkour.modules:ActorCriticVisionE2E"
    init_noise_std: float = 1.0
    noise_std_type: Literal["scalar", "log"] = "scalar"
    state_dependent_std: bool = False
    min_noise_std: float = 0.05
    max_noise_std: float = 2.0
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    critic_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    proprio_encoder_hidden_dims: list[int] = MISSING  # type: ignore[assignment]
    expert_num: int = 8
    proprio_latent_dim: int = 32
    terrain_latent_dim: int = 64
    implicit_latent_dim: int = 16
    explicit_vel_dim: int = 3
    foot_clearance_dim: int = 4
    depth_shape: tuple[int, int] = (36, 64)
    depth_feature_dim: int = 128
    gru_hidden_dim: int = 256
    height_recon_dim: int = 273
    activation: str = "elu"
    norm_type: Literal["l2norm", "simnorm"] = "l2norm"
    vae_logvar_clamp: tuple[float, float] = (-6.0, 2.0)
    vae_init_logvar: float = -2.0


@configclass
class RslRlVisionParkourAlgorithmCfg:
    """Algorithm hyperparameters for Teacher PPO, Student DAgger/PPO, and Single-Stage PIE-START E2E PPO."""

    class_name: str = "rsl_rl.vision_parkour.algorithm:VisionParkourAlgorithm"
    mode: Literal["teacher_ppo", "student_dagger", "student_ppo", "e2e_pie_ppo"] = "teacher_ppo"
    # PPO parameters
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.004
    load_balance_coef: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 3.0e-3
    vision_lr_ratio: float = 0.5
    vision_max_learning_rate: float = 5.0e-4
    schedule: Literal["adaptive", "fixed"] = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    normalize_advantage_per_mini_batch: bool = False
    # Auxiliary PIE-START estimation losses
    height_recon_loss_coef: float = 0.5
    vel_loss_coef: float = 0.5
    foot_clearance_loss_coef: float = 0.5
    next_obs_loss_coef: float = 0.25
    kl_loss_coef: float = 0.01
    kl_warmup_iters: int = 200
    store_depth_fp16: bool = False
    # Stage 2 Online Recurrent DAgger distillation parameters
    student_learning_rate: float = 1.0e-3
    student_num_epochs: int = 4
    student_num_mini_batches: int = 4
    action_loss_coef: float = 1.0
    latent_loss_coef: float = 1.0
    dagger_finetune_actor: bool = False
    dagger_teacher_blend_iters: int = 50
    # Optional symmetry augmentation
    symmetry_cfg: VisionSymmetryCfg | None = None


@configclass
class RslRlVisionParkourRunnerCfg(RslRlBaseRunnerCfg):
    """Runner configuration for Lope Vision Parkour & Single-Stage E2E Vision."""

    class_name: str = "rsl_rl.vision_parkour.runner:VisionParkourRunner"
    policy: RslRlVisionParkourActorCriticCfg | RslRlVisionE2EActorCriticCfg = MISSING  # type: ignore[assignment]
    algorithm: RslRlVisionParkourAlgorithmCfg = MISSING  # type: ignore[assignment]
    teacher_checkpoint: str | None = None
