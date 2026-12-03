"""Configuration dataclasses for Vision Parkour RL (Teacher PPO & Depth+GRU Student DAgger/PPO)."""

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
class RslRlVisionParkourAlgorithmCfg:
    """Algorithm hyperparameters for Stage 1 Teacher PPO, Stage 2 DAgger, and Stage 2b Vision PPO."""

    class_name: str = "rsl_rl.vision_parkour.algorithm:VisionParkourAlgorithm"
    mode: Literal["teacher_ppo", "student_dagger", "student_ppo"] = "teacher_ppo"
    # PPO parameters (Stage 1 teacher_ppo & Stage 2b student_ppo)
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.004
    load_balance_coef: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: Literal["adaptive", "fixed"] = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    normalize_advantage_per_mini_batch: bool = False
    # Stage 2 Online Recurrent DAgger distillation parameters
    student_learning_rate: float = 1.0e-3
    student_num_epochs: int = 4
    student_num_mini_batches: int = 4
    action_loss_coef: float = 1.0
    latent_loss_coef: float = 1.0
    height_recon_loss_coef: float = 0.5
    dagger_finetune_actor: bool = False
    dagger_teacher_blend_iters: int = 50
    # Optional symmetry augmentation
    symmetry_cfg: VisionSymmetryCfg | None = None


@configclass
class RslRlVisionParkourRunnerCfg(RslRlBaseRunnerCfg):
    """Runner configuration for Lope Vision Parkour."""

    class_name: str = "rsl_rl.vision_parkour.runner:VisionParkourRunner"
    policy: RslRlVisionParkourActorCriticCfg = MISSING  # type: ignore[assignment]
    algorithm: RslRlVisionParkourAlgorithmCfg = MISSING  # type: ignore[assignment]
    teacher_checkpoint: str | None = None
