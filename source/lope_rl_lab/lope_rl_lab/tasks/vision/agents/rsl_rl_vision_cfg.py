"""Runner configurations for Lope Vision (Teacher PPO, Student DAgger, and Single-Stage PIE-START E2E)."""
from __future__ import annotations

from isaaclab.utils import configclass
from rsl_rl.vision_parkour.config import (
    RslRlVisionE2EActorCriticCfg,
    RslRlVisionParkourActorCriticCfg,
    RslRlVisionParkourAlgorithmCfg,
    RslRlVisionParkourRunnerCfg,
    VisionSymmetryCfg,
)

from lope_rl_lab.tasks.vision.config import (
    VISION_DEPTH_FEATURE_DIM,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_WIDTH,
    VISION_E2E_EXPERIMENT_NAME,
    VISION_E2E_MAX_ITERATIONS,
    VISION_EXPERTS,
    VISION_EXPLICIT_VEL_DIM,
    VISION_FOOT_CLEARANCE_DIM,
    VISION_GRU_HIDDEN_DIM,
    VISION_HEIGHT_RAYS,
    VISION_IMPLICIT_LATENT_DIM,
    VISION_PROPRIO_LATENT_DIM,
    VISION_ROLLOUT_STEPS,
    VISION_SAVE_INTERVAL,
    VISION_STUDENT_EXPERIMENT_NAME,
    VISION_STUDENT_MAX_ITERATIONS,
    VISION_TEACHER_EXPERIMENT_NAME,
    VISION_TEACHER_MAX_ITERATIONS,
    VISION_TERRAIN_LATENT_DIM,
)


@configclass
class LopeVisionTeacherRunnerCfg(RslRlVisionParkourRunnerCfg):
    """Stage 1 Oracle Teacher runner (16,384 envs, factorized proprio MoE + 273-D height_scan PPO)."""

    num_steps_per_env = VISION_ROLLOUT_STEPS
    max_iterations = VISION_TEACHER_MAX_ITERATIONS
    clip_actions = None
    clip_rewards = 10.0
    save_interval = VISION_SAVE_INTERVAL
    log_interval = 1
    experiment_name = VISION_TEACHER_EXPERIMENT_NAME
    obs_groups = {
        "policy": ["policy"],
        "single_obs": ["single_obs"],
        "height_scan": ["height_scan"],
        "critic": ["critic"],
    }
    policy = RslRlVisionParkourActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        proprio_encoder_hidden_dims=[512, 256, 256],
        terrain_encoder_hidden_dims=[256, 128],
        expert_num=VISION_EXPERTS,
        proprio_latent_dim=VISION_PROPRIO_LATENT_DIM,
        terrain_latent_dim=VISION_TERRAIN_LATENT_DIM,
        activation="elu",
        norm_type="l2norm",
        use_vision_student=False,
    )
    algorithm = RslRlVisionParkourAlgorithmCfg(
        mode="teacher_ppo",
        value_loss_coef=1.0,
        load_balance_coef=0.01,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=VisionSymmetryCfg(
            use_symmetric_augmentation=True,
            symmetry_class="lope_rl_lab.tasks.vision.mdp.symmetry:LopeVisionSymmetry",
        ),
    )


@configclass
class LopeVisionStudentRunnerCfg(RslRlVisionParkourRunnerCfg):
    """Stage 2 End-to-End Depth-Camera Student runner (4,096 envs, DepthCNN + GRU Online DAgger)."""

    num_steps_per_env = VISION_ROLLOUT_STEPS
    max_iterations = VISION_STUDENT_MAX_ITERATIONS
    clip_actions = None
    clip_rewards = 10.0
    save_interval = VISION_SAVE_INTERVAL
    log_interval = 1
    experiment_name = VISION_STUDENT_EXPERIMENT_NAME
    obs_groups = {
        "policy": ["policy"],
        "single_obs": ["single_obs"],
        "height_scan": ["height_scan"],
        "critic": ["critic"],
        "depth": ["depth"],
    }
    policy = RslRlVisionParkourActorCriticCfg(
        init_noise_std=0.5,
        noise_std_type="scalar",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        proprio_encoder_hidden_dims=[512, 256, 256],
        terrain_encoder_hidden_dims=[256, 128],
        expert_num=VISION_EXPERTS,
        proprio_latent_dim=VISION_PROPRIO_LATENT_DIM,
        terrain_latent_dim=VISION_TERRAIN_LATENT_DIM,
        activation="elu",
        norm_type="l2norm",
        use_vision_student=True,
        depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
        depth_feature_dim=VISION_DEPTH_FEATURE_DIM,
        gru_hidden_dim=VISION_GRU_HIDDEN_DIM,
        height_recon_dim=VISION_HEIGHT_RAYS,
    )
    algorithm = RslRlVisionParkourAlgorithmCfg(
        mode="student_dagger",
        student_learning_rate=1.0e-3,
        student_num_epochs=4,
        student_num_mini_batches=4,
        action_loss_coef=1.0,
        latent_loss_coef=1.0,
        height_recon_loss_coef=0.5,
        dagger_finetune_actor=False,
        dagger_teacher_blend_iters=50,
        max_grad_norm=1.0,
        symmetry_cfg=VisionSymmetryCfg(
            use_symmetric_augmentation=True,
            symmetry_class="lope_rl_lab.tasks.vision.mdp.symmetry:LopeVisionSymmetry",
        ),
    )


@configclass
class LopeVisionE2ERunnerCfg(RslRlVisionParkourRunnerCfg):
    """Single-stage PIE-START Asymmetric Depth+GRU runner (4,096 envs, ~17.3 GB VRAM on RTX 5090)."""

    num_steps_per_env = VISION_ROLLOUT_STEPS
    max_iterations = VISION_E2E_MAX_ITERATIONS
    clip_actions = None
    clip_rewards = 10.0
    save_interval = VISION_SAVE_INTERVAL
    log_interval = 1
    experiment_name = VISION_E2E_EXPERIMENT_NAME
    obs_groups = {
        "policy": ["policy"],
        "single_obs": ["single_obs"],
        "height_scan": ["height_scan"],
        "critic": ["critic"],
        "depth": ["depth"],
        "foot_clearance": ["foot_clearance"],
    }
    policy = RslRlVisionE2EActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        state_dependent_std=False,
        min_noise_std=0.05,
        max_noise_std=2.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        proprio_encoder_hidden_dims=[512, 256, 256],
        expert_num=VISION_EXPERTS,
        proprio_latent_dim=VISION_PROPRIO_LATENT_DIM,
        terrain_latent_dim=VISION_TERRAIN_LATENT_DIM,
        implicit_latent_dim=VISION_IMPLICIT_LATENT_DIM,
        explicit_vel_dim=VISION_EXPLICIT_VEL_DIM,
        foot_clearance_dim=VISION_FOOT_CLEARANCE_DIM,
        depth_shape=(VISION_DEPTH_HEIGHT, VISION_DEPTH_WIDTH),
        depth_feature_dim=VISION_DEPTH_FEATURE_DIM,
        gru_hidden_dim=VISION_GRU_HIDDEN_DIM,
        height_recon_dim=VISION_HEIGHT_RAYS,
        activation="elu",
        norm_type="l2norm",
        vae_logvar_clamp=(-6.0, 2.0),
        vae_init_logvar=-2.0,
    )
    algorithm = RslRlVisionParkourAlgorithmCfg(
        mode="e2e_pie_ppo",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        load_balance_coef=0.20,
        height_recon_loss_coef=1.5,
        vel_loss_coef=0.5,
        foot_clearance_loss_coef=0.5,
        next_obs_loss_coef=0.25,
        kl_loss_coef=0.01,
        kl_warmup_iters=200,
        num_learning_epochs=4,
        num_mini_batches=8,
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-5,
        max_learning_rate=3.0e-3,
        vision_lr_ratio=0.5,
        vision_max_learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        store_depth_fp16=True,
        symmetry_cfg=VisionSymmetryCfg(
            use_symmetric_augmentation=True,
            symmetry_class="lope_rl_lab.tasks.vision.mdp.symmetry:LopeVisionSymmetry",
        ),
    )


__all__ = [
    "LopeVisionE2ERunnerCfg",
    "LopeVisionStudentRunnerCfg",
    "LopeVisionTeacherRunnerCfg",
]
