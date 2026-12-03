"""MoE-CTS runner configuration for Lope blind high-platform climbing."""
from isaaclab.utils import configclass

from lope_rl_lab.tasks.climb.config import (
    CLIMB_ENTROPY_COEF,
    CLIMB_EXPERIMENT_NAME,
    CLIMB_SAVE_INTERVAL,
    CLIMB_STUDENT_LATENT_LOSS_COEF,
    CLIMB_STUDENT_PPO_GRAD,
    CLIMB_TEACHER_ENV_RATIO,
)
from lope_rl_lab.tasks.locomotion.agents.rsl_rl_moe_cts_cfg import LopeLocomotionMoeCtsRunnerCfg


@configclass
class LopeClimbMoeCtsRunnerCfg(LopeLocomotionMoeCtsRunnerCfg):
    """Shares identical 450-D/275-D MoE-CTS architecture so locomotion weights warm-start cleanly."""

    experiment_name = CLIMB_EXPERIMENT_NAME
    save_interval = CLIMB_SAVE_INTERVAL

    def __post_init__(self):
        parent = getattr(super(), "__post_init__", None)
        if callable(parent):
            parent()
        self.algorithm.teacher_env_ratio = CLIMB_TEACHER_ENV_RATIO
        self.algorithm.student_ppo_grad = CLIMB_STUDENT_PPO_GRAD
        self.algorithm.student_latent_loss_coef = CLIMB_STUDENT_LATENT_LOSS_COEF
        self.algorithm.entropy_coef = CLIMB_ENTROPY_COEF
