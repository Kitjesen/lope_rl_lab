"""Lope vision-based all-terrain & parkour Gym task registrations."""
try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from lope_rl_lab.tasks.vision.config import (
    VISION_E2E_TASK_ID,
    VISION_STUDENT_TASK_ID,
    VISION_TEACHER_TASK_ID,
)


def register_vision_tasks():
    """Register Teacher, Student, and Single-Stage PIE-START E2E Lope Vision Parkour tasks."""
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Lope Vision tasks")
    gym.register(
        id=VISION_TEACHER_TASK_ID,
        entry_point="lope_rl_lab.tasks.locomotion:make_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionTeacherEnvCfg",
            "play_env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionTeacherPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "lope_rl_lab.tasks.vision.agents.rsl_rl_vision_cfg:LopeVisionTeacherRunnerCfg",
        },
    )
    gym.register(
        id=VISION_STUDENT_TASK_ID,
        entry_point="lope_rl_lab.tasks.locomotion:make_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionStudentEnvCfg",
            "play_env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionStudentPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "lope_rl_lab.tasks.vision.agents.rsl_rl_vision_cfg:LopeVisionStudentRunnerCfg",
        },
    )
    gym.register(
        id=VISION_E2E_TASK_ID,
        entry_point="lope_rl_lab.tasks.locomotion:make_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionE2EEnvCfg",
            "play_env_cfg_entry_point": "lope_rl_lab.tasks.vision.env_cfg:LopeVisionE2EPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "lope_rl_lab.tasks.vision.agents.rsl_rl_vision_cfg:LopeVisionE2ERunnerCfg",
        },
    )


if gym is not None:
    register_vision_tasks()
