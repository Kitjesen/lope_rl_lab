"""Lope vision-based all-terrain & parkour Gym task registrations."""
try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from lope_rl_lab.tasks.vision.config import VISION_STUDENT_TASK_ID, VISION_TEACHER_TASK_ID


def register_vision_tasks():
    """Register Stage 1 (Teacher) and Stage 2 (Depth-Camera Student) Lope Vision Parkour tasks."""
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


if gym is not None:
    register_vision_tasks()
