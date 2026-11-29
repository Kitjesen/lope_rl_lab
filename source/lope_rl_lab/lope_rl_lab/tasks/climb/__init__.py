"""Lope blind high-platform climbing task registration."""
try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

from lope_rl_lab.tasks.climb.config import CLIMB_TASK_ID


def register_climb_tasks():
    """Register the Lope blind high-platform climbing Gym environment."""
    if gym is None:
        raise ModuleNotFoundError("gymnasium is required to register Lope Gym tasks")
    gym.register(
        id=CLIMB_TASK_ID,
        entry_point="lope_rl_lab.tasks.locomotion:make_env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "lope_rl_lab.tasks.climb.env_cfg:LopeClimbHighPlatformEnvCfg",
            "play_env_cfg_entry_point": "lope_rl_lab.tasks.climb.env_cfg:LopeClimbHighPlatformPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "lope_rl_lab.tasks.climb.agents.rsl_rl_moe_cts_cfg:LopeClimbMoeCtsRunnerCfg",
        },
    )


if gym is not None:
    register_climb_tasks()
