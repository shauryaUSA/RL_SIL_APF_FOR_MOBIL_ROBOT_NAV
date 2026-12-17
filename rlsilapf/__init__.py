"""RL + Self-Imitation Learning + Artificial Potential Fields for mobile robot navigation."""

import gymnasium as gym

from .config import Config, load_config  # noqa: F401
from .envs.nav_env import APFPriorWrapper, APFResidualWrapper, NavEnv, make_env  # noqa: F401

if "RobotNav-v0" not in gym.registry:
    gym.register(id="RobotNav-v0", entry_point="rlsilapf.envs.nav_env:NavEnv")

__version__ = "0.1.0"
