"""Single-arm Franka Emika Panda MuJoCo dual-task simulation package.

Public entrypoints (conforming to ``env_spec.json``):
- ``make_env(task_name, render_width=640, render_height=480) -> SimEnv``
- ``SimEnv``, ``WaterCarryEnv``, ``LunchboxGraspEnv``
- ``AI_OBSERVATION_WHITELIST``, ``FORBIDDEN_AI_KEYS``
"""

from __future__ import annotations

from .base_arm_env import AI_OBSERVATION_WHITELIST, FORBIDDEN_AI_KEYS, SimEnv
from .ik_controller import SPEED_PROFILES, STEP_SIZE_PRESETS
from .task_lunchbox_grasp import LUNCHBOX_VARIANTS, LunchboxGraspEnv
from .task_water_carry import WATER_CARRY_VARIANTS, WaterCarryEnv

AVAILABLE_TASKS = ("water_carry", "lunchbox_grasp")


def make_env(
    task_name: str,
    render_width: int = 640,
    render_height: int = 480,
) -> SimEnv:
    """Create a MuJoCo single-arm simulation environment by task name."""
    key = str(task_name).strip().lower()
    if key == "water_carry":
        return WaterCarryEnv(render_width=render_width, render_height=render_height)
    if key == "lunchbox_grasp":
        return LunchboxGraspEnv(render_width=render_width, render_height=render_height)
    raise ValueError(
        f"Unknown task_name '{task_name}'. Expected one of {AVAILABLE_TASKS}"
    )


__all__ = [
    "AI_OBSERVATION_WHITELIST",
    "AVAILABLE_TASKS",
    "FORBIDDEN_AI_KEYS",
    "LUNCHBOX_VARIANTS",
    "LunchboxGraspEnv",
    "SPEED_PROFILES",
    "STEP_SIZE_PRESETS",
    "SimEnv",
    "WATER_CARRY_VARIANTS",
    "WaterCarryEnv",
    "make_env",
]
