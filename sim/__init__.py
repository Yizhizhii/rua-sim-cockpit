"""Single-arm Franka Emika Panda MuJoCo dual-task simulation package.

Public entrypoints (conforming to ``env_spec.json``):
- ``make_env(task_name, render_width=640, render_height=480) -> SimEnv``
- ``SimEnv``, ``WaterCarryEnv``, ``LunchboxGraspEnv``
- ``AI_OBSERVATION_WHITELIST``, ``FORBIDDEN_AI_KEYS``
"""

from __future__ import annotations

from .base_arm_env import AI_OBSERVATION_WHITELIST, FORBIDDEN_AI_KEYS, SimEnv
from .ik_controller import SPEED_PROFILES, STEP_SIZE_PRESETS
from .task_fragile_cylinder import FRAGILE_CYLINDER_VARIANTS, FragileCylinderGraspEnv
from .task_fragile_flask import FRAGILE_FLASK_VARIANTS, FragileFlaskGraspEnv
from .task_giftbox_grasp import GIFTBOX_VARIANTS, GiftboxGraspEnv
from .task_lunchbox_grasp import LUNCHBOX_VARIANTS, LunchboxGraspEnv
from .task_mallet_grasp import MALLET_VARIANTS, MalletGraspEnv
from .task_saucepan_grasp import SAUCEPAN_VARIANTS, SaucepanGraspEnv
from .task_water_carry import WATER_CARRY_VARIANTS, WaterCarryEnv

AVAILABLE_TASKS = (
    "water_carry",
    "mallet_grasp",
    "saucepan_grasp",
    "fragile_cylinder_grasp",
    "fragile_flask_grasp",
)


def make_env(
    task_name: str,
    render_width: int = 640,
    render_height: int = 480,
) -> SimEnv:
    """Create a MuJoCo single-arm simulation environment by task name."""
    key = str(task_name).strip().lower()
    if key == "water_carry":
        return WaterCarryEnv(render_width=render_width, render_height=render_height)
    if key == "mallet_grasp":
        return MalletGraspEnv(render_width=render_width, render_height=render_height)
    if key == "saucepan_grasp":
        return SaucepanGraspEnv(render_width=render_width, render_height=render_height)
    if key == "fragile_cylinder_grasp":
        return FragileCylinderGraspEnv(render_width=render_width, render_height=render_height)
    if key == "fragile_flask_grasp":
        return FragileFlaskGraspEnv(render_width=render_width, render_height=render_height)
    if key == "lunchbox_grasp":
        return LunchboxGraspEnv(render_width=render_width, render_height=render_height)
    if key == "giftbox_grasp":
        return GiftboxGraspEnv(render_width=render_width, render_height=render_height)
    raise ValueError(
        f"Unknown task_name '{task_name}'. Expected one of {AVAILABLE_TASKS}"
    )


__all__ = [
    "AI_OBSERVATION_WHITELIST",
    "AVAILABLE_TASKS",
    "FORBIDDEN_AI_KEYS",
    "FRAGILE_CYLINDER_VARIANTS",
    "FRAGILE_FLASK_VARIANTS",
    "FragileCylinderGraspEnv",
    "FragileFlaskGraspEnv",
    "GIFTBOX_VARIANTS",
    "GiftboxGraspEnv",
    "LUNCHBOX_VARIANTS",
    "LunchboxGraspEnv",
    "MALLET_VARIANTS",
    "MalletGraspEnv",
    "SAUCEPAN_VARIANTS",
    "SaucepanGraspEnv",
    "SPEED_PROFILES",
    "STEP_SIZE_PRESETS",
    "SimEnv",
    "WATER_CARRY_VARIANTS",
    "WaterCarryEnv",
    "make_env",
]
