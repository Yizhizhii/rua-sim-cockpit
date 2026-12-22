"""Task 2: Heavy-Headed Workshop Mallet Grasp (``mallet_grasp``).

A non-cuboid, severely asymmetric center-of-mass manipulation benchmark:
- Heavy dark-steel cylindrical mallet head with brass striking faces (diameter 48 mm,
  length 90 mm > 80 mm max gripper opening, 380 g) mounted perpendicular to one end.
- Slender cylindrical oak wooden handle (diameter 23 mm, length 145 mm, 65 g) extending
  along the shaft axis.
- Starts at an oblique angle on the dark start pad while the Panda arm begins at a
  non-ideal hover pose (~10 cm offset in XY, higher Z, mild tilt & opposite yaw).

Three realistic physical failure modes for unguided zero-shot control:
1. Grasping the visual middle/tail of the wooden handle (far from the heavy head CoM)
   produces strong gravitational torque that pitches/spins the mallet downward out of
   the jaws (``object_tipped=True``).
2. Attempting to clamp across the 90 mm wide metal head (or unaligned yaw) collides with
   the oversized head (> 80 mm max jaw opening) and knocks the mallet aside.
3. Shallow/inaccurate Z descent misses the thin 23 mm cylindrical handle.

Supports variants: ``standard``, ``reversed_yaw``, ``shifted_pos``.
Strictly preserves the zero-privilege AI observation firewall.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

from .base_arm_env import SimEnv
from .ik_controller import mat_to_rpy
from .visual_assets import (
    add_crafted_rect_goal_tray,
    add_crafted_rect_start_mat,
    add_lathe_mesh,
)

MALLET_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.42, -0.17),
        "initial_yaw_deg": 48.0,
        "goal_xy_m": (0.45, 0.21),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.35, -0.09, 0.255),
        "arm_init_rpy_deg": (4.0, -5.0, -16.0),
    },
    "reversed_yaw": {
        "start_xy_m": (0.46, -0.16),
        "initial_yaw_deg": -132.0,
        "goal_xy_m": (0.43, 0.20),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.52, -0.09, 0.255),
        "arm_init_rpy_deg": (-4.0, 5.0, 18.0),
    },
    "shifted_pos": {
        "start_xy_m": (0.49, -0.13),
        "initial_yaw_deg": -52.0,
        "goal_xy_m": (0.41, 0.22),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.41, -0.20, 0.255),
        "arm_init_rpy_deg": (3.0, 4.0, -14.0),
    },
}


def _yaw_err_mod_180_deg(a_deg: float, b_deg: float) -> float:
    """Minimal angular error in [0, 90] deg between two 180-deg symmetric axes."""
    diff = (a_deg - b_deg + 90.0) % 180.0 - 90.0
    return abs(float(diff))


class MalletGraspEnv(SimEnv):
    """Franka Emika Panda heavy-headed workshop mallet grasp environment."""

    TASK_NAME: str = "mallet_grasp"
    TASK_INSTRUCTION: str = (
        "Grasp the heavy-headed cylindrical mallet steadily from the dark start pad, "
        "lift and carry it balanced onto the green goal tray on the right, and set it down."
    )

    # Heavy cylindrical mallet head (perpendicular to handle along local Y)
    HEAD_X_LOCAL: float = 0.068
    HEAD_RADIUS: float = 0.024
    HEAD_HALF_LEN: float = 0.045  # 90 mm total width (> 80 mm max gripper opening!)
    HEAD_MASS: float = 0.38

    # Slender cylindrical oak handle along local X
    HANDLE_X_TAIL: float = -0.092
    HANDLE_X_NECK: float = 0.044
    HANDLE_RADIUS: float = 0.0115  # 23 mm diameter
    HANDLE_Z_LOCAL: float = 0.024
    HANDLE_MASS: float = 0.065

    # Ideal balance-neck grasp offset along local X (right behind heavy head)
    NECK_GRASP_X_LOCAL: float = 0.032

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._obj_body_id: int = -1
        self._obj_qpos_adr: int = -1
        self._obj_dof_adr: int = -1

        self._active_start_xy: Tuple[float, float] = (0.42, -0.17)
        self._active_goal_xy: Tuple[float, float] = (0.45, 0.21)
        self._active_initial_yaw_deg: float = 48.0
        self._obj_lifted_max_z_m: float = 0.0
        self._ever_obj_tipped: bool = False
        self._peak_tilt_deg: float = 0.0

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in MALLET_VARIANTS:
            raise ValueError(
                f"Unknown mallet_grasp variant '{variant}'. "
                f"Expected one of {sorted(MALLET_VARIANTS)}"
            )
        return MALLET_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        yaw_rad = math.radians(float(vcfg["initial_yaw_deg"]))
        tray_hx, tray_hy = vcfg["target_tray_half_extents_m"]
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        wb = spec.worldbody

        # 1. Precision dark-slate silicone start work mat with brushed steel trim
        add_crafted_rect_start_mat(spec, sx, sy, hx=0.112, hy=0.112)

        # 2. 3D walnut-framed emerald-linen goal serving tray with brass corner accents
        add_crafted_rect_goal_tray(spec, gx, gy, hx=tray_hx, hy=tray_hy)

        # 3. Compound non-cuboid artisan forged-steel & brass mallet (origin at z=0)
        mallet = wb.add_body(
            name="mallet_body",
            pos=[sx, sy, 0.0005],
            quat=[cz, 0.0, 0.0, sz],
        )
        mallet.add_freejoint(name="mallet_free")

        # --- Hidden analytic collision primitives (group=3, zero visual clutter) ---
        q_y_cyl = [0.7071068, 0.7071068, 0.0, 0.0]
        mallet.add_geom(
            name="mallet_head_steel_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[self.HEAD_X_LOCAL, 0.0, self.HEAD_RADIUS],
            quat=q_y_cyl,
            size=[self.HEAD_RADIUS, self.HEAD_HALF_LEN, 0.0],
            mass=self.HEAD_MASS,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.34, 0.001, 0.0005],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Subtle anti-roll flat contact facets flush with bottom of head
        for dx_off, tag in ((-0.011, "back"), (0.011, "front")):
            mallet.add_geom(
                name=f"mallet_head_rest_{tag}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[
                    self.HEAD_X_LOCAL + dx_off,
                    -(self.HEAD_HALF_LEN - 0.008),
                    0.005,
                    self.HEAD_X_LOCAL + dx_off,
                    self.HEAD_HALF_LEN - 0.008,
                    0.005,
                ],
                size=[0.005, 0.0, 0.0],
                mass=0.001,
                rgba=[0.0, 0.0, 0.0, 0.0],
                group=3,
                friction=[0.65, 0.005, 0.001],
                condim=3,
            )
        # Slender cylindrical handle collision capsule along local X
        mallet.add_geom(
            name="mallet_handle_shaft_col",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                self.HANDLE_X_TAIL,
                0.0,
                self.HANDLE_Z_LOCAL,
                self.HANDLE_X_NECK,
                0.0,
                self.HANDLE_Z_LOCAL,
            ],
            size=[self.HANDLE_RADIUS, 0.0, 0.0],
            mass=self.HANDLE_MASS,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.72, 0.0018, 0.0004],
            condim=4,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )

        # --- Sculpted smooth lathe-revolved visual meshes (contype=0, conaffinity=0) ---
        # (a) Crowned barrel-profile forged gunmetal steel head along local Y
        hl = self.HEAD_HALF_LEN - 0.0075
        hr = self.HEAD_RADIUS
        add_lathe_mesh(
            spec,
            "mallet_head_barrel_mesh",
            profile_rz=[
                (hr - 0.0022, -hl),
                (hr - 0.0006, -hl + 0.0020),
                (hr - 0.0018, -hl + 0.0042),  # decorative machined groove
                (hr - 0.0002, -hl + 0.0062),
                (hr + 0.0010, -hl * 0.45),
                (hr + 0.0016, 0.0),           # subtle central barrel crown
                (hr + 0.0010, hl * 0.45),
                (hr - 0.0002, hl - 0.0062),
                (hr - 0.0018, hl - 0.0042),
                (hr - 0.0006, hl - 0.0020),
                (hr - 0.0022, hl),
            ],
            segments=56,
            axis="y",
            close_bottom=True,
            close_top=True,
        )
        mallet.add_geom(
            name="mallet_head_steel_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_head_barrel_mesh",
            pos=[self.HEAD_X_LOCAL, 0.0, self.HEAD_RADIUS],
            material="mat_forged_steel",
            contype=0,
            conaffinity=0,
        )

        # (b) Twin beveled domed polished-brass striking faces at +/- Y ends
        add_lathe_mesh(
            spec,
            "mallet_brass_cap_pos_mesh",
            profile_rz=[
                (hr - 0.0015, hl - 0.0005),
                (hr + 0.0010, hl + 0.0012),
                (hr + 0.0012, hl + 0.0050),
                (hr - 0.0008, hl + 0.0072),
                (hr - 0.0060, hl + 0.0080),
                (0.0010, hl + 0.0085),
            ],
            segments=56,
            axis="y",
            close_bottom=True,
            close_top=True,
        )
        add_lathe_mesh(
            spec,
            "mallet_brass_cap_neg_mesh",
            profile_rz=[
                (0.0010, -(hl + 0.0085)),
                (hr - 0.0060, -(hl + 0.0080)),
                (hr - 0.0008, -(hl + 0.0072)),
                (hr + 0.0012, -(hl + 0.0050)),
                (hr + 0.0010, -(hl + 0.0012)),
                (hr - 0.0015, -(hl - 0.0005)),
            ],
            segments=56,
            axis="y",
            close_bottom=True,
            close_top=True,
        )
        mallet.add_geom(
            name="mallet_head_cap_pos_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_brass_cap_pos_mesh",
            pos=[self.HEAD_X_LOCAL, 0.0, self.HEAD_RADIUS],
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )
        mallet.add_geom(
            name="mallet_head_cap_neg_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_brass_cap_neg_mesh",
            pos=[self.HEAD_X_LOCAL, 0.0, self.HEAD_RADIUS],
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )

        # (c) Turned ergonomic oiled-walnut wooden handle along local X
        r_h = self.HANDLE_RADIUS
        add_lathe_mesh(
            spec,
            "mallet_handle_walnut_mesh",
            profile_rz=[
                (r_h * 0.72, self.HANDLE_X_TAIL - 0.007),
                (r_h * 1.12, self.HANDLE_X_TAIL - 0.003),
                (r_h * 1.18, self.HANDLE_X_TAIL + 0.006),   # ergonomic pommel flare
                (r_h * 1.06, self.HANDLE_X_TAIL + 0.022),
                (r_h * 1.11, self.HANDLE_X_TAIL + 0.044),   # palm swell
                (r_h * 1.02, self.HANDLE_X_TAIL + 0.072),
                (r_h * 0.96, self.HANDLE_X_NECK - 0.032),   # slim neck waist
                (r_h * 1.02, self.HANDLE_X_NECK - 0.012),
                (r_h * 1.06, self.HANDLE_X_NECK - 0.006),
            ],
            segments=48,
            axis="x",
            close_bottom=True,
            close_top=True,
        )
        mallet.add_geom(
            name="mallet_handle_walnut_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_handle_walnut_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_walnut_wood",
            contype=0,
            conaffinity=0,
        )

        # (d) Stepped brushed-steel reinforcement ferrule + brass collar at head joint
        add_lathe_mesh(
            spec,
            "mallet_ferrule_mesh",
            profile_rz=[
                (r_h * 1.04, self.HANDLE_X_NECK - 0.008),
                (r_h * 1.16, self.HANDLE_X_NECK - 0.005),
                (r_h * 1.16, self.HANDLE_X_NECK + 0.003),
                (r_h * 1.28, self.HANDLE_X_NECK + 0.006),
                (r_h * 1.28, self.HANDLE_X_NECK + 0.011),
            ],
            segments=48,
            axis="x",
            close_bottom=True,
            close_top=True,
        )
        mallet.add_geom(
            name="mallet_neck_ferrule_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_ferrule_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_brushed_steel",
            contype=0,
            conaffinity=0,
        )
        # Subtle brass accent ring & brass pommel end-cap
        add_lathe_mesh(
            spec,
            "mallet_brass_collar_mesh",
            profile_rz=[
                (r_h * 1.04, self.HANDLE_X_NECK - 0.0115),
                (r_h * 1.18, self.HANDLE_X_NECK - 0.0105),
                (r_h * 1.18, self.HANDLE_X_NECK - 0.0075),
                (r_h * 1.04, self.HANDLE_X_NECK - 0.0065),
            ],
            segments=48,
            axis="x",
        )
        mallet.add_geom(
            name="mallet_neck_brass_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_brass_collar_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )
        add_lathe_mesh(
            spec,
            "mallet_pommel_brass_mesh",
            profile_rz=[
                (0.001, self.HANDLE_X_TAIL - 0.0115),
                (r_h * 0.62, self.HANDLE_X_TAIL - 0.0102),
                (r_h * 0.90, self.HANDLE_X_TAIL - 0.0065),
                (r_h * 0.85, self.HANDLE_X_TAIL - 0.0045),
            ],
            segments=48,
            axis="x",
        )
        mallet.add_geom(
            name="mallet_tail_pommel_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="mallet_pommel_brass_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._obj_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mallet_body")
        jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mallet_free")
        self._obj_qpos_adr = int(m.jnt_qposadr[jnt])
        self._obj_dof_adr = int(m.jnt_dofadr[jnt])

    def _reset_task_state(self, rng: np.random.Generator, variant: str) -> None:
        assert self.model is not None and self.data is not None
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        yaw_deg = float(vcfg["initial_yaw_deg"])

        if self._seed > 0:
            sx = float(sx + rng.uniform(-0.008, 0.008))
            sy = float(sy + rng.uniform(-0.008, 0.008))
            yaw_deg = float(yaw_deg + rng.uniform(-5.0, 5.0))

        self._active_start_xy = (sx, sy)
        self._active_goal_xy = (gx, gy)
        self._active_initial_yaw_deg = yaw_deg
        self._obj_lifted_max_z_m = 0.0
        self._ever_obj_tipped = False
        self._peak_tilt_deg = 0.0

        yaw_rad = math.radians(yaw_deg)
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        self.data.qpos[self._obj_qpos_adr : self._obj_qpos_adr + 7] = [
            sx, sy, 0.0008, cz, 0.0, 0.0, sz
        ]
        self.data.qvel[self._obj_dof_adr : self._obj_dof_adr + 6] = 0.0

        # Non-ideal offset & tilted arm starting pose
        arm_pos = tuple(vcfg.get("arm_init_pos_m", (sx - 0.07, sy + 0.08, 0.255)))
        arm_rpy = tuple(vcfg.get("arm_init_rpy_deg", (4.0, -5.0, -16.0)))
        if self._seed > 0:
            arm_pos = (
                float(arm_pos[0] + rng.uniform(-0.015, 0.015)),
                float(arm_pos[1] + rng.uniform(-0.015, 0.015)),
                float(arm_pos[2] + rng.uniform(-0.01, 0.01)),
            )
            arm_rpy = (
                float(arm_rpy[0] + rng.uniform(-2.0, 2.0)),
                float(arm_rpy[1] + rng.uniform(-2.0, 2.0)),
                float(arm_rpy[2] + rng.uniform(-5.0, 5.0)),
            )
        self._set_arm_to_pose_instant_locked(
            target_pos=arm_pos,
            target_rpy_deg=arm_rpy,
            gripper_width_mm=80.0,
        )

    def _on_physics_substep(self, dt: float) -> None:
        assert self.data is not None
        obj_pos = self.data.xpos[self._obj_body_id]
        obj_rot = self.data.xmat[self._obj_body_id].reshape(3, 3)

        # Track CoM height (near heavy head at local x=+0.055, z=0.024)
        com_world = obj_pos + obj_rot @ np.array([0.055, 0.0, self.HANDLE_Z_LOCAL])
        if float(com_world[2]) > self._obj_lifted_max_z_m:
            self._obj_lifted_max_z_m = float(com_world[2])

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(obj_rot[2, 2])))))
        if tilt_deg > self._peak_tilt_deg:
            self._peak_tilt_deg = tilt_deg
        if tilt_deg > 26.0:
            self._ever_obj_tipped = True

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        obj_pos = self.data.xpos[self._obj_body_id].copy()
        obj_rot = self.data.xmat[self._obj_body_id].reshape(3, 3).copy()
        ee_pos, ee_rot = self._get_ee_pos_rot_locked()

        _, _, obj_yaw_rad = mat_to_rpy(obj_rot)
        obj_yaw_deg = math.degrees(obj_yaw_rad)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(obj_rot[2, 2])))))
        _, _, ee_yaw_rad = self.tool_frame.site_mat_to_tool_rpy(ee_rot)
        ee_yaw_deg = math.degrees(ee_yaw_rad)

        # True CoM sits near heavy head (x_local = +0.055)
        com_world = obj_pos + obj_rot @ np.array([0.055, 0.0, self.HANDLE_Z_LOCAL])
        neck_world = obj_pos + obj_rot @ np.array([self.NECK_GRASP_X_LOCAL, 0.0, self.HANDLE_Z_LOCAL])
        goal_xyz = np.array([self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64)

        xy_dist = float(np.linalg.norm(com_world[:2] - goal_xyz[:2]))
        ee_to_neck = float(np.linalg.norm(ee_pos - neck_world))
        grasp_yaw_err_deg = _yaw_err_mod_180_deg(ee_yaw_deg, obj_yaw_deg)

        grip = self._read_gripper_proprio_locked()
        in_target_zone = xy_dist <= 0.060
        on_table = float(com_world[2]) <= 0.036
        gripper_released = grip["width_mm"] >= 68.0 or not grip["contact_detected"]
        tipped = bool(tilt_deg > 22.0 or (self._ever_obj_tipped and self._peak_tilt_deg > 28.0))

        failure_reasons: List[str] = []
        if tipped:
            failure_reasons.append(f"mallet_tipped:{self._peak_tilt_deg:.1f}deg")

        failed = bool(tipped)
        success = bool(
            in_target_zone
            and self._obj_lifted_max_z_m >= 0.090
            and not failed
            and tilt_deg <= 12.0
            and on_table
            and gripper_released
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": com_world.tolist(),
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": ee_to_neck,
            "object_to_target_xy_dist_m": xy_dist,
            "task_specific": {
                "object_pos_xyz": [round(float(v), 5) for v in com_world],
                "neck_pos_xyz": [round(float(v), 5) for v in neck_world],
                "object_yaw_deg": round(obj_yaw_deg, 2),
                "object_tilt_deg": round(tilt_deg, 2),
                "peak_tilt_deg": round(self._peak_tilt_deg, 2),
                "object_lifted_max_z_m": round(self._obj_lifted_max_z_m, 4),
                "object_in_target_zone": in_target_zone,
                "grasp_yaw_alignment_err_deg": round(grasp_yaw_err_deg, 2),
                "object_tipped": tipped,
            },
        }
