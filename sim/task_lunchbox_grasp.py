"""Task 2: Rectangular Lunchbox Grasp with Separable Lid (``lunchbox_grasp``).

A cream rectangular lunchbox body (145 x 66 x 52 mm, 240 g) topped by an
independent freejoint coral-orange lid (149 x 70 x 14 mm with 4 mm overhanging
retaining skirt, 45 g) starts at a rotated angle on the dark start pad and must
be grasped across its 66 mm short axis on the lower body (below the lid seam),
lifted intact without detaching the lid, carried to the green goal tray on the
right, and set down cleanly.

Two natural physical failure modes for unguided zero-shot control:
1. Unaligned wrist yaw collides with the rotated 145 mm long axis (> 80 mm max
   gripper opening) and pushes/misses the box.
2. Shallow grasp depth (TCP z ~ 54-60 mm) clamps only the 70 mm coral-orange
   lid and lifts it right off the cream box body (``lid_only_lifted=True``).

Supports variants: ``standard``, ``rotated_45``, ``shifted_pos``.
Strictly preserves the zero-privilege AI observation firewall.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

from .base_arm_env import SimEnv
from .ik_controller import mat_to_rpy

LUNCHBOX_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.42, -0.18),
        "initial_yaw_deg": 52.0,
        "goal_xy_m": (0.45, 0.21),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.35, -0.11, 0.255),
        "arm_init_rpy_deg": (4.0, -5.0, -14.0),
    },
    "rotated_45": {
        "start_xy_m": (0.45, -0.17),
        "initial_yaw_deg": -56.0,
        "goal_xy_m": (0.43, 0.20),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.52, -0.10, 0.255),
        "arm_init_rpy_deg": (-4.0, 5.0, 18.0),
    },
    "shifted_pos": {
        "start_xy_m": (0.50, -0.13),
        "initial_yaw_deg": 48.0,
        "goal_xy_m": (0.41, 0.22),
        "target_tray_half_extents_m": (0.082, 0.082),
        "arm_init_pos_m": (0.42, -0.20, 0.255),
        "arm_init_rpy_deg": (3.0, 4.0, -16.0),
    },
}


def _yaw_err_mod_180_deg(a_deg: float, b_deg: float) -> float:
    """Minimal angular error in [0, 90] deg between two 180-deg symmetric axes."""
    diff = (a_deg - b_deg + 90.0) % 180.0 - 90.0
    return abs(float(diff))


class LunchboxGraspEnv(SimEnv):
    """Franka Emika Panda rectangular lunchbox grasp environment (env_spec.json)."""

    TASK_NAME: str = "lunchbox_grasp"
    TASK_INSTRUCTION: str = (
        "Grasp the rectangular lunchbox securely with its lid intact from the "
        "dark start pad, lift and carry it onto the green goal tray on the "
        "right, and set it down."
    )

    # Box body dimensions (m) — longer lever arm, realistic loaded weight & 6mm/side jaw clearance
    BOX_LEN: float = 0.160
    BOX_WID: float = 0.068
    BOX_HGT: float = 0.052
    BOX_MASS: float = 0.42

    # Separable lid dimensions (m) — shallower skirt & lighter lid punish shallow/jerky grasps
    LID_LEN: float = 0.164
    LID_WID: float = 0.072
    LID_HGT: float = 0.014
    LID_LIP_DEPTH: float = 0.0025
    LID_MASS: float = 0.036

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._box_body_id: int = -1
        self._box_qpos_adr: int = -1
        self._box_dof_adr: int = -1
        self._lid_body_id: int = -1
        self._lid_qpos_adr: int = -1
        self._lid_dof_adr: int = -1

        self._active_start_xy: Tuple[float, float] = (0.44, -0.16)
        self._active_goal_xy: Tuple[float, float] = (0.44, 0.20)
        self._active_initial_yaw_deg: float = 32.0
        self._box_lifted_max_z_m: float = 0.0
        self._lid_lifted_max_z_m: float = 0.0
        self._ever_lid_only_lifted: bool = False
        self._ever_box_tipped: bool = False

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in LUNCHBOX_VARIANTS:
            raise ValueError(
                f"Unknown lunchbox_grasp variant '{variant}'. "
                f"Expected one of {sorted(LUNCHBOX_VARIANTS)}"
            )
        return LUNCHBOX_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        yaw_rad = math.radians(float(vcfg["initial_yaw_deg"]))
        tray_hx, tray_hy = vcfg["target_tray_half_extents_m"]
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        wb = spec.worldbody

        # 1. Physical dark slate start mat
        wb.add_geom(
            name="start_pad_outer",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx, sy, 0.0008],
            size=[0.095, 0.095, 0.0008],
            rgba=[0.16, 0.19, 0.24, 1.0],
            contype=0,
            conaffinity=0,
        )
        wb.add_geom(
            name="start_pad_inner",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx, sy, 0.0012],
            size=[0.082, 0.082, 0.0005],
            rgba=[0.23, 0.27, 0.33, 1.0],
            contype=0,
            conaffinity=0,
        )

        # 2. Physical green goal tray
        wb.add_geom(
            name="goal_tray_outer",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[gx, gy, 0.0010],
            size=[tray_hx + 0.007, tray_hy + 0.007, 0.0010],
            rgba=[0.14, 0.56, 0.30, 1.0],
            contype=0,
            conaffinity=0,
        )
        wb.add_geom(
            name="goal_tray_inner",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[gx, gy, 0.0016],
            size=[tray_hx - 0.005, tray_hy - 0.005, 0.0006],
            rgba=[0.24, 0.72, 0.42, 1.0],
            contype=0,
            conaffinity=0,
        )

        # 3. Cream rectangular lunchbox body (origin at bottom center z=0)
        hx = 0.5 * self.BOX_LEN
        hy = 0.5 * self.BOX_WID
        hz = 0.5 * self.BOX_HGT

        box = wb.add_body(
            name="lunchbox_body",
            pos=[sx, sy, 0.0005],
            quat=[cz, 0.0, 0.0, sz],
        )
        box.add_freejoint(name="lunchbox_body_free")
        box.add_geom(
            name="lunchbox_body_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, hz],
            size=[hx, hy, hz],
            mass=self.BOX_MASS,
            rgba=[0.95, 0.92, 0.84, 1.0],
            friction=[0.24, 0.0005, 0.0002],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Subtle mid-height contrasting band (visual only) marking lower-body grip region
        box.add_geom(
            name="lunchbox_body_mid_band",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.025],
            size=[hx + 0.0003, hy + 0.0003, 0.0085],
            rgba=[0.76, 0.72, 0.64, 1.0],
            contype=0,
            conaffinity=0,
        )
        # Dark silicone gasket seam around top of box body (z = 49..52 mm)
        box.add_geom(
            name="lunchbox_body_seam",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, self.BOX_HGT - 0.0018],
            size=[hx + 0.0004, hy + 0.0004, 0.0018],
            rgba=[0.22, 0.18, 0.16, 1.0],
            contype=0,
            conaffinity=0,
        )

        # 4. Separable coral-orange lid (independent freejoint, origin at lid bottom z=BOX_HGT)
        lhx = 0.5 * self.LID_LEN  # 74.5 mm
        lhy = 0.5 * self.LID_WID  # 35.0 mm
        lhz = 0.5 * self.LID_HGT  # 7.0 mm

        lid = wb.add_body(
            name="lunchbox_lid",
            pos=[sx, sy, self.BOX_HGT + 0.0008],
            quat=[cz, 0.0, 0.0, sz],
        )
        lid.add_freejoint(name="lunchbox_lid_free")

        # Main solid coral-orange lid cap (z_local = 0..14 mm => world z = 52..66 mm)
        lid.add_geom(
            name="lunchbox_lid_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, lhz],
            size=[lhx, lhy, lhz],
            mass=self.LID_MASS * 0.78,
            rgba=[0.92, 0.32, 0.18, 1.0],
            friction=[0.30, 0.004, 0.001],
            condim=4,
            solref=[0.006, 1.0],
            solimp=[0.92, 0.99, 0.001, 0.5, 2.0],
        )
        # Subtle recessed top decorative panel (visual only) making box aspect ratio pop in wrist_cam
        lid.add_geom(
            name="lunchbox_lid_inlay",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, self.LID_HGT + 0.0004],
            size=[lhx - 0.012, lhy - 0.009, 0.0005],
            rgba=[0.96, 0.48, 0.32, 1.0],
            contype=0,
            conaffinity=0,
        )
        # 4 mm shallow overhanging retaining skirt around outside of box top (z_local = -4..0 mm)
        # Leaves ~0.5 mm clearance around box (66 mm -> 67 mm inner skirt) so the lid stays
        # aligned during smooth lower-body carry, yet lifts right off if gripped too high!
        lip_h = 0.5 * self.LID_LIP_DEPTH
        lip_z = -lip_h
        lip_t = 0.0015  # 1.5 mm thick skirt
        lip_y_center = hy + 0.0005 + 0.5 * lip_t  # 33.0 + 0.5 + 0.75 = 34.25 mm (outer=35.0)
        lip_x_center = hx + 0.0005 + 0.5 * lip_t  # 72.5 + 0.5 + 0.75 = 73.75 mm (outer=74.5)
        lip_mass = (self.LID_MASS * 0.22) / 4.0

        for sign, tag in ((-1.0, "neg"), (1.0, "pos")):
            # Long-side skirts (at +/- Y)
            lid.add_geom(
                name=f"lunchbox_lid_lip_y_{tag}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, sign * lip_y_center, lip_z],
                size=[lhx, 0.5 * lip_t, lip_h],
                mass=lip_mass,
                rgba=[0.80, 0.25, 0.14, 1.0],
                friction=[0.35, 0.01, 0.002],
                condim=3,
                solref=[0.006, 1.0],
                solimp=[0.90, 0.98, 0.001, 0.5, 2.0],
            )
            # Short-side skirts (at +/- X)
            lid.add_geom(
                name=f"lunchbox_lid_lip_x_{tag}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[sign * lip_x_center, 0.0, lip_z],
                size=[0.5 * lip_t, hy + 0.0004, lip_h],
                mass=lip_mass,
                rgba=[0.80, 0.25, 0.14, 1.0],
                friction=[0.35, 0.01, 0.002],
                condim=3,
                solref=[0.006, 1.0],
                solimp=[0.90, 0.98, 0.001, 0.5, 2.0],
            )

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._box_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "lunchbox_body"
        )
        box_jnt = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "lunchbox_body_free"
        )
        self._box_qpos_adr = int(m.jnt_qposadr[box_jnt])
        self._box_dof_adr = int(m.jnt_dofadr[box_jnt])

        self._lid_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "lunchbox_lid"
        )
        lid_jnt = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "lunchbox_lid_free"
        )
        self._lid_qpos_adr = int(m.jnt_qposadr[lid_jnt])
        self._lid_dof_adr = int(m.jnt_dofadr[lid_jnt])

    def _reset_task_state(self, rng: np.random.Generator, variant: str) -> None:
        assert self.model is not None and self.data is not None
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        yaw_deg = float(vcfg["initial_yaw_deg"])

        # Deterministic nominal pose at seed=0; mild jitter for seed>0
        if self._seed > 0:
            sx = float(sx + rng.uniform(-0.008, 0.008))
            sy = float(sy + rng.uniform(-0.008, 0.008))
            yaw_deg = float(yaw_deg + rng.uniform(-4.0, 4.0))

        self._active_start_xy = (sx, sy)
        self._active_goal_xy = (gx, gy)
        self._active_initial_yaw_deg = yaw_deg
        self._box_lifted_max_z_m = 0.0
        self._lid_lifted_max_z_m = 0.0
        self._ever_lid_only_lifted = False
        self._ever_box_tipped = False

        yaw_rad = math.radians(yaw_deg)
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        # Place cream box body at start mat
        self.data.qpos[self._box_qpos_adr : self._box_qpos_adr + 7] = [
            sx,
            sy,
            0.0005,
            cz,
            0.0,
            0.0,
            sz,
        ]
        self.data.qvel[self._box_dof_adr : self._box_dof_adr + 6] = 0.0

        # Place coral-orange lid neatly seated atop box body
        self.data.qpos[self._lid_qpos_adr : self._lid_qpos_adr + 7] = [
            sx,
            sy,
            self.BOX_HGT + 0.0008,
            cz,
            0.0,
            0.0,
            sz,
        ]
        self.data.qvel[self._lid_dof_adr : self._lid_dof_adr + 6] = 0.0

        # Start Panda arm at a realistic non-ideal hover pose offset from the box (~10 cm in XY,
        # higher Z, mild wrist tilt & opposite yaw) so true visual servoing & alignment are required.
        arm_pos = tuple(vcfg.get("arm_init_pos_m", (sx - 0.07, sy + 0.07, 0.255)))
        arm_rpy = tuple(vcfg.get("arm_init_rpy_deg", (4.0, -5.0, -14.0)))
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
        box_pos = self.data.xpos[self._box_body_id]
        box_rot = self.data.xmat[self._box_body_id].reshape(3, 3)
        lid_pos = self.data.xpos[self._lid_body_id]

        box_z = float(box_pos[2])
        lid_z = float(lid_pos[2])
        if box_z > self._box_lifted_max_z_m:
            self._box_lifted_max_z_m = box_z
        if lid_z > self._lid_lifted_max_z_m:
            self._lid_lifted_max_z_m = lid_z

        box_tilt_deg = math.degrees(
            math.acos(max(-1.0, min(1.0, float(box_rot[2, 2]))))
        )
        if box_tilt_deg > 28.0:
            self._ever_box_tipped = True

        expected_lid_pos = box_pos + box_rot @ np.array([0.0, 0.0, self.BOX_HGT])
        sep_mm = float(np.linalg.norm(lid_pos - expected_lid_pos)) * 1000.0
        if (lid_z - self.BOX_HGT) > 0.030 and box_z < 0.015 and sep_mm > 22.0:
            self._ever_lid_only_lifted = True

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        box_pos = self.data.xpos[self._box_body_id].copy()
        box_rot = self.data.xmat[self._box_body_id].reshape(3, 3).copy()
        lid_pos = self.data.xpos[self._lid_body_id].copy()
        ee_pos, ee_rot = self._get_ee_pos_rot_locked()

        _, _, box_yaw_rad = mat_to_rpy(box_rot)
        box_yaw_deg = math.degrees(box_yaw_rad)
        box_tilt_deg = math.degrees(
            math.acos(max(-1.0, min(1.0, float(box_rot[2, 2]))))
        )
        _, _, ee_yaw_rad = self.tool_frame.site_mat_to_tool_rpy(ee_rot)
        ee_yaw_deg = math.degrees(ee_yaw_rad)

        expected_lid_pos = box_pos + box_rot @ np.array([0.0, 0.0, self.BOX_HGT])
        lid_separation_mm = float(np.linalg.norm(lid_pos - expected_lid_pos)) * 1000.0
        lid_detached = bool(lid_separation_mm > 15.0)
        lid_only_lifted = bool(
            self._ever_lid_only_lifted
            or (
                (float(lid_pos[2]) - self.BOX_HGT) > 0.030
                and float(box_pos[2]) < 0.015
                and lid_separation_mm > 22.0
            )
        )

        goal_xyz = np.array(
            [self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64
        )
        xy_dist = float(np.linalg.norm(box_pos[:2] - goal_xyz[:2]))
        box_center = box_pos + box_rot @ np.array([0.0, 0.0, 0.5 * self.BOX_HGT])
        ee_to_obj = float(np.linalg.norm(ee_pos - box_center))

        grasp_yaw_err_deg = _yaw_err_mod_180_deg(ee_yaw_deg, box_yaw_deg)
        grasp_z_offset_mm = float((ee_pos[2] - (box_pos[2] + 0.5 * self.BOX_HGT)) * 1000.0)

        grip = self._read_gripper_proprio_locked()
        box_in_target_zone = xy_dist <= 0.048
        box_on_table = float(box_pos[2]) <= 0.012
        gripper_released = grip["width_mm"] >= 70.0 or not grip["contact_detected"]
        box_dropped_or_tipped = bool(
            box_tilt_deg > 16.0
            or (self._ever_box_tipped and box_tilt_deg > 8.0)
        )

        failure_reasons: List[str] = []
        if lid_only_lifted:
            failure_reasons.append("lid_only_lifted")
        elif lid_detached:
            failure_reasons.append(f"lid_detached:{lid_separation_mm:.1f}mm")
        if box_dropped_or_tipped:
            failure_reasons.append(f"box_tipped:{box_tilt_deg:.1f}deg")

        failed = bool(lid_only_lifted or lid_detached or box_dropped_or_tipped)
        success = bool(
            box_in_target_zone
            and self._box_lifted_max_z_m >= 0.075
            and lid_separation_mm <= 15.0
            and not lid_detached
            and not lid_only_lifted
            and box_tilt_deg <= 8.0
            and box_on_table
            and gripper_released
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": box_pos.tolist(),
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": ee_to_obj,
            "object_to_target_xy_dist_m": xy_dist,
            "task_specific": {
                "box_pos_xyz": [round(float(v), 5) for v in box_pos],
                "box_yaw_deg": round(box_yaw_deg, 2),
                "box_tilt_deg": round(box_tilt_deg, 2),
                "box_lifted_max_z_m": round(self._box_lifted_max_z_m, 4),
                "box_in_target_zone": box_in_target_zone,
                "lid_pos_xyz": [round(float(v), 5) for v in lid_pos],
                "lid_separation_mm": round(lid_separation_mm, 2),
                "lid_detached": lid_detached,
                "lid_only_lifted": lid_only_lifted,
                "grasp_yaw_alignment_err_deg": round(grasp_yaw_err_deg, 2),
                "grasp_z_offset_from_box_center_mm": round(grasp_z_offset_mm, 2),
                "box_dropped_or_tipped": box_dropped_or_tipped,
            },
        }
