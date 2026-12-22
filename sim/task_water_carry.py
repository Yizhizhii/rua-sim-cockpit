"""Task 1: Steady Water Carry (``water_carry``).

A translucent open cylindrical water cup filled with a dual-layer cobalt-blue
liquid model (coupled 2-DoF tilting free-surface gimbal + 28 real freejoint
spillable water droplets) starts on a dark start pad and must be carried
smoothly across a 38-41 cm span to a green goal tray and set down upright
without spilling.

Supports variants: ``standard``, ``fuller_cup``, ``shifted_target``.
Strictly preserves the zero-privilege AI observation firewall.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Set, Tuple

import mujoco
import numpy as np

from .base_arm_env import SimEnv
from .slosh_dynamics import SloshConfig, WaterSloshModel
from .visual_assets import (
    add_crafted_round_goal_tray,
    add_crafted_round_start_coaster,
    add_hollow_ring_mesh,
    add_lathe_mesh,
)

WATER_CARRY_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.45, -0.18),
        "goal_xy_m": (0.45, 0.20),
        "rim_clearance_mm": 15.0,
        "target_tray_radius_m": 0.075,
    },
    "fuller_cup": {
        "start_xy_m": (0.45, -0.18),
        "goal_xy_m": (0.45, 0.20),
        "rim_clearance_mm": 9.5,
        "target_tray_radius_m": 0.075,
    },
    "shifted_target": {
        "start_xy_m": (0.42, -0.18),
        "goal_xy_m": (0.52, 0.22),
        "rim_clearance_mm": 14.0,
        "target_tray_radius_m": 0.075,
    },
}


class WaterCarryEnv(SimEnv):
    """Franka Emika Panda steady water carry environment (env_spec.json)."""

    TASK_NAME: str = "water_carry"
    TASK_INSTRUCTION: str = (
        "Pick up the open cup of blue water from the dark start pad, carry it "
        "smoothly without spilling onto the green goal tray on the right, and "
        "set it down upright."
    )

    CUP_OUTER_R: float = 0.031  # 62 mm outer diameter
    CUP_INNER_R: float = 0.027  # 54 mm inner diameter
    CUP_HEIGHT: float = 0.096  # 96 mm height
    CUP_WALL_SEGS: int = 16
    DROPLET_COUNT: int = 28
    DROPLET_RADIUS: float = 0.0044  # 4.4 mm radius (8.8 mm dia)

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._slosh_model = WaterSloshModel(SloshConfig())
        self._cup_body_id: int = -1
        self._cup_qpos_adr: int = -1
        self._cup_dof_adr: int = -1
        self._slosh_act_x_id: int = -1
        self._slosh_act_y_id: int = -1
        self._slosh_jnt_x_qadr: int = -1
        self._slosh_jnt_y_qadr: int = -1
        self._droplet_body_ids: List[int] = []
        self._droplet_qpos_adrs: List[int] = []
        self._droplet_dof_adrs: List[int] = []

        self._active_start_xy: Tuple[float, float] = (0.45, -0.18)
        self._active_goal_xy: Tuple[float, float] = (0.45, 0.20)
        self._active_rim_clearance_mm: float = 15.0
        self._active_tray_radius: float = 0.075
        self._cup_lifted_max_z_m: float = 0.0
        self._spilled_indices: Set[int] = set()
        self._slosh_plate_top_z: float = 0.065

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in WATER_CARRY_VARIANTS:
            raise ValueError(
                f"Unknown water_carry variant '{variant}'. "
                f"Expected one of {sorted(WATER_CARRY_VARIANTS)}"
            )
        return WATER_CARRY_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        rim_clear_m = float(vcfg["rim_clearance_mm"]) * 1e-3
        tray_r = float(vcfg["target_tray_radius_m"])

        # Top surface of tilting liquid plate calibrated so droplets sit cleanly
        # at rim_clear_m below the 96 mm cup rim at rest.
        plate_top_z = self.CUP_HEIGHT - rim_clear_m - 0.009
        self._slosh_plate_top_z = plate_top_z

        wb = spec.worldbody

        # 1. Sculpted circular slate-silicone start coaster with steel & brass inlay
        add_crafted_round_start_coaster(spec, sx, sy, radius=0.062)

        # 2. Sculpted round walnut-rimmed emerald linen goal serving tray
        add_crafted_round_goal_tray(spec, gx, gy, radius=tray_r)

        # 3. Translucent sculpted glass tumbler (origin at bottom center z=0)
        cup = wb.add_body(name="water_cup", pos=[sx, sy, 0.0005])
        cup.add_freejoint(name="water_cup_free")

        # Solid bottom disk (collision + glass foot)
        cup.add_geom(
            name="cup_bottom_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0025],
            size=[self.CUP_OUTER_R, 0.0025, 0.0],
            mass=0.045,
            material="mat_glass_rim",
            friction=[0.85, 0.015, 0.002],
            condim=4,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )

        # Watertight 16-segment cylindrical collision wall (invisible, group 3)
        mid_r = 0.5 * (self.CUP_OUTER_R + self.CUP_INNER_R)  # 0.029 m
        wall_half_t = 0.5 * (self.CUP_OUTER_R - self.CUP_INNER_R)  # 0.002 m
        wall_z_center = 0.5 * (0.005 + self.CUP_HEIGHT)
        wall_half_h = 0.5 * (self.CUP_HEIGHT - 0.005)
        # Overlap adjacent segments so 4.4mm droplets cannot leak through corners
        seg_half_w = self.CUP_OUTER_R * math.sin(math.pi / self.CUP_WALL_SEGS) + 0.0012
        wall_seg_mass = 0.045 / self.CUP_WALL_SEGS

        for i in range(self.CUP_WALL_SEGS):
            theta = (2.0 * math.pi * i) / self.CUP_WALL_SEGS
            wx = mid_r * math.cos(theta)
            wy = mid_r * math.sin(theta)
            # Local X points radially outward, Y tangentially
            cz, sz = math.cos(0.5 * theta), math.sin(0.5 * theta)
            cup.add_geom(
                name=f"cup_wall_col_{i:02d}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[wx, wy, wall_z_center],
                quat=[cz, 0.0, 0.0, sz],
                size=[wall_half_t, seg_half_w, wall_half_h],
                mass=wall_seg_mass,
                rgba=[0.0, 0.0, 0.0, 0.0],
                group=3,
                friction=[1.30, 0.025, 0.003],
                condim=4,
                solref=[0.005, 1.0],
                solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
            )

        # Smooth lathe-revolved glass tumbler exterior + tactile contoured grip sleeve
        r0 = self.CUP_OUTER_R
        add_lathe_mesh(
            spec,
            "cup_vis_lower_mesh",
            profile_rz=[
                (r0 - 0.0018, 0.0002),
                (r0 + 0.0002, 0.0032),
                (r0 + 0.0004, 0.012),
                (r0 + 0.0003, 0.0345),
            ],
            segments=56,
            axis="z",
            close_bottom=True,
            close_top=False,
        )
        cup.add_geom(
            name="cup_vis_lower",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cup_vis_lower_mesh",
            material="mat_glass_lower",
            contype=0,
            conaffinity=0,
        )
        # Tactile contoured dark-slate silicone grip band (z = 34..69 mm)
        add_lathe_mesh(
            spec,
            "cup_vis_grip_mesh",
            profile_rz=[
                (r0 + 0.0002, 0.0340),
                (r0 + 0.0014, 0.0365),
                (r0 + 0.0011, 0.0410),
                (r0 + 0.0015, 0.0455),
                (r0 + 0.0011, 0.0500),
                (r0 + 0.0015, 0.0545),
                (r0 + 0.0011, 0.0590),
                (r0 + 0.0015, 0.0635),
                (r0 + 0.0013, 0.0675),
                (r0 + 0.0002, 0.0695),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        cup.add_geom(
            name="cup_vis_grip_band",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cup_vis_grip_mesh",
            material="mat_silicone_grip",
            contype=0,
            conaffinity=0,
        )
        # Subtle twin brushed-steel trim collars bracketing the grip band
        for tag, zc in (("bot", 0.0342), ("top", 0.0693)):
            add_hollow_ring_mesh(
                spec,
                f"cup_collar_{tag}_mesh",
                outer_r=r0 + 0.0012,
                inner_r=r0 - 0.0002,
                z_bottom=zc - 0.0009,
                z_top=zc + 0.0009,
                bevel=0.0003,
                segments=56,
            )
            cup.add_geom(
                name=f"cup_vis_collar_{tag}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"cup_collar_{tag}_mesh",
                material="mat_brushed_steel",
                contype=0,
                conaffinity=0,
            )
        # Crystal-clear upper glass wall (open cylinder so liquid & slosh shine through)
        add_lathe_mesh(
            spec,
            "cup_vis_upper_mesh",
            profile_rz=[
                (r0 + 0.0002, 0.0695),
                (r0 + 0.0005, 0.0820),
                (r0 + 0.0010, self.CUP_HEIGHT - 0.0020),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        cup.add_geom(
            name="cup_vis_upper_glass",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cup_vis_upper_mesh",
            material="mat_glass_upper",
            contype=0,
            conaffinity=0,
        )
        # Smooth rolled circular glass drinking rim (replaces faceted 16-box rim!)
        add_hollow_ring_mesh(
            spec,
            "cup_vis_lip_mesh",
            outer_r=r0 + 0.0014,
            inner_r=self.CUP_INNER_R - 0.0003,
            z_bottom=self.CUP_HEIGHT - 0.0028,
            z_top=self.CUP_HEIGHT + 0.0006,
            bevel=0.0011,
            segments=56,
        )
        cup.add_geom(
            name="cup_vis_rim",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cup_vis_lip_mesh",
            material="mat_glass_rim",
            contype=0,
            conaffinity=0,
        )

        # 4. Coupled 2-DoF tilting cobalt-blue liquid surface gimbal inside cup
        # Static lower water core inside cup (visual only, visible through glass wall)
        core_h = max(0.015, plate_top_z - 0.012)
        cup.add_geom(
            name="water_core_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.006 + 0.5 * core_h],
            size=[self.CUP_INNER_R - 0.0012, 0.5 * core_h, 0.0],
            material="mat_water_deep",
            contype=0,
            conaffinity=0,
        )

        gimbal_x = cup.add_body(
            name="slosh_gimbal_x",
            pos=[0.0, 0.0, plate_top_z - 0.003],
            mass=0.001,
            inertia=[1e-6, 1e-6, 1e-6],
        )
        gimbal_x.add_joint(
            name="slosh_hinge_x",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[1.0, 0.0, 0.0],
            range=[-0.55, 0.55],
            damping=0.002,
            armature=1e-4,
        )

        gimbal_y = gimbal_x.add_body(
            name="slosh_gimbal_y",
            pos=[0.0, 0.0, 0.0],
            mass=0.002,
            inertia=[2e-6, 2e-6, 2e-6],
        )
        gimbal_y.add_joint(
            name="slosh_hinge_y",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            range=[-0.55, 0.55],
            damping=0.002,
            armature=1e-4,
        )
        # Support collision plate ONLY collides with water droplets (bitmask 2 <-> 4)
        gimbal_y.add_geom(
            name="slosh_surface_disk",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0],
            size=[self.CUP_INNER_R - 0.0010, 0.0030, 0.0],
            material="mat_water_deep",
            contype=2,
            conaffinity=4,
            friction=[0.015, 0.002, 0.001],
            solref=[0.008, 1.0],
            solimp=[0.90, 0.98, 0.001, 0.5, 2.0],
        )
        # Bright cyan surface meniscus highlight disk (makes tilt unmistakable in wrist_cam)
        gimbal_y.add_geom(
            name="slosh_meniscus_ring",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0026],
            size=[self.CUP_INNER_R - 0.0020, 0.0008, 0.0],
            material="mat_water_meniscus",
            contype=0,
            conaffinity=0,
        )

        # Position servos driving the 2-DoF gimbal smoothly to Abramson slosh ODE angles
        spec.add_actuator(
            name="slosh_act_x",
            target="slosh_hinge_x",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            gainprm=[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            biasprm=[0.0, -4.0, -0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrlrange=[-0.55, 0.55],
            forcerange=[-1.8, 1.8],
        )
        spec.add_actuator(
            name="slosh_act_y",
            target="slosh_hinge_y",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            gainprm=[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            biasprm=[0.0, -4.0, -0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrlrange=[-0.55, 0.55],
            forcerange=[-1.8, 1.8],
        )

        # 5. 28 real freejoint spillable water droplets resting atop the slosh surface
        offsets = self._droplet_local_offsets(plate_top_z)
        for idx, (dx, dy, dz) in enumerate(offsets):
            dbody = wb.add_body(
                name=f"water_drop_{idx:02d}",
                pos=[sx + dx, sy + dy, dz],
            )
            dbody.add_freejoint(name=f"water_drop_free_{idx:02d}")
            # High-contrast glossy cobalt/sapphire blue droplets so spills pop clearly
            mat_name = "mat_water_drop_a" if idx % 3 != 0 else "mat_water_drop_b"
            dbody.add_geom(
                name=f"water_drop_geom_{idx:02d}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[self.DROPLET_RADIUS, 0.0, 0.0],
                density=980.0,
                material=mat_name,
                contype=4,
                conaffinity=7,
                friction=[0.02, 0.005, 0.001],
                solref=[0.010, 1.0],
                solimp=[0.88, 0.96, 0.001, 0.5, 2.0],
            )

    def _droplet_local_offsets(self, plate_top_z: float) -> List[Tuple[float, float, float]]:
        """Generate 28 non-overlapping droplet positions (19 lower + 9 upper layer)."""
        pts: List[Tuple[float, float, float]] = []
        z1 = plate_top_z + self.DROPLET_RADIUS + 0.0005
        # Layer 1: 1 center + 6 inner + 12 outer = 19 droplets
        pts.append((0.0, 0.0, z1))
        for i in range(6):
            a = (2.0 * math.pi * i) / 6.0
            pts.append((0.0092 * math.cos(a), 0.0092 * math.sin(a), z1))
        for i in range(12):
            a = (2.0 * math.pi * i) / 12.0 + math.pi / 12.0
            pts.append((0.0184 * math.cos(a), 0.0184 * math.sin(a), z1))

        # Layer 2: 1 center + 8 ring = 9 droplets (top at plate_top_z + 16 mm)
        z2 = plate_top_z + self.DROPLET_RADIUS + 0.0076
        pts.append((0.0, 0.0, z2))
        for i in range(8):
            a = (2.0 * math.pi * i) / 8.0
            pts.append((0.0124 * math.cos(a), 0.0124 * math.sin(a), z2))

        assert len(pts) == self.DROPLET_COUNT
        return pts

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._cup_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "water_cup")
        cup_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "water_cup_free")
        self._cup_qpos_adr = int(m.jnt_qposadr[cup_jnt])
        self._cup_dof_adr = int(m.jnt_dofadr[cup_jnt])

        self._slosh_act_x_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, "slosh_act_x"
        )
        self._slosh_act_y_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, "slosh_act_y"
        )
        sx_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slosh_hinge_x")
        sy_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slosh_hinge_y")
        self._slosh_jnt_x_qadr = int(m.jnt_qposadr[sx_jnt])
        self._slosh_jnt_y_qadr = int(m.jnt_qposadr[sy_jnt])

        self._droplet_body_ids = []
        self._droplet_qpos_adrs = []
        self._droplet_dof_adrs = []
        for idx in range(self.DROPLET_COUNT):
            bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, f"water_drop_{idx:02d}"
            )
            jid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_JOINT, f"water_drop_free_{idx:02d}"
            )
            self._droplet_body_ids.append(bid)
            self._droplet_qpos_adrs.append(int(m.jnt_qposadr[jid]))
            self._droplet_dof_adrs.append(int(m.jnt_dofadr[jid]))

    def _reset_task_state(self, rng: np.random.Generator, variant: str) -> None:
        assert self.model is not None and self.data is not None
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]

        # Deterministic exact nominal pose for seed=0; subtle +/-6 mm jitter for seed>0
        if self._seed > 0:
            sx = float(sx + rng.uniform(-0.006, 0.006))
            sy = float(sy + rng.uniform(-0.006, 0.006))

        self._active_start_xy = (sx, sy)
        self._active_goal_xy = (gx, gy)
        self._active_rim_clearance_mm = float(vcfg["rim_clearance_mm"])
        self._active_tray_radius = float(vcfg["target_tray_radius_m"])
        self._cup_lifted_max_z_m = 0.0
        self._spilled_indices = set()

        # Reset coupled slosh model
        self._slosh_model.reset(rim_clearance_mm=self._active_rim_clearance_mm)

        # Place cup upright at start pad
        self.data.qpos[self._cup_qpos_adr : self._cup_qpos_adr + 7] = [
            sx,
            sy,
            0.0005,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 6] = 0.0

        # Zero slosh gimbal joints and targets
        self.data.qpos[self._slosh_jnt_x_qadr] = 0.0
        self.data.qpos[self._slosh_jnt_y_qadr] = 0.0
        self.data.ctrl[self._slosh_act_x_id] = 0.0
        self.data.ctrl[self._slosh_act_y_id] = 0.0

        # Place 28 water droplets cleanly inside cup atop the liquid plate
        offsets = self._droplet_local_offsets(self._slosh_plate_top_z)
        for idx, (dx, dy, dz) in enumerate(offsets):
            qadr = self._droplet_qpos_adrs[idx]
            dadr = self._droplet_dof_adrs[idx]
            self.data.qpos[qadr : qadr + 7] = [
                sx + dx,
                sy + dy,
                dz + 0.0005,
                1.0,
                0.0,
                0.0,
                0.0,
            ]
            self.data.qvel[dadr : dadr + 6] = 0.0

        # Position Panda gripper open & level directly above cup so both cams see it clearly
        self._set_arm_to_pose_instant_locked(
            target_pos=(sx, sy, 0.168),
            target_rpy_deg=(0.0, 0.0, 0.0),
            gripper_width_mm=80.0,
        )

        # Settle droplets gently for 20 substeps, then clear slosh peaks from settle
        self._settle_steps_internal(20)
        self._slosh_model.reset(rim_clearance_mm=self._active_rim_clearance_mm)
        self._cup_lifted_max_z_m = 0.0
        self._spilled_indices = set()

    def _on_physics_substep(self, dt: float) -> None:
        assert self.data is not None
        cup_pos = self.data.xpos[self._cup_body_id].copy()
        cup_rot = self.data.xmat[self._cup_body_id].reshape(3, 3).copy()
        cup_linvel = self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 3].copy()
        cup_angvel = self.data.qvel[self._cup_dof_adr + 3 : self._cup_dof_adr + 6].copy()

        # Track maximum lift height of cup base
        if float(cup_pos[2]) > self._cup_lifted_max_z_m:
            self._cup_lifted_max_z_m = float(cup_pos[2])

        # Step coupled 2-DoF slosh ODE and drive liquid gimbal plate
        hx, hy = self._slosh_model.step(dt, cup_rot, cup_linvel, cup_angvel)
        self.data.ctrl[self._slosh_act_x_id] = hx
        self.data.ctrl[self._slosh_act_y_id] = hy

        # Continuous hydrodynamic wall-runup pressure force when wave crest exceeds
        # rim clearance threshold (models incompressible fluid climbing vertical wall
        # and spilling over the lip; strictly ZERO force during calm/slow carry).
        slosh_deg = self._slosh_model.slosh_angle_deg
        overflow_thresh_deg = 12.0 if self._active_rim_clearance_mm <= 11.0 else 16.5
        overflow_excess = max(0.0, slosh_deg - overflow_thresh_deg)
        slosh_ang = self._slosh_model.slosh_angle_rad
        if slosh_ang > 1e-4:
            crest_ux = self._slosh_model.state.phi_x / slosh_ang
            crest_uy = self._slosh_model.state.phi_y / slosh_ang
        else:
            crest_ux, crest_uy = 0.0, 1.0

        # Track spilled water droplets (env_spec.json spill detection rule)
        for idx, bid in enumerate(self._droplet_body_ids):
            self.data.xfrc_applied[bid, :] = 0.0
            dpos = self.data.xpos[bid]
            rel_local = cup_rot.T @ (dpos - cup_pos)
            rx, ry, rz = float(rel_local[0]), float(rel_local[1]), float(rel_local[2])
            radial_dist = math.hypot(rx, ry)

            if idx not in self._spilled_indices and (
                radial_dist > 0.034 or (rz < 0.015 and radial_dist > self.CUP_INNER_R)
            ):
                self._spilled_indices.add(idx)

            # Apply incompressible wave-runup lift only to droplets inside cup on the
            # rising wave-crest side while slosh exceeds the physical rim threshold
            if (
                overflow_excess > 0.0
                and idx not in self._spilled_indices
                and radial_dist <= 0.033
                and self._slosh_plate_top_z - 0.003 <= rz <= self.CUP_HEIGHT + 0.012
            ):
                # Projection along wave-crest direction
                proj = rx * crest_ux + ry * crest_uy
                if proj > 0.003:
                    intensity = min(1.0, overflow_excess / 10.0)
                    # Mass of one 4.4mm sphere at 980 kg/m^3 is ~3.5e-4 kg (weight 3.43 mN)
                    f_up = 0.0145 * intensity
                    f_out = (0.0085 if rz > self.CUP_HEIGHT - 0.010 else 0.0035) * intensity
                    f_local = np.array(
                        [f_out * crest_ux, f_out * crest_uy, f_up], dtype=np.float64
                    )
                    self.data.xfrc_applied[bid, :3] = cup_rot @ f_local

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        cup_pos = self.data.xpos[self._cup_body_id].copy()
        cup_rot = self.data.xmat[self._cup_body_id].reshape(3, 3).copy()
        ee_pos = self.data.site_xpos[self._ee_site_id].copy()

        cup_tilt_deg = math.degrees(
            math.acos(max(-1.0, min(1.0, float(cup_rot[2, 2]))))
        )
        goal_xyz = np.array(
            [self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64
        )
        xy_dist = float(np.linalg.norm(cup_pos[:2] - goal_xyz[:2]))
        cup_center = cup_pos + cup_rot @ np.array([0.0, 0.0, 0.052])
        ee_to_obj = float(np.linalg.norm(ee_pos - cup_center))

        grip = self._read_gripper_proprio_locked()
        spilled_count = len(self._spilled_indices)
        spill_ratio = spilled_count / float(self.DROPLET_COUNT)
        slosh_peak_deg = self._slosh_model.slosh_peak_deg

        cup_in_target_zone = xy_dist <= 0.045
        cup_on_table = float(cup_pos[2]) <= 0.012
        gripper_released = grip["width_mm"] >= 68.0 or not grip["contact_detected"]
        cup_released_upright = bool(
            cup_on_table and gripper_released and cup_tilt_deg <= 7.0
        )

        failure_reasons: List[str] = []
        if spilled_count > 0:
            failure_reasons.append(f"water_spilled:{spilled_count}/{self.DROPLET_COUNT}")
        if slosh_peak_deg > 14.0:
            failure_reasons.append(f"excessive_slosh:{slosh_peak_deg:.1f}deg")
        if cup_tilt_deg > 25.0:
            failure_reasons.append(f"cup_tipped:{cup_tilt_deg:.1f}deg")

        failed = bool(spilled_count > 0 or cup_tilt_deg > 25.0)
        success = bool(
            cup_in_target_zone
            and self._cup_lifted_max_z_m >= 0.08
            and cup_tilt_deg <= 7.0
            and spilled_count == 0
            and slosh_peak_deg <= 14.0
            and cup_released_upright
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": cup_pos.tolist(),
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": ee_to_obj,
            "object_to_target_xy_dist_m": xy_dist,
            "task_specific": {
                "cup_pos_xyz": [round(float(v), 5) for v in cup_pos],
                "cup_tilt_deg": round(cup_tilt_deg, 2),
                "cup_lifted_max_z_m": round(self._cup_lifted_max_z_m, 4),
                "cup_in_target_zone": cup_in_target_zone,
                "cup_released_upright": cup_released_upright,
                "slosh_angle_deg": round(self._slosh_model.slosh_angle_deg, 2),
                "slosh_peak_deg": round(slosh_peak_deg, 2),
                "water_particles_total": self.DROPLET_COUNT,
                "water_particles_spilled": spilled_count,
                "spill_ratio": round(spill_ratio, 4),
                "min_rim_margin_mm": round(self._slosh_model.state.min_rim_margin_mm, 2),
            },
        }
