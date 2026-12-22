"""Task 3: Long-Handle Round Saucepan with Loose Lid (``saucepan_grasp``).

Cross-object generalization benchmark paired with ``mallet_grasp`` (same
``asymmetric_handle_grasp`` family, completely different non-cuboid geometry & appearance):
- Heavy round deep-teal cylindrical pot body (diameter 90 mm > 80 mm max gripper opening,
  height 44 mm, 330 g) with polished steel rim.
- Independent freejoint loose coral-copper round lid with central gold knob (36 g) seated
  atop the pot rim.
- Slender cylindrical birch handle (diameter 21 mm, length 128 mm, 55 g) extending radially
  from the pot wall at z = 28 mm.
- Starts at a non-ideal arm hover pose (~10.5 cm offset in opposite direction, tilted,
  opposite yaw).

Four realistic physical failure modes for unguided zero-shot control:
1. Trying to wrap around the 90 mm round pot body fails (> 80 mm max jaw opening) and knocks
   the pot/lid aside.
2. Grabbing the central gold lid knob lifts ONLY the loose round lid (``lid_only_lifted=True``).
3. Grabbing the middle/far end of the long slender handle creates excessive cantilever torque,
   pitching the heavy pot downward (> 20 deg) and dumping the loose lid right off!
4. Wrong yaw or inaccurate Z misses the thin 21 mm cylindrical handle.

Supports variants: ``standard``, ``rotated_pos_55``, ``far_start``.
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
    add_hollow_ring_mesh,
    add_lathe_mesh,
)

SAUCEPAN_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.48, -0.16),
        "initial_yaw_deg": -54.0,
        "goal_xy_m": (0.43, 0.20),
        "target_tray_half_extents_m": (0.080, 0.080),
        "arm_init_pos_m": (0.37, -0.09, 0.260),
        "arm_init_rpy_deg": (-5.0, 4.0, 16.0),
    },
    "rotated_pos_55": {
        "start_xy_m": (0.44, -0.17),
        "initial_yaw_deg": 55.0,
        "goal_xy_m": (0.45, 0.21),
        "target_tray_half_extents_m": (0.080, 0.080),
        "arm_init_pos_m": (0.37, -0.09, 0.260),
        "arm_init_rpy_deg": (4.0, -4.0, -18.0),
    },
    "far_start": {
        "start_xy_m": (0.50, -0.13),
        "initial_yaw_deg": -135.0,
        "goal_xy_m": (0.42, 0.21),
        "target_tray_half_extents_m": (0.080, 0.080),
        "arm_init_pos_m": (0.42, -0.21, 0.260),
        "arm_init_rpy_deg": (-4.0, -4.0, 20.0),
    },
}


def _yaw_err_mod_180_deg(a_deg: float, b_deg: float) -> float:
    """Minimal angular error in [0, 90] deg between two 180-deg symmetric axes."""
    diff = (a_deg - b_deg + 90.0) % 180.0 - 90.0
    return abs(float(diff))


class SaucepanGraspEnv(SimEnv):
    """Franka Emika Panda long-handle lidded saucepan grasp environment."""

    TASK_NAME: str = "saucepan_grasp"
    TASK_INSTRUCTION: str = (
        "Grasp the round lidded saucepan by its handle steadily without dropping the lid "
        "from the dark start pad, carry it onto the green goal tray on the right, and set it down."
    )

    # Heavy round cylindrical pot body (diameter 90 mm > 80 mm gripper opening!)
    POT_RADIUS: float = 0.045
    POT_HGT: float = 0.044
    POT_MASS: float = 0.26

    # Slender cylindrical side handle along local -X
    HANDLE_X_ROOT: float = -0.045
    HANDLE_X_TAIL: float = -0.168
    HANDLE_RADIUS: float = 0.0105  # 21 mm diameter
    HANDLE_Z_LOCAL: float = 0.028
    HANDLE_MASS: float = 0.055

    # Ideal handle-neck grasp offset closest to heavy pot wall (cleanly clears lid rim)
    NECK_GRASP_X_LOCAL: float = -0.070

    # Independent separable round lid + central knob
    LID_RADIUS: float = 0.046
    LID_HGT: float = 0.008
    LID_MASS: float = 0.036

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._pot_body_id: int = -1
        self._pot_qpos_adr: int = -1
        self._pot_dof_adr: int = -1
        self._lid_body_id: int = -1
        self._lid_qpos_adr: int = -1
        self._lid_dof_adr: int = -1

        self._active_start_xy: Tuple[float, float] = (0.48, -0.16)
        self._active_goal_xy: Tuple[float, float] = (0.43, 0.20)
        self._active_initial_yaw_deg: float = -54.0
        self._pot_lifted_max_z_m: float = 0.0
        self._ever_lid_only_lifted: bool = False
        self._ever_pot_tipped: bool = False
        self._peak_tilt_deg: float = 0.0

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in SAUCEPAN_VARIANTS:
            raise ValueError(
                f"Unknown saucepan_grasp variant '{variant}'. "
                f"Expected one of {sorted(SAUCEPAN_VARIANTS)}"
            )
        return SAUCEPAN_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        yaw_rad = math.radians(float(vcfg["initial_yaw_deg"]))
        tray_hx, tray_hy = vcfg["target_tray_half_extents_m"]
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        wb = spec.worldbody

        # 1. Precision dark-slate silicone start work mat with brushed steel trim
        add_crafted_rect_start_mat(spec, sx, sy, hx=0.116, hy=0.116)

        # 2. 3D walnut-framed emerald-linen goal serving tray with brass corner accents
        add_crafted_rect_goal_tray(spec, gx, gy, hx=tray_hx, hy=tray_hy)

        # 3. Round heavy French enameled saucepan + slender radial birch handle
        pot = wb.add_body(
            name="saucepan_body",
            pos=[sx, sy, 0.0005],
            quat=[cz, 0.0, 0.0, sz],
        )
        pot.add_freejoint(name="saucepan_body_free")

        # --- Hidden analytic collision primitives (group=3) ---
        pot.add_geom(
            name="saucepan_pot_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.5 * self.POT_HGT],
            size=[self.POT_RADIUS, 0.5 * self.POT_HGT, 0.0],
            mass=self.POT_MASS,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.40, 0.001, 0.0005],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        pot.add_geom(
            name="saucepan_handle_shaft_col",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                self.HANDLE_X_TAIL,
                0.0,
                self.HANDLE_Z_LOCAL,
                self.HANDLE_X_ROOT - 0.002,
                0.0,
                self.HANDLE_Z_LOCAL,
            ],
            size=[self.HANDLE_RADIUS, 0.0, 0.0],
            mass=self.HANDLE_MASS,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.95, 0.0102, 0.0010],
            condim=4,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )

        # --- Sculpted smooth lathe-revolved saucepan visual meshes ---
        pr = self.POT_RADIUS
        ph = self.POT_HGT
        # (a) Brushed stainless-steel induction base heel
        add_lathe_mesh(
            spec,
            "saucepan_base_steel_mesh",
            profile_rz=[
                (pr - 0.0060, 0.0000),
                (pr - 0.0035, 0.0012),
                (pr - 0.0012, 0.0042),
                (pr + 0.0004, 0.0078),
            ],
            segments=56,
            axis="z",
            close_bottom=True,
            close_top=False,
        )
        pot.add_geom(
            name="saucepan_base_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_base_steel_mesh",
            material="mat_brushed_steel",
            contype=0,
            conaffinity=0,
        )

        # (b) Curved-belly French Aegean-teal enameled pot body with decorative cast ridge
        add_lathe_mesh(
            spec,
            "saucepan_belly_enamel_mesh",
            profile_rz=[
                (pr + 0.0002, 0.0074),
                (pr + 0.0016, 0.0145),
                (pr + 0.0022, 0.0235),
                (pr + 0.0018, 0.0320),
                (pr + 0.0024, 0.0342),  # subtle French cast-iron decorative bead
                (pr + 0.0013, 0.0365),
                (pr + 0.0008, ph - 0.0030),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        pot.add_geom(
            name="saucepan_belly_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_belly_enamel_mesh",
            material="mat_enamel_teal",
            contype=0,
            conaffinity=0,
        )

        # (c) Rolled polished stainless-steel pouring lip + satin cast-iron dark interior
        add_hollow_ring_mesh(
            spec,
            "saucepan_rolled_lip_mesh",
            outer_r=pr + 0.0024,
            inner_r=pr - 0.0032,
            z_bottom=ph - 0.0034,
            z_top=ph + 0.0008,
            bevel=0.0013,
            segments=56,
        )
        pot.add_geom(
            name="saucepan_rim_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_rolled_lip_mesh",
            material="mat_brushed_steel",
            contype=0,
            conaffinity=0,
        )
        pot.add_geom(
            name="saucepan_interior_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, ph - 0.0010],
            size=[pr - 0.0026, 0.0005, 0.0],
            material="mat_cast_iron_interior",
            contype=0,
            conaffinity=0,
        )

        # (d) Riveted brushed-steel tapered handle bolster & twin brass mounting rivets
        rh = self.HANDLE_RADIUS
        add_lathe_mesh(
            spec,
            "saucepan_bolster_mesh",
            profile_rz=[
                (rh * 1.15, self.HANDLE_X_ROOT - 0.015),
                (rh * 1.24, self.HANDLE_X_ROOT - 0.011),
                (rh * 1.32, self.HANDLE_X_ROOT - 0.003),
                (rh * 1.48, self.HANDLE_X_ROOT + 0.004),
            ],
            segments=48,
            axis="x",
        )
        pot.add_geom(
            name="saucepan_handle_bracket_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_bolster_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_brushed_steel",
            contype=0,
            conaffinity=0,
        )
        for sign, tag in ((-1.0, "neg"), (1.0, "pos")):
            pot.add_geom(
                name=f"saucepan_rivet_{tag}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[self.HANDLE_X_ROOT - 0.002, sign * 0.0135, self.HANDLE_Z_LOCAL],
                size=[0.0024, 0.0, 0.0],
                material="mat_polished_brass",
                contype=0,
                conaffinity=0,
            )

        # (e) Turned Scandinavian blonde-birch wooden handle + brass end-cap
        add_lathe_mesh(
            spec,
            "saucepan_birch_handle_mesh",
            profile_rz=[
                (rh * 0.72, self.HANDLE_X_TAIL - 0.004),
                (rh * 1.12, self.HANDLE_X_TAIL + 0.002),
                (rh * 1.20, self.HANDLE_X_TAIL + 0.018),
                (rh * 1.14, self.HANDLE_X_TAIL + 0.048),
                (rh * 1.05, self.HANDLE_X_TAIL + 0.082),
                (rh * 0.98, self.HANDLE_X_ROOT - 0.022),
                (rh * 1.08, self.HANDLE_X_ROOT - 0.014),
            ],
            segments=48,
            axis="x",
        )
        pot.add_geom(
            name="saucepan_handle_birch_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_birch_handle_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_birch_wood",
            contype=0,
            conaffinity=0,
        )
        add_lathe_mesh(
            spec,
            "saucepan_handle_cap_mesh",
            profile_rz=[
                (0.001, self.HANDLE_X_TAIL - 0.0105),
                (rh * 0.58, self.HANDLE_X_TAIL - 0.0085),
                (rh * 0.88, self.HANDLE_X_TAIL - 0.0038),
                (rh * 0.84, self.HANDLE_X_TAIL - 0.0022),
            ],
            segments=48,
            axis="x",
        )
        pot.add_geom(
            name="saucepan_handle_cap_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_handle_cap_mesh",
            pos=[0.0, 0.0, self.HANDLE_Z_LOCAL],
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )

        # 4. Independent loose sculpted spun-copper domed lid + turned brass finial knob
        lid = wb.add_body(
            name="saucepan_lid",
            pos=[sx, sy, self.POT_HGT + 0.0008],
            quat=[cz, 0.0, 0.0, sz],
        )
        lid.add_freejoint(name="saucepan_lid_free")

        # --- Hidden analytic collision primitives for loose lid ---
        lid.add_geom(
            name="saucepan_lid_disc",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.5 * self.LID_HGT],
            size=[self.LID_RADIUS, 0.5 * self.LID_HGT, 0.0],
            mass=self.LID_MASS * 0.78,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.26, 0.002, 0.0005],
            condim=3,
            priority=1,
            solref=[0.006, 1.0],
            solimp=[0.92, 0.99, 0.001, 0.5, 2.0],
        )
        lid.add_geom(
            name="saucepan_lid_knob",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, self.LID_HGT + 0.0085],
            size=[0.0105, 0.0, 0.0],
            mass=self.LID_MASS * 0.14,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.55, 0.004, 0.001],
            condim=4,
        )
        # 8 tiny shallow INNER locating nubs (like a real European saucepan lid lip)
        # seated inside the pot rim: zero external overhang to snag fingers on open/retract!
        n_nubs = 8
        nub_mass = (self.LID_MASS * 0.08) / n_nubs
        for k in range(n_nubs):
            ang = 2.0 * math.pi * k / n_nubs
            nx = (self.POT_RADIUS - 0.0040) * math.cos(ang)
            ny = (self.POT_RADIUS - 0.0040) * math.sin(ang)
            lid.add_geom(
                name=f"saucepan_lid_lip_{k}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[nx, ny, 0.0012],
                size=[0.0012, 0.0, 0.0],
                mass=nub_mass,
                rgba=[0.0, 0.0, 0.0, 0.0],
                group=3,
                friction=[0.18, 0.001, 0.0005],
                condim=3,
            )

        # --- Sculpted vaulted spun-copper lid + turned brass knob visuals ---
        lr = self.LID_RADIUS
        add_lathe_mesh(
            spec,
            "saucepan_lid_dome_mesh",
            profile_rz=[
                (lr + 0.0012, -0.0016),
                (lr + 0.0026, 0.0004),
                (lr + 0.0022, 0.0026),
                (lr - 0.0015, 0.0042),
                (lr - 0.0065, 0.0066),
                (lr - 0.0125, 0.0074),   # spun concentric accent step
                (lr - 0.0145, 0.0086),
                (lr - 0.0240, 0.0108),
                (0.0110, 0.0120),
                (0.0010, 0.0124),
            ],
            segments=56,
            axis="z",
            close_bottom=True,
            close_top=True,
        )
        lid.add_geom(
            name="saucepan_lid_dome_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_lid_dome_mesh",
            material="mat_spun_copper",
            contype=0,
            conaffinity=0,
        )
        # Turned brushed-steel steam collar + sculpted polished-brass finial knob
        add_lathe_mesh(
            spec,
            "saucepan_lid_knob_mesh",
            profile_rz=[
                (0.0115, 0.0106),
                (0.0092, 0.0122),
                (0.0056, 0.0142),   # slim pedestal neck
                (0.0062, 0.0168),
                (0.0098, 0.0195),
                (0.0112, 0.0226),   # sculpted round brass knob
                (0.0096, 0.0255),
                (0.0056, 0.0270),
                (0.0010, 0.0274),
            ],
            segments=48,
            axis="z",
            close_bottom=True,
            close_top=True,
        )
        lid.add_geom(
            name="saucepan_lid_knob_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="saucepan_lid_knob_mesh",
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._pot_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "saucepan_body")
        pot_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "saucepan_body_free")
        self._pot_qpos_adr = int(m.jnt_qposadr[pot_jnt])
        self._pot_dof_adr = int(m.jnt_dofadr[pot_jnt])

        self._lid_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "saucepan_lid")
        lid_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "saucepan_lid_free")
        self._lid_qpos_adr = int(m.jnt_qposadr[lid_jnt])
        self._lid_dof_adr = int(m.jnt_dofadr[lid_jnt])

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
        self._pot_lifted_max_z_m = 0.0
        self._ever_lid_only_lifted = False
        self._ever_pot_tipped = False
        self._peak_tilt_deg = 0.0

        yaw_rad = math.radians(yaw_deg)
        cz, sz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

        self.data.qpos[self._pot_qpos_adr : self._pot_qpos_adr + 7] = [
            sx, sy, 0.0005, cz, 0.0, 0.0, sz
        ]
        self.data.qvel[self._pot_dof_adr : self._pot_dof_adr + 6] = 0.0

        self.data.qpos[self._lid_qpos_adr : self._lid_qpos_adr + 7] = [
            sx, sy, self.POT_HGT + 0.0008, cz, 0.0, 0.0, sz
        ]
        self.data.qvel[self._lid_dof_adr : self._lid_dof_adr + 6] = 0.0

        arm_pos = tuple(vcfg.get("arm_init_pos_m", (sx + 0.06, sy + 0.09, 0.260)))
        arm_rpy = tuple(vcfg.get("arm_init_rpy_deg", (-5.0, 4.0, 16.0)))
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
        pot_pos = self.data.xpos[self._pot_body_id]
        pot_rot = self.data.xmat[self._pot_body_id].reshape(3, 3)
        lid_pos = self.data.xpos[self._lid_body_id]

        pot_z = float(pot_pos[2])
        lid_z = float(lid_pos[2])
        if pot_z > self._pot_lifted_max_z_m:
            self._pot_lifted_max_z_m = pot_z

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(pot_rot[2, 2])))))
        if tilt_deg > self._peak_tilt_deg:
            self._peak_tilt_deg = tilt_deg
        if tilt_deg > 24.0:
            self._ever_pot_tipped = True

        expected_lid_pos = pot_pos + pot_rot @ np.array([0.0, 0.0, self.POT_HGT])
        sep_mm = float(np.linalg.norm(lid_pos - expected_lid_pos)) * 1000.0
        if (lid_z - self.POT_HGT) > 0.025 and pot_z < 0.015 and sep_mm > 20.0:
            self._ever_lid_only_lifted = True

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        pot_pos = self.data.xpos[self._pot_body_id].copy()
        pot_rot = self.data.xmat[self._pot_body_id].reshape(3, 3).copy()
        lid_pos = self.data.xpos[self._lid_body_id].copy()
        ee_pos, ee_rot = self._get_ee_pos_rot_locked()

        _, _, pot_yaw_rad = mat_to_rpy(pot_rot)
        pot_yaw_deg = math.degrees(pot_yaw_rad)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(pot_rot[2, 2])))))
        _, _, ee_yaw_rad = self.tool_frame.site_mat_to_tool_rpy(ee_rot)
        ee_yaw_deg = math.degrees(ee_yaw_rad)

        expected_lid_pos = pot_pos + pot_rot @ np.array([0.0, 0.0, self.POT_HGT])
        lid_separation_mm = float(np.linalg.norm(lid_pos - expected_lid_pos)) * 1000.0
        lid_detached = bool(lid_separation_mm > 16.0)
        lid_only_lifted = bool(
            self._ever_lid_only_lifted
            or (
                (float(lid_pos[2]) - self.POT_HGT) > 0.025
                and float(pot_pos[2]) < 0.015
                and lid_separation_mm > 20.0
            )
        )

        goal_xyz = np.array([self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64)
        xy_dist = float(np.linalg.norm(pot_pos[:2] - goal_xyz[:2]))
        neck_world = pot_pos + pot_rot @ np.array([self.NECK_GRASP_X_LOCAL, 0.0, self.HANDLE_Z_LOCAL])
        ee_to_neck = float(np.linalg.norm(ee_pos - neck_world))
        grasp_yaw_err_deg = _yaw_err_mod_180_deg(ee_yaw_deg, pot_yaw_deg)

        grip = self._read_gripper_proprio_locked()
        in_target_zone = xy_dist <= 0.055
        on_table = float(pot_pos[2]) <= 0.014
        gripper_released = grip["width_mm"] >= 68.0 or not grip["contact_detected"]
        tipped = bool(tilt_deg > 18.0 or (self._ever_pot_tipped and self._peak_tilt_deg > 24.0))

        failure_reasons: List[str] = []
        if lid_only_lifted:
            failure_reasons.append("lid_only_lifted")
        elif lid_detached:
            failure_reasons.append(f"lid_detached:{lid_separation_mm:.1f}mm")
        if tipped:
            failure_reasons.append(f"saucepan_tipped:{self._peak_tilt_deg:.1f}deg")

        failed = bool(lid_only_lifted or lid_detached or tipped)
        success = bool(
            in_target_zone
            and self._pot_lifted_max_z_m >= 0.070
            and not failed
            and tilt_deg <= 10.0
            and on_table
            and gripper_released
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": pot_pos.tolist(),
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": ee_to_neck,
            "object_to_target_xy_dist_m": xy_dist,
            "task_specific": {
                "pot_pos_xyz": [round(float(v), 5) for v in pot_pos],
                "neck_pos_xyz": [round(float(v), 5) for v in neck_world],
                "pot_yaw_deg": round(pot_yaw_deg, 2),
                "pot_tilt_deg": round(tilt_deg, 2),
                "peak_tilt_deg": round(self._peak_tilt_deg, 2),
                "pot_lifted_max_z_m": round(self._pot_lifted_max_z_m, 4),
                "pot_in_target_zone": in_target_zone,
                "lid_pos_xyz": [round(float(v), 5) for v in lid_pos],
                "lid_separation_mm": round(lid_separation_mm, 2),
                "lid_detached": lid_detached,
                "lid_only_lifted": lid_only_lifted,
                "grasp_yaw_alignment_err_deg": round(grasp_yaw_err_deg, 2),
                "pot_tipped": tipped,
            },
        }
