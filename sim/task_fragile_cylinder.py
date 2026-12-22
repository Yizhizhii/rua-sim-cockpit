"""Task 4: Fragile Smooth Porcelain Cylinder Grasp (``fragile_cylinder_grasp``).

A high-precision force-and-zone manipulation benchmark:
- Tall thin-walled glazed celadon porcelain cylinder (diameter 56 mm, height 122 mm,
  280 g) with ultra-smooth slippery upper/lower glazed walls (mu = 0.06) and a narrow
  24 mm satin-frosted champagne waist band (z = 48..72 mm, mu = 0.16) bordered by thin
  gold trim rings.
- Starts at a non-ideal offset and tilted arm pose (~9-10 cm XY offset).

Three realistic physical failure modes for unguided zero-shot control:
1. **Too weak / slipped** (e.g., ``soft_close`` or insufficient tightening): on the smooth
   ceramic surface, normal clamping force is below the gravity friction threshold and the
   cylinder slips cleanly out of the fingers during lift (``object_slipped=True``).
2. **Too strong / crushed** (e.g., ``firm_close`` or over-tightening): clamping force
   exceeds the thin porcelain wall fracture limit, visually and physically shattering the
   cylinder into 4 scattered ceramic shards (``object_crushed=True``).
3. **Outside the narrow waist zone** (too high above z=72 mm or too low below z=48 mm, or
   off-center in XY): ultra-slick glazed ceramic walls cannot hold the weight without
   exceeding the crush limit, causing slip or knock-over.

Only landing accurately inside the narrow mid-waist zone AND closing progressively into
the controlled middle force window (``soft_close`` + gradual ``tighten`` or unlocked
closed-loop force macro) lifts and delivers the fragile cylinder intact onto the goal tray.

Supports variants: ``standard``, ``shifted_left``, ``far_right``.
Strictly preserves the zero-privilege AI observation firewall.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Set, Tuple

import mujoco
import numpy as np

from .base_arm_env import SimEnv
from .visual_assets import (
    add_crafted_round_goal_tray,
    add_crafted_round_start_coaster,
    add_hollow_ring_mesh,
    add_lathe_mesh,
)

FRAGILE_CYLINDER_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.45, -0.17),
        "goal_xy_m": (0.45, 0.20),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.37, -0.10, 0.255),
        "arm_init_rpy_deg": (4.0, -4.0, 12.0),
    },
    "shifted_left": {
        "start_xy_m": (0.48, -0.14),
        "goal_xy_m": (0.42, 0.21),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.40, -0.21, 0.255),
        "arm_init_rpy_deg": (-4.0, 4.0, -14.0),
    },
    "far_right": {
        "start_xy_m": (0.42, -0.19),
        "goal_xy_m": (0.49, 0.21),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.50, -0.12, 0.255),
        "arm_init_rpy_deg": (3.0, 5.0, -10.0),
    },
}


class FragileCylinderGraspEnv(SimEnv):
    """Franka Emika Panda fragile smooth porcelain cylinder grasp environment."""

    TASK_NAME: str = "fragile_cylinder_grasp"
    TASK_INSTRUCTION: str = (
        "Pick up the smooth fragile porcelain cylinder by centering on its narrow middle "
        "band and applying just enough controlled grip force (too light slips, too hard "
        "shatters it), then carry it smoothly onto the green goal tray on the right."
    )

    CYL_RADIUS: float = 0.028  # 56 mm outer diameter
    CYL_HEIGHT: float = 0.092  # 92 mm tall thin-walled vessel (clean Panda palm clearance!)
    CYL_MASS: float = 0.28     # 280 g

    # Narrow mid-waist grip band (only 22 mm vertical window!)
    BAND_Z_MIN: float = 0.050
    BAND_Z_MAX: float = 0.072
    BAND_Z_CENTER: float = 0.061

    # Fracture threshold: bilateral opposing per-finger squeeze force (N)
    # Calibrated so soft_close/x1 (<7 N) slips, controlled mid pinch (x3-x4, 14-20 N) holds,
    # and firm_close or over-tightening (x6+, >23.5 N/finger) shatters cleanly.
    CRUSH_PER_FINGER_N: float = 23.5
    CRUSH_CONSEC_SUBSTEPS: int = 4
    SHARD_COUNT: int = 4

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._cyl_body_id: int = -1
        self._cyl_qpos_adr: int = -1
        self._cyl_dof_adr: int = -1
        self._cyl_geom_ids: Set[int] = set()
        self._left_finger_geom_ids: Set[int] = set()
        self._right_finger_geom_ids: Set[int] = set()
        self._shard_qpos_adrs: List[int] = []
        self._shard_dof_adrs: List[int] = []

        self._active_start_xy: Tuple[float, float] = (0.45, -0.17)
        self._active_goal_xy: Tuple[float, float] = (0.45, 0.20)
        self._active_tray_radius: float = 0.075

        self._cyl_lifted_max_z_m: float = 0.0
        self._peak_tilt_deg: float = 0.0
        self._ever_tipped: bool = False
        self._peak_squeeze_n: float = 0.0
        self._crush_counter: int = 0
        self._crushed: bool = False
        self._ever_contacted: bool = False
        self._slipped_during_lift: bool = False
        self._contact_start_z: float = 0.0
        self._max_ee_z_after_contact: float = 0.0

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in FRAGILE_CYLINDER_VARIANTS:
            raise ValueError(
                f"Unknown fragile_cylinder_grasp variant '{variant}'. "
                f"Expected one of {sorted(FRAGILE_CYLINDER_VARIANTS)}"
            )
        return FRAGILE_CYLINDER_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        tray_r = float(vcfg["target_tray_radius_m"])

        wb = spec.worldbody

        # 1. Sculpted circular slate-silicone start coaster & walnut goal tray
        add_crafted_round_start_coaster(spec, sx, sy, radius=0.064)
        add_crafted_round_goal_tray(spec, gx, gy, radius=tray_r)

        # 2. Intact fragile smooth porcelain cylinder (origin at bottom center z=0)
        cyl = wb.add_body(name="fragile_cyl_body", pos=[sx, sy, 0.0005])
        cyl.add_freejoint(name="fragile_cyl_free")

        # --- Hidden 3-zone analytic collision stack (group=3) ---
        # Lower ultra-slick glazed zone (z = 0..48 mm, mu = 0.06 -> slips!)
        low_h = self.BAND_Z_MIN
        cyl.add_geom(
            name="fragile_cyl_col_lower",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.5 * low_h],
            size=[self.CYL_RADIUS, 0.5 * low_h, 0.0],
            mass=self.CYL_MASS * 0.44,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.05, 0.0004, 0.0001],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Narrow central satin waist zone (z = 50..72 mm, 22 mm tall, mu = 0.22)
        band_h = self.BAND_Z_MAX - self.BAND_Z_MIN
        cyl.add_geom(
            name="fragile_cyl_col_band",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, self.BAND_Z_CENTER],
            size=[self.CYL_RADIUS, 0.5 * band_h, 0.0],
            mass=self.CYL_MASS * 0.24,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.22, 0.0025, 0.0004],
            condim=4,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Upper ultra-slick glazed zone (z = 72..92 mm, mu = 0.05 -> slips!)
        up_h = self.CYL_HEIGHT - self.BAND_Z_MAX
        cyl.add_geom(
            name="fragile_cyl_col_upper",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, self.BAND_Z_MAX + 0.5 * up_h],
            size=[self.CYL_RADIUS, 0.5 * up_h, 0.0],
            mass=self.CYL_MASS * 0.32,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.05, 0.0004, 0.0001],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Bottom anti-skid foot pad touching tabletop (so cylinder stands steady at rest)
        cyl.add_geom(
            name="fragile_cyl_col_foot",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0015],
            size=[self.CYL_RADIUS - 0.0025, 0.0015, 0.0],
            mass=0.002,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.65, 0.005, 0.001],
            condim=4,
        )

        # --- Sculpted smooth lathe-revolved celadon porcelain visuals ---
        r0 = self.CYL_RADIUS
        add_lathe_mesh(
            spec,
            "fragile_cyl_lower_mesh",
            profile_rz=[
                (r0 - 0.0032, 0.0000),
                (r0 - 0.0010, 0.0022),
                (r0 + 0.0002, 0.0085),
                (r0 + 0.0004, 0.0260),
                (r0 + 0.0002, self.BAND_Z_MIN),
            ],
            segments=56,
            axis="z",
            close_bottom=True,
            close_top=False,
        )
        cyl.add_geom(
            name="fragile_cyl_vis_lower",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_cyl_lower_mesh",
            material="mat_porcelain_celadon",
            contype=0,
            conaffinity=0,
        )
        # Narrow champagne-ivory satin grip waist band (z = 48..72 mm)
        add_lathe_mesh(
            spec,
            "fragile_cyl_band_mesh",
            profile_rz=[
                (r0 + 0.0002, self.BAND_Z_MIN),
                (r0 + 0.0006, self.BAND_Z_MIN + 0.003),
                (r0 + 0.0006, self.BAND_Z_MAX - 0.003),
                (r0 + 0.0002, self.BAND_Z_MAX),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        cyl.add_geom(
            name="fragile_cyl_vis_band",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_cyl_band_mesh",
            material="mat_porcelain_satin_band",
            contype=0,
            conaffinity=0,
        )
        # Twin delicate polished-gold hairline trim rings bracketing the narrow waist zone
        for tag, z_ring in (("bot", self.BAND_Z_MIN), ("top", self.BAND_Z_MAX)):
            add_hollow_ring_mesh(
                spec,
                f"fragile_gold_ring_{tag}_mesh",
                outer_r=r0 + 0.0011,
                inner_r=r0 - 0.0002,
                z_bottom=z_ring - 0.0011,
                z_top=z_ring + 0.0011,
                bevel=0.0003,
                segments=56,
            )
            cyl.add_geom(
                name=f"fragile_cyl_gold_{tag}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"fragile_gold_ring_{tag}_mesh",
                material="mat_polished_brass",
                contype=0,
                conaffinity=0,
            )
        # Glossy upper celadon neck + rolled thin-walled hollow porcelain rim
        add_lathe_mesh(
            spec,
            "fragile_cyl_upper_mesh",
            profile_rz=[
                (r0 + 0.0002, self.BAND_Z_MAX),
                (r0 + 0.0004, self.BAND_Z_MAX + 0.009),
                (r0 + 0.0008, self.CYL_HEIGHT - 0.0030),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        cyl.add_geom(
            name="fragile_cyl_vis_upper",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_cyl_upper_mesh",
            material="mat_porcelain_celadon",
            contype=0,
            conaffinity=0,
        )
        add_hollow_ring_mesh(
            spec,
            "fragile_cyl_lip_mesh",
            outer_r=r0 + 0.0011,
            inner_r=r0 - 0.0034,
            z_bottom=self.CYL_HEIGHT - 0.0034,
            z_top=self.CYL_HEIGHT + 0.0006,
            bevel=0.0010,
            segments=56,
        )
        cyl.add_geom(
            name="fragile_cyl_vis_lip",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_cyl_lip_mesh",
            material="mat_porcelain_celadon",
            contype=0,
            conaffinity=0,
        )
        # Delicate gold rim fillet + dark hollow interior depth (unmistakably thin-walled in WRIST_CAM!)
        add_hollow_ring_mesh(
            spec,
            "fragile_cyl_lip_gold_mesh",
            outer_r=r0 + 0.0007,
            inner_r=r0 - 0.0012,
            z_bottom=self.CYL_HEIGHT - 0.0004,
            z_top=self.CYL_HEIGHT + 0.0009,
            bevel=0.0002,
            segments=56,
        )
        cyl.add_geom(
            name="fragile_cyl_vis_lip_gold",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_cyl_lip_gold_mesh",
            material="mat_polished_brass",
            contype=0,
            conaffinity=0,
        )
        cyl.add_geom(
            name="fragile_cyl_interior_shadow",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, self.CYL_HEIGHT - 0.0040],
            size=[r0 - 0.0035, 0.0008, 0.0],
            material="mat_cast_iron_interior",
            contype=0,
            conaffinity=0,
        )

        # 3. Four dormant porcelain shards (parked safely below floor until shatter event!)
        for k in range(self.SHARD_COUNT):
            sb = wb.add_body(
                name=f"fragile_shard_{k}",
                pos=[0.0, 0.25 * k, -4.5],
            )
            sb.add_freejoint(name=f"fragile_shard_free_{k}")
            # Curved broken porcelain wall slab (outer celadon glaze + inner raw fracture edge)
            sb.add_geom(
                name=f"fragile_shard_col_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.0],
                size=[0.015, 0.0036, 0.028 + 0.005 * (k % 2)],
                mass=self.CYL_MASS / float(self.SHARD_COUNT),
                material="mat_porcelain_celadon",
                friction=[0.45, 0.005, 0.001],
                condim=3,
            )
            sb.add_geom(
                name=f"fragile_shard_edge_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, -0.0020, 0.001],
                size=[0.013, 0.0016, 0.025 + 0.004 * (k % 2)],
                material="mat_porcelain_fracture",
                contype=0,
                conaffinity=0,
            )
            sb.add_geom(
                name=f"fragile_shard_band_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0022, 0.005],
                size=[0.0152, 0.0015, 0.0095],
                material="mat_porcelain_satin_band",
                contype=0,
                conaffinity=0,
            )

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._cyl_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fragile_cyl_body")
        jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "fragile_cyl_free")
        self._cyl_qpos_adr = int(m.jnt_qposadr[jnt])
        self._cyl_dof_adr = int(m.jnt_dofadr[jnt])

        self._cyl_geom_ids = set()
        for gname in (
            "fragile_cyl_col_lower",
            "fragile_cyl_col_band",
            "fragile_cyl_col_upper",
            "fragile_cyl_col_foot",
        ):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self._cyl_geom_ids.add(gid)

        left_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        right_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        self._left_finger_geom_ids = {
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) == left_bid
        }
        self._right_finger_geom_ids = {
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) == right_bid
        }

        self._shard_qpos_adrs = []
        self._shard_dof_adrs = []
        for k in range(self.SHARD_COUNT):
            sj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fragile_shard_free_{k}")
            self._shard_qpos_adrs.append(int(m.jnt_qposadr[sj]))
            self._shard_dof_adrs.append(int(m.jnt_dofadr[sj]))

    def _reset_task_state(self, rng: np.random.Generator, variant: str) -> None:
        assert self.model is not None and self.data is not None
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        tray_r = float(vcfg["target_tray_radius_m"])

        if self._seed > 0:
            sx = float(sx + rng.uniform(-0.008, 0.008))
            sy = float(sy + rng.uniform(-0.008, 0.008))

        self._active_start_xy = (sx, sy)
        self._active_goal_xy = (gx, gy)
        self._active_tray_radius = tray_r

        self._cyl_lifted_max_z_m = 0.0
        self._peak_tilt_deg = 0.0
        self._ever_tipped = False
        self._peak_squeeze_n = 0.0
        self._crush_counter = 0
        self._crushed = False
        self._ever_contacted = False
        self._slipped_during_lift = False
        self._contact_start_z = 0.0
        self._max_ee_z_after_contact = 0.0

        self.data.qpos[self._cyl_qpos_adr : self._cyl_qpos_adr + 7] = [
            sx, sy, 0.0005, 1.0, 0.0, 0.0, 0.0
        ]
        self.data.qvel[self._cyl_dof_adr : self._cyl_dof_adr + 6] = 0.0

        # Park all shards out of sight below studio floor
        for k, (qadr, dadr) in enumerate(zip(self._shard_qpos_adrs, self._shard_dof_adrs)):
            self.data.qpos[qadr : qadr + 7] = [0.0, 0.25 * k, -4.5, 1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dadr : dadr + 6] = 0.0

        # Non-ideal offset & tilted starting pose
        arm_pos = tuple(vcfg.get("arm_init_pos_m", (sx - 0.08, sy + 0.07, 0.255)))
        arm_rpy = tuple(vcfg.get("arm_init_rpy_deg", (4.0, -4.0, 12.0)))
        if self._seed > 0:
            arm_pos = (
                float(arm_pos[0] + rng.uniform(-0.012, 0.012)),
                float(arm_pos[1] + rng.uniform(-0.012, 0.012)),
                float(arm_pos[2] + rng.uniform(-0.010, 0.010)),
            )
            arm_rpy = (
                float(arm_rpy[0] + rng.uniform(-2.0, 2.0)),
                float(arm_rpy[1] + rng.uniform(-2.0, 2.0)),
                float(arm_rpy[2] + rng.uniform(-4.0, 4.0)),
            )
        self._set_arm_to_pose_instant_locked(
            target_pos=arm_pos,
            target_rpy_deg=arm_rpy,
            gripper_width_mm=80.0,
        )

    def _trigger_shatter_locked(self) -> None:
        """Fracture intact cylinder into 4 physically scattered ceramic shards."""
        assert self.model is not None and self.data is not None
        self._crushed = True
        cyl_pos = self.data.xpos[self._cyl_body_id].copy()
        cyl_rot = self.data.xmat[self._cyl_body_id].reshape(3, 3).copy()

        # Hide intact cylinder below studio floor
        self.data.qpos[self._cyl_qpos_adr : self._cyl_qpos_adr + 7] = [
            0.0, -2.0, -4.5, 1.0, 0.0, 0.0, 0.0
        ]
        self.data.qvel[self._cyl_dof_adr : self._cyl_dof_adr + 6] = 0.0

        # Spawn 4 broken porcelain wall shards bursting gently outward from cylinder center
        for k, (qadr, dadr) in enumerate(zip(self._shard_qpos_adrs, self._shard_dof_adrs)):
            ang = (2.0 * math.pi * k) / float(self.SHARD_COUNT) + 0.35
            local_off = np.array(
                [
                    (self.CYL_RADIUS - 0.004) * math.cos(ang),
                    (self.CYL_RADIUS - 0.004) * math.sin(ang),
                    0.048 + 0.014 * (k % 2),
                ],
                dtype=np.float64,
            )
            world_p = cyl_pos + cyl_rot @ local_off
            world_p[2] = max(0.036, float(world_p[2]))
            cz, sz = math.cos(0.5 * (ang + math.pi * 0.5)), math.sin(0.5 * (ang + math.pi * 0.5))
            self.data.qpos[qadr : qadr + 7] = [
                float(world_p[0]),
                float(world_p[1]),
                float(world_p[2]),
                cz,
                0.08 * math.cos(ang),
                0.08 * math.sin(ang),
                sz,
            ]
            # Subtle outward fracture burst + spin
            self.data.qvel[dadr : dadr + 6] = [
                0.18 * math.cos(ang),
                0.18 * math.sin(ang),
                0.10,
                2.5 * math.sin(ang),
                -2.5 * math.cos(ang),
                1.2 * (1 if k % 2 == 0 else -1),
            ]
        mujoco.mj_forward(self.model, self.data)

    def _on_physics_substep(self, dt: float) -> None:
        assert self.model is not None and self.data is not None
        if self._crushed:
            return

        # 1) Measure real opposing finger squeeze force on the fragile porcelain cylinder
        left_n = 0.0
        right_n = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self._cyl_geom_ids:
                other = g2
            elif g2 in self._cyl_geom_ids:
                other = g1
            else:
                continue
            if other in self._left_finger_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                left_n += max(0.0, float(cf[0]))
            elif other in self._right_finger_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                right_n += max(0.0, float(cf[0]))

        # Opposing bilateral pinch force (minimum of left & right jaw normal force!)
        if left_n > 1.5 and right_n > 1.5:
            squeeze_per_finger = min(left_n, right_n)
            if squeeze_per_finger > self._peak_squeeze_n:
                self._peak_squeeze_n = squeeze_per_finger
            self._ever_contacted = True
            if squeeze_per_finger >= self.CRUSH_PER_FINGER_N:
                self._crush_counter += 1
                if self._crush_counter >= self.CRUSH_CONSEC_SUBSTEPS:
                    self._trigger_shatter_locked()
                    return
            else:
                self._crush_counter = 0
        else:
            self._crush_counter = 0

        # 2) Track lift height, tilt, and slip during lift
        cyl_pos = self.data.xpos[self._cyl_body_id]
        cyl_rot = self.data.xmat[self._cyl_body_id].reshape(3, 3)
        cyl_z = float(cyl_pos[2])
        if cyl_z > self._cyl_lifted_max_z_m:
            self._cyl_lifted_max_z_m = cyl_z

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(cyl_rot[2, 2])))))
        if tilt_deg > self._peak_tilt_deg:
            self._peak_tilt_deg = tilt_deg
        if tilt_deg > 22.0:
            self._ever_tipped = True

        ee_pos = self.data.site_xpos[self._ee_site_id]
        # Clear recoverable slip latch if operator cleanly re-grasps and lifts upright!
        if cyl_z >= 0.032 and tilt_deg < 15.0:
            self._slipped_during_lift = False
        if self._ever_contacted:
            if float(ee_pos[2]) > self._max_ee_z_after_contact:
                self._max_ee_z_after_contact = float(ee_pos[2])
            # Detect slip: gripper tried to lift up >= 5.5 cm above waist while closed,
            # yet cylinder slid back down near tabletop!
            if (
                self._gripper_target_ctrl < 230.0
                and float(ee_pos[2]) >= self.BAND_Z_CENTER + 0.055
                and cyl_z < 0.012
                and (left_n + right_n) < 1.0
            ):
                self._slipped_during_lift = True

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        cyl_pos = self.data.xpos[self._cyl_body_id].copy()
        cyl_rot = self.data.xmat[self._cyl_body_id].reshape(3, 3).copy()
        ee_pos, _ = self._get_ee_pos_rot_locked()

        tilt_deg = 0.0 if self._crushed else math.degrees(
            math.acos(max(-1.0, min(1.0, float(cyl_rot[2, 2]))))
        )
        goal_xyz = np.array([self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64)
        band_world = cyl_pos + cyl_rot @ np.array([0.0, 0.0, self.BAND_Z_CENTER])

        xy_dist = 9.99 if self._crushed else float(np.linalg.norm(cyl_pos[:2] - goal_xyz[:2]))
        ee_to_band = 9.99 if self._crushed else float(np.linalg.norm(ee_pos - band_world))
        grip = self._read_gripper_proprio_locked()

        in_target_zone = (not self._crushed) and (xy_dist <= self._active_tray_radius - 0.015)
        on_table = (not self._crushed) and (float(cyl_pos[2]) <= 0.012)
        gripper_released = grip["width_mm"] >= 66.0 or not grip["contact_detected"]
        tipped = bool((not self._crushed) and (tilt_deg > 18.0 or self._ever_tipped))

        active_slip = bool(self._slipped_during_lift and not in_target_zone and float(cyl_pos[2]) < 0.025)
        failure_reasons: List[str] = []
        if self._crushed:
            failure_reasons.append(f"cylinder_crushed:{self._peak_squeeze_n:.1f}N")
        if active_slip:
            failure_reasons.append("cylinder_slipped")
        if tipped:
            failure_reasons.append(f"cylinder_tipped:{self._peak_tilt_deg:.1f}deg")

        failed = bool(self._crushed or tipped or active_slip)
        success = bool(
            in_target_zone
            and self._cyl_lifted_max_z_m >= 0.030
            and not failed
            and tilt_deg <= 10.0
            and on_table
            and gripper_released
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": [round(float(v), 5) for v in cyl_pos],
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": round(ee_to_band, 5),
            "object_to_target_xy_dist_m": round(xy_dist, 5),
            "task_specific": {
                "cylinder_pos_xyz": [round(float(v), 5) for v in cyl_pos],
                "cylinder_tilt_deg": round(tilt_deg, 2),
                "peak_tilt_deg": round(self._peak_tilt_deg, 2),
                "cylinder_lifted_max_z_m": round(self._cyl_lifted_max_z_m, 4),
                "cylinder_in_target_zone": in_target_zone,
                "peak_squeeze_per_finger_n": round(self._peak_squeeze_n, 2),
                "crush_threshold_n": self.CRUSH_PER_FINGER_N,
                "object_crushed": self._crushed,
                "object_slipped": self._slipped_during_lift,
                "object_tipped": tipped,
            },
        }
