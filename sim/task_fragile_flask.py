"""Task 5: Fragile Smoked-Amber Crystal Flask Grasp (``fragile_flask_grasp``).

Cross-object generalization benchmark paired with ``fragile_cylinder_grasp`` (same
``fragile_force_grasp`` family, completely distinct silhouette, diameter, material,
color, and start/goal layout):
- Thin-walled smoked-amber crystal glass decanter/flask (wider Ø 60 mm lower bulb
  tapering into a slimmer Ø 50 mm narrow frosted pearl-white waist collar at
  z = 52..72 mm, height 95 mm, 300 g filled with golden-amber liquid).
- Starts on a shifted tabletop position with an opposite non-ideal offset & tilted
  arm hover pose (~10.5 cm XY offset).

Shares the exact same qualitative physical principle as ``fragile_cylinder_grasp`` so
both positive M1/M2 ExperienceCards AND ``Task Fail`` failure-avoidance cards
persisted on ``fragile_cylinder_grasp`` transfer and generalize directly:
1. Too weak (``soft_close`` or ``tighten x1``): fails to grip the slimmer Ø 50 mm
   smooth waist -> slips cleanly on lift (``object_slipped=True``).
2. Too strong (``firm_close`` or over-tightening >= 22.0 N/finger): shatters the
   thin crystal flask into 5 glittering amber glass shards (``object_crushed=True``).
3. Outside the narrow 20 mm frosted pearl waist collar (lower wide glass bulb or
   upper flared lip, mu = 0.045): ultra-slick crystal glass slips even at mid force.
4. Centering accurately on the narrow frosted pearl waist collar and gradually
   tightening into the safe middle load band (~35%-50%) delivers the flask intact.

Supports variants: ``standard``, ``swapped_offset``, ``far_reach``.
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

FRAGILE_FLASK_VARIANTS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "start_xy_m": (0.49, -0.14),
        "goal_xy_m": (0.41, 0.21),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.40, -0.08, 0.260),
        "arm_init_rpy_deg": (-4.0, 5.0, -15.0),
    },
    "swapped_offset": {
        "start_xy_m": (0.42, -0.19),
        "goal_xy_m": (0.49, 0.18),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.35, -0.11, 0.258),
        "arm_init_rpy_deg": (5.0, -4.0, 16.0),
    },
    "far_reach": {
        "start_xy_m": (0.51, -0.17),
        "goal_xy_m": (0.44, 0.22),
        "target_tray_radius_m": 0.075,
        "arm_init_pos_m": (0.42, -0.23, 0.260),
        "arm_init_rpy_deg": (-3.0, -5.0, 14.0),
    },
}


class FragileFlaskGraspEnv(SimEnv):
    """Franka Emika Panda fragile smoked-amber crystal flask grasp environment."""

    TASK_NAME: str = "fragile_flask_grasp"
    TASK_INSTRUCTION: str = (
        "Pick up the delicate smoked-amber glass flask by centering on its narrow frosted "
        "white waist collar and applying controlled mid-range grip force (too light slips, "
        "too hard shatters the glass), then carry it smoothly onto the green goal tray."
    )

    BULB_RADIUS: float = 0.0295   # 59 mm lower crystal bulb
    WAIST_RADIUS: float = 0.0250  # 50 mm slimmer frosted grip waist (6 mm narrower than porcelain cyl!)
    LIP_RADIUS: float = 0.0265    # 53 mm flared upper pouring lip
    FLASK_HEIGHT: float = 0.095   # 95 mm tall (clean Panda palm clearance at z_tcp = 62 mm!)
    FLASK_MASS: float = 0.30      # 300 g filled decanter

    # Narrow 20 mm frosted pearl grip collar
    BAND_Z_MIN: float = 0.052
    BAND_Z_MAX: float = 0.072
    BAND_Z_CENTER: float = 0.062

    # Tighter crystal glass fracture limit (per-finger opposing normal force, N)
    CRUSH_PER_FINGER_N: float = 22.0
    CRUSH_CONSEC_SUBSTEPS: int = 4
    SHARD_COUNT: int = 5

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self._flask_body_id: int = -1
        self._flask_qpos_adr: int = -1
        self._flask_dof_adr: int = -1
        self._flask_geom_ids: Set[int] = set()
        self._left_finger_geom_ids: Set[int] = set()
        self._right_finger_geom_ids: Set[int] = set()
        self._shard_qpos_adrs: List[int] = []
        self._shard_dof_adrs: List[int] = []

        self._active_start_xy: Tuple[float, float] = (0.49, -0.14)
        self._active_goal_xy: Tuple[float, float] = (0.41, 0.21)
        self._active_tray_radius: float = 0.075

        self._flask_lifted_max_z_m: float = 0.0
        self._peak_tilt_deg: float = 0.0
        self._ever_tipped: bool = False
        self._peak_squeeze_n: float = 0.0
        self._crush_counter: int = 0
        self._crushed: bool = False
        self._ever_contacted: bool = False
        self._slipped_during_lift: bool = False

        super().__init__(render_width=render_width, render_height=render_height)

    def _get_variant_cfg(self, variant: str) -> Dict[str, Any]:
        if variant not in FRAGILE_FLASK_VARIANTS:
            raise ValueError(
                f"Unknown fragile_flask_grasp variant '{variant}'. "
                f"Expected one of {sorted(FRAGILE_FLASK_VARIANTS)}"
            )
        return FRAGILE_FLASK_VARIANTS[variant]

    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        vcfg = self._get_variant_cfg(variant)
        sx, sy = vcfg["start_xy_m"]
        gx, gy = vcfg["goal_xy_m"]
        tray_r = float(vcfg["target_tray_radius_m"])

        wb = spec.worldbody

        # 1. Sculpted circular slate-silicone start coaster & walnut goal serving tray
        add_crafted_round_start_coaster(spec, sx, sy, radius=0.064)
        add_crafted_round_goal_tray(spec, gx, gy, radius=tray_r)

        # 2. Fragile smoked-amber crystal glass flask (origin at bottom center z=0)
        flask = wb.add_body(name="fragile_flask_body", pos=[sx, sy, 0.0005])
        flask.add_freejoint(name="fragile_flask_free")

        # --- Hidden smooth analytic collision stack (group=3, flush across waist so fingers never snag!) ---
        # Lower wide crystal bulb base (z = 0..36 mm) + flush glossy shoulder (z = 36..51 mm), mu = 0.045 -> slips!
        flask.add_geom(
            name="fragile_flask_col_bulb",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.018],
            size=[self.BULB_RADIUS, 0.018, 0.0],
            mass=self.FLASK_MASS * 0.44,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.045, 0.0003, 0.0001],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        flask.add_geom(
            name="fragile_flask_col_shoulder",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0435],
            size=[self.WAIST_RADIUS, 0.0075, 0.0],
            mass=self.FLASK_MASS * 0.12,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.045, 0.0003, 0.0001],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Narrow slimmer frosted waist collar (Ø 50 mm, z = 51..73 mm, 22 mm tall, mu = 0.24)
        flask.add_geom(
            name="fragile_flask_col_waist",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, self.BAND_Z_CENTER],
            size=[self.WAIST_RADIUS, 0.011, 0.0],
            mass=self.FLASK_MASS * 0.24,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.28, 0.0032, 0.0005],
            condim=4,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Upper flush ultra-slick crystal neck & pouring lip (z = 73..95 mm, mu = 0.045 -> slips!)
        up_h = self.FLASK_HEIGHT - 0.073
        flask.add_geom(
            name="fragile_flask_col_lip",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.073 + 0.5 * up_h],
            size=[self.WAIST_RADIUS, 0.5 * up_h, 0.0],
            mass=self.FLASK_MASS * 0.20,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.045, 0.0003, 0.0001],
            condim=3,
            priority=1,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        )
        # Stable base foot ring on tabletop
        flask.add_geom(
            name="fragile_flask_col_foot",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0015],
            size=[self.BULB_RADIUS - 0.0040, 0.0015, 0.0],
            mass=0.002,
            rgba=[0.0, 0.0, 0.0, 0.0],
            group=3,
            friction=[0.65, 0.005, 0.001],
            condim=4,
        )

        # --- Sculpted smooth lathe-revolved smoked-amber crystal decanter visuals ---
        br = self.BULB_RADIUS
        wr = self.WAIST_RADIUS
        lr = self.LIP_RADIUS

        # (a) Glowing golden-amber liquid core inside lower bulb (opaque inside translucent crystal)
        add_lathe_mesh(
            spec,
            "fragile_flask_elixir_mesh",
            profile_rz=[
                (br - 0.0065, 0.0045),
                (br - 0.0032, 0.0140),
                (br - 0.0025, 0.0260),
                (br - 0.0045, 0.0390),
                (wr - 0.0038, 0.0450),
            ],
            segments=48,
            axis="z",
            close_bottom=True,
            close_top=True,
        )
        flask.add_geom(
            name="fragile_flask_elixir_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_flask_elixir_mesh",
            material="mat_amber_elixir",
            contype=0,
            conaffinity=0,
        )

        # (b) Curved bulbous smoked-amber crystal glass lower body (z = 0..52 mm)
        add_lathe_mesh(
            spec,
            "fragile_flask_bulb_mesh",
            profile_rz=[
                (br - 0.0062, 0.0000),
                (br - 0.0032, 0.0030),
                (br + 0.0006, 0.0125),
                (br + 0.0014, 0.0245),  # graceful decanter belly
                (br + 0.0002, 0.0365),
                (wr + 0.0022, 0.0455),
                (wr + 0.0002, self.BAND_Z_MIN),
            ],
            segments=56,
            axis="z",
            close_bottom=True,
            close_top=False,
        )
        flask.add_geom(
            name="fragile_flask_vis_bulb",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_flask_bulb_mesh",
            material="mat_amber_crystal",
            contype=0,
            conaffinity=0,
        )

        # (c) Narrow frosted pearl-white tactile grip collar (z = 52..72 mm, Ø 50 mm)
        add_lathe_mesh(
            spec,
            "fragile_flask_collar_mesh",
            profile_rz=[
                (wr + 0.0001, self.BAND_Z_MIN),
                (wr + 0.0007, self.BAND_Z_MIN + 0.0025),
                (wr + 0.0007, self.BAND_Z_MAX - 0.0025),
                (wr + 0.0001, self.BAND_Z_MAX),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        flask.add_geom(
            name="fragile_flask_vis_collar",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_flask_collar_mesh",
            material="mat_frosted_pearl_collar",
            contype=0,
            conaffinity=0,
        )
        # Twin crisp brushed-steel hairline measurement rings framing the narrow collar
        for tag, z_ring in (("bot", self.BAND_Z_MIN), ("top", self.BAND_Z_MAX)):
            add_hollow_ring_mesh(
                spec,
                f"fragile_flask_ring_{tag}_mesh",
                outer_r=wr + 0.0013,
                inner_r=wr - 0.0003,
                z_bottom=z_ring - 0.0011,
                z_top=z_ring + 0.0011,
                bevel=0.0003,
                segments=56,
            )
            flask.add_geom(
                name=f"fragile_flask_ring_{tag}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"fragile_flask_ring_{tag}_mesh",
                material="mat_brushed_steel",
                contype=0,
                conaffinity=0,
            )

        # (d) Gracefully flared smoked-amber crystal upper neck & rolled glass mouth
        add_lathe_mesh(
            spec,
            "fragile_flask_upper_mesh",
            profile_rz=[
                (wr + 0.0001, self.BAND_Z_MAX),
                (wr + 0.0004, self.BAND_Z_MAX + 0.008),
                (lr - 0.0004, self.FLASK_HEIGHT - 0.007),
                (lr + 0.0010, self.FLASK_HEIGHT - 0.0026),
            ],
            segments=56,
            axis="z",
            close_bottom=False,
            close_top=False,
        )
        flask.add_geom(
            name="fragile_flask_vis_upper",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_flask_upper_mesh",
            material="mat_amber_crystal",
            contype=0,
            conaffinity=0,
        )
        add_hollow_ring_mesh(
            spec,
            "fragile_flask_lip_mesh",
            outer_r=lr + 0.0016,
            inner_r=wr - 0.0028,
            z_bottom=self.FLASK_HEIGHT - 0.0032,
            z_top=self.FLASK_HEIGHT + 0.0008,
            bevel=0.0012,
            segments=56,
        )
        flask.add_geom(
            name="fragile_flask_vis_lip",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fragile_flask_lip_mesh",
            material="mat_amber_crystal_solid",
            contype=0,
            conaffinity=0,
        )
        # Subtle dark recessed throat inside crystal mouth (clear thin-wall cue in WRIST_CAM)
        flask.add_geom(
            name="fragile_flask_throat_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, self.FLASK_HEIGHT - 0.0055],
            size=[wr - 0.0032, 0.0008, 0.0],
            material="mat_cast_iron_interior",
            contype=0,
            conaffinity=0,
        )

        # 3. Five dormant smoked-amber glass shards parked safely below floor until shatter!
        for k in range(self.SHARD_COUNT):
            sb = wb.add_body(
                name=f"fragile_glass_shard_{k}",
                pos=[0.30, 0.22 * k, -4.6],
            )
            sb.add_freejoint(name=f"fragile_glass_shard_free_{k}")
            sb.add_geom(
                name=f"fragile_glass_shard_col_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.0],
                size=[0.0135, 0.0030, 0.026 + 0.005 * (k % 2)],
                mass=self.FLASK_MASS / float(self.SHARD_COUNT),
                material="mat_amber_crystal_solid",
                friction=[0.42, 0.005, 0.001],
                condim=3,
            )
            sb.add_geom(
                name=f"fragile_glass_shard_edge_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, -0.0018, 0.001],
                size=[0.012, 0.0014, 0.023 + 0.004 * (k % 2)],
                material="mat_glass_shard_edge",
                contype=0,
                conaffinity=0,
            )
            sb.add_geom(
                name=f"fragile_glass_shard_collar_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0020, 0.006],
                size=[0.0138, 0.0013, 0.0085],
                material="mat_frosted_pearl_collar",
                contype=0,
                conaffinity=0,
            )

    def _on_model_compiled(self, variant: str) -> None:
        assert self.model is not None
        m = self.model
        self._flask_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fragile_flask_body")
        jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "fragile_flask_free")
        self._flask_qpos_adr = int(m.jnt_qposadr[jnt])
        self._flask_dof_adr = int(m.jnt_dofadr[jnt])

        self._flask_geom_ids = set()
        for gname in (
            "fragile_flask_col_bulb",
            "fragile_flask_col_shoulder",
            "fragile_flask_col_waist",
            "fragile_flask_col_lip",
            "fragile_flask_col_foot",
        ):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self._flask_geom_ids.add(gid)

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
            sj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fragile_glass_shard_free_{k}")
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

        self._flask_lifted_max_z_m = 0.0
        self._peak_tilt_deg = 0.0
        self._ever_tipped = False
        self._peak_squeeze_n = 0.0
        self._crush_counter = 0
        self._crushed = False
        self._ever_contacted = False
        self._slipped_during_lift = False

        self.data.qpos[self._flask_qpos_adr : self._flask_qpos_adr + 7] = [
            sx, sy, 0.0005, 1.0, 0.0, 0.0, 0.0
        ]
        self.data.qvel[self._flask_dof_adr : self._flask_dof_adr + 6] = 0.0

        for k, (qadr, dadr) in enumerate(zip(self._shard_qpos_adrs, self._shard_dof_adrs)):
            self.data.qpos[qadr : qadr + 7] = [0.30, 0.22 * k, -4.6, 1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dadr : dadr + 6] = 0.0

        arm_pos = tuple(vcfg.get("arm_init_pos_m", (sx - 0.09, sy + 0.06, 0.260)))
        arm_rpy = tuple(vcfg.get("arm_init_rpy_deg", (-4.0, 5.0, -15.0)))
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
        """Fracture intact smoked-amber crystal flask into 5 scattered glass shards."""
        assert self.model is not None and self.data is not None
        self._crushed = True
        pos = self.data.xpos[self._flask_body_id].copy()
        rot = self.data.xmat[self._flask_body_id].reshape(3, 3).copy()

        self.data.qpos[self._flask_qpos_adr : self._flask_qpos_adr + 7] = [
            0.30, -2.0, -4.6, 1.0, 0.0, 0.0, 0.0
        ]
        self.data.qvel[self._flask_dof_adr : self._flask_dof_adr + 6] = 0.0

        for k, (qadr, dadr) in enumerate(zip(self._shard_qpos_adrs, self._shard_dof_adrs)):
            ang = (2.0 * math.pi * k) / float(self.SHARD_COUNT) + 0.25
            local_off = np.array(
                [
                    (self.WAIST_RADIUS - 0.002) * math.cos(ang),
                    (self.WAIST_RADIUS - 0.002) * math.sin(ang),
                    0.044 + 0.012 * (k % 2),
                ],
                dtype=np.float64,
            )
            world_p = pos + rot @ local_off
            world_p[2] = max(0.032, float(world_p[2]))
            cz, sz = math.cos(0.5 * (ang + math.pi * 0.5)), math.sin(0.5 * (ang + math.pi * 0.5))
            self.data.qpos[qadr : qadr + 7] = [
                float(world_p[0]),
                float(world_p[1]),
                float(world_p[2]),
                cz,
                0.09 * math.cos(ang),
                0.09 * math.sin(ang),
                sz,
            ]
            self.data.qvel[dadr : dadr + 6] = [
                0.20 * math.cos(ang),
                0.20 * math.sin(ang),
                0.11,
                2.8 * math.sin(ang),
                -2.8 * math.cos(ang),
                1.4 * (1 if k % 2 == 0 else -1),
            ]
        mujoco.mj_forward(self.model, self.data)

    def _on_physics_substep(self, dt: float) -> None:
        assert self.model is not None and self.data is not None
        if self._crushed:
            return

        left_n = 0.0
        right_n = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self._flask_geom_ids:
                other = g2
            elif g2 in self._flask_geom_ids:
                other = g1
            else:
                continue
            if other in self._left_finger_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                left_n += max(0.0, float(cf[0]))
            elif other in self._right_finger_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                right_n += max(0.0, float(cf[0]))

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

        f_pos = self.data.xpos[self._flask_body_id]
        f_rot = self.data.xmat[self._flask_body_id].reshape(3, 3)
        f_z = float(f_pos[2])
        if f_z > self._flask_lifted_max_z_m:
            self._flask_lifted_max_z_m = f_z

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(f_rot[2, 2])))))
        if tilt_deg > self._peak_tilt_deg:
            self._peak_tilt_deg = tilt_deg
        if tilt_deg > 20.0:
            self._ever_tipped = True

        ee_pos = self.data.site_xpos[self._ee_site_id]
        # Clear recoverable slip latch if operator cleanly re-grasps and lifts upright!
        if f_z >= 0.032 and tilt_deg < 15.0:
            self._slipped_during_lift = False
        # Detect slip: either contacted lightly or closed on slim waist and tried to lift
        if (
            self._gripper_target_ctrl < 230.0
            and float(ee_pos[2]) >= self.BAND_Z_CENTER + 0.055
            and f_z < 0.012
            and (left_n + right_n) < 1.0
            and float(np.linalg.norm(ee_pos[:2] - f_pos[:2])) < 0.035
        ):
            self._slipped_during_lift = True

    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        assert self.data is not None
        f_pos = self.data.xpos[self._flask_body_id].copy()
        f_rot = self.data.xmat[self._flask_body_id].reshape(3, 3).copy()
        ee_pos, _ = self._get_ee_pos_rot_locked()

        tilt_deg = 0.0 if self._crushed else math.degrees(
            math.acos(max(-1.0, min(1.0, float(f_rot[2, 2]))))
        )
        goal_xyz = np.array([self._active_goal_xy[0], self._active_goal_xy[1], 0.0], dtype=np.float64)
        band_world = f_pos + f_rot @ np.array([0.0, 0.0, self.BAND_Z_CENTER])

        xy_dist = 9.99 if self._crushed else float(np.linalg.norm(f_pos[:2] - goal_xyz[:2]))
        ee_to_band = 9.99 if self._crushed else float(np.linalg.norm(ee_pos - band_world))
        grip = self._read_gripper_proprio_locked()

        in_target_zone = (not self._crushed) and (xy_dist <= self._active_tray_radius - 0.015)
        on_table = (not self._crushed) and (float(f_pos[2]) <= 0.012)
        gripper_released = grip["width_mm"] >= 66.0 or not grip["contact_detected"]
        tipped = bool((not self._crushed) and (tilt_deg > 18.0 or self._ever_tipped))

        active_slip = bool(self._slipped_during_lift and not in_target_zone and float(f_pos[2]) < 0.025)
        failure_reasons: List[str] = []
        if self._crushed:
            failure_reasons.append(f"flask_crushed:{self._peak_squeeze_n:.1f}N")
        if active_slip:
            failure_reasons.append("flask_slipped")
        if tipped:
            failure_reasons.append(f"flask_tipped:{self._peak_tilt_deg:.1f}deg")

        failed = bool(self._crushed or tipped or active_slip)
        success = bool(
            in_target_zone
            and self._flask_lifted_max_z_m >= 0.030
            and not failed
            and tilt_deg <= 10.0
            and on_table
            and gripper_released
        )

        return {
            "success": success,
            "failed": failed,
            "failure_reasons": failure_reasons,
            "object_pos_xyz": [round(float(v), 5) for v in f_pos],
            "target_pos_xyz": goal_xyz.tolist(),
            "ee_to_object_dist_m": round(ee_to_band, 5),
            "object_to_target_xy_dist_m": round(xy_dist, 5),
            "task_specific": {
                "flask_pos_xyz": [round(float(v), 5) for v in f_pos],
                "flask_tilt_deg": round(tilt_deg, 2),
                "peak_tilt_deg": round(self._peak_tilt_deg, 2),
                "flask_lifted_max_z_m": round(self._flask_lifted_max_z_m, 4),
                "flask_in_target_zone": in_target_zone,
                "peak_squeeze_per_finger_n": round(self._peak_squeeze_n, 2),
                "crush_threshold_n": self.CRUSH_PER_FINGER_N,
                "object_crushed": self._crushed,
                "object_slipped": self._slipped_during_lift,
                "object_tipped": tipped,
            },
        }
