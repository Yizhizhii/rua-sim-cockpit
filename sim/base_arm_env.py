"""Base single-arm MuJoCo environment (Franka Emika Panda + parallel gripper)
with strict real-robot observation firewall, dual RGB cameras, DLS-IK, smooth
S-curve trajectories, and interruptible Motion Lease.

Conforms to ``env_spec.json`` (schema_version 1.0.0).
"""

from __future__ import annotations

import math
import threading
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .ik_controller import (
    CartesianTrajectory,
    DampedLeastSquaresIK,
    MotionLease,
    MotionLeaseManager,
    ToolFrameConvention,
    WorkspaceBounds,
    get_speed_profile,
    rpy_to_mat,
    wrap_angle,
)
from .visual_assets import build_studio_workbench, register_studio_materials

# ---------------------------------------------------------------------------
# Strict real-robot observation firewall constants (env_spec.json)
# ---------------------------------------------------------------------------

AI_OBSERVATION_WHITELIST: FrozenSet[str] = frozenset(
    {
        "task_name",
        "task_instruction",
        "episode_id",
        "step_count",
        "sim_time_s",
        "phase",
        "head_rgb",
        "side_rgb",
        "wrist_rgb",
        "ee_pose",
        "joint_positions_rad",
        "gripper",
        "active_lease_id",
        "last_receipt",
    }
)

FORBIDDEN_AI_KEYS: FrozenSet[str] = frozenset(
    {
        "cup_pos",
        "cup_pos_xyz",
        "cup_quat",
        "cup_tilt_deg",
        "lunchbox_pos",
        "box_pos_xyz",
        "box_yaw_deg",
        "lid_pos_xyz",
        "lid_separation_mm",
        "lid_detached",
        "lid_only_lifted",
        "target_pos",
        "target_pos_xyz",
        "object_pos_xyz",
        "ee_to_object_dist_m",
        "object_to_target_xy_dist_m",
        "slosh_angle_deg",
        "slosh_peak_deg",
        "water_particles_spilled",
        "spill_ratio",
        "grasp_yaw_alignment_err_deg",
        "grasp_z_offset_from_box_center_mm",
        "success",
        "failed",
        "failure_reasons",
        "reward",
        "depth",
        "segmentation",
        "variant",
        "seed",
    }
)

VALID_PHASES: FrozenSet[str] = frozenset(
    {"READY", "MOVING", "SETTLING", "HUMAN_TAKEOVER", "ESTOP", "DONE", "FAILED"}
)

GRIPPER_MODE_PRESETS: Dict[str, Dict[str, float]] = {
    "open": {"target_width_mm": 80.0, "ctrl_val": 255.0, "force_scale": 1.0},
    "soft_close": {"target_width_mm": 54.0, "ctrl_val": 172.0, "force_scale": 0.35},
    "firm_close": {"target_width_mm": 2.0, "ctrl_val": 6.0, "force_scale": 0.90},
}

# Panda asset path relative to this file
PANDA_XML_PATH: Path = (
    Path(__file__).resolve().parent / "assets" / "franka_emika_panda" / "panda.xml"
)

# Home joint configuration where hand TCP is level downward (roll=0, pitch=0, yaw=0)
# joint7 = +pi/4 aligns hand xmat cleanly to diag(1, -1, -1) (approach -Z, fingers along Y)
PANDA_LEVEL_HOME_Q: np.ndarray = np.array(
    [0.0, -0.35, 0.0, -2.15, 0.0, 1.80, math.pi / 4.0], dtype=np.float64
)


def compute_camera_xyaxes(
    cam_pos: Sequence[float],
    target_pos: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> List[float]:
    """Compute MuJoCo camera ``xyaxes`` (x_right, y_up) looking from cam_pos to target_pos."""
    p = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target_pos, dtype=np.float64)
    up = np.asarray(up_hint, dtype=np.float64)

    fwd = t - p
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-9:
        raise ValueError("cam_pos and target_pos must be distinct")
    fwd = fwd / fwd_norm

    right = np.cross(fwd, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        # Degenerate up_hint parallel to view direction; pick fallback
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, alt)
        r_norm = float(np.linalg.norm(right))
    right = right / r_norm
    cam_up = np.cross(right, fwd)
    cam_up = cam_up / float(np.linalg.norm(cam_up))
    return [
        float(right[0]),
        float(right[1]),
        float(right[2]),
        float(cam_up[0]),
        float(cam_up[1]),
        float(cam_up[2]),
    ]


class _DedicatedWGLRenderer:
    """Thread-affine MuJoCo Renderer wrapper for Windows WGL/GLFW stability.

    All OpenGL context creation, scene updates, renders, and teardown run
    exclusively on one private daemon worker thread so FastAPI / WebSocket
    caller threads never violate Windows WGL thread affinity.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mujoco_wgl"
        )
        self._renderer: Optional[mujoco.Renderer] = None
        self._closed = False

    def bind_model(self, model: mujoco.MjModel) -> None:
        if self._closed:
            return

        def _create() -> None:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
                self._renderer = None
            self._renderer = mujoco.Renderer(
                model, height=self.height, width=self.width
            )

        self._executor.submit(_create).result()

    def render_pair(
        self,
        data: mujoco.MjData,
        cam_a: str = "head_cam",
        cam_b: str = "wrist_cam",
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._closed:
            raise RuntimeError("Renderer is closed")

        def _render() -> Tuple[np.ndarray, np.ndarray]:
            if self._renderer is None:
                raise RuntimeError("Renderer not bound to a MuJoCo model")
            self._renderer.update_scene(data, camera=cam_a)
            img_a = self._renderer.render().copy()
            self._renderer.update_scene(data, camera=cam_b)
            img_b = self._renderer.render().copy()
            return (img_a, img_b)

        return self._executor.submit(_render).result()

    def render_triple(
        self,
        data: mujoco.MjData,
        cam_a: str = "head_cam",
        cam_b: str = "side_cam",
        cam_c: str = "wrist_cam",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._closed:
            raise RuntimeError("Renderer is closed")

        def _render() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if self._renderer is None:
                raise RuntimeError("Renderer not bound to a MuJoCo model")
            self._renderer.update_scene(data, camera=cam_a)
            img_a = self._renderer.render().copy()
            self._renderer.update_scene(data, camera=cam_b)
            img_b = self._renderer.render().copy()
            self._renderer.update_scene(data, camera=cam_c)
            img_c = self._renderer.render().copy()
            return (img_a, img_b, img_c)

        return self._executor.submit(_render).result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        def _destroy() -> None:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
                self._renderer = None

        try:
            self._executor.submit(_destroy).result(timeout=5.0)
        except Exception:
            pass
        self._executor.shutdown(wait=True)


class SimEnv(ABC):
    """Abstract base class for single-arm Franka Panda MuJoCo tabletop tasks.

    Strict Firewall Guarantee:
    - ``get_ai_observation()`` returns ONLY whitelisted proprioception + dual RGB.
    - ``get_eval_telemetry_HIDDEN()`` (alias ``get_hidden_eval_metrics()``) holds
      all ground-truth task metrics for offline evaluation and researcher /eval.
    """

    TASK_NAME: str = "base_arm"
    TASK_INSTRUCTION: str = "Operate the tabletop manipulator safely."
    PHYSICS_DT: float = 0.002
    CONTROL_CHUNK_S: float = 0.02
    GRIPPER_KP: float = 3200.0
    GRIPPER_KD: float = 85.0
    GRIPPER_BASE_FORCE_N: float = 100.0

    # Camera configs (env_spec.json + low-elevation SIDE camera for exact Z grasp depth)
    HEAD_CAM_POS: Tuple[float, float, float] = (0.96, -0.34, 0.78)
    HEAD_CAM_TARGET: Tuple[float, float, float] = (0.44, 0.02, 0.11)
    HEAD_CAM_FOVY: float = 46.0

    SIDE_CAM_POS: Tuple[float, float, float] = (0.98, 0.02, 0.19)
    SIDE_CAM_TARGET: Tuple[float, float, float] = (0.44, 0.02, 0.085)
    SIDE_CAM_FOVY: float = 42.0

    WRIST_CAM_POS: Tuple[float, float, float] = (0.004, 0.0, 0.059)
    WRIST_CAM_LOOKAT: Tuple[float, float, float] = (0.0, 0.0, 0.22)
    WRIST_CAM_FOVY: float = 76.0

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        if not PANDA_XML_PATH.exists():
            raise FileNotFoundError(
                f"Franka Panda MJCF asset not found at {PANDA_XML_PATH}. "
                "Please ensure sim/assets/franka_emika_panda is populated."
            )

        self.render_width = int(render_width)
        self.render_height = int(render_height)

        self._sim_lock = threading.RLock()
        self._lease_mgr = MotionLeaseManager()
        self._wgl = _DedicatedWGLRenderer(self.render_width, self.render_height)

        self.workspace = WorkspaceBounds()
        self.tool_frame = ToolFrameConvention(
            r_level_zero=np.diag([1.0, -1.0, -1.0]).astype(np.float64)
        )

        # Runtime state
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.ik: Optional[DampedLeastSquaresIK] = None

        self._seed: int = 0
        self._variant: str = "standard"
        self._episode_id: str = ""
        self._step_count: int = 0
        self._action_seq: int = 0
        self._phase: str = "READY"
        self._gripper_mode: str = "open"
        self._gripper_force_scale: float = 1.0
        self._gripper_target_ctrl: float = 255.0
        self._last_receipt: Dict[str, Any] = self._make_receipt(
            action_id="init-0000",
            lease_id="lease-init",
            owner="system",
            cmd_type="reset",
            status="OK",
            duration_s=0.0,
            interrupted=False,
            message="Environment initialized.",
        )

        # Joint / site / actuator index caches (populated on model compile)
        self._arm_joint_ids: List[int] = []
        self._arm_qpos_ids: np.ndarray = np.zeros(7, dtype=np.int32)
        self._arm_dof_ids: np.ndarray = np.zeros(7, dtype=np.int32)
        self._arm_act_ids: np.ndarray = np.zeros(7, dtype=np.int32)
        self._finger_jnt_ids: List[int] = []
        self._finger_qpos_ids: np.ndarray = np.zeros(2, dtype=np.int32)
        self._finger_dof_ids: np.ndarray = np.zeros(2, dtype=np.int32)
        self._gripper_act_id: int = -1
        self._ee_site_id: int = -1
        self._hand_body_id: int = -1

        # Kinematics telemetry (hidden eval only)
        self._peak_ee_speed_mps: float = 0.0
        self._peak_ee_accel_mps2: float = 0.0
        self._prev_ee_pos: Optional[np.ndarray] = None
        self._prev_ee_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._filt_ee_acc: np.ndarray = np.zeros(3, dtype=np.float64)

        # Build initial model for default variant
        self._build_and_compile_model(variant="standard")

    # ------------------------------------------------------------------
    # Model construction (MjSpec on untouched official Panda MJCF)
    # ------------------------------------------------------------------

    def _build_and_compile_model(self, variant: str) -> None:
        spec = mujoco.MjSpec.from_file(str(PANDA_XML_PATH))
        spec.modelname = f"rua_{self.TASK_NAME}_{variant}"

        # Physics timing & solver precision for stable contacts
        spec.option.timestep = self.PHYSICS_DT
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 4.0
        spec.option.noslip_iterations = 2

        # Visual settings: high-craft studio quality, 8x MSAA, crisp 4K shadows, close wrist znear
        spec.stat.extent = 1.0
        spec.stat.center = [0.40, 0.0, 0.22]
        spec.visual.global_.offwidth = max(1280, self.render_width)
        spec.visual.global_.offheight = max(720, self.render_height)
        spec.visual.map.znear = 0.005
        spec.visual.map.zfar = 20.0
        spec.visual.headlight.ambient = [0.22, 0.22, 0.23]
        spec.visual.headlight.diffuse = [0.22, 0.22, 0.24]
        spec.visual.headlight.specular = [0.06, 0.06, 0.07]
        spec.visual.quality.shadowsize = 4096
        spec.visual.quality.offsamples = 8
        spec.visual.quality.numslices = 48
        spec.visual.quality.numstacks = 32

        # Soft architectural studio skybox + procedural PBR/Phong materials
        spec.add_texture(
            name="studio_sky",
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.90, 0.91, 0.92],
            rgb2=[0.74, 0.77, 0.81],
            width=512,
            height=512,
        )
        register_studio_materials(spec)

        # Balanced 3-point studio lighting (soft area key + cool architectural fill + warm rim)
        wb = spec.worldbody
        wb.add_light(
            name="key_light",
            pos=[0.82, -0.68, 1.55],
            dir=[-0.26, 0.34, -0.90],
            diffuse=[0.60, 0.58, 0.55],
            specular=[0.30, 0.29, 0.27],
            bulbradius=0.18,
            cutoff=58.0,
            exponent=3.5,
            castshadow=1,
            type=mujoco.mjtLightType.mjLIGHT_SPOT,
        )
        wb.add_light(
            name="fill_light",
            pos=[0.36, 0.82, 1.35],
            dir=[0.04, -0.45, -0.89],
            diffuse=[0.35, 0.38, 0.43],
            specular=[0.10, 0.11, 0.13],
            bulbradius=0.26,
            cutoff=68.0,
            exponent=2.8,
            castshadow=0,
            type=mujoco.mjtLightType.mjLIGHT_SPOT,
        )
        wb.add_light(
            name="rim_light",
            pos=[-0.24, -0.45, 1.15],
            dir=[0.42, 0.26, -0.87],
            diffuse=[0.22, 0.20, 0.18],
            specular=[0.26, 0.24, 0.20],
            bulbradius=0.12,
            cutoff=60.0,
            exponent=4.0,
            castshadow=0,
            type=mujoco.mjtLightType.mjLIGHT_SPOT,
        )

        # Studio workbench: butcher-block oak tabletop (z=0), edge trim, Panda pedestal, backdrop
        build_studio_workbench(spec)

        # Fixed head camera (worldbody)
        head_xyaxes = compute_camera_xyaxes(
            self.HEAD_CAM_POS, self.HEAD_CAM_TARGET, up_hint=(0.0, 0.0, 1.0)
        )
        wb.add_camera(
            name="head_cam",
            pos=list(self.HEAD_CAM_POS),
            xyaxes=head_xyaxes,
            fovy=self.HEAD_CAM_FOVY,
        )

        # Fixed low-elevation side/front-profile camera (worldbody) for exact Z-depth & lid-seam visibility
        side_xyaxes = compute_camera_xyaxes(
            self.SIDE_CAM_POS, self.SIDE_CAM_TARGET, up_hint=(0.0, 0.0, 1.0)
        )
        wb.add_camera(
            name="side_cam",
            pos=list(self.SIDE_CAM_POS),
            xyaxes=side_xyaxes,
            fovy=self.SIDE_CAM_FOVY,
        )

        # Attach invisible TCP site & eye-in-hand wrist_cam onto official Panda 'hand'
        hand = spec.body("hand")
        hand.add_site(
            name="ee_tcp",
            pos=[0.0, 0.0, 0.1034],
            size=[0.001, 0.001, 0.001],
            rgba=[0.0, 0.0, 0.0, 0.0],
        )
        # In hand frame: +X points away from base, +Y is finger slide axis, +Z points down.
        # Near-nadir palm-center view keeps optical center aligned with TCP across all heights;
        # up_hint = (-1, 0, 0) puts hand -Y (= world +Y at yaw=0) to screen RIGHT and robot base UP.
        wrist_xyaxes = compute_camera_xyaxes(
            self.WRIST_CAM_POS, self.WRIST_CAM_LOOKAT, up_hint=(-1.0, 0.0, 0.0)
        )
        hand.add_camera(
            name="wrist_cam",
            pos=list(self.WRIST_CAM_POS),
            xyaxes=wrist_xyaxes,
            fovy=self.WRIST_CAM_FOVY,
        )

        # Enable realistic Franka Panda gravity compensation on arm & hand bodies
        for bname in (
            "link1",
            "link2",
            "link3",
            "link4",
            "link5",
            "link6",
            "link7",
            "hand",
            "left_finger",
            "right_finger",
        ):
            spec.body(bname).gravcomp = 1.0

        # Upgrade fingertip collision pad friction + torsional contact (condim=4)
        # and replace the L-shaped finger_0 convex hull web with a slim shank box
        # so the gripper preserves its true physical 80 mm clear inner opening.
        for finger_name in ("left_finger", "right_finger"):
            fbody = spec.body(finger_name)
            for geom in fbody.geoms:
                if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
                    geom.friction = [1.35, 0.025, 0.003]
                    geom.condim = 4
                    geom.solref = [0.005, 1.0]
                    geom.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]
                elif geom.group == 3 and geom.meshname == "finger_0":
                    geom.contype = 0
                    geom.conaffinity = 0
            fbody.add_geom(
                name=f"{finger_name}_shank_col",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0115, 0.018],
                size=[0.0085, 0.0055, 0.017],
                group=3,
                rgba=[0.0, 0.0, 0.0, 0.0],
                friction=[1.0, 0.01, 0.002],
                condim=3,
            )

        # Upgrade gripper actuator8 stiffness while keeping exact 0..255 -> 0..80mm mapping
        # length_eq = (gain / kp) * ctrl = (0.04 / 255) * ctrl
        for act in spec.actuators:
            if act.name == "actuator8":
                gain = self.GRIPPER_KP * (0.04 / 255.0)
                act.gainprm = [gain, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                act.biasprm = [
                    0.0,
                    -self.GRIPPER_KP,
                    -self.GRIPPER_KD,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                act.forcerange = [-self.GRIPPER_BASE_FORCE_N, self.GRIPPER_BASE_FORCE_N]

        # Let subclass inject task-specific physical props (mats, cup/water, lunchbox/lid)
        self._populate_task_spec(spec, variant)

        # Compile model & data
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._cache_panda_ids()

        # Build DLS-IK solver over arm 7 joints -> ee_tcp site
        self.ik = DampedLeastSquaresIK(
            model=self.model,
            arm_joint_ids=self._arm_joint_ids,
            ee_site_id=self._ee_site_id,
            q_home=PANDA_LEVEL_HOME_Q,
            damping=0.04,
            nullspace_gain=0.14,
            pos_weight=1.0,
            rot_weight=0.72,
            joint_limit_margin=0.04,
            max_step_rad=0.16,
        )

        self._on_model_compiled(variant)
        self._wgl.bind_model(self.model)

    def _cache_panda_ids(self) -> None:
        assert self.model is not None
        m = self.model
        self._arm_joint_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            for i in range(1, 8)
        ]
        self._arm_qpos_ids = np.array(
            [int(m.jnt_qposadr[j]) for j in self._arm_joint_ids], dtype=np.int32
        )
        self._arm_dof_ids = np.array(
            [int(m.jnt_dofadr[j]) for j in self._arm_joint_ids], dtype=np.int32
        )
        self._arm_act_ids = np.array(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}")
                for i in range(1, 8)
            ],
            dtype=np.int32,
        )
        self._finger_jnt_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ]
        self._finger_qpos_ids = np.array(
            [int(m.jnt_qposadr[j]) for j in self._finger_jnt_ids], dtype=np.int32
        )
        self._finger_dof_ids = np.array(
            [int(m.jnt_dofadr[j]) for j in self._finger_jnt_ids], dtype=np.int32
        )
        self._gripper_act_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8"
        )
        self._ee_site_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp"
        )
        self._hand_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "hand"
        )

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def _populate_task_spec(self, spec: mujoco.MjSpec, variant: str) -> None:
        """Add physically realistic task props (no debug overlays) to MjSpec."""

    @abstractmethod
    def _on_model_compiled(self, variant: str) -> None:
        """Cache task-specific body/joint/geom IDs after model compile."""

    @abstractmethod
    def _reset_task_state(self, rng: np.random.Generator, variant: str) -> None:
        """Initialize robot start pose and task object states cleanly."""

    def _on_physics_substep(self, dt: float) -> None:
        """Optional hook called after each 2 ms MuJoCo mj_step."""

    @abstractmethod
    def _compute_task_hidden_telemetry(self) -> Dict[str, Any]:
        """Compute task-specific hidden ground-truth evaluation metrics."""

    # ------------------------------------------------------------------
    # Public SimEnv API (env_spec.json)
    # ------------------------------------------------------------------

    def reset(self, seed: int = 0, variant: str = "standard") -> Dict[str, Any]:
        with self._sim_lock:
            self._seed = int(seed)
            variant_str = str(variant).strip()
            if variant_str != self._variant or self.model is None:
                self._variant = variant_str
                self._build_and_compile_model(variant_str)
            assert self.model is not None and self.data is not None

            mujoco.mj_resetData(self.model, self.data)
            self._lease_mgr.release_human_lock(clear_estop=True)
            self._episode_id = f"{self.TASK_NAME}-{uuid.uuid4().hex[:8]}"
            self._step_count = 0
            self._action_seq = 0
            self._phase = "READY"
            self._gripper_mode = "open"
            self._set_gripper_force_scale(1.0)
            self._gripper_target_ctrl = 255.0

            # Reset kinematics hidden telemetry
            self._peak_ee_speed_mps = 0.0
            self._peak_ee_accel_mps2 = 0.0
            self._prev_ee_pos = None
            self._prev_ee_vel = np.zeros(3, dtype=np.float64)
            self._filt_ee_acc = np.zeros(3, dtype=np.float64)

            # Set baseline open home posture, then let subclass place arm & props
            self.data.qpos[self._arm_qpos_ids] = PANDA_LEVEL_HOME_Q
            self.data.qpos[self._finger_qpos_ids] = [0.04, 0.04]
            self.data.ctrl[self._arm_act_ids] = PANDA_LEVEL_HOME_Q
            self.data.ctrl[self._gripper_act_id] = 255.0
            mujoco.mj_forward(self.model, self.data)

            rng = np.random.default_rng(self._seed)
            self._reset_task_state(rng, variant_str)

            # Settle briefly with zero velocity tracking so initial contacts are clean
            self._settle_steps_internal(25)
            # Zero out peak telemetry accumulated during initial contact settle
            self._peak_ee_speed_mps = 0.0
            self._peak_ee_accel_mps2 = 0.0
            self._prev_ee_pos = self.data.site_xpos[self._ee_site_id].copy()
            self._prev_ee_vel = np.zeros(3, dtype=np.float64)
            self._filt_ee_acc = np.zeros(3, dtype=np.float64)
            self.data.time = 0.0

            self._last_receipt = self._make_receipt(
                action_id="reset-0000",
                lease_id="lease-reset",
                owner="system",
                cmd_type="reset",
                status="OK",
                duration_s=0.0,
                interrupted=False,
                message=f"Reset {self.TASK_NAME}.",
            )
            return self._build_ai_observation_locked()

    def get_ai_observation(self) -> Dict[str, Any]:
        """Return strictly whitelisted real-robot observation (ZERO privileged state)."""
        with self._sim_lock:
            return self._build_ai_observation_locked()

    def get_eval_telemetry_HIDDEN(self) -> Dict[str, Any]:
        """Return isolated ground-truth metrics for offline evaluation & /eval ONLY."""
        with self._sim_lock:
            assert self.data is not None
            task_info = self._compute_task_hidden_telemetry()
            return {
                "task_name": self.TASK_NAME,
                "variant": self._variant,
                "seed": self._seed,
                "episode_id": self._episode_id,
                "step_count": self._step_count,
                "sim_time_s": round(float(self.data.time), 4),
                "success": bool(task_info["success"]),
                "failed": bool(task_info["failed"]),
                "failure_reasons": list(task_info["failure_reasons"]),
                "object_pos_xyz": [round(float(v), 5) for v in task_info["object_pos_xyz"]],
                "target_pos_xyz": [round(float(v), 5) for v in task_info["target_pos_xyz"]],
                "ee_to_object_dist_m": round(float(task_info["ee_to_object_dist_m"]), 5),
                "object_to_target_xy_dist_m": round(
                    float(task_info["object_to_target_xy_dist_m"]), 5
                ),
                "peak_ee_speed_mps": round(float(self._peak_ee_speed_mps), 4),
                "peak_ee_accel_mps2": round(float(self._peak_ee_accel_mps2), 4),
                "task_specific": dict(task_info["task_specific"]),
            }

    def get_hidden_eval_metrics(self) -> Dict[str, Any]:
        """Alias for ``get_eval_telemetry_HIDDEN()``."""
        return self.get_eval_telemetry_HIDDEN()

    def interrupt_motion(
        self,
        reason: str = "human_takeover",
        lease_id: Optional[str] = None,
        owner: str = "human_m2",
        lock_owner: bool = False,
        trigger_estop: bool = False,
    ) -> Dict[str, Any]:
        """Preempt any active motion immediately without waiting for simulation lock.

        Can be called safely from another thread while ``step_action`` is mid-flight.
        """
        revoked = self._lease_mgr.preempt(
            new_owner=owner,
            reason=reason,
            lock_owner=lock_owner,
            trigger_estop=trigger_estop,
            target_lease_id=lease_id,
        )
        # If no motion is actively holding _sim_lock, latch current measured qpos right away
        if self._sim_lock.acquire(blocking=False):
            try:
                if self.data is not None:
                    self._hold_current_qpos_locked()
                if trigger_estop:
                    self._phase = "ESTOP"
                elif lock_owner:
                    self._phase = "HUMAN_TAKEOVER"
                else:
                    self._phase = "READY"
            finally:
                self._sim_lock.release()

        status = "ESTOP_ACTIVE" if trigger_estop else "INTERRUPTED_BY_HUMAN"
        receipt = self._make_receipt(
            action_id=self._next_action_id(),
            lease_id=revoked or (lease_id or "lease-none"),
            owner=owner,
            cmd_type="interrupt_motion",
            status=status,
            duration_s=0.0,
            interrupted=True,
            message=f"Motion preempted ({reason}).",
        )
        self._last_receipt = receipt
        return dict(receipt)

    def set_human_takeover(
        self, active: bool, owner: str = "human_m2"
    ) -> Dict[str, Any]:
        """Toggle human M2/M3 exclusive motion ownership."""
        if active:
            return self.interrupt_motion(
                reason="human_takeover",
                owner=owner,
                lock_owner=True,
                trigger_estop=False,
            )
        self._lease_mgr.release_human_lock(clear_estop=False)
        with self._sim_lock:
            if not self._lease_mgr.estop_active:
                self._phase = "READY"
            receipt = self._make_receipt(
                action_id=self._next_action_id(),
                lease_id="lease-release",
                owner=owner,
                cmd_type="release_takeover",
                status="OK",
                duration_s=0.0,
                interrupted=False,
                message="Human control released back to AI.",
            )
            self._last_receipt = receipt
            return dict(receipt)

    def clear_estop(self, owner: str = "human_m4") -> Dict[str, Any]:
        """Clear E-stop and return manipulator to READY."""
        self._lease_mgr.release_human_lock(clear_estop=True)
        with self._sim_lock:
            if self.data is not None:
                self._hold_current_qpos_locked()
            self._phase = "READY"
            receipt = self._make_receipt(
                action_id=self._next_action_id(),
                lease_id="lease-clear",
                owner=owner,
                cmd_type="clear_estop",
                status="OK",
                duration_s=0.0,
                interrupted=False,
                message="E-stop cleared; arm holding steady.",
            )
            self._last_receipt = receipt
            return dict(receipt)

    def step_action(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single high-level motion/gripper command cleanly and smoothly."""
        if not isinstance(cmd, dict):
            raise TypeError("cmd must be a dict")

        cmd_type = str(cmd.get("cmd_type") or cmd.get("type") or "").strip().lower()
        owner = str(cmd.get("owner", "ai")).strip()
        req_lease_id = cmd.get("lease_id")

        # Handle stop immediately (even before acquiring _sim_lock)
        if cmd_type == "stop":
            is_estop = owner == "human_m4" or bool(cmd.get("estop", False))
            self.interrupt_motion(
                reason="estop" if is_estop else "stop_cmd",
                lease_id=req_lease_id,
                owner=owner,
                lock_owner=False,
                trigger_estop=is_estop,
            )
            with self._sim_lock:
                self._step_count += 1
                self._hold_current_qpos_locked()
                self._step_physics_chunk_locked(self.CONTROL_CHUNK_S)
                return self._build_ai_observation_locked()

        with self._sim_lock:
            assert self.model is not None and self.data is not None
            action_id = self._next_action_id()

            if cmd_type == "task_done":
                self._step_count += 1
                self._hold_current_qpos_locked()
                self._step_physics_chunk_locked(0.10)
                self._phase = "DONE"
                self._last_receipt = self._make_receipt(
                    action_id=action_id,
                    lease_id=str(req_lease_id or "lease-done"),
                    owner=owner,
                    cmd_type="task_done",
                    status="OK",
                    duration_s=0.10,
                    interrupted=False,
                    message="Task marked done by operator.",
                )
                return self._build_ai_observation_locked()

            if cmd_type == "task_fail":
                self._step_count += 1
                self._hold_current_qpos_locked()
                self._step_physics_chunk_locked(0.10)
                self._phase = "FAILED"
                self._last_receipt = self._make_receipt(
                    action_id=action_id,
                    lease_id=str(req_lease_id or "lease-fail"),
                    owner=owner,
                    cmd_type="task_fail",
                    status="TASK_FAILED",
                    duration_s=0.10,
                    interrupted=False,
                    message="Task marked failed; failure experience recorded.",
                )
                return self._build_ai_observation_locked()

            lease, block_reason = self._lease_mgr.acquire(
                owner=owner, ttl_s=20.0, requested_lease_id=req_lease_id
            )
            if lease is None:
                status = (
                    "ESTOP_ACTIVE"
                    if block_reason == "estop_active"
                    else "INTERRUPTED_BY_HUMAN"
                )
                self._last_receipt = self._make_receipt(
                    action_id=action_id,
                    lease_id=str(req_lease_id or "lease-denied"),
                    owner=owner,
                    cmd_type=cmd_type or "unknown",
                    status=status,
                    duration_s=0.0,
                    interrupted=True,
                    message=f"Command blocked ({block_reason}).",
                )
                return self._build_ai_observation_locked()

            try:
                self._step_count += 1
                if cmd_type == "move_delta":
                    receipt = self._exec_move_delta_locked(cmd, action_id, lease)
                elif cmd_type == "rotate_delta":
                    receipt = self._exec_rotate_delta_locked(cmd, action_id, lease)
                elif cmd_type == "gripper":
                    receipt = self._exec_gripper_locked(cmd, action_id, lease)
                elif cmd_type == "hold_settle":
                    receipt = self._exec_hold_settle_locked(cmd, action_id, lease)
                elif cmd_type == "keep_level_wrist":
                    receipt = self._exec_keep_level_locked(cmd, action_id, lease)
                else:
                    receipt = self._make_receipt(
                        action_id=action_id,
                        lease_id=lease.lease_id,
                        owner=owner,
                        cmd_type=cmd_type or "unknown",
                        status="REJECTED_WORKSPACE",
                        duration_s=0.0,
                        interrupted=False,
                        message=f"Unsupported cmd_type '{cmd_type}'.",
                    )
                self._last_receipt = receipt
            finally:
                self._lease_mgr.complete(lease)
                if self._lease_mgr.estop_active:
                    self._phase = "ESTOP"
                elif self._lease_mgr.current_owner.startswith("human"):
                    self._phase = "HUMAN_TAKEOVER"
                elif self._phase not in ("DONE", "FAILED", "ESTOP", "HUMAN_TAKEOVER"):
                    self._phase = "READY"

            return self._build_ai_observation_locked()

    def render_triple(
        self,
        data: mujoco.MjData,
        cam_a: str = "head_cam",
        cam_b: str = "side_cam",
        cam_c: str = "wrist_cam",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._closed:
            raise RuntimeError("Renderer is closed")

        def _render() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if self._renderer is None:
                raise RuntimeError("Renderer not bound to a MuJoCo model")
            self._renderer.update_scene(data, camera=cam_a)
            img_a = self._renderer.render().copy()
            self._renderer.update_scene(data, camera=cam_b)
            img_b = self._renderer.render().copy()
            self._renderer.update_scene(data, camera=cam_c)
            img_c = self._renderer.render().copy()
            return (img_a, img_b, img_c)

        return self._executor.submit(_render).result()

    def close(self) -> None:
        with self._sim_lock:
            self._wgl.close()

    # ------------------------------------------------------------------
    # Command executors (run under self._sim_lock)
    # ------------------------------------------------------------------

    def _exec_move_delta_locked(
        self, cmd: Dict[str, Any], action_id: str, lease: MotionLease
    ) -> Dict[str, Any]:
        dx = float(cmd.get("dx", 0.0))
        dy = float(cmd.get("dy", 0.0))
        dz = float(cmd.get("dz", 0.0))
        frame = str(cmd.get("frame", "base")).strip().lower()
        speed_mode = str(cmd.get("speed_mode", "normal")).strip().lower()
        keep_level = bool(cmd.get("keep_level", False))

        cur_pos, cur_rot = self._get_ee_pos_rot_locked()
        cur_roll, cur_pitch, cur_yaw = self.tool_frame.site_mat_to_tool_rpy(cur_rot)

        delta_vec = np.array([dx, dy, dz], dtype=np.float64)
        if frame == "tool":
            # Tool horizontal frame aligned with wrist yaw
            delta_world = rpy_to_mat(0.0, 0.0, cur_yaw) @ delta_vec
        elif frame in ("camera", "head_cam"):
            # Map camera-frame (right, forward, up) onto world horizontal + Z
            head_xy = compute_camera_xyaxes(
                self.HEAD_CAM_POS, self.HEAD_CAM_TARGET, up_hint=(0.0, 0.0, 1.0)
            )
            cam_right = np.array(head_xy[0:3], dtype=np.float64)
            cam_right[2] = 0.0
            cam_right = cam_right / max(1e-6, float(np.linalg.norm(cam_right)))
            cam_fwd = np.cross(np.array([0.0, 0.0, 1.0]), cam_right)
            delta_world = (
                delta_vec[0] * cam_right
                + delta_vec[1] * cam_fwd
                + delta_vec[2] * np.array([0.0, 0.0, 1.0])
            )
        else:
            delta_world = delta_vec

        raw_target_pos = cur_pos + delta_world
        target_rpy = (0.0, 0.0, cur_yaw) if keep_level else (cur_roll, cur_pitch, cur_yaw)

        return self._execute_cartesian_target_locked(
            raw_target_pos=raw_target_pos,
            raw_target_rpy=target_rpy,
            speed_mode=speed_mode,
            keep_level=keep_level,
            action_id=action_id,
            lease=lease,
            cmd_type="move_delta",
        )

    def _exec_rotate_delta_locked(
        self, cmd: Dict[str, Any], action_id: str, lease: MotionLease
    ) -> Dict[str, Any]:
        droll_deg = float(cmd.get("droll", 0.0))
        dpitch_deg = float(cmd.get("dpitch", 0.0))
        dyaw_deg = float(cmd.get("dyaw", 0.0))
        speed_mode = str(cmd.get("speed_mode", "normal")).strip().lower()

        cur_pos, cur_rot = self._get_ee_pos_rot_locked()
        cur_roll, cur_pitch, cur_yaw = self.tool_frame.site_mat_to_tool_rpy(cur_rot)

        target_rpy = (
            cur_roll + math.radians(droll_deg),
            cur_pitch + math.radians(dpitch_deg),
            wrap_angle(cur_yaw + math.radians(dyaw_deg)),
        )
        return self._execute_cartesian_target_locked(
            raw_target_pos=cur_pos,
            raw_target_rpy=target_rpy,
            speed_mode=speed_mode,
            keep_level=False,
            action_id=action_id,
            lease=lease,
            cmd_type="rotate_delta",
        )

    def _exec_keep_level_locked(
        self, cmd: Dict[str, Any], action_id: str, lease: MotionLease
    ) -> Dict[str, Any]:
        speed_mode = str(cmd.get("speed_mode", "slow")).strip().lower()
        cur_pos, cur_rot = self._get_ee_pos_rot_locked()
        _, _, cur_yaw = self.tool_frame.site_mat_to_tool_rpy(cur_rot)
        return self._execute_cartesian_target_locked(
            raw_target_pos=cur_pos,
            raw_target_rpy=(0.0, 0.0, cur_yaw),
            speed_mode=speed_mode,
            keep_level=True,
            action_id=action_id,
            lease=lease,
            cmd_type="keep_level_wrist",
        )

    def _execute_cartesian_target_locked(
        self,
        raw_target_pos: np.ndarray,
        raw_target_rpy: Tuple[float, float, float],
        speed_mode: str,
        keep_level: bool,
        action_id: str,
        lease: MotionLease,
        cmd_type: str,
    ) -> Dict[str, Any]:
        assert self.data is not None and self.ik is not None

        clamped_pos, clamped_rpy, clipped_axes = self.workspace.clamp_pose(
            raw_target_pos, raw_target_rpy
        )
        cur_pos, cur_rot = self._get_ee_pos_rot_locked()
        target_rot = self.tool_frame.tool_rpy_to_site_mat(*clamped_rpy)

        # Pre-validate target IK before starting motion
        q_cur = self.data.qpos[self._arm_qpos_ids].copy()
        _, pos_err, rot_err, _ = self.ik.solve(
            clamped_pos, target_rot, q_cur, max_iters=45
        )
        if pos_err > 0.025 or rot_err > 0.18:
            return self._make_receipt(
                action_id=action_id,
                lease_id=lease.lease_id,
                owner=lease.owner,
                cmd_type=cmd_type,
                status="REJECTED_IK",
                duration_s=0.0,
                interrupted=False,
                message=f"Target pose unreachable by IK (pos_err={pos_err:.3f}m).",
            )

        profile = get_speed_profile(speed_mode)
        traj = CartesianTrajectory(
            start_pos=cur_pos,
            start_rot=cur_rot,
            target_pos=clamped_pos,
            target_rot=target_rot,
            speed_profile=profile,
        )

        self._phase = "MOVING"
        elapsed = 0.0
        n_chunks = max(1, int(math.ceil(traj.duration / self.CONTROL_CHUNK_S)))
        dt_chunk = traj.duration / n_chunks
        q_track = q_cur.copy()
        interrupted = False

        for i in range(1, n_chunks + 1):
            if not self._lease_mgr.is_valid(lease):
                interrupted = True
                self._hold_current_qpos_locked()
                self._step_physics_chunk_locked(self.CONTROL_CHUNK_S)
                break

            t_wp = min(traj.duration, i * dt_chunk)
            wp_pos, wp_rot, _ = traj.sample(t_wp)
            if keep_level:
                wp_rot = self.tool_frame.keep_level_mat(wp_rot)

            q_next, _, _, _ = self.ik.solve(
                wp_pos, wp_rot, q_track, max_iters=14, pos_tol=2e-4, rot_tol=1e-3
            )
            q_track = q_next
            self.data.ctrl[self._arm_act_ids] = q_track
            self._step_physics_chunk_locked(dt_chunk)
            elapsed += dt_chunk

        if not interrupted:
            # Brief 40ms tracking settlement at final waypoint so PD catches up smoothly
            self._step_physics_chunk_locked(0.04)
            elapsed += 0.04

        if interrupted:
            status = (
                "ESTOP_ACTIVE"
                if self._lease_mgr.estop_active
                else "INTERRUPTED_BY_HUMAN"
            )
            msg = f"Motion interrupted cleanly at {elapsed:.2f}s ({lease.preempt_reason})."
        elif clipped_axes:
            status = "CLAMPED"
            msg = f"Completed with workspace clamp on {','.join(clipped_axes)}."
        else:
            status = "OK"
            msg = f"Completed {cmd_type} ({speed_mode}) in {elapsed:.2f}s."

        return self._make_receipt(
            action_id=action_id,
            lease_id=lease.lease_id,
            owner=lease.owner,
            cmd_type=cmd_type,
            status=status,
            duration_s=round(elapsed, 4),
            interrupted=interrupted,
            message=msg,
        )

    def _exec_gripper_locked(
        self, cmd: Dict[str, Any], action_id: str, lease: MotionLease
    ) -> Dict[str, Any]:
        assert self.data is not None
        mode = str(cmd.get("mode", "open")).strip().lower()
        if mode in GRIPPER_MODE_PRESETS:
            preset = GRIPPER_MODE_PRESETS[mode]
            target_ctrl = float(preset["ctrl_val"])
            force_scale = float(preset["force_scale"])
        elif mode == "width_mm":
            w_mm = float(np.clip(float(cmd.get("width_mm", 80.0)), 0.0, 80.0))
            target_ctrl = (w_mm / 80.0) * 255.0
            force_scale = float(np.clip(float(cmd.get("force_scale", 0.72)), 0.2, 1.0))
        elif mode == "tighten":
            cur_target_mm = (self._gripper_target_ctrl / 255.0) * 80.0
            f_q = self.data.qpos[self._finger_qpos_ids]
            cur_width_mm = float(np.clip((float(f_q[0]) + float(f_q[1])) * 1000.0, 0.0, 80.0))
            default_step = 8.0 if cur_target_mm > 62.0 else 5.0
            step_mm = float(np.clip(float(cmd.get("delta_mm", default_step)), 1.0, 15.0))
            base_mm = min(cur_target_mm, cur_width_mm) if cur_width_mm < 76.0 else cur_target_mm
            w_mm = float(np.clip(base_mm - step_mm, 2.0, 80.0))
            target_ctrl = (w_mm / 80.0) * 255.0
            force_scale = float(np.clip(float(cmd.get("force_scale", 0.72)), 0.2, 1.0))
        elif mode == "loosen":
            cur_target_mm = (self._gripper_target_ctrl / 255.0) * 80.0
            step_mm = float(np.clip(float(cmd.get("delta_mm", 5.0)), 1.0, 15.0))
            w_mm = float(np.clip(cur_target_mm + step_mm, 2.0, 80.0))
            target_ctrl = (w_mm / 80.0) * 255.0
            force_scale = float(np.clip(float(cmd.get("force_scale", 0.72)), 0.2, 1.0))
        else:
            return self._make_receipt(
                action_id=action_id,
                lease_id=lease.lease_id,
                owner=lease.owner,
                cmd_type="gripper",
                status="REJECTED_WORKSPACE",
                duration_s=0.0,
                interrupted=False,
                message=f"Unknown gripper mode '{mode}'.",
            )

        self._gripper_mode = mode
        self._set_gripper_force_scale(force_scale)
        start_ctrl = float(self.data.ctrl[self._gripper_act_id])
        self._gripper_target_ctrl = target_ctrl

        # Smooth ramp over 0.36 s so soft_close does not jolt the cup of water
        ramp_duration = 0.36 if mode == "soft_close" else 0.28
        hold_duration = 0.14
        n_ramp = max(1, int(math.ceil(ramp_duration / self.CONTROL_CHUNK_S)))
        n_hold = max(1, int(math.ceil(hold_duration / self.CONTROL_CHUNK_S)))

        self._phase = "MOVING"
        elapsed = 0.0
        interrupted = False

        for i in range(1, n_ramp + 1):
            if not self._lease_mgr.is_valid(lease):
                interrupted = True
                break
            tau = i / n_ramp
            s = 3.0 * tau * tau - 2.0 * tau * tau * tau  # smoothstep
            self.data.ctrl[self._gripper_act_id] = start_ctrl + s * (
                target_ctrl - start_ctrl
            )
            self._step_physics_chunk_locked(self.CONTROL_CHUNK_S)
            elapsed += self.CONTROL_CHUNK_S

        if not interrupted:
            self.data.ctrl[self._gripper_act_id] = target_ctrl
            for _ in range(n_hold):
                if not self._lease_mgr.is_valid(lease):
                    interrupted = True
                    break
                self._step_physics_chunk_locked(self.CONTROL_CHUNK_S)
                elapsed += self.CONTROL_CHUNK_S

        grip_obs = self._read_gripper_proprio_locked()
        status = (
            ("ESTOP_ACTIVE" if self._lease_mgr.estop_active else "INTERRUPTED_BY_HUMAN")
            if interrupted
            else "OK"
        )
        msg = (
            f"Gripper {mode}: width={grip_obs['width_mm']:.1f}mm, "
            f"load={grip_obs['load_ratio']:.2f}, contact={grip_obs['contact_detected']}."
        )
        return self._make_receipt(
            action_id=action_id,
            lease_id=lease.lease_id,
            owner=lease.owner,
            cmd_type="gripper",
            status=status,
            duration_s=round(elapsed, 4),
            interrupted=interrupted,
            message=msg,
        )

    def _exec_hold_settle_locked(
        self, cmd: Dict[str, Any], action_id: str, lease: MotionLease
    ) -> Dict[str, Any]:
        duration_s = float(np.clip(float(cmd.get("duration_s", 0.5)), 0.1, 3.0))
        self._phase = "SETTLING"
        n_chunks = max(1, int(math.ceil(duration_s / self.CONTROL_CHUNK_S)))
        dt_chunk = duration_s / n_chunks
        elapsed = 0.0
        interrupted = False

        for _ in range(n_chunks):
            if not self._lease_mgr.is_valid(lease):
                interrupted = True
                break
            self._step_physics_chunk_locked(dt_chunk)
            elapsed += dt_chunk

        status = (
            ("ESTOP_ACTIVE" if self._lease_mgr.estop_active else "INTERRUPTED_BY_HUMAN")
            if interrupted
            else "OK"
        )
        return self._make_receipt(
            action_id=action_id,
            lease_id=lease.lease_id,
            owner=lease.owner,
            cmd_type="hold_settle",
            status=status,
            duration_s=round(elapsed, 4),
            interrupted=interrupted,
            message=f"Held steady for {elapsed:.2f}s.",
        )

    # ------------------------------------------------------------------
    # Low-level physics stepping & proprioception helpers
    # ------------------------------------------------------------------

    def _set_gripper_force_scale(self, force_scale: float) -> None:
        assert self.model is not None
        self._gripper_force_scale = float(np.clip(force_scale, 0.15, 1.0))
        f_lim = self.GRIPPER_BASE_FORCE_N * self._gripper_force_scale
        self.model.actuator_forcerange[self._gripper_act_id] = [-f_lim, f_lim]

    def _hold_current_qpos_locked(self) -> None:
        assert self.data is not None
        self.data.ctrl[self._arm_act_ids] = self.data.qpos[self._arm_qpos_ids].copy()

    def _settle_steps_internal(self, n_steps: int) -> None:
        assert self.model is not None and self.data is not None
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self._on_physics_substep(self.PHYSICS_DT)

    def _step_physics_chunk_locked(self, duration_s: float) -> None:
        assert self.model is not None and self.data is not None
        n_sub = max(1, int(round(duration_s / self.PHYSICS_DT)))
        for _ in range(n_sub):
            mujoco.mj_step(self.model, self.data)
            self._update_ee_kinematics_metrics_locked(self.PHYSICS_DT)
            self._on_physics_substep(self.PHYSICS_DT)

    def _update_ee_kinematics_metrics_locked(self, dt: float) -> None:
        assert self.data is not None
        pos = self.data.site_xpos[self._ee_site_id].copy()
        if self._prev_ee_pos is None:
            self._prev_ee_pos = pos
            return
        vel = (pos - self._prev_ee_pos) / dt
        acc = (vel - self._prev_ee_vel) / dt
        self._filt_ee_acc = 0.75 * self._filt_ee_acc + 0.25 * acc
        spd = float(np.linalg.norm(vel))
        acc_mag = float(np.linalg.norm(self._filt_ee_acc))
        if spd > self._peak_ee_speed_mps:
            self._peak_ee_speed_mps = spd
        if acc_mag > self._peak_ee_accel_mps2:
            self._peak_ee_accel_mps2 = acc_mag
        self._prev_ee_pos = pos
        self._prev_ee_vel = vel

    def _get_ee_pos_rot_locked(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.data is not None
        pos = self.data.site_xpos[self._ee_site_id].copy()
        rot = self.data.site_xmat[self._ee_site_id].reshape(3, 3).copy()
        return (pos, rot)

    def _set_arm_to_pose_instant_locked(
        self,
        target_pos: Sequence[float],
        target_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
        gripper_width_mm: float = 80.0,
    ) -> None:
        """Reset-only helper to initialize arm cleanly at a starting pose via IK."""
        assert self.model is not None and self.data is not None and self.ik is not None
        t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        t_rot = self.tool_frame.tool_rpy_to_site_mat(
            math.radians(float(target_rpy_deg[0])),
            math.radians(float(target_rpy_deg[1])),
            math.radians(float(target_rpy_deg[2])),
        )
        q_sol, _, _, _ = self.ik.solve(
            t_pos, t_rot, PANDA_LEVEL_HOME_Q, max_iters=80, pos_tol=1e-4, rot_tol=5e-4
        )
        half_w = float(np.clip(gripper_width_mm, 0.0, 80.0)) * 0.5e-3
        ctrl_g = (float(np.clip(gripper_width_mm, 0.0, 80.0)) / 80.0) * 255.0

        self.data.qpos[self._arm_qpos_ids] = q_sol
        self.data.qvel[self._arm_dof_ids] = 0.0
        self.data.ctrl[self._arm_act_ids] = q_sol
        self.data.qpos[self._finger_qpos_ids] = [half_w, half_w]
        self.data.qvel[self._finger_dof_ids] = 0.0
        self.data.ctrl[self._gripper_act_id] = ctrl_g
        self._gripper_target_ctrl = ctrl_g
        mujoco.mj_forward(self.model, self.data)

    def _read_gripper_proprio_locked(self) -> Dict[str, Any]:
        """Strictly proprioceptive gripper encoder + actuator force reading."""
        assert self.data is not None
        f_q = self.data.qpos[self._finger_qpos_ids]
        f_v = self.data.qvel[self._finger_dof_ids]
        width_mm = float(np.clip((float(f_q[0]) + float(f_q[1])) * 1000.0, 0.0, 80.0))

        act_force = abs(float(self.data.actuator_force[self._gripper_act_id]))
        f_lim = max(1.0, self.GRIPPER_BASE_FORCE_N * self._gripper_force_scale)
        load_ratio = float(np.clip(act_force / f_lim, 0.0, 1.0))

        finger_speed = float(abs(f_v[0]) + abs(f_v[1]))
        closing_cmd = self._gripper_mode in ("soft_close", "firm_close", "tighten") or (
            self._gripper_target_ctrl < 245.0
        )
        contact_detected = bool(
            closing_cmd
            and load_ratio > 0.18
            and width_mm > 3.0
            and finger_speed < 0.03
        )
        return {
            "width_mm": round(width_mm, 2),
            "load_ratio": round(load_ratio, 3),
            "contact_detected": contact_detected,
            "mode": self._gripper_mode,
        }

    def _build_ai_observation_locked(self) -> Dict[str, Any]:
        """Assemble strictly whitelisted AI observation with runtime firewall assertion."""
        assert self.data is not None
        head_rgb, side_rgb, wrist_rgb = self._wgl.render_triple(
            self.data, "head_cam", "side_cam", "wrist_cam"
        )
        pos, rot = self._get_ee_pos_rot_locked()
        roll_r, pitch_r, yaw_r = self.tool_frame.site_mat_to_tool_rpy(rot)
        q_arm = [round(float(v), 5) for v in self.data.qpos[self._arm_qpos_ids]]

        obs: Dict[str, Any] = {
            "task_name": self.TASK_NAME,
            "task_instruction": self.TASK_INSTRUCTION,
            "episode_id": self._episode_id,
            "step_count": int(self._step_count),
            "sim_time_s": round(float(self.data.time), 4),
            "phase": self._phase,
            "head_rgb": head_rgb,
            "side_rgb": side_rgb,
            "wrist_rgb": wrist_rgb,
            "ee_pose": {
                "x": round(float(pos[0]), 5),
                "y": round(float(pos[1]), 5),
                "z": round(float(pos[2]), 5),
                "roll": round(math.degrees(roll_r), 2),
                "pitch": round(math.degrees(pitch_r), 2),
                "yaw": round(math.degrees(yaw_r), 2),
            },
            "joint_positions_rad": q_arm,
            "gripper": self._read_gripper_proprio_locked(),
            "active_lease_id": self._lease_mgr.active_lease_id,
            "last_receipt": dict(self._last_receipt),
        }

        # Runtime firewall assertion: guarantees zero privilege leakage
        keys = set(obs.keys())
        if keys != AI_OBSERVATION_WHITELIST:
            extra = keys - AI_OBSERVATION_WHITELIST
            missing = AI_OBSERVATION_WHITELIST - keys
            raise AssertionError(
                f"AI observation firewall violation! extra={extra}, missing={missing}"
            )
        if keys & FORBIDDEN_AI_KEYS:
            raise AssertionError(
                f"Forbidden privileged keys in AI observation: {keys & FORBIDDEN_AI_KEYS}"
            )
        # Ensure hidden variant/seed metadata never leaks through string fields
        hidden_tokens = (self._variant.lower(), "seed=")
        for text_val in (
            str(obs["episode_id"]),
            str(obs["task_instruction"]),
            str(obs["last_receipt"].get("message", "")),
        ):
            lowered = text_val.lower()
            for tok in hidden_tokens:
                if tok and tok in lowered:
                    raise AssertionError(
                        f"Privileged metadata token '{tok}' leaked in AI observation text: {text_val!r}"
                    )
        return obs

    def _next_action_id(self) -> str:
        self._action_seq += 1
        return f"act-{self._action_seq:05d}"

    @staticmethod
    def _make_receipt(
        action_id: str,
        lease_id: str,
        owner: str,
        cmd_type: str,
        status: str,
        duration_s: float,
        interrupted: bool,
        message: str,
    ) -> Dict[str, Any]:
        return {
            "action_id": str(action_id),
            "lease_id": str(lease_id),
            "owner": str(owner),
            "cmd_type": str(cmd_type),
            "status": str(status),
            "duration_s": float(duration_s),
            "interrupted": bool(interrupted),
            "message": str(message),
        }
