"""Robot-agnostic Damped Least Squares (DLS) IK, C2 jerk-limited S-curve
trajectory generator, workspace safety shield, and interruptible Motion Lease.

Pure-physics kinematics and motion control utilities with zero task or object
privilege dependencies. Compatible with any single-arm MuJoCo model (e.g. Franka
Emika Panda 7-DoF, UR5e 6-DoF, xArm 6/7-DoF).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover - allows importing pure math helpers in minimal envs
    mujoco = None


# ---------------------------------------------------------------------------
# SO(3) / Euler RPY (extrinsic XYZ == intrinsic ZYX) / Quaternion (wxyz) math
# ---------------------------------------------------------------------------


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def rpy_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert (roll, pitch, yaw) radians (Rz(yaw) @ Ry(pitch) @ Rx(roll)) to 3x3 SO(3)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def mat_to_rpy(rot: np.ndarray) -> Tuple[float, float, float]:
    """Extract (roll, pitch, yaw) radians from 3x3 rotation matrix R = Rz(y) Ry(p) Rx(r)."""
    r = np.asarray(rot, dtype=np.float64)
    sy = -float(np.clip(r[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    cp = math.cos(pitch)
    if abs(cp) > 1e-6:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # Gimbal lock fallback (pitch ~= +/- pi/2)
        roll = 0.0
        yaw = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    return (roll, pitch, yaw)


def rotvec_to_mat(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues formula."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        skew = np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + skew + 0.5 * (skew @ skew)
    axis = v / theta
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


def rot_to_rotvec(rot: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3) returning axis * angle in radians."""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)

    vee = np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        dtype=np.float64,
    )

    if theta < 1e-6:
        # First-order Taylor: theta / (2 * sin(theta)) ~= 0.5 + theta^2 / 12
        scale = 0.5 + (theta * theta) / 12.0
        return scale * vee

    if math.pi - theta < 1e-4:
        # Near pi: extract unit axis from diagonal of (R + I) / 2
        diag = np.maximum(0.0, 0.5 * (np.diag(r) + 1.0))
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        if axis[idx] > 1e-6:
            for j in range(3):
                if j != idx:
                    if r[idx, j] + r[j, idx] < 0.0:
                        axis[j] = -axis[j]
            norm = float(np.linalg.norm(axis))
            if norm > 1e-8:
                axis = axis / norm
                if float(np.dot(axis, vee)) < 0.0:
                    axis = -axis
                return theta * axis

    return (theta / (2.0 * math.sin(theta))) * vee


def slerp_mat(rot0: np.ndarray, rot1: np.ndarray, s: float) -> np.ndarray:
    """Geodesic SLERP on SO(3) between rot0 (s=0) and rot1 (s=1)."""
    s_clamped = max(0.0, min(1.0, float(s)))
    delta = rot_to_rotvec(rot1 @ rot0.T)
    return rotvec_to_mat(s_clamped * delta) @ rot0


def mat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z] (MuJoCo order)."""
    r = np.asarray(rot, dtype=np.float64)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Tool-frame convention: roll=0, pitch=0 => level downward-pointing gripper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolFrameConvention:
    """Maps MuJoCo EE site rotation <-> intuitive task-frame (roll, pitch, yaw).

    When tool (roll, pitch, yaw) == (0, 0, 0), the EE site world rotation equals
    ``r_level_zero`` (e.g. diag(1, -1, -1) for a Panda gripper pointing straight
    down along -Z_world with fingers opening along Y_world).

    Therefore:
    - ``roll = 0, pitch = 0`` ALWAYS means a perfectly level vertical gripper;
    - ``yaw`` rotates purely around world +Z (aligning gripper jaws with objects);
    - No gimbal lock near vertical-downward tabletop manipulation poses.
    """

    r_level_zero: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    )

    def site_mat_to_tool_rpy(self, r_site: np.ndarray) -> Tuple[float, float, float]:
        r_rel = np.asarray(r_site, dtype=np.float64) @ self.r_level_zero.T
        return mat_to_rpy(r_rel)

    def tool_rpy_to_site_mat(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        return rpy_to_mat(roll, pitch, yaw) @ self.r_level_zero

    def keep_level_mat(
        self, r_site: np.ndarray, yaw_override: Optional[float] = None
    ) -> np.ndarray:
        _, _, yaw = self.site_mat_to_tool_rpy(r_site)
        target_yaw = yaw if yaw_override is None else float(yaw_override)
        return self.tool_rpy_to_site_mat(0.0, 0.0, target_yaw)


# ---------------------------------------------------------------------------
# Speed profiles and C2 jerk-limited sin^2-acceleration S-curve trajectory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeedProfile:
    """Linear and angular kinematic limits for a named speed mode."""

    name: str
    v_lin_max: float  # m/s
    a_lin_max: float  # m/s^2
    v_ang_max: float  # rad/s
    a_ang_max: float  # rad/s^2
    min_duration: float  # s


SPEED_PROFILES: Dict[str, SpeedProfile] = {
    # Matches env_spec.json -> action_contract.speed_profiles
    "normal": SpeedProfile(
        name="normal",
        v_lin_max=0.34,
        a_lin_max=2.6,
        v_ang_max=math.radians(80.0),
        a_ang_max=math.radians(320.0),
        min_duration=0.22,
    ),
    "slow": SpeedProfile(
        name="slow",
        v_lin_max=0.08,
        a_lin_max=0.28,
        v_ang_max=math.radians(24.0),
        a_ang_max=math.radians(90.0),
        min_duration=0.48,
    ),
    "ultra_slow": SpeedProfile(
        name="ultra_slow",
        v_lin_max=0.04,
        a_lin_max=0.12,
        v_ang_max=math.radians(12.0),
        a_ang_max=math.radians(45.0),
        min_duration=0.68,
    ),
}

STEP_SIZE_PRESETS: Dict[str, Dict[str, float]] = {
    "coarse": {"delta_m": 0.06, "delta_deg": 20.0},
    "medium": {"delta_m": 0.025, "delta_deg": 8.0},
    "fine": {"delta_m": 0.008, "delta_deg": 3.0},
}


def get_speed_profile(speed_mode: str) -> SpeedProfile:
    key = str(speed_mode).strip().lower()
    if key not in SPEED_PROFILES:
        raise ValueError(
            f"Unknown speed_mode '{speed_mode}'. Expected one of {sorted(SPEED_PROFILES)}"
        )
    return SPEED_PROFILES[key]


class SmoothSCurve1D:
    """C2 jerk-limited 1D scalar profile s(t) in [0, 1] using sin^2 acceleration pulses.

    Properties:
    - Exact closed-form evaluation of s(t), ds/dt, d2s/dt2.
    - Zero velocity, zero acceleration, and zero jerk at t = 0 and t = duration.
    - Respects both peak velocity v_max and peak acceleration a_max over total
      path length ``distance`` (unlike a pure 5th-order polynomial, longer moves
      cruise at v_max after accelerating smoothly at a_max).
    """

    def __init__(
        self,
        distance: float,
        v_max: float,
        a_max: float,
        min_duration: float = 0.15,
    ) -> None:
        self.distance = max(0.0, float(distance))
        self.v_max = max(1e-6, float(v_max))
        self.a_max = max(1e-6, float(a_max))
        self.min_duration = max(1e-3, float(min_duration))

        if self.distance < 1e-9:
            self.t_accel = 0.5 * self.min_duration
            self.t_cruise = 0.0
            self.duration = self.min_duration
            self.a_peak = 0.0
            self.v_cruise = 0.0
            self.d_accel = 0.0
            return

        # Distance needed to reach v_max and decelerate back to 0 using sin^2 pulses:
        # t_a = 2 * v_max / a_max, d_a = 0.5 * v_max * t_a = v_max^2 / a_max, total 2*d_a
        d_thresh = 2.0 * (self.v_max * self.v_max) / self.a_max
        if self.distance <= d_thresh:
            # No cruise segment
            t_a = math.sqrt(2.0 * self.distance / self.a_max)
            t_a = max(t_a, 0.5 * self.min_duration)
            self.t_accel = t_a
            self.t_cruise = 0.0
            self.v_cruise = self.distance / t_a
            self.a_peak = 2.0 * self.v_cruise / t_a
            self.d_accel = 0.5 * self.distance
            self.duration = 2.0 * t_a
        else:
            t_a = 2.0 * self.v_max / self.a_max
            t_c = self.distance / self.v_max - t_a
            total = 2.0 * t_a + t_c
            if total < self.min_duration:
                scale = self.min_duration / total
                t_a *= scale
                t_c *= scale
                self.v_cruise = self.v_max / scale
                self.a_peak = self.a_max / (scale * scale)
            else:
                self.v_cruise = self.v_max
                self.a_peak = self.a_max
            self.t_accel = t_a
            self.t_cruise = t_c
            self.d_accel = 0.5 * self.v_cruise * self.t_accel
            self.duration = 2.0 * self.t_accel + self.t_cruise

    def _accel_phase_pos_vel_acc(self, tau: float) -> Tuple[float, float, float]:
        t_a = self.t_accel
        if t_a <= 1e-12:
            return (0.0, 0.0, 0.0)
        omega = 2.0 * math.pi / t_a
        half_a = 0.5 * self.a_peak
        pos = half_a * (
            0.5 * tau * tau - (1.0 - math.cos(omega * tau)) / (omega * omega)
        )
        vel = half_a * (tau - math.sin(omega * tau) / omega)
        acc = half_a * (1.0 - math.cos(omega * tau))
        return (pos, vel, acc)

    def evaluate(self, t: float) -> Tuple[float, float, float]:
        """Return normalized (s, ds_dt, d2s_dt2) at time t in [0, duration]."""
        if self.distance < 1e-9 or self.duration <= 1e-9:
            return (1.0 if t >= self.duration else 0.0, 0.0, 0.0)
        if t <= 0.0:
            return (0.0, 0.0, 0.0)
        if t >= self.duration:
            return (1.0, 0.0, 0.0)

        t_a = self.t_accel
        t_c = self.t_cruise
        if t < t_a:
            p, v, a = self._accel_phase_pos_vel_acc(t)
        elif t < t_a + t_c:
            p = self.d_accel + self.v_cruise * (t - t_a)
            v = self.v_cruise
            a = 0.0
        else:
            rem = max(0.0, self.duration - t)
            p_rem, v_rem, a_rem = self._accel_phase_pos_vel_acc(rem)
            p = self.distance - p_rem
            v = v_rem
            a = -a_rem

        inv_d = 1.0 / self.distance
        return (
            max(0.0, min(1.0, p * inv_d)),
            v * inv_d,
            a * inv_d,
        )


class CartesianTrajectory:
    """Synchronized SE(3) smooth S-curve trajectory between two EE poses."""

    def __init__(
        self,
        start_pos: np.ndarray,
        start_rot: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        speed_profile: SpeedProfile,
        duration_override: Optional[float] = None,
    ) -> None:
        self.start_pos = np.asarray(start_pos, dtype=np.float64).reshape(3).copy()
        self.start_rot = np.asarray(start_rot, dtype=np.float64).reshape(3, 3).copy()
        self.target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3).copy()
        self.target_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3).copy()

        self.delta_pos = self.target_pos - self.start_pos
        self.delta_rotvec = rot_to_rotvec(self.target_rot @ self.start_rot.T)
        self.lin_dist = float(np.linalg.norm(self.delta_pos))
        self.ang_dist = float(np.linalg.norm(self.delta_rotvec))

        lin_curve = SmoothSCurve1D(
            self.lin_dist,
            speed_profile.v_lin_max,
            speed_profile.a_lin_max,
            speed_profile.min_duration,
        )
        ang_curve = SmoothSCurve1D(
            self.ang_dist,
            speed_profile.v_ang_max,
            speed_profile.a_ang_max,
            speed_profile.min_duration,
        )

        # Synchronize translation and rotation on the slower axis so neither exceeds limits
        if lin_curve.duration >= ang_curve.duration and self.lin_dist > 1e-9:
            self._curve = lin_curve
        elif self.ang_dist > 1e-9:
            self._curve = ang_curve
        else:
            self._curve = lin_curve

        if duration_override is not None and duration_override > self._curve.duration:
            scale = float(duration_override) / max(self._curve.duration, 1e-6)
            self._curve = SmoothSCurve1D(
                max(self._curve.distance, 1.0),
                max(self._curve.v_cruise / scale, 1e-6),
                max(self._curve.a_peak / (scale * scale), 1e-6),
                float(duration_override),
            )

        self.duration = self._curve.duration

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (pos_3, rot_3x3, normalized_progress_s) at elapsed time t."""
        s, _, _ = self._curve.evaluate(t)
        pos = self.start_pos + s * self.delta_pos
        rot = rotvec_to_mat(s * self.delta_rotvec) @ self.start_rot
        return (pos, rot, s)

    def peak_linear_accel(self) -> float:
        if self._curve.distance < 1e-9 or self.lin_dist < 1e-9:
            return 0.0
        return float(self._curve.a_peak * (self.lin_dist / self._curve.distance))


# ---------------------------------------------------------------------------
# Workspace safety shield (pure proprioceptive bounds, zero object privilege)
# ---------------------------------------------------------------------------


@dataclass
class WorkspaceBounds:
    """Safe Cartesian and wrist-orientation operating envelope (env_spec.json)."""

    x_range: Tuple[float, float] = (0.22, 0.68)
    y_range: Tuple[float, float] = (-0.36, 0.36)
    z_range: Tuple[float, float] = (0.015, 0.48)
    roll_range: Tuple[float, float] = (-math.radians(35.0), math.radians(35.0))
    pitch_range: Tuple[float, float] = (-math.radians(35.0), math.radians(35.0))
    yaw_range: Tuple[float, float] = (-math.pi, math.pi)

    def clamp_pose(
        self,
        pos: Sequence[float],
        rpy: Sequence[float],
    ) -> Tuple[np.ndarray, Tuple[float, float, float], List[str]]:
        p = np.asarray(pos, dtype=np.float64).reshape(3).copy()
        r, pt, y = (
            wrap_angle(float(rpy[0])),
            wrap_angle(float(rpy[1])),
            wrap_angle(float(rpy[2])),
        )
        clipped: List[str] = []

        for idx, (name, bounds) in enumerate(
            [("x", self.x_range), ("y", self.y_range), ("z", self.z_range)]
        ):
            lo, hi = bounds
            if p[idx] < lo:
                p[idx] = lo
                clipped.append(f"{name}_min")
            elif p[idx] > hi:
                p[idx] = hi
                clipped.append(f"{name}_max")

        out_rpy: List[float] = []
        for val, (name, bounds) in zip(
            (r, pt, y),
            [
                ("roll", self.roll_range),
                ("pitch", self.pitch_range),
                ("yaw", self.yaw_range),
            ],
        ):
            lo, hi = bounds
            if val < lo:
                val = lo
                clipped.append(f"{name}_min")
            elif val > hi:
                val = hi
                clipped.append(f"{name}_max")
            out_rpy.append(val)

        return (p, (out_rpy[0], out_rpy[1], out_rpy[2]), clipped)


# ---------------------------------------------------------------------------
# Damped Least Squares (DLS) Inverse Kinematics with nullspace regularization
# ---------------------------------------------------------------------------


class DampedLeastSquaresIK:
    """Weighted DLS IK with nullspace posture regularization for MuJoCo arms.

    Operates on an internal scratch ``MjData`` so iterative solves never mutate
    the active physics simulation state.
    """

    def __init__(
        self,
        model: "mujoco.MjModel",
        arm_joint_ids: Sequence[int],
        ee_site_id: int,
        q_home: Optional[Sequence[float]] = None,
        damping: float = 0.045,
        nullspace_gain: float = 0.15,
        pos_weight: float = 1.0,
        rot_weight: float = 0.65,
        joint_limit_margin: float = 0.03,
        max_step_rad: float = 0.15,
    ) -> None:
        if mujoco is None:
            raise RuntimeError("mujoco package is required for DampedLeastSquaresIK")
        self.model = model
        self.arm_joint_ids = [int(j) for j in arm_joint_ids]
        self.n_arm = len(self.arm_joint_ids)
        self.qpos_ids = np.array(
            [int(model.jnt_qposadr[j]) for j in self.arm_joint_ids], dtype=np.int32
        )
        self.dof_ids = np.array(
            [int(model.jnt_dofadr[j]) for j in self.arm_joint_ids], dtype=np.int32
        )
        self.ee_site_id = int(ee_site_id)

        self.q_min = np.array(
            [float(model.jnt_range[j, 0]) + joint_limit_margin for j in self.arm_joint_ids],
            dtype=np.float64,
        )
        self.q_max = np.array(
            [float(model.jnt_range[j, 1]) - joint_limit_margin for j in self.arm_joint_ids],
            dtype=np.float64,
        )
        if q_home is None:
            self.q_home = 0.5 * (self.q_min + self.q_max)
        else:
            self.q_home = np.asarray(q_home, dtype=np.float64).reshape(self.n_arm).copy()

        self.damping = float(damping)
        self.nullspace_gain = float(nullspace_gain)
        self.weights = np.array(
            [pos_weight, pos_weight, pos_weight, rot_weight, rot_weight, rot_weight],
            dtype=np.float64,
        )
        self.max_step_rad = float(max_step_rad)

        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def forward_kinematics(self, q_arm: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute EE site (pos_3, rot_3x3) for arm joint vector q_arm."""
        self._scratch.qpos[self.qpos_ids] = np.asarray(q_arm, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self._scratch)
        pos = self._scratch.site_xpos[self.ee_site_id].copy()
        rot = self._scratch.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        return (pos, rot)

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: Sequence[float],
        max_iters: int = 40,
        pos_tol: float = 3e-4,
        rot_tol: float = 1.5e-3,
        max_pos_err: float = 0.08,
        max_rot_err: float = 0.35,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """Solve IK for (target_pos, target_rot) starting from q_init.

        Returns:
            (q_sol, final_pos_err_m, final_rot_err_rad, converged)
        """
        t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        t_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        q = np.clip(
            np.asarray(q_init, dtype=np.float64).reshape(self.n_arm).copy(),
            self.q_min,
            self.q_max,
        )

        eye6 = np.eye(6, dtype=np.float64)
        eye_n = np.eye(self.n_arm, dtype=np.float64)
        lam2 = self.damping * self.damping

        pos_err_norm = float("inf")
        rot_err_norm = float("inf")

        for _ in range(max_iters):
            self._scratch.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, self._scratch)
            mujoco.mj_comPos(self.model, self._scratch)

            cur_pos = self._scratch.site_xpos[self.ee_site_id]
            cur_rot = self._scratch.site_xmat[self.ee_site_id].reshape(3, 3)

            pos_err = t_pos - cur_pos
            rot_err = rot_to_rotvec(t_rot @ cur_rot.T)

            pos_err_norm = float(np.linalg.norm(pos_err))
            rot_err_norm = float(np.linalg.norm(rot_err))
            if pos_err_norm <= pos_tol and rot_err_norm <= rot_tol:
                return (q, pos_err_norm, rot_err_norm, True)

            if pos_err_norm > max_pos_err:
                pos_err = pos_err * (max_pos_err / pos_err_norm)
            if rot_err_norm > max_rot_err:
                rot_err = rot_err * (max_rot_err / rot_err_norm)

            mujoco.mj_jacSite(
                self.model, self._scratch, self._jacp, self._jacr, self.ee_site_id
            )
            j_arm = np.vstack(
                [self._jacp[:, self.dof_ids], self._jacr[:, self.dof_ids]]
            )

            err_6 = np.concatenate([pos_err, rot_err])
            j_w = self.weights[:, None] * j_arm
            e_w = self.weights * err_6

            # Weighted DLS pseudoinverse: J_w^T (J_w J_w^T + lam^2 I_6)^-1
            gram = j_w @ j_w.T + lam2 * eye6
            j_pinv = j_w.T @ np.linalg.solve(gram, eye6)

            dq_task = j_pinv @ e_w
            null_proj = eye_n - j_pinv @ j_w
            dq_null = self.nullspace_gain * (self.q_home - q)
            dq = dq_task + null_proj @ dq_null

            max_dq = float(np.max(np.abs(dq)))
            if max_dq > self.max_step_rad:
                dq = dq * (self.max_step_rad / max_dq)

            q = np.clip(q + dq, self.q_min, self.q_max)

        # Final error measurement after last update
        self._scratch.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self._scratch)
        cur_pos = self._scratch.site_xpos[self.ee_site_id]
        cur_rot = self._scratch.site_xmat[self.ee_site_id].reshape(3, 3)
        pos_err_norm = float(np.linalg.norm(t_pos - cur_pos))
        rot_err_norm = float(np.linalg.norm(rot_to_rotvec(t_rot @ cur_rot.T)))
        converged = pos_err_norm <= pos_tol * 3.0 and rot_err_norm <= rot_tol * 3.0
        return (q, pos_err_norm, rot_err_norm, converged)


# ---------------------------------------------------------------------------
# Thread-safe interruptible Motion Lease (AI <-> Human M2/M3/M4 handoff)
# ---------------------------------------------------------------------------


@dataclass
class MotionLease:
    """Handle for a single active motion command execution."""

    lease_id: str
    owner: str
    acquired_at: float
    ttl_s: float
    preempted: bool = False
    preempt_reason: str = ""
    preempted_by: str = ""


class MotionLeaseManager:
    """Thread-safe motion ownership & instant preemption controller.

    Allows human M2 (button takeover), M3 (continuous teleop), or M4 (E-stop)
    to preempt an in-flight AI motion at any physics control tick with zero
    pose jump or teleportation.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_seq: int = 1
        self._active: Optional[MotionLease] = None
        self._owner_lock: Optional[str] = None
        self._estop_active: bool = False

    @property
    def estop_active(self) -> bool:
        with self._lock:
            return self._estop_active

    @property
    def active_lease_id(self) -> Optional[str]:
        with self._lock:
            if self._active is not None and not self._active.preempted:
                return self._active.lease_id
            return None

    @property
    def current_owner(self) -> str:
        with self._lock:
            if self._estop_active:
                return "estop"
            if self._owner_lock is not None:
                return self._owner_lock
            if self._active is not None and not self._active.preempted:
                return self._active.owner
            return "idle"

    def acquire(
        self,
        owner: str = "ai",
        ttl_s: float = 15.0,
        requested_lease_id: Optional[str] = None,
    ) -> Tuple[Optional[MotionLease], str]:
        """Try to acquire a motion lease for ``owner``.

        Returns ``(lease, "")`` on success or ``(None, reason)`` if blocked by
        E-stop or human takeover lock.
        """
        with self._lock:
            if self._estop_active and owner != "system":
                return (None, "estop_active")
            if (
                self._owner_lock is not None
                and owner != self._owner_lock
                and owner != "system"
            ):
                return (None, f"locked_by_{self._owner_lock}")
            if self._active is not None and not self._active.preempted:
                self._active.preempted = True
                self._active.preempted_by = owner
                self._active.preempt_reason = "superseded"
            lease_id = (
                str(requested_lease_id)
                if requested_lease_id
                else f"lease-{self._next_seq:05d}"
            )
            self._next_seq += 1
            lease = MotionLease(
                lease_id=lease_id,
                owner=owner,
                acquired_at=time.monotonic(),
                ttl_s=float(ttl_s),
            )
            self._active = lease
            return (lease, "")

    def is_valid(self, lease: MotionLease) -> bool:
        """Check whether ``lease`` is still the active, non-preempted lease."""
        with self._lock:
            if self._estop_active and lease.owner != "system":
                return False
            if self._active is None or self._active.lease_id != lease.lease_id:
                return False
            if lease.preempted:
                return False
            if (time.monotonic() - lease.acquired_at) > lease.ttl_s:
                lease.preempted = True
                lease.preempt_reason = "ttl_expired"
                return False
            return True

    def preempt(
        self,
        new_owner: str = "human_m2",
        reason: str = "human_takeover",
        lock_owner: bool = False,
        trigger_estop: bool = False,
        target_lease_id: Optional[str] = None,
    ) -> Optional[str]:
        """Immediately revoke any active motion lease without waiting for completion."""
        with self._lock:
            revoked_id: Optional[str] = None
            if self._active is not None and not self._active.preempted:
                if target_lease_id is None or self._active.lease_id == target_lease_id:
                    self._active.preempted = True
                    self._active.preempted_by = new_owner
                    self._active.preempt_reason = reason
                    revoked_id = self._active.lease_id
            if lock_owner:
                self._owner_lock = new_owner
            if trigger_estop:
                self._estop_active = True
            return revoked_id

    def release_human_lock(self, clear_estop: bool = True) -> None:
        """Release human takeover lock (and optionally clear E-stop) back to AI."""
        with self._lock:
            self._owner_lock = None
            if clear_estop:
                self._estop_active = False

    def complete(self, lease: MotionLease) -> None:
        with self._lock:
            if self._active is not None and self._active.lease_id == lease.lease_id:
                self._active = None
