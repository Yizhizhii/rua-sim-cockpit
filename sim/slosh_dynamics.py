"""Coupled 2-DOF cylindrical-tank liquid sloshing dynamics for water_carry.

Implements the fundamental antisymmetric slosh mode (Abramson / NASA SP-106)
calibrated to ``env_spec.json`` (natural_freq_rad_s=11.5, damping_ratio=0.10)
and driven by the cup's true MuJoCo 3D inertial acceleration and tilt relative
to world gravity.

Drives the 2-DoF tilted liquid surface gimbal inside the cup and reports hidden
slosh telemetry (slosh_angle_deg, slosh_peak_deg, min_rim_margin_mm) strictly
for ``get_eval_telemetry_HIDDEN()``. Never exposed to ``get_ai_observation()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


GRAVITY = 9.81


@dataclass
class SloshConfig:
    """Physical parameters matching env_spec.json -> tasks.water_carry.liquid_model."""

    cup_inner_radius_m: float = 0.027  # 54 mm inner diameter
    cup_inner_height_m: float = 0.092  # 96 mm outer height minus 4 mm bottom wall
    rim_clearance_mm: float = 15.0  # 15.0 mm standard, 9.5 mm fuller_cup
    natural_freq_rad_s: float = 11.5
    damping_ratio: float = 0.10
    accel_gain: float = 1.35  # Effective excitation gain for fundamental wave crest
    rot_coupling: float = 0.18
    accel_lpf_alpha: float = 0.30
    max_tilt_deg: float = 34.0  # Dynamic wave limit
    max_visual_tilt_deg: float = 28.0  # Gimbal plate visual clamp


@dataclass
class SloshState:
    """Mutable dynamic state of the water surface inside the cup."""

    phi_x: float = 0.0  # Surface tilt (rad) raising +X wall
    phi_y: float = 0.0  # Surface tilt (rad) raising +Y wall
    dphi_x: float = 0.0
    dphi_y: float = 0.0
    max_slosh_angle_rad: float = 0.0
    max_cup_tilt_rad: float = 0.0
    min_rim_margin_mm: float = 15.0
    prev_cup_vel_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    prev_cup_angvel_cup: np.ndarray = field(default_factory=lambda: np.zeros(3))
    filt_acc_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initialized: bool = False


class WaterSloshModel:
    """Physical 2-DOF damped slosh oscillator coupled to a MuJoCo cup body."""

    def __init__(self, config: Optional[SloshConfig] = None) -> None:
        self.cfg = config or SloshConfig()
        self.state = SloshState(min_rim_margin_mm=float(self.cfg.rim_clearance_mm))

    def reset(self, rim_clearance_mm: Optional[float] = None) -> None:
        if rim_clearance_mm is not None:
            self.cfg.rim_clearance_mm = float(rim_clearance_mm)
        self.state = SloshState(min_rim_margin_mm=float(self.cfg.rim_clearance_mm))

    @property
    def slosh_angle_rad(self) -> float:
        return math.hypot(self.state.phi_x, self.state.phi_y)

    @property
    def slosh_angle_deg(self) -> float:
        return math.degrees(self.slosh_angle_rad)

    @property
    def slosh_peak_deg(self) -> float:
        return math.degrees(self.state.max_slosh_angle_rad)

    @property
    def visual_hinge_angles_rad(self) -> tuple[float, float]:
        """Return (hinge_x_rad, hinge_y_rad) clamped to max_visual_tilt_deg.

        Mapping:
        - Surface height z(x, y) = z0 + x*tan(phi_x) + y*tan(phi_y).
        - Rotating a horizontal disk around local +Y by ``-phi_x`` raises its +X edge!
        - Rotating a horizontal disk around local +X by ``+phi_y`` raises its +Y edge!
        """
        max_rad = math.radians(self.cfg.max_visual_tilt_deg)
        ang = self.slosh_angle_rad
        if ang > max_rad and ang > 1e-8:
            scale = max_rad / ang
            px = self.state.phi_x * scale
            py = self.state.phi_y * scale
        else:
            px = self.state.phi_x
            py = self.state.phi_y
        # hinge_x rotates around local X (raises +Y for +angle),
        # hinge_y rotates around local Y (raises +X for -angle).
        return (py, -px)

    def current_rim_margin_mm(self) -> float:
        crest_mm = (self.cfg.cup_inner_radius_m * 1000.0) * math.tan(
            min(1.3, self.slosh_angle_rad)
        )
        return float(self.cfg.rim_clearance_mm - crest_mm)

    def step(
        self,
        dt: float,
        cup_rot_world: np.ndarray,
        cup_vel_world: np.ndarray,
        cup_angvel_world: np.ndarray,
    ) -> tuple[float, float]:
        """Advance slosh ODE by ``dt`` seconds using real MuJoCo cup kinematics.

        Returns the updated visual ``(hinge_x_rad, hinge_y_rad)`` targets for the
        2-DoF liquid surface gimbal inside the cup.
        """
        st = self.state
        dt = max(1e-5, float(dt))
        r_cup = np.asarray(cup_rot_world, dtype=np.float64).reshape(3, 3)
        v_cup = np.asarray(cup_vel_world, dtype=np.float64).reshape(3)
        w_cup_local = r_cup.T @ np.asarray(cup_angvel_world, dtype=np.float64).reshape(3)

        if not st.initialized:
            st.prev_cup_vel_world = v_cup.copy()
            st.prev_cup_angvel_cup = w_cup_local.copy()
            st.filt_acc_world = np.zeros(3, dtype=np.float64)
            st.initialized = True
            return (0.0, 0.0)

        raw_acc_world = np.clip((v_cup - st.prev_cup_vel_world) / dt, -25.0, 25.0)
        alpha = self.cfg.accel_lpf_alpha
        st.filt_acc_world = (1.0 - alpha) * st.filt_acc_world + alpha * raw_acc_world
        ang_acc_cup = np.clip((w_cup_local - st.prev_cup_angvel_cup) / dt, -40.0, 40.0)

        st.prev_cup_vel_world = v_cup.copy()
        st.prev_cup_angvel_cup = w_cup_local.copy()

        # Cup tilt relative to world vertical +Z
        cup_up_world = r_cup[:, 2]
        cup_tilt_rad = math.acos(max(-1.0, min(1.0, float(cup_up_world[2]))))
        if cup_tilt_rad > st.max_cup_tilt_rad:
            st.max_cup_tilt_rad = cup_tilt_rad

        # Effective gravity vector in cup local frame: g_eff = R^T (g_world - a_cup)
        g_world = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
        g_eff_cup = r_cup.T @ (g_world - self.cfg.accel_gain * st.filt_acc_world)

        g_down = max(0.5, float(-g_eff_cup[2]))
        phi_x_eq = math.atan2(float(g_eff_cup[0]), g_down)
        phi_y_eq = math.atan2(float(g_eff_cup[1]), g_down)

        wn = self.cfg.natural_freq_rad_s
        zeta = self.cfg.damping_ratio
        max_tilt_rad = math.radians(self.cfg.max_tilt_deg)
        cur_angle = math.hypot(st.phi_x, st.phi_y)
        extra_damp = 0.12 * max(0.0, cur_angle - 0.35)
        c_damp = 2.0 * (zeta + extra_damp) * wn

        n_sub = max(1, int(math.ceil(dt / 0.002)))
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            err_x = st.phi_x - phi_x_eq
            err_y = st.phi_y - phi_y_eq
            ddphi_x = (
                -(wn * wn) * math.sin(max(-1.4, min(1.4, err_x)))
                - c_damp * st.dphi_x
                - self.cfg.rot_coupling * float(ang_acc_cup[1])
            )
            ddphi_y = (
                -(wn * wn) * math.sin(max(-1.4, min(1.4, err_y)))
                - c_damp * st.dphi_y
                + self.cfg.rot_coupling * float(ang_acc_cup[0])
            )
            st.dphi_x += ddphi_x * sub_dt
            st.dphi_y += ddphi_y * sub_dt
            st.phi_x += st.dphi_x * sub_dt
            st.phi_y += st.dphi_y * sub_dt

            ang = math.hypot(st.phi_x, st.phi_y)
            if ang > max_tilt_rad:
                scale = max_tilt_rad / ang
                st.phi_x *= scale
                st.phi_y *= scale
                st.dphi_x *= 0.72
                st.dphi_y *= 0.72

        slosh_ang = math.hypot(st.phi_x, st.phi_y)
        if slosh_ang > st.max_slosh_angle_rad:
            st.max_slosh_angle_rad = slosh_ang

        margin_mm = self.current_rim_margin_mm()
        if margin_mm < st.min_rim_margin_mm:
            st.min_rim_margin_mm = margin_mm

        return self.visual_hinge_angles_rad
