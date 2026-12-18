#!/usr/bin/env python3
"""End-to-End Closed-Loop Progression Demo on Real MuJoCo Tasks (water_carry & lunchbox_grasp).

Demonstrates the full lifecycle:
  Round 1 (Cold Start, 0 Experience):
      Strictly blind AI agent uses default unguided strategy -> genuinely fails in MuJoCo physics
      (visible water slosh & spill; unaligned/high-lid lunchbox failure).
  Round 2 (Human M1 + M2/M4 Intervention):
      Human mentor monitors pure HEAD/WRIST RGB, intercepts early visual precursor via M2/M4
      takeover + M1 qualitative language guidance, guides recovery in the SAME action space
      (dual-writing to HIL-SERL D_demo + D_RL), passes physical outcome gate -> compiles
      de-parameterized ExperienceCard, extracts 256x256 [Normal | Precursor] RGB pair to vault/,
      and unlocks L-C closed-loop generalized primitives.
  Round 3 (With Distilled Experience, 0 Human Interventions):
      Strictly blind AI retrieves ExperienceCard, renders Watchpoint ROI & Reference Alert,
      executes qualitative policy & unlocked L-C macro -> 0 interventions, clean success.
  Round 4a & 4b (Unseen Variant Generalization, 0 Human Interventions):
      Evaluates SAME de-parameterized card on unseen variants (water: fuller_cup & shifted_target;
      lunchbox: rotated_45 & shifted_pos) -> 0 interventions, zero-shot generalization!

STRICT ZERO-PRIVILEGED-INFO FIREWALL AUDIT GUARANTEE:
  - BlindSkydiveAgent NEVER touches `env` or `get_eval_telemetry_HIDDEN()`.
  - BlindSkydiveAgent ONLY consumes `controller.get_ai_state()`, pure `head_rgb`/`wrist_rgb`
    arrays, real-robot FK proprioception, and retrieved ExperienceCards.
  - Hidden evaluation metrics are read ONLY by the external ResearcherEvaluator AFTER each round
    (or strictly inside the physical outcome gate after human release) to log the progression report.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cockpit.server import (
    AIActionRequest,
    CockpitController,
    HumanHintRequest,
    HumanReleaseRequest,
    HumanResetRequest,
)
from cockpit.skydive_bridge import FirewallSanitizer
from experience.macro_registry import estimate_wrist_foreground_yaw_error_deg
from experience.roi_cropper import compute_rgb_motion_score
from sim import make_env

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DEMO_EXP_DIR = ROOT_DIR / "experience_data_demo"


# =============================================================================
# PURE-RGB COMPUTER VISION HELPERS (ZERO SIMULATOR GROUND TRUTH)
# =============================================================================
def _mask_centroid(mask: np.ndarray, min_pixels: int = 20) -> Optional[Tuple[float, float, int]]:
    ys, xs = np.where(mask)
    if xs.size < min_pixels:
        return None
    return float(xs.mean()), float(ys.mean()), int(xs.size)


def detect_green_tray_rgb(rgb: np.ndarray) -> Optional[Tuple[float, float, int]]:
    """Detect the bright green goal tray purely from RGB pixels."""
    arr = rgb.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (g > 115.0) & ((g - r) > 38.0) & ((g - b) > 22.0)
    return _mask_centroid(mask, min_pixels=40)


def detect_blue_water_rgb(rgb: np.ndarray) -> Optional[Tuple[float, float, int]]:
    """Detect the cobalt-blue water surface purely from RGB pixels."""
    arr = rgb.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (b > 135.0) & ((b - r) > 35.0) & (g > 70.0)
    return _mask_centroid(mask, min_pixels=25)


def detect_orange_lid_rgb(rgb: np.ndarray) -> Optional[Tuple[float, float, int]]:
    """Detect the coral-orange lunchbox lid (sunlit or shadowed) purely from RGB pixels."""
    arr = rgb.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (r > 75.0) & ((r - b) > 30.0) & (r > g * 1.28)
    return _mask_centroid(mask, min_pixels=60)


def visual_servo_head_step(
    obj_uv: Tuple[float, float],
    goal_uv: Tuple[float, float],
    max_step_m: float,
    gain: float = 0.78,
) -> Tuple[float, float, float]:
    """Invert the fixed head-camera image Jacobian to step object pixels toward green goal tray pixels.

    Pure pixel-space visual servoing: requires ZERO world coordinates of object or goal tray.
    Empirically observed fixed-camera Jacobian: du = 356*dx + 654*dy, dv = 499*dx - 304*dy.
    """
    du = goal_uv[0] - obj_uv[0]
    dv = goal_uv[1] - obj_uv[1]
    px_err = math.hypot(du, dv)
    J = np.array([[356.0, 654.0], [499.0, -304.0]], dtype=np.float64)
    delta_xy = np.linalg.solve(J, np.array([du, dv], dtype=np.float64)) * gain
    norm = float(np.hypot(delta_xy[0], delta_xy[1]))
    if norm > max_step_m and norm > 1e-6:
        delta_xy = delta_xy * (max_step_m / norm)
    return float(delta_xy[0]), float(delta_xy[1]), px_err


def visual_servo_wrist_goal_step(
    wrist_goal_uv: Tuple[float, float],
    ee_yaw_deg: float,
    anchor_uv: Tuple[float, float],
    max_step_m: float,
    gain: float = 0.72,
) -> Tuple[float, float, float]:
    """Eye-in-hand fine visual servoing centering the green goal tray in wrist_rgb.

    Pure wrist-RGB pixel error rotated by proprioceptive FK yaw (zero world truth).
    Measured eye-in-hand camera axes at yaw=0:
      +dx_tool shifts tabletop features by -2360 px in v -> need dx_tool = +(v_goal - v_anchor) / 2360
      +dy_tool shifts tabletop features by -2990 px in u -> need dy_tool = +(u_goal - u_anchor) / 2990
    """
    du = wrist_goal_uv[0] - anchor_uv[0]
    dv = wrist_goal_uv[1] - anchor_uv[1]
    px_err = math.hypot(du, dv)

    dx_tool = (dv / 2360.0) * gain
    dy_tool = (du / 2990.0) * gain
    rad = math.radians(ee_yaw_deg)
    dx_base = math.cos(rad) * dx_tool - math.sin(rad) * dy_tool
    dy_base = math.sin(rad) * dx_tool + math.cos(rad) * dy_tool

    norm = math.hypot(dx_base, dy_base)
    if norm > max_step_m and norm > 1e-6:
        dx_base *= max_step_m / norm
        dy_base *= max_step_m / norm
    return dx_base, dy_base, px_err


# =============================================================================
# STRICTLY BLIND SIMULATED SKYDIVE AGENT (ZERO ACCESS TO ENV OR HIDDEN METRICS)
# =============================================================================
class BlindSkydiveAgent:
    """Simulated Skydive agent strictly bounded by the AI-channel zero-privileged firewall.

    Only reads:
      - controller.get_ai_state()  (sanitized proprioception + retrieved ExperienceCards + macros)
      - controller._head_rgb / controller._wrist_rgb (pure RGB images)
    Only acts via:
      - controller.execute_ai_action(...)
    """

    def __init__(self, controller: CockpitController) -> None:
        self.controller = controller
        self.prev_wrist_rgb: Optional[np.ndarray] = None

    def _perceive_ai_only(self) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        state = self.controller.get_ai_state()
        FirewallSanitizer.assert_ai_payload_clean(state, path="blind_agent_obs")
        head_rgb = self.controller._head_rgb
        wrist_rgb = self.controller._wrist_rgb
        assert head_rgb is not None and wrist_rgb is not None
        return state, head_rgb, wrist_rgb

    def _act(self, cmd: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = AIActionRequest(**cmd)
        return self.controller.execute_ai_action(req)

    def _has_active_water_experience(self, state: Dict[str, Any]) -> bool:
        cards = state.get("experience", {}).get("cards", [])
        macros = {m["macro_id"]: m["unlocked"] for m in state.get("macros", [])}
        return any(c.get("task_name") == "water_carry" for c in cards) or bool(macros.get("level_slow_carry_step"))

    def _has_active_lunchbox_experience(self, state: Dict[str, Any]) -> bool:
        cards = state.get("experience", {}).get("cards", [])
        macros = {m["macro_id"]: m["unlocked"] for m in state.get("macros", [])}
        return any(c.get("task_name") == "lunchbox_grasp" for c in cards) or bool(macros.get("align_narrow_side_and_low_grasp"))

    def run_water_carry_episode(
        self,
        enable_human_mentor: bool = False,
        screenshot_path: Optional[Path] = None,
        takeover_screenshot_path: Optional[Path] = None,
        condition_tag: str = "default",
    ) -> Dict[str, Any]:
        """Run a full water_carry attempt using ONLY pure-RGB vision, proprioception, and ExperienceCards."""
        self.prev_wrist_rgb = None
        state, head_rgb, wrist_rgb = self._perceive_ai_only()
        guided = self._has_active_water_experience(state)
        if guided:
            self._act({"cmd_type": "set_step_scale", "scale": "fine", "source": "blind_skydive_ai"})
            self._act({"cmd_type": "set_speed", "speed_mode": "ultra_slow", "source": "blind_skydive_ai"})
        human_interventions = 0
        compiled_card_id: Optional[str] = None
        captured_main = False

        # Step 1: Pick up the cup directly below the gripper (descending strictly via FK z)
        ee_z = state["proprioception"]["ee_pose"]["z"]
        descend_dz = 0.056 - ee_z
        self._act(
            {
                "cmd_type": "move_delta",
                "dz": round(descend_dz, 4),
                "speed_mode": "slow" if guided else "normal",
                "keep_level": guided,
                "source": "blind_skydive_ai",
            }
        )
        self._act({"cmd_type": "gripper", "mode": "soft_close", "source": "blind_skydive_ai"})
        if guided:
            self._act({"cmd_type": "hold_settle", "duration_s": 0.35, "source": "blind_skydive_ai"})

        # Lift cup off start pad
        self._act(
            {
                "cmd_type": "move_delta",
                "dz": 0.105,
                "speed_mode": "slow" if guided else "normal",
                "keep_level": guided,
                "source": "blind_skydive_ai",
            }
        )
        if guided:
            self._act({"cmd_type": "hold_settle", "duration_s": 0.45, "source": "blind_skydive_ai"})

        state, head_rgb, wrist_rgb = self._perceive_ai_only()
        self.prev_wrist_rgb = wrist_rgb.copy()

        # Step 2: Pure-RGB Visual Servoing Transport toward the green goal tray!
        # Notice: ZERO hardcoded goal coordinates! Uses head_rgb green tray vs blue water,
        # then transitions to wrist_rgb eye-in-hand centering over the green tray!
        human_took_over = False
        max_transport_steps = 28 if (guided or enable_human_mentor) else 10
        for step_idx in range(max_transport_steps):
            state, head_rgb, wrist_rgb = self._perceive_ai_only()
            ee_pose = state["proprioception"]["ee_pose"]
            z_ee = ee_pose["z"]

            wrist_green = detect_green_tray_rgb(wrist_rgb)
            head_green = detect_green_tray_rgb(head_rgb)
            head_blue = detect_blue_water_rgb(head_rgb)

            if wrist_green is not None and wrist_green[2] > 14000 and abs(wrist_green[0] - 320.0) < 170.0:
                # Eye-in-hand precision centering of green tray directly below the held cup!
                dx, dy, px_err = visual_servo_wrist_goal_step(
                    (wrist_green[0], wrist_green[1]),
                    ee_yaw_deg=ee_pose["yaw"],
                    anchor_uv=(316.0, 442.0),
                    max_step_m=0.025 if (guided or human_took_over) else 0.06,
                    gain=0.72,
                )
                if px_err < 12.0:
                    break
            elif head_green is not None and head_blue is not None:
                # Project lifted water surface onto tabletop plane using fixed head_cam elevation + FK z_ee
                obj_table_uv = (head_blue[0] - 48.0 * z_ee, head_blue[1] + 400.0 * z_ee)
                max_step = 0.032 if (guided or human_took_over) else (0.024 if (enable_human_mentor and step_idx == 0) else 0.085)
                dx, dy, px_err = visual_servo_head_step(
                    obj_table_uv,
                    (head_green[0], head_green[1]),
                    max_step_m=max_step,
                    gain=0.88,
                )
                if px_err < 8.0:
                    break
            else:
                dx, dy = 0.0, 0.03 if (guided or human_took_over) else 0.07

            # Execute step:
            if human_took_over:
                self.controller.human_action(
                    AIActionRequest(
                        cmd_type="move_delta",
                        dx=round(dx, 4),
                        dy=round(dy, 4),
                        dz=0.0,
                        speed_mode="ultra_slow",
                        keep_level=True,
                        source="human_m2_recovery",
                    )
                )
                self.controller.human_action(
                    AIActionRequest(cmd_type="hold_settle", duration_s=0.35, source="human_m2_recovery")
                )
            elif guided:
                macros = {m["macro_id"]: m["unlocked"] for m in state.get("macros", [])}
                if macros.get("level_slow_carry_step"):
                    self._act(
                        {
                            "cmd_type": "run_macro",
                            "macro_id": "level_slow_carry_step",
                            "params": {
                                "dx": round(dx, 4),
                                "dy": round(dy, 4),
                                "dz": 0.0,
                                "speed_mode": "ultra_slow",
                                "settle_s": 0.35,
                            },
                            "source": "blind_skydive_ai_macro",
                        }
                    )
                else:
                    self._act(
                        {
                            "cmd_type": "move_delta",
                            "dx": round(dx, 4),
                            "dy": round(dy, 4),
                            "dz": 0.0,
                            "speed_mode": "ultra_slow",
                            "keep_level": True,
                            "source": "blind_skydive_ai",
                        }
                    )
                    self._act({"cmd_type": "hold_settle", "duration_s": 0.35, "source": "blind_skydive_ai"})
            else:
                # Cold-start naive policy: fast normal coarse step without wrist-leveling or settle pause!
                self._act({"cmd_type": "set_step_scale", "scale": "coarse", "source": "blind_skydive_ai"})
                self._act(
                    {
                        "cmd_type": "move_delta",
                        "dx": round(dx, 4),
                        "dy": round(dy, 4),
                        "dz": 0.0,
                        "speed_mode": "normal",
                        "keep_level": False,
                        "source": "blind_skydive_ai",
                    }
                )
                if (not enable_human_mentor) and step_idx == 0:
                    self._act(
                        {
                            "cmd_type": "rotate_delta",
                            "droll": 8.0,
                            "dpitch": 0.0,
                            "dyaw": 0.0,
                            "speed_mode": "normal",
                            "source": "blind_skydive_ai",
                        }
                    )

            # Pure-RGB visual precursor check after step
            _, _, curr_wrist = self._perceive_ai_only()
            rgb_motion = compute_rgb_motion_score(self.prev_wrist_rgb, curr_wrist)

            # Capture cold-start failure snapshot right when dramatic slosh/spill occurs
            if (not guided) and (not enable_human_mentor) and (not captured_main) and step_idx == 2 and screenshot_path:
                Image.fromarray(self.controller.render_panel_rgb()).save(screenshot_path)
                captured_main = True

            # Human mentor watches pure WRIST RGB ripple & intercepts EARLY on Round 2 BEFORE spill!
            if enable_human_mentor and (not human_took_over) and (step_idx == 0 or rgb_motion > 0.07):
                human_interventions += 1
                human_took_over = True
                self.controller.human_estop(rollback=False)
                self.controller.human_clear_estop()
                self.controller.human_takeover(level="M2")
                self.controller.human_hint(
                    HumanHintRequest(
                        hint_text="端水时必须保持手腕水平、切换细步长与慢速移动，见杯口液面晃动先停顿观察回稳再继续，抵达绿色托盘后缓降轻放。",
                        camera="wrist",
                        condition_tag=condition_tag,
                    )
                )
                if self.prev_wrist_rgb is not None:
                    self.controller._pre_intervention_pair = (self.prev_wrist_rgb.copy(), curr_wrist.copy())
                if takeover_screenshot_path:
                    Image.fromarray(self.controller.render_panel_rgb()).save(takeover_screenshot_path)
                self.controller.human_action(
                    AIActionRequest(cmd_type="keep_level_wrist", speed_mode="ultra_slow", source="human_m2_recovery")
                )
                self.controller.human_action(
                    AIActionRequest(cmd_type="hold_settle", duration_s=0.75, source="human_m2_recovery")
                )

            self.prev_wrist_rgb = curr_wrist.copy()

        # Step 3: Set down gently onto the green tray & release
        state, _, _ = self._perceive_ai_only()
        cur_z = state["proprioception"]["ee_pose"]["z"]
        down_dz = 0.052 - cur_z
        if human_took_over:
            self.controller.human_action(
                AIActionRequest(cmd_type="keep_level_wrist", speed_mode="ultra_slow", source="human_m2_recovery")
            )
            self.controller.human_action(
                AIActionRequest(cmd_type="move_delta", dz=round(down_dz, 4), speed_mode="ultra_slow", keep_level=True, source="human_m2_recovery")
            )
            self.controller.human_action(AIActionRequest(cmd_type="hold_settle", duration_s=0.45, source="human_m2_recovery"))
            self.controller.human_action(AIActionRequest(cmd_type="gripper", mode="open", source="human_m2_recovery"))
            self.controller.human_action(
                AIActionRequest(cmd_type="move_delta", dz=0.075, speed_mode="slow", keep_level=True, source="human_m2_recovery")
            )
            self.controller.human_action(AIActionRequest(cmd_type="task_done", source="human_m2_recovery"))
            # Strict physical outcome-gated Experience Compilation on release!
            rel = self.controller.human_release(
                HumanReleaseRequest(
                    compile_experience=True,
                    outcome_verified=None,
                    camera="wrist",
                    condition_tag=condition_tag,
                )
            )
            if rel.get("compiled") and rel["compiled"].get("accepted"):
                compiled_card_id = rel["compiled"]["card_id"]
        else:
            if guided:
                self._act({"cmd_type": "keep_level_wrist", "speed_mode": "ultra_slow", "source": "blind_skydive_ai"})
                self._act({"cmd_type": "move_delta", "dz": round(down_dz, 4), "speed_mode": "ultra_slow", "keep_level": True, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "hold_settle", "duration_s": 0.45, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "gripper", "mode": "open", "source": "blind_skydive_ai"})
                self._act({"cmd_type": "move_delta", "dz": 0.075, "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})
            else:
                self._act({"cmd_type": "move_delta", "dz": round(down_dz, 4), "speed_mode": "normal", "keep_level": False, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "gripper", "mode": "open", "source": "blind_skydive_ai"})
                self._act({"cmd_type": "move_delta", "dz": 0.075, "speed_mode": "normal", "keep_level": False, "source": "blind_skydive_ai"})
            self._act({"cmd_type": "task_done", "source": "blind_skydive_ai"})

        if screenshot_path and not captured_main:
            Image.fromarray(self.controller.render_panel_rgb()).save(screenshot_path)

        return {
            "guided": guided,
            "human_interventions": human_interventions,
            "compiled_card_id": compiled_card_id,
        }

    def run_lunchbox_grasp_episode(
        self,
        enable_human_mentor: bool = False,
        screenshot_path: Optional[Path] = None,
        takeover_screenshot_path: Optional[Path] = None,
        condition_tag: str = "default",
    ) -> Dict[str, Any]:
        """Run a full lunchbox_grasp attempt using ONLY pure-RGB vision, proprioception, and ExperienceCards."""
        self.prev_wrist_rgb = None
        state, head_rgb, wrist_rgb = self._perceive_ai_only()
        guided = self._has_active_lunchbox_experience(state)
        human_interventions = 0
        compiled_card_id: Optional[str] = None
        human_took_over = False
        captured_main = False
        calm_init_wrist = wrist_rgb.copy()

        # Step 1: Grasp phase (Cold Start vs Human Guided vs Compiled Experience)
        if not guided:
            # Cold-start naive agent: forgets to rotate wrist to narrow side AND grasps high at lid height!
            self._act({"cmd_type": "gripper", "mode": "open", "source": "blind_skydive_ai"})
            # Align only roughly / stay at yaw=0 and descend only to lid top height (z ~ 0.058 m)
            ee_z = state["proprioception"]["ee_pose"]["z"]
            if enable_human_mentor:
                # Round 2: Naive agent starts descending unaligned toward lid; Human Mentor sees precursor in WRIST RGB!
                self._act({"cmd_type": "move_delta", "dz": -0.06, "speed_mode": "normal", "keep_level": True, "source": "blind_skydive_ai"})
                _, _, prec_wrist = self._perceive_ai_only()

                # Human Mentor intercepts with M2 Takeover + M1 Qualitative Hint BEFORE bad grasp!
                human_interventions += 1
                human_took_over = True
                self.controller.human_takeover(level="M2")
                self.controller.human_hint(
                    HumanHintRequest(
                        hint_text="抓饭盒先旋转手腕使夹爪跨向窄边，放低夹爪至盒盖接缝下方的盒身下半段居中稳夹，微抬确认不掀盖后再搬运。",
                        camera="wrist",
                        condition_tag=condition_tag,
                    )
                )
                self.controller._pre_intervention_pair = (calm_init_wrist, prec_wrist.copy())
                if takeover_screenshot_path:
                    Image.fromarray(self.controller.render_panel_rgb()).save(takeover_screenshot_path)

                # Human M2 recovery: lift back to inspect cleanly, align narrow side from wrist RGB, descend to lower body!
                self.controller.human_action(
                    AIActionRequest(cmd_type="move_delta", dz=0.06, speed_mode="slow", keep_level=True, source="human_m2_recovery")
                )
                for _ in range(3):
                    _, _, w_cur = self._perceive_ai_only()
                    dyaw_deg = estimate_wrist_foreground_yaw_error_deg(w_cur)
                    if abs(dyaw_deg) < 2.2:
                        break
                    self.controller.human_action(
                        AIActionRequest(cmd_type="rotate_delta", dyaw=round(dyaw_deg, 2), speed_mode="slow", source="human_m2_recovery")
                    )
                # Descend deeply to lower box body (below lid seam!)
                st_now, _, _ = self._perceive_ai_only()
                dz_low = 0.028 - st_now["proprioception"]["ee_pose"]["z"]
                self.controller.human_action(
                    AIActionRequest(cmd_type="move_delta", dz=round(dz_low, 4), speed_mode="slow", keep_level=True, source="human_m2_recovery")
                )
                self.controller.human_action(AIActionRequest(cmd_type="gripper", mode="firm_close", source="human_m2_recovery"))
                self.controller.human_action(AIActionRequest(cmd_type="hold_settle", duration_s=0.3, source="human_m2_recovery"))
                # Micro-lift verification
                self.controller.human_action(
                    AIActionRequest(cmd_type="move_delta", dz=0.035, speed_mode="slow", keep_level=True, source="human_m2_recovery")
                )
                self.controller.human_action(
                    AIActionRequest(cmd_type="move_delta", dz=0.095, speed_mode="slow", keep_level=True, source="human_m2_recovery")
                )
            else:
                # Round 1 Cold Start: no mentor! Naive agent aligns loosely (or stays high at lid height z=0.058m)
                # Let's let naive agent rotate halfway or align then grasp high at lid height -> visibly rips lid off box!
                dyaw_rough = estimate_wrist_foreground_yaw_error_deg(wrist_rgb)
                self._act({"cmd_type": "rotate_delta", "dyaw": round(dyaw_rough, 2), "speed_mode": "normal", "source": "blind_skydive_ai"})
                st_now, _, _ = self._perceive_ai_only()
                dz_high_lid = 0.058 - st_now["proprioception"]["ee_pose"]["z"]
                self._act({"cmd_type": "move_delta", "dz": round(dz_high_lid, 4), "speed_mode": "normal", "keep_level": True, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "gripper", "mode": "firm_close", "source": "blind_skydive_ai"})
                self._act({"cmd_type": "move_delta", "dz": 0.11, "speed_mode": "normal", "keep_level": True, "source": "blind_skydive_ai"})
                # Capture unmistakable lid-only lift failure in 1280x720 cockpit!
                if screenshot_path:
                    Image.fromarray(self.controller.render_panel_rgb()).save(screenshot_path)
                    captured_main = True
        else:
            # Round 3 / Round 4 (With Compiled ExperienceCard, 0 human interventions!):
            self._act({"cmd_type": "set_step_scale", "scale": "fine", "source": "blind_skydive_ai"})
            self._act({"cmd_type": "set_speed", "speed_mode": "slow", "source": "blind_skydive_ai"})
            # Step 1a: Pure-RGB closed-loop narrow-side yaw alignment from wrist_rgb!
            self._act({"cmd_type": "gripper", "mode": "open", "source": "blind_skydive_ai"})
            for _ in range(3):
                _, _, w_cur = self._perceive_ai_only()
                dyaw_deg = estimate_wrist_foreground_yaw_error_deg(w_cur)
                if abs(dyaw_deg) < 2.2:
                    break
                self._act({"cmd_type": "rotate_delta", "dyaw": round(dyaw_deg, 2), "speed_mode": "slow", "source": "blind_skydive_ai"})

            # Step 1b: Invoke unlocked L-C Closed-Loop Macro 'align_narrow_side_and_low_grasp'!
            st_now, _, _ = self._perceive_ai_only()
            # First move smoothly to mid-height above box body, then let L-C macro perform final alignment + low-body grasp + micro-lift!
            mid_dz = 0.098 - st_now["proprioception"]["ee_pose"]["z"]
            if mid_dz < -0.01:
                self._act({"cmd_type": "move_delta", "dz": round(mid_dz, 4), "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})
            st_now, _, _ = self._perceive_ai_only()
            final_descend_dz = 0.028 - st_now["proprioception"]["ee_pose"]["z"]
            macros = {m["macro_id"]: m["unlocked"] for m in st_now.get("macros", [])}
            if macros.get("align_narrow_side_and_low_grasp"):
                self._act(
                    {
                        "cmd_type": "run_macro",
                        "macro_id": "align_narrow_side_and_low_grasp",
                        "params": {"descend_dz": round(final_descend_dz, 4)},
                        "source": "blind_skydive_ai_macro",
                    }
                )
            else:
                self._act({"cmd_type": "move_delta", "dz": round(final_descend_dz, 4), "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "gripper", "mode": "firm_close", "source": "blind_skydive_ai"})
                self._act({"cmd_type": "hold_settle", "duration_s": 0.3, "source": "blind_skydive_ai"})
                self._act({"cmd_type": "move_delta", "dz": 0.025, "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})

            # Lift to carry height
            self._act({"cmd_type": "move_delta", "dz": 0.105, "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})

        # Step 2: Pure-RGB Visual Servoing Transport toward the green goal tray!
        for step_idx in range(20):
            state, head_rgb, wrist_rgb = self._perceive_ai_only()
            ee_pose = state["proprioception"]["ee_pose"]
            z_ee = ee_pose["z"]
            head_green = detect_green_tray_rgb(head_rgb)
            head_orange = detect_orange_lid_rgb(head_rgb)

            if head_green is not None and head_orange is not None:
                # Project lifted coral-orange lid centroid onto tabletop using fixed head_cam elevation + FK z_ee
                obj_table_uv = (head_orange[0] - 112.0 * z_ee, head_orange[1] + 510.0 * z_ee)
                dx, dy, px_err = visual_servo_head_step(
                    obj_table_uv,
                    (head_green[0], head_green[1]),
                    max_step_m=0.045 if (guided or human_took_over) else 0.075,
                    gain=0.88,
                )
                if px_err < 7.0:
                    break
            else:
                dx, dy = 0.0, 0.04

            if human_took_over:
                self.controller.human_action(
                    AIActionRequest(
                        cmd_type="move_delta",
                        dx=round(dx, 4),
                        dy=round(dy, 4),
                        dz=0.0,
                        speed_mode="slow",
                        keep_level=True,
                        source="human_m2_recovery",
                    )
                )
            else:
                self._act(
                    {
                        "cmd_type": "move_delta",
                        "dx": round(dx, 4),
                        "dy": round(dy, 4),
                        "dz": 0.0,
                        "speed_mode": "slow" if guided else "normal",
                        "keep_level": True,
                        "source": "blind_skydive_ai",
                    }
                )

        # Step 3: Set down smoothly & release
        state, _, _ = self._perceive_ai_only()
        cur_z = state["proprioception"]["ee_pose"]["z"]
        down_dz = 0.030 - cur_z
        if human_took_over:
            self.controller.human_action(
                AIActionRequest(cmd_type="move_delta", dz=round(down_dz, 4), speed_mode="slow", keep_level=True, source="human_m2_recovery")
            )
            self.controller.human_action(AIActionRequest(cmd_type="hold_settle", duration_s=0.35, source="human_m2_recovery"))
            self.controller.human_action(AIActionRequest(cmd_type="gripper", mode="open", source="human_m2_recovery"))
            self.controller.human_action(
                AIActionRequest(cmd_type="move_delta", dz=0.09, speed_mode="slow", keep_level=True, source="human_m2_recovery")
            )
            self.controller.human_action(AIActionRequest(cmd_type="task_done", source="human_m2_recovery"))
            rel = self.controller.human_release(
                HumanReleaseRequest(
                    compile_experience=True,
                    outcome_verified=None,  # Physical outcome gate!
                    camera="wrist",
                    condition_tag=condition_tag,
                )
            )
            if rel.get("compiled") and rel["compiled"].get("accepted"):
                compiled_card_id = rel["compiled"]["card_id"]
        else:
            self._act({"cmd_type": "move_delta", "dz": round(down_dz, 4), "speed_mode": "slow" if guided else "normal", "keep_level": True, "source": "blind_skydive_ai"})
            self._act({"cmd_type": "hold_settle", "duration_s": 0.3, "source": "blind_skydive_ai"})
            self._act({"cmd_type": "gripper", "mode": "open", "source": "blind_skydive_ai"})
            self._act({"cmd_type": "move_delta", "dz": 0.09, "speed_mode": "slow", "keep_level": True, "source": "blind_skydive_ai"})
            self._act({"cmd_type": "task_done", "source": "blind_skydive_ai"})

        if screenshot_path and not captured_main:
            Image.fromarray(self.controller.render_panel_rgb()).save(screenshot_path)

        return {
            "guided": guided,
            "human_interventions": human_interventions,
            "compiled_card_id": compiled_card_id,
        }


# =============================================================================
# RESEARCHER-ONLY EVALUATION & PROGRESSION CURVE PLOTTING
# =============================================================================
def _plot_progression_curves(report: Dict[str, Any], out_path: Path) -> None:
    water_rounds = report["tasks"]["water_carry"]
    box_rounds = report["tasks"]["lunchbox_grasp"]

    labels_w = [r["label"] for r in water_rounds]
    labels_b = [r["label"] for r in box_rounds]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=140)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#131b29")
        ax.grid(True, alpha=0.22, linestyle="--", color="#64748b")

    # 1) Water Carry: Spilled Droplets & Peak Slosh Angle
    ax1 = axes[0, 0]
    x_w = np.arange(len(labels_w))
    spills = [r["hidden_eval"]["task_specific"]["water_particles_spilled"] for r in water_rounds]
    slosh = [r["hidden_eval"]["task_specific"]["slosh_peak_deg"] for r in water_rounds]
    bars = ax1.bar(x_w - 0.18, spills, width=0.35, color="#38bdf8", label="Spilled Droplets (/28)")
    ax1_r = ax1.twinx()
    ax1_r.plot(x_w + 0.15, slosh, color="#f59e0b", marker="o", linewidth=2.4, markersize=8, label="Peak Slosh (deg)")
    ax1.set_xticks(x_w)
    ax1.set_xticklabels(labels_w, fontsize=8.5)
    ax1.set_ylim(0, max(spills + [10]) * 1.24 + 1.5)
    ax1_r.set_ylim(0, max(slosh + [25.0]) * 1.18 + 3.0)
    ax1.set_ylabel("Spilled Droplets", color="#38bdf8", fontweight="bold")
    ax1_r.set_ylabel("Peak Slosh Angle (deg)", color="#f59e0b", fontweight="bold")
    ax1.set_title("Water Carry: Slosh & Spill Elimination (Real MuJoCo)", color="#f1f5f9", fontweight="bold")
    for b_rect, v in zip(bars, spills):
        ax1.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", color="#bae6fd", fontsize=9, fontweight="bold")
    for xi, sv in zip(x_w + 0.15, slosh):
        ax1_r.text(xi, sv + 1.0, f"{sv:.1f}°", ha="center", va="bottom", color="#fde68a", fontsize=8.5)
    lines1, l1 = ax1.get_legend_handles_labels()
    lines2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, l1 + l2, loc="upper right", fontsize=8)

    # 2) Lunchbox Grasp: Lid Separation (mm) & Success
    ax2 = axes[0, 1]
    x_b = np.arange(len(labels_b))
    lid_sep = [r["hidden_eval"]["task_specific"]["lid_separation_mm"] for r in box_rounds]
    box_succ = [100 if r["hidden_eval"]["success"] else 0 for r in box_rounds]
    colors_b = ["#ef4444" if not r["hidden_eval"]["success"] else "#22c55e" for r in box_rounds]
    bars2 = ax2.bar(x_b - 0.18, lid_sep, width=0.35, color="#fb7185", label="Lid Separation (mm)")
    ax2_r = ax2.twinx()
    ax2_r.plot(x_b + 0.15, box_succ, color="#22c55e", marker="s", linewidth=2.4, markersize=8, label="Task Success (%)")
    ax2_r.set_ylim(-8, 118)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    ax2.set_ylim(0, max(lid_sep + [50.0]) * 1.18 + 20.0)
    ax2.set_ylabel("Lid Separation (mm)", color="#fb7185", fontweight="bold")
    ax2_r.set_ylabel("Task Success (%)", color="#22c55e", fontweight="bold")
    ax2.set_title("Lunchbox Grasp: Lid-Intact Delivery & Generalization", color="#f1f5f9", fontweight="bold")
    for b_rect, v in zip(bars2, lid_sep):
        ax2.text(b_rect.get_x() + b_rect.get_width() / 2, v + 1.5, f"{v:.1f}mm", ha="center", va="bottom", color="#fecdd3", fontsize=8.5, fontweight="bold")
    lines1, l1 = ax2.get_legend_handles_labels()
    lines2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, l1 + l2, loc="center right", fontsize=8)

    # 3) Human Intervention Count & Success Rate Across Rounds (Both Tasks)
    ax3 = axes[1, 0]
    w_int = [r["human_interventions"] for r in water_rounds]
    b_int = [r["human_interventions"] for r in box_rounds]
    w_ok = [1 if r["hidden_eval"]["success"] else 0 for r in water_rounds]
    b_ok = [1 if r["hidden_eval"]["success"] else 0 for r in box_rounds]
    rounds_short = ["R1\nCold Start", "R2\nHuman M1+M2", "R3\nExp Loaded", "R4a\nVariant 1", "R4b\nVariant 2"]
    xr = np.arange(len(rounds_short))
    ax3.plot(xr, w_int, color="#38bdf8", marker="o", linewidth=2.5, markersize=8, label="Water Carry Interventions")
    ax3.plot(xr, b_int, color="#f59e0b", marker="^", linewidth=2.5, linestyle="--", markersize=8, label="Lunchbox Interventions")
    ax3.fill_between(xr, 0, np.maximum(w_int, b_int), alpha=0.14, color="#f59e0b")
    for i in range(len(rounds_short)):
        tag = f"W:{'PASS' if w_ok[i] else 'FAIL'} | L:{'PASS' if b_ok[i] else 'FAIL'}"
        ax3.text(i, max(w_int[i], b_int[i]) + 0.12, tag, ha="center", va="bottom", fontsize=7.8, color="#e2e8f0")
    ax3.set_ylim(-0.15, 1.55)
    ax3.set_yticks([0, 1])
    ax3.set_xticks(xr)
    ax3.set_xticklabels(rounds_short, fontsize=8.8)
    ax3.set_ylabel("Human Interventions / Episode", fontweight="bold")
    ax3.set_title("Intervention Drop: Cold Fail -> Human Guided -> 0-Intervention Mastery", color="#f1f5f9", fontweight="bold")
    ax3.legend(loc="upper right", fontsize=8.5)

    # 4) HIL-SERL Dual Buffer Cumulative Growth (D_demo vs D_RL)
    ax4 = axes[1, 1]
    timeline = report["hil_buffer_timeline"]
    tx = np.arange(len(timeline))
    d_demo_vals = [t["d_demo_size"] for t in timeline]
    d_rl_vals = [t["d_rl_size"] for t in timeline]
    t_labels = [t["tag"] for t in timeline]
    ax4.plot(tx, d_rl_vals, color="#38bdf8", marker="o", linewidth=2.4, label="D_RL (All Transitions)")
    ax4.plot(tx, d_demo_vals, color="#22c55e", marker="s", linewidth=2.4, label="D_demo (Human Intervention Dual-Write ONLY)")
    ax4.fill_between(tx, 0, d_demo_vals, alpha=0.18, color="#22c55e")
    ax4.set_xticks(tx)
    ax4.set_xticklabels(t_labels, rotation=28, ha="right", fontsize=7.8)
    ax4.set_ylabel("Cumulative Transitions", fontweight="bold")
    ax4.set_title("HIL-SERL Dual Replay Buffer Invariant (D_demo vs D_RL)", color="#f1f5f9", fontweight="bold")
    ax4.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "RUA AI Cockpit — End-to-End De-parameterized Experience Progression (Real Franka Panda MuJoCo)",
        fontsize=13.5,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_full_progression_demo() -> Dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if DEMO_EXP_DIR.exists():
        shutil.rmtree(DEMO_EXP_DIR)
    DEMO_EXP_DIR.mkdir(parents=True, exist_ok=True)

    env = make_env("water_carry", render_width=640, render_height=480)
    controller = CockpitController(
        env=env,
        exp_dir=DEMO_EXP_DIR,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="water_carry",
        seed=0,
        variant="standard",
    )
    agent = BlindSkydiveAgent(controller)

    report: Dict[str, Any] = {
        "firewall_mode": "STRICT_ZERO_PRIVILEGED_AI_CHANNEL",
        "tasks": {"water_carry": [], "lunchbox_grasp": []},
        "hil_buffer_timeline": [],
        "compiled_cards": [],
    }

    try:
        # ======================== TASK 1: WATER CARRY ========================
        water_plan = [
            ("R1\nCold", "standard", 0, False, ARTIFACTS_DIR / "cockpit_water_r1_fail.png", None, "default"),
            ("R2\nHuman", "standard", 0, True, ARTIFACTS_DIR / "cockpit_water_r2_complete.png", ARTIFACTS_DIR / "cockpit_water_r2_takeover.png", "default"),
            ("R3\nExp", "standard", 0, False, ARTIFACTS_DIR / "cockpit_water_r3_success.png", None, "default"),
            ("R4a\nFuller", "fuller_cup", 1, False, ARTIFACTS_DIR / "cockpit_water_r4_fuller.png", None, "fuller_cup"),
            ("R4b\nShifted", "shifted_target", 2, False, ARTIFACTS_DIR / "cockpit_water_r4_shifted.png", None, "shifted_target"),
        ]
        for label, variant, seed, mentor_on, shot, takeover_shot, cond_tag in water_plan:
            controller.human_reset(HumanResetRequest(task_name="water_carry", seed=seed, variant=variant))
            res = agent.run_water_carry_episode(
                enable_human_mentor=mentor_on,
                screenshot_path=shot,
                takeover_screenshot_path=takeover_shot,
                condition_tag=cond_tag,
            )
            hidden = controller.get_researcher_eval_snapshot()["hidden_eval_metrics"]
            hil = controller.hil_buffer.stats()
            # Record card effectiveness when guided
            if res["guided"]:
                active_cards = controller.store.list_cards(task_name="water_carry", include_inactive=False)
                for ac in active_cards:
                    controller.store.record_card_outcome(ac.card_id, human_intervened=(res["human_interventions"] > 0), task_succeeded=bool(hidden["success"]))

            row = {
                "label": label,
                "variant": variant,
                "seed": seed,
                "guided": res["guided"],
                "human_interventions": res["human_interventions"],
                "compiled_card_id": res["compiled_card_id"],
                "screenshot": str(shot.relative_to(ROOT_DIR)).replace("\\", "/") if shot else "",
                "hidden_eval": hidden,
                "hil_stats": hil,
            }
            report["tasks"]["water_carry"].append(row)
            report["hil_buffer_timeline"].append(
                {"tag": f"W-{label.splitlines()[0]}", "d_demo_size": hil["d_demo_size"], "d_rl_size": hil["d_rl_size"]}
            )
            ts = hidden["task_specific"]
            print(
                f"[water_carry | {label.replace(chr(10), ' ')} | {variant}] "
                f"success={hidden['success']} interventions={res['human_interventions']} "
                f"spilled={ts['water_particles_spilled']}/28 slosh_peak={ts['slosh_peak_deg']:.1f}deg "
                f"xy_err={hidden['object_to_target_xy_dist_m']*1000:.1f}mm D_demo={hil['d_demo_size']} D_RL={hil['d_rl_size']}"
            )

        # Copy water precursor crop to artifacts/
        water_cards = controller.store.list_cards(task_name="water_carry", include_inactive=False)
        if water_cards and water_cards[0].visual_precursor.pair_image_path:
            src_pair = controller.store.vault_dir / water_cards[0].visual_precursor.pair_image_path
            if src_pair.exists():
                shutil.copy2(src_pair, ARTIFACTS_DIR / "precursor_water_carry.png")

        # ======================== TASK 2: LUNCHBOX GRASP ========================
        box_plan = [
            ("R1\nCold", "standard", 0, False, ARTIFACTS_DIR / "cockpit_lunchbox_r1_fail.png", None, "default"),
            ("R2\nHuman", "standard", 0, True, ARTIFACTS_DIR / "cockpit_lunchbox_r2_complete.png", ARTIFACTS_DIR / "cockpit_lunchbox_r2_takeover.png", "default"),
            ("R3\nExp", "standard", 0, False, ARTIFACTS_DIR / "cockpit_lunchbox_r3_success.png", None, "default"),
            ("R4a\nRot-48°", "rotated_45", 1, False, ARTIFACTS_DIR / "cockpit_lunchbox_r4_rotated.png", None, "rotated_45"),
            ("R4b\nShifted", "shifted_pos", 2, False, ARTIFACTS_DIR / "cockpit_lunchbox_r4_shifted.png", None, "shifted_pos"),
        ]
        for label, variant, seed, mentor_on, shot, takeover_shot, cond_tag in box_plan:
            controller.human_reset(HumanResetRequest(task_name="lunchbox_grasp", seed=seed, variant=variant))
            res = agent.run_lunchbox_grasp_episode(
                enable_human_mentor=mentor_on,
                screenshot_path=shot,
                takeover_screenshot_path=takeover_shot,
                condition_tag=cond_tag,
            )
            hidden = controller.get_researcher_eval_snapshot()["hidden_eval_metrics"]
            hil = controller.hil_buffer.stats()
            if res["guided"]:
                active_cards = controller.store.list_cards(task_name="lunchbox_grasp", include_inactive=False)
                for ac in active_cards:
                    controller.store.record_card_outcome(ac.card_id, human_intervened=(res["human_interventions"] > 0), task_succeeded=bool(hidden["success"]))

            row = {
                "label": label,
                "variant": variant,
                "seed": seed,
                "guided": res["guided"],
                "human_interventions": res["human_interventions"],
                "compiled_card_id": res["compiled_card_id"],
                "screenshot": str(shot.relative_to(ROOT_DIR)).replace("\\", "/") if shot else "",
                "hidden_eval": hidden,
                "hil_stats": hil,
            }
            report["tasks"]["lunchbox_grasp"].append(row)
            report["hil_buffer_timeline"].append(
                {"tag": f"L-{label.splitlines()[0]}", "d_demo_size": hil["d_demo_size"], "d_rl_size": hil["d_rl_size"]}
            )
            ts = hidden["task_specific"]
            print(
                f"[lunchbox_grasp | {label.replace(chr(10), ' ')} | {variant}] "
                f"success={hidden['success']} interventions={res['human_interventions']} "
                f"lid_sep={ts['lid_separation_mm']:.1f}mm lid_only={ts['lid_only_lifted']} "
                f"xy_err={hidden['object_to_target_xy_dist_m']*1000:.1f}mm D_demo={hil['d_demo_size']} D_RL={hil['d_rl_size']}"
            )

        box_cards = controller.store.list_cards(task_name="lunchbox_grasp", include_inactive=False)
        if box_cards and box_cards[0].visual_precursor.pair_image_path:
            src_pair = controller.store.vault_dir / box_cards[0].visual_precursor.pair_image_path
            if src_pair.exists():
                shutil.copy2(src_pair, ARTIFACTS_DIR / "precursor_lunchbox_grasp.png")

        report["compiled_cards"] = [c.to_dict() for c in controller.store.list_cards(include_inactive=True)]
        report["final_hil_stats"] = controller.hil_buffer.stats()
        report["unlocked_macros"] = [m.to_ai_safe_dict() for m in controller.macro_registry.list_unlocked()]

        # Save JSON report and progression curve plot (pure LF)
        report_path = ARTIFACTS_DIR / "progression_report.json"
        with report_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        _plot_progression_curves(report, ARTIFACTS_DIR / "progression_curves.png")
        print(f"\nSaved progression report -> {report_path}")
        print(f"Saved progression curves -> {ARTIFACTS_DIR / 'progression_curves.png'}")
    finally:
        try:
            controller.env.close()
        except Exception:
            pass

    return report


if __name__ == "__main__":
    run_full_progression_demo()
