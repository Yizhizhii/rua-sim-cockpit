"""FastAPI + WebSocket/MJPEG + REST Server for the RUA AI Cockpit & 5-Level Human Mentor Console.

Aligned 100% with env_spec.json:
- STRICT ARCHITECTURAL SEPARATION:
  * /ai, /v1/ai/*, /ws/ai, /ws/ai/stream: Pure real-robot-equivalent channel (HEAD RGB, WRIST RGB,
    pure-RGB Watchpoint ROI, Reference Alert qualitative cards, FK proprioception, gripper load).
    Every payload is verified by FirewallSanitizer; ZERO privileged simulator truth can pass.
  * /mentor, /v1/human/*: 5-level Human Mentor console (M0..M4), Watchpoint ROI click/drag,
    Experience DAG tree, and HIL-SERL dual-write transition capture.
  * /eval, /v1/eval/metrics, /v1/eval/telemetry: Isolated researcher-only post-hoc eval panel.
- WGL THREAD AFFINITY: All env step/render calls execute under a dedicated single-thread executor
  or controller lock matching Windows MuJoCo WGL thread-affinity requirements.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cockpit.panel_renderer import encode_rgb_jpeg, render_ai_cockpit_panel
from cockpit.skydive_bridge import FirewallSanitizer, MotionLeaseManager, build_ai_prompt
from experience.compiler import ExperienceCompiler
from experience.hil_buffer import HILReplayBuffer
from experience.macro_registry import MacroRegistry
from experience.retriever import ExperienceRetriever
from experience.roi_cropper import crop_watchpoint_roi
from experience.schema import ExperienceContext, InterventionLevel
from experience.store import ExperienceStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AIActionRequest(BaseModel):
    """Accepts either 'cmd_type' (canonical env_spec.json) or 'type' (shorthand)."""

    cmd_type: Optional[str] = None
    type: Optional[str] = None
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    droll: float = 0.0
    dpitch: float = 0.0
    dyaw: float = 0.0
    frame: str = "base"
    scale: Optional[str] = None
    speed_mode: Optional[str] = None
    mode: Optional[str] = None
    width_mm: Optional[float] = None
    duration_s: Optional[float] = None
    duration_sec: Optional[float] = None
    keep_level: bool = False
    macro_id: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    expected_lease_id: Optional[int] = None
    source: str = "api_json"
    hotkey: Optional[str] = None

    def resolved_cmd_type(self) -> str:
        raw = (self.cmd_type or self.type or "").strip()
        aliases = {
            "wait_observe": "hold_settle",
            "cancel_stop": "stop",
        }
        return aliases.get(raw, raw)


class HumanModeRequest(BaseModel):
    level: InterventionLevel


class HumanHintRequest(BaseModel):
    hint_text: str
    camera: str = "wrist"
    condition_tag: str = "default"
    compile_now: bool = False
    outcome_verified: bool = True


class HumanTakeoverRequest(BaseModel):
    level: InterventionLevel = "M2"


class HumanReleaseRequest(BaseModel):
    compile_experience: bool = False
    hint_text: str = ""
    outcome_verified: Optional[bool] = None
    camera: str = "wrist"
    condition_tag: str = "default"


class HumanEStopRequest(BaseModel):
    rollback: bool = False


class HumanWatchpointRequest(BaseModel):
    camera: str = "wrist"
    norm_box: Optional[List[float]] = None
    region_preset: Optional[str] = None
    zoom: float = 2.8
    clear: bool = False


class HumanResetRequest(BaseModel):
    task_name: Optional[str] = None
    seed: int = 0
    variant: str = "standard"


class MockDummyEnv:
    """Offline env_spec.json-compliant mock environment for isolated cockpit unit tests."""

    def __init__(self, task_name: str = "water_carry") -> None:
        self.task_name = task_name
        self.seed = 0
        self.variant = "standard"
        self.episode_id = f"mock_{uuid.uuid4().hex[:6]}"
        self.step_count = 0
        self.sim_time_s = 0.0
        self.ee_pose = {"x": 0.45, "y": -0.18, "z": 0.24, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        self.gripper = {"width_mm": 64.0, "load_ratio": 0.22, "contact_detected": True, "mode": "soft_close"}
        self.phase = "READY"
        self.active_lease_id: Optional[str] = None
        self.last_receipt: Dict[str, Any] = {
            "action_id": "init",
            "lease_id": "0",
            "owner": "system",
            "cmd_type": "reset",
            "status": "OK",
            "duration_s": 0.0,
            "interrupted": False,
            "message": "READY",
        }
        self._success = False

    def reset(self, seed: int = 0, variant: str = "standard") -> Dict[str, Any]:
        self.seed = seed
        self.variant = variant
        self.episode_id = f"mock_{self.task_name}_{seed}"
        self.step_count = 0
        self.sim_time_s = 0.0
        self.ee_pose = {"x": 0.45, "y": -0.18, "z": 0.24, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        if self.task_name == "water_carry":
            self.gripper = {"width_mm": 62.0, "load_ratio": 0.25, "contact_detected": True, "mode": "soft_close"}
        else:
            self.gripper = {"width_mm": 80.0, "load_ratio": 0.04, "contact_detected": False, "mode": "open"}
        self.phase = "READY"
        self._success = False
        self.last_receipt = {
            "action_id": "reset",
            "lease_id": "0",
            "owner": "system",
            "cmd_type": "reset",
            "status": "OK",
            "duration_s": 0.0,
            "interrupted": False,
            "message": f"RESET:{self.task_name}",
        }
        return self.get_ai_observation()

    def _render_dummy_rgb(self, cam: str) -> np.ndarray:
        h, w = 480, 640
        img = np.full((h, w, 3), (32, 42, 56), dtype=np.uint8)
        img[260:, :, :] = (92, 98, 110)
        cx = int(np.clip(320 + (self.ee_pose["y"] * 420), 90, 550))
        cy = int(np.clip(270 - (self.ee_pose["z"] - 0.20) * 320, 90, 390))
        if self.task_name == "water_carry":
            img[cy - 55 : cy + 55, cx - 44 : cx + 44] = (210, 226, 240)
            img[cy - 24 : cy + 44, cx - 36 : cx + 36] = (14, 148, 245)
        else:
            img[cy - 34 : cy + 44, cx - 76 : cx + 76] = (242, 234, 214)
            img[cy - 48 : cy - 22, cx - 80 : cx + 80] = (235, 82, 46)
        if cam == "wrist":
            gap = int(np.clip(self.gripper["width_mm"] * 1.8, 28, 175))
            img[350:470, max(0, 320 - gap - 28) : max(4, 320 - gap)] = (60, 68, 82)
            img[350:470, min(w - 4, 320 + gap) : min(w, 320 + gap + 28)] = (60, 68, 82)
        return img

    def step_action(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        ctype = str(cmd.get("cmd_type") or cmd.get("type") or "")
        self.step_count += 1
        self.sim_time_s += 0.35
        owner = str(cmd.get("owner", "ai"))
        lease_id = str(cmd.get("lease_id", "0"))
        msg = f"OK {ctype}"

        if ctype == "move_delta":
            self.ee_pose["x"] = float(np.clip(self.ee_pose["x"] + float(cmd.get("dx", 0.0)), 0.22, 0.68))
            self.ee_pose["y"] = float(np.clip(self.ee_pose["y"] + float(cmd.get("dy", 0.0)), -0.36, 0.36))
            self.ee_pose["z"] = float(np.clip(self.ee_pose["z"] + float(cmd.get("dz", 0.0)), 0.015, 0.48))
            if cmd.get("keep_level"):
                self.ee_pose["roll"] = 0.0
                self.ee_pose["pitch"] = 0.0
            msg = f"move_delta ({cmd.get('speed_mode', 'normal')})"
        elif ctype == "rotate_delta":
            self.ee_pose["roll"] = float(np.clip(self.ee_pose["roll"] + float(cmd.get("droll", 0.0)), -35.0, 35.0))
            self.ee_pose["pitch"] = float(np.clip(self.ee_pose["pitch"] + float(cmd.get("dpitch", 0.0)), -35.0, 35.0))
            self.ee_pose["yaw"] = float(np.clip(self.ee_pose["yaw"] + float(cmd.get("dyaw", 0.0)), -180.0, 180.0))
        elif ctype == "keep_level_wrist":
            self.ee_pose["roll"] = 0.0
            self.ee_pose["pitch"] = 0.0
        elif ctype == "gripper":
            mode = str(cmd.get("mode", "open"))
            if mode == "open":
                self.gripper = {"width_mm": 80.0, "load_ratio": 0.04, "contact_detected": False, "mode": "open"}
            elif mode == "soft_close":
                self.gripper = {"width_mm": 54.0, "load_ratio": 0.34, "contact_detected": True, "mode": "soft_close"}
            elif mode == "firm_close":
                self.gripper = {"width_mm": 48.0, "load_ratio": 0.72, "contact_detected": True, "mode": "firm_close"}
            elif mode == "width_mm":
                wmm = float(np.clip(cmd.get("width_mm", 60.0), 0.0, 80.0))
                self.gripper = {"width_mm": wmm, "load_ratio": 0.3, "contact_detected": wmm < 66.0, "mode": "width_mm"}
        elif ctype in ("hold_settle", "wait_observe"):
            msg = f"settled {cmd.get('duration_s', 0.35)}s"
        elif ctype == "task_done":
            self._success = True
            self.phase = "DONE"
            msg = "task_done"
        elif ctype in ("stop", "cancel_stop"):
            self.phase = "ESTOP" if owner == "human_m4" else "READY"
            msg = "stopped"

        self.last_receipt = {
            "action_id": f"act_{self.step_count}",
            "lease_id": lease_id,
            "owner": owner,
            "cmd_type": ctype,
            "status": "OK",
            "duration_s": 0.35,
            "interrupted": False,
            "message": msg,
        }
        return self.get_ai_observation()

    def interrupt_motion(self, reason: str = "human_takeover", lease_id: Optional[str] = None) -> Dict[str, Any]:
        self.phase = "HUMAN_TAKEOVER" if "human" in reason else "ESTOP"
        self.last_receipt = {
            "action_id": f"int_{self.step_count}",
            "lease_id": str(lease_id or "0"),
            "owner": "human_m2",
            "cmd_type": "stop",
            "status": "INTERRUPTED_BY_HUMAN",
            "duration_s": 0.0,
            "interrupted": True,
            "message": reason,
        }
        return dict(self.last_receipt)

    def get_ai_observation(self) -> Dict[str, Any]:
        instr = (
            "Pick up the open cup of blue water from the dark start pad, carry it smoothly without spilling onto the green goal tray on the right, and set it down upright."
            if self.task_name == "water_carry"
            else "Grasp the rectangular lunchbox securely with its lid intact from the dark start pad, lift and carry it onto the green goal tray on the right, and set it down."
        )
        return {
            "task_name": self.task_name,
            "task_instruction": instr,
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "sim_time_s": round(self.sim_time_s, 3),
            "phase": self.phase,
            "head_rgb": self._render_dummy_rgb("head"),
            "wrist_rgb": self._render_dummy_rgb("wrist"),
            "ee_pose": dict(self.ee_pose),
            "joint_positions_rad": [0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, -0.7853],
            "gripper": dict(self.gripper),
            "active_lease_id": self.active_lease_id,
            "last_receipt": dict(self.last_receipt),
        }

    def get_eval_telemetry_HIDDEN(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "variant": self.variant,
            "seed": self.seed,
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "sim_time_s": round(self.sim_time_s, 3),
            "success": self._success,
            "failed": False,
            "failure_reasons": [],
            "object_pos_xyz": [0.45, self.ee_pose["y"], 0.05],
            "target_pos_xyz": [0.45, 0.20, 0.0],
            "ee_to_object_dist_m": 0.04,
            "object_to_target_xy_dist_m": round(abs(0.20 - self.ee_pose["y"]), 4),
            "peak_ee_speed_mps": 0.08,
            "peak_ee_accel_mps2": 0.25,
            "task_specific": {
                "slosh_angle_deg": 2.1,
                "slosh_peak_deg": 3.4,
                "water_particles_spilled": 0,
                "lid_separation_mm": 0.0,
                "lid_detached": False,
            },
        }

    def get_hidden_eval_metrics(self) -> Dict[str, Any]:
        return self.get_eval_telemetry_HIDDEN()

    def close(self) -> None:
        pass


class CockpitController:
    """Central runtime binding SimEnv, Experience Engine, HIL-SERL Dual Buffer, and Motion Lease."""

    def __init__(
        self,
        env: Any,
        exp_dir: str | Path,
        env_factory: Optional[Callable[[str], Any]] = None,
        task_name: str = "water_carry",
        seed: int = 0,
        variant: str = "standard",
        base_url: str = "http://127.0.0.1:8765",
    ) -> None:
        self._lock = threading.RLock()
        self.env = env
        self.env_factory = env_factory
        self.task_name = task_name
        self.seed = seed
        self.variant = variant
        self.base_url = base_url.rstrip("/")

        self.exp_dir = Path(exp_dir)
        self.store = ExperienceStore(self.exp_dir)
        self.retriever = ExperienceRetriever(self.store)
        self.macro_registry = MacroRegistry()
        self.macro_registry.sync_from_store(self.store)
        self.compiler = ExperienceCompiler(self.store, self.macro_registry)
        self.hil_buffer = HILReplayBuffer(self.exp_dir / "hil_buffer")
        self.lease = MotionLeaseManager(log_path=self.exp_dir / "session_events.jsonl")

        self._watchpoint_override: Optional[Dict[str, Any]] = None
        self._rgb_history: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=16)
        self._prev_wrist_rgb: Optional[np.ndarray] = None
        self._pre_intervention_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._last_safe_ee_pose: Optional[Dict[str, float]] = None
        self._active_demo_actions: List[str] = []
        self._last_human_demo_summary: List[str] = []

        self._sanitized_state: Dict[str, Any] = {}
        self._head_rgb: Optional[np.ndarray] = None
        self._wrist_rgb: Optional[np.ndarray] = None
        self._exp_context = ExperienceContext(task_name=self.task_name, sub_phase="READY")
        self._refresh_from_env(self.env.reset(seed=self.seed, variant=self.variant))

    def _call_env_hidden_metrics(self) -> Dict[str, Any]:
        """Researcher-only hidden telemetry getter — NEVER exposed to AI routes."""
        if hasattr(self.env, "get_eval_telemetry_HIDDEN"):
            return dict(self.env.get_eval_telemetry_HIDDEN())
        if hasattr(self.env, "get_hidden_eval_metrics"):
            return dict(self.env.get_hidden_eval_metrics())
        return {}

    def _refresh_from_env(self, raw_obs: Optional[Dict[str, Any]] = None) -> None:
        obs = raw_obs if raw_obs is not None else self.env.get_ai_observation()
        safe_state, head_rgb, wrist_rgb = FirewallSanitizer.sanitize_observation(obs, task_name_fallback=self.task_name)
        if self._wrist_rgb is not None:
            self._prev_wrist_rgb = self._wrist_rgb.copy()
        self._sanitized_state = safe_state
        self._head_rgb = head_rgb
        self._wrist_rgb = wrist_rgb
        if head_rgb is not None and wrist_rgb is not None:
            self._rgb_history.append((head_rgb.copy(), wrist_rgb.copy()))
        self.macro_registry.sync_from_store(self.store)
        self._exp_context = self.retriever.build_context(
            task_name=self.task_name,
            sub_phase=str(safe_state.get("phase", "")),
            head_rgb=self._head_rgb,
            wrist_rgb=self._wrist_rgb,
            active_human_hint=self.lease.snapshot().get("active_hint", ""),
            unlocked_macros=[m.to_ai_safe_dict() for m in self.macro_registry.list_unlocked()],
        )
        self._exp_context.recent_human_demo = list(
            self._active_demo_actions[-6:] if self._active_demo_actions else self._last_human_demo_summary[-6:]
        )

    def _get_normal_and_precursor_frames(self, camera: str) -> Tuple[np.ndarray, np.ndarray]:
        cam_idx = 0 if camera == "head" else 1
        if self._pre_intervention_pair is not None:
            return self._pre_intervention_pair
        if len(self._rgb_history) >= 2:
            normal = self._rgb_history[max(0, len(self._rgb_history) - 6)][cam_idx]
            precursor = self._rgb_history[-1][cam_idx]
            return normal, precursor
        fallback = self._head_rgb if camera == "head" else self._wrist_rgb
        if fallback is None:
            fallback = np.zeros((480, 640, 3), dtype=np.uint8)
        return fallback, fallback

    def _snapshot_pre_intervention_frames(self, camera: str = "wrist") -> None:
        cam_idx = 0 if camera == "head" else 1
        if len(self._rgb_history) >= 2:
            normal = self._rgb_history[max(0, len(self._rgb_history) - 6)][cam_idx].copy()
            precursor = self._rgb_history[-1][cam_idx].copy()
            self._pre_intervention_pair = (normal, precursor)

    def _active_watchpoint_spec(self) -> Dict[str, Any]:
        if self._watchpoint_override is not None:
            return dict(self._watchpoint_override)
        card = self._exp_context.primary_card
        if card is not None:
            return {
                "camera": card.watchpoint_roi.camera,
                "region_preset": card.watchpoint_roi.region_preset,
                "zoom": card.watchpoint_roi.zoom,
                "norm_box": card.watchpoint_roi.norm_box,
                "reason": card.watchpoint_roi.reason,
            }
        return {
            "camera": "wrist",
            "region_preset": "wrist_center",
            "zoom": 2.5,
            "norm_box": None,
            "reason": "Default eye-in-hand pure-RGB monitor",
        }

    def get_ai_state(self) -> Dict[str, Any]:
        with self._lock:
            lease_snap = self.lease.snapshot()
            wp = self._active_watchpoint_spec()
            payload = {
                "proprioception": dict(self._sanitized_state),
                "cockpit_status": {
                    "status_badge": lease_snap["status_badge"],
                    "lease_id": lease_snap["lease_id"],
                    "owner": lease_snap["owner"],
                    "step_scale": lease_snap["step_scale"],
                    "speed_mode": lease_snap["speed_mode"],
                },
                "watchpoint_roi": wp,
                "experience": self._exp_context.to_ai_safe_dict(),
                "macros": [m.to_ai_safe_dict() for m in self.macro_registry.list_macros()],
            }
            FirewallSanitizer.assert_ai_payload_clean(payload, path="get_ai_state")
            return payload

    def get_ai_prompt(self) -> Dict[str, Any]:
        with self._lock:
            return build_ai_prompt(
                sanitized_state=self._sanitized_state,
                lease_snapshot=self.lease.snapshot(),
                experience_context=self._exp_context,
                base_url=self.base_url,
            )

    def render_panel_rgb(self) -> np.ndarray:
        with self._lock:
            return render_ai_cockpit_panel(
                sanitized_state=self._sanitized_state,
                head_rgb=self._head_rgb,
                wrist_rgb=self._wrist_rgb,
                lease_snapshot=self.lease.snapshot(),
                experience_context=self._exp_context,
                watchpoint_roi_spec=self._active_watchpoint_spec(),
                vault_dir=self.store.vault_dir,
            )

    def get_camera_jpeg(self, cam: str) -> bytes:
        with self._lock:
            if cam == "head":
                img = self._head_rgb if self._head_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                return encode_rgb_jpeg(img)
            if cam == "wrist":
                img = self._wrist_rgb if self._wrist_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                return encode_rgb_jpeg(img)
            if cam == "roi":
                spec = self._active_watchpoint_spec()
                src = self._head_rgb if spec.get("camera") == "head" else self._wrist_rgb
                if src is None:
                    src = np.zeros((480, 640, 3), dtype=np.uint8)
                roi_rgb, _ = crop_watchpoint_roi(src, roi_spec=spec, output_size=(360, 270), annotate=True)
                return encode_rgb_jpeg(roi_rgb)
            raise KeyError(f"Unknown camera: {cam}")

    def _to_sim_cmd(self, raw_cmd: Dict[str, Any], owner_tag: str, lease_id: int) -> Dict[str, Any]:
        ctype = str(raw_cmd.get("cmd_type") or raw_cmd.get("type") or "")
        if ctype == "wait_observe":
            ctype = "hold_settle"
        elif ctype == "cancel_stop":
            ctype = "stop"

        lease_snap = self.lease.snapshot()
        spd = str(raw_cmd.get("speed_mode") or lease_snap["speed_mode"] or "normal")

        sim_cmd: Dict[str, Any] = {
            "cmd_type": ctype,
            "lease_id": str(lease_id),
            "owner": owner_tag,
        }
        if ctype == "move_delta":
            sim_cmd.update(
                {
                    "dx": float(raw_cmd.get("dx", 0.0)),
                    "dy": float(raw_cmd.get("dy", 0.0)),
                    "dz": float(raw_cmd.get("dz", 0.0)),
                    "frame": str(raw_cmd.get("frame", "base")),
                    "speed_mode": spd,
                    "keep_level": bool(raw_cmd.get("keep_level", False)),
                }
            )
        elif ctype == "rotate_delta":
            sim_cmd.update(
                {
                    "droll": float(raw_cmd.get("droll", 0.0)),
                    "dpitch": float(raw_cmd.get("dpitch", 0.0)),
                    "dyaw": float(raw_cmd.get("dyaw", 0.0)),
                    "speed_mode": spd,
                }
            )
        elif ctype == "keep_level_wrist":
            sim_cmd["speed_mode"] = spd
        elif ctype == "gripper":
            sim_cmd["mode"] = str(raw_cmd.get("mode", "open"))
            if raw_cmd.get("width_mm") is not None:
                sim_cmd["width_mm"] = float(raw_cmd["width_mm"])
        elif ctype == "hold_settle":
            dur = raw_cmd.get("duration_s", raw_cmd.get("duration_sec", 0.45))
            sim_cmd["duration_s"] = float(dur if dur is not None else 0.45)
        return sim_cmd

    @staticmethod
    def _qualitative_demo_label(cmd: Dict[str, Any]) -> str:
        """Convert a human action into a strictly de-parameterized qualitative step label."""
        ctype = str(cmd.get("cmd_type") or cmd.get("type") or "")
        if ctype == "set_step_scale":
            return f"Scale:{str(cmd.get('scale', 'medium')).title()}"
        if ctype == "set_speed":
            return f"Speed:{str(cmd.get('speed_mode', 'normal')).replace('_', '-').title()}"
        if ctype == "move_delta":
            parts: List[str] = []
            dx = float(cmd.get("dx", 0.0) or 0.0)
            dy = float(cmd.get("dy", 0.0) or 0.0)
            dz = float(cmd.get("dz", 0.0) or 0.0)
            if abs(dx) > 1e-6:
                parts.append("+X Fwd" if dx > 0 else "-X Back")
            if abs(dy) > 1e-6:
                parts.append("+Y Left" if dy > 0 else "-Y Right")
            if abs(dz) > 1e-6:
                parts.append("+Z Up" if dz > 0 else "-Z Down")
            return "Move(" + "/".join(parts or ["Hold"]) + ")"
        if ctype == "rotate_delta":
            parts = []
            dr = float(cmd.get("droll", 0.0) or 0.0)
            dp = float(cmd.get("dpitch", 0.0) or 0.0)
            dyaw = float(cmd.get("dyaw", 0.0) or 0.0)
            if abs(dp) > 1e-6:
                parts.append("Pitch+" if dp > 0 else "Pitch-")
            if abs(dr) > 1e-6:
                parts.append("Roll+" if dr > 0 else "Roll-")
            if abs(dyaw) > 1e-6:
                parts.append("Yaw+" if dyaw > 0 else "Yaw-")
            return "Rotate(" + "/".join(parts or ["Zero"]) + ")"
        if ctype == "gripper":
            return f"Gripper:{str(cmd.get('mode', 'open')).replace('_', '-').title()}"
        if ctype in ("wait_observe", "hold_settle"):
            return "Wait/Observe"
        if ctype == "keep_level_wrist":
            return "LevelWrist"
        if ctype == "run_macro":
            return f"Macro:{cmd.get('macro_id', '')}"
        if ctype == "task_done":
            return "TaskDone"
        return ctype or "Action"

    def _record_human_demo_label(self, cmd: Dict[str, Any]) -> None:
        lbl = self._qualitative_demo_label(cmd)
        if not self._active_demo_actions or self._active_demo_actions[-1] != lbl:
            self._active_demo_actions.append(lbl)
            if len(self._active_demo_actions) > 12:
                self._active_demo_actions = self._active_demo_actions[-12:]
        self._last_human_demo_summary = list(self._active_demo_actions)
        self._exp_context.recent_human_demo = list(self._last_human_demo_summary[-6:])

    def _execute_env_cmd(self, cmd: Dict[str, Any], is_human: bool, human_level: str) -> Dict[str, Any]:
        prev_safe = dict(self._sanitized_state)
        if isinstance(prev_safe.get("ee_pose"), dict):
            self._last_safe_ee_pose = dict(prev_safe["ee_pose"])

        if is_human:
            self._record_human_demo_label(cmd)

        ctype = str(cmd.get("cmd_type") or cmd.get("type") or "")
        if ctype == "set_step_scale":
            scale = self.lease.set_step_scale(str(cmd.get("scale", "medium")))
            self._sanitized_state["last_receipt"] = {"status": "OK", "cmd_type": "set_step_scale", "message": scale}
            return self.get_ai_state()

        if ctype == "set_speed":
            spd = self.lease.set_speed_mode(str(cmd.get("speed_mode", "normal")))
            self._sanitized_state["last_receipt"] = {"status": "OK", "cmd_type": "set_speed", "message": spd}
            return self.get_ai_state()

        if ctype == "run_macro":
            macro_id = str(cmd.get("macro_id", ""))
            obs_for_macro = dict(self._sanitized_state)
            obs_for_macro["wrist_rgb"] = self._wrist_rgb
            obs_for_macro["head_rgb"] = self._head_rgb
            sub_cmds = self.macro_registry.plan_macro_actions(
                macro_id=macro_id,
                ai_obs=obs_for_macro,
                prev_wrist_rgb=self._prev_wrist_rgb,
                params=cmd.get("params") or {},
            )
            start_lease_id = self.lease.snapshot()["lease_id"]
            for sc in sub_cmds:
                if not is_human:
                    cur_snap = self.lease.snapshot()
                    if cur_snap["estop_active"] or cur_snap["owner"] == "human" or cur_snap["lease_id"] != start_lease_id:
                        break
                self._execute_env_cmd(sc, is_human=is_human, human_level=human_level)
            return self.get_ai_state()

        lease_snap = self.lease.snapshot()
        owner_tag = f"human_{human_level.lower()}" if is_human else "ai"
        sim_cmd = self._to_sim_cmd(cmd, owner_tag=owner_tag, lease_id=lease_snap["lease_id"])
        raw_next = self.env.step_action(sim_cmd)
        self._refresh_from_env(raw_next)

        done_flag = sim_cmd["cmd_type"] == "task_done"
        self.hil_buffer.add_transition(
            obs_ai=prev_safe,
            action=sim_cmd,
            next_obs_ai=self._sanitized_state,
            reward=1.0 if done_flag else 0.0,
            done=done_flag,
            is_human_intervention=is_human,
            intervention_level=human_level,
            task_name=self.task_name,
        )
        return self.get_ai_state()

    def execute_ai_action(self, req: AIActionRequest) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            ctype = req.resolved_cmd_type()
            if ctype == "stop":
                self.lease.log_interaction("ai", "stop", {"source": req.source})
                raw_next = self.env.step_action({"cmd_type": "stop", "owner": "ai"})
                self._refresh_from_env(raw_next)
                return 200, {"accepted": True, "state": self.get_ai_state()}

            ok, lease_id, reason = self.lease.acquire_ai_lease(expected_lease_id=req.expected_lease_id)
            if not ok:
                self.lease.log_interaction("ai", "action_blocked", {"reason": reason, "cmd_type": ctype})
                return 409, {
                    "accepted": False,
                    "reason": reason,
                    "current_lease_id": lease_id,
                    "state": self.get_ai_state(),
                }
            try:
                cmd = req.model_dump(exclude_none=True)
                cmd["cmd_type"] = ctype
                self.lease.log_interaction(
                    "ai",
                    f"action:{ctype}",
                    {"source": req.source, "hotkey": req.hotkey, "lease_id": lease_id},
                )
                state = self._execute_env_cmd(cmd, is_human=False, human_level="M0")
                return 200, {"accepted": True, "lease_id": lease_id, "state": state}
            except PermissionError as exc:
                return 403, {"accepted": False, "reason": str(exc), "state": self.get_ai_state()}
            finally:
                self.lease.finish_ai_lease(lease_id)

    def human_set_mode(self, level: InterventionLevel) -> Dict[str, Any]:
        # Lock-free preemption BEFORE acquiring self._lock so in-flight AI step_action() interrupts within 20 ms
        snap = self.lease.set_human_mode(level)
        if level in ("M2", "M3"):
            owner = f"human_{level.lower()}"
            if hasattr(self.env, "interrupt_motion"):
                try:
                    self.env.interrupt_motion(reason=owner, lease_id=None, owner=owner, lock_owner=True)
                except TypeError:
                    self.env.interrupt_motion(reason=owner, lease_id=None)
            elif hasattr(self.env, "set_human_takeover"):
                self.env.set_human_takeover(True, owner=owner)
        elif level == "M4":
            if hasattr(self.env, "interrupt_motion"):
                try:
                    self.env.interrupt_motion(reason="human_m4_estop", lease_id=None, owner="human_m4", trigger_estop=True)
                except TypeError:
                    self.env.interrupt_motion(reason="human_m4_estop", lease_id=None)

        with self._lock:
            if level in ("M1", "M2", "M3", "M4"):
                self._snapshot_pre_intervention_frames("wrist")
            if level == "M4":
                raw = self.env.step_action({"cmd_type": "stop", "owner": "human_m4"})
                self._refresh_from_env(raw)
            elif level in ("M0", "M1") and hasattr(self.env, "set_human_takeover"):
                self.env.set_human_takeover(False, owner="human_m2")
                self._refresh_from_env(self.env.get_ai_observation())
            else:
                self._refresh_from_env(self.env.get_ai_observation())
            return {"lease": self.lease.snapshot(), "state": self.get_ai_state()}

    def human_hint(self, req: HumanHintRequest) -> Dict[str, Any]:
        with self._lock:
            self._snapshot_pre_intervention_frames(req.camera)
            snap = self.lease.set_human_hint(req.hint_text)
            compiled_info = None
            if req.compile_now:
                normal_rgb, precursor_rgb = self._get_normal_and_precursor_frames(req.camera)
                active_card = self._exp_context.primary_card
                res = self.compiler.compile_from_intervention(
                    task_name=self.task_name,
                    sub_phase=str(self._sanitized_state.get("phase", "execution")),
                    intervention_level="M1",
                    human_hint=req.hint_text,
                    normal_rgb=normal_rgb,
                    precursor_rgb=precursor_rgb,
                    outcome_verified=req.outcome_verified,
                    head_rgb=self._head_rgb,
                    wrist_rgb=self._wrist_rgb,
                    camera=req.camera if req.camera in ("head", "wrist") else "wrist",  # type: ignore[arg-type]
                    condition_tag=req.condition_tag,
                    active_card_id=active_card.card_id if active_card else None,
                    roi_focus_hint=self._watchpoint_override,
                    demo_actions=list(self._active_demo_actions or self._last_human_demo_summary),
                )
                compiled_info = {
                    "accepted": res.accepted,
                    "reason": res.reason,
                    "card_id": res.card.card_id if res.card else None,
                    "store_action": res.store_action,
                    "unlocked_macro_id": res.unlocked_macro_id,
                }
                self.lease.log_interaction("compiler", "M1_compile", compiled_info)
            self._refresh_from_env(self.env.get_ai_observation())
            return {"lease": snap, "compiled": compiled_info, "state": self.get_ai_state()}

    def human_takeover(self, level: InterventionLevel = "M2") -> Dict[str, Any]:
        # Preempt lease & signal SimEnv interrupt BEFORE acquiring self._lock so in-flight AI motion halts immediately!
        snap = self.lease.human_takeover(level=level)
        owner = f"human_{level.lower()}"
        if hasattr(self.env, "interrupt_motion"):
            try:
                self.env.interrupt_motion(reason=f"{owner}_takeover", lease_id=None, owner=owner, lock_owner=True)
            except TypeError:
                self.env.interrupt_motion(reason=f"{owner}_takeover", lease_id=None)
        elif hasattr(self.env, "set_human_takeover"):
            self.env.set_human_takeover(True, owner=owner)

        with self._lock:
            self._snapshot_pre_intervention_frames("wrist")
            self._active_demo_actions = []
            if hasattr(self.env, "set_human_takeover"):
                self.env.set_human_takeover(True, owner=owner)
            self._refresh_from_env(self.env.get_ai_observation())
            return {"lease": self.lease.snapshot(), "state": self.get_ai_state()}

    def human_action(self, req: AIActionRequest) -> Dict[str, Any]:
        with self._lock:
            snap = self.lease.snapshot()
            if snap["owner"] != "human":
                snap = self.lease.human_takeover(level="M2")
            ctype = req.resolved_cmd_type()
            cmd = req.model_dump(exclude_none=True)
            cmd["cmd_type"] = ctype
            level = snap["human_level"] if snap["human_level"] in ("M2", "M3") else "M2"
            self.lease.log_interaction("human", f"{level}_action:{ctype}", {"source": req.source})
            state = self._execute_env_cmd(cmd, is_human=True, human_level=level)
            return {"accepted": True, "lease": self.lease.snapshot(), "state": state}

    def human_release(self, req: HumanReleaseRequest) -> Dict[str, Any]:
        with self._lock:
            compiled_info = None
            if req.compile_experience:
                hint = req.hint_text.strip() or self.lease.snapshot().get("active_hint", "")
                if req.outcome_verified is None:
                    hidden = self._call_env_hidden_metrics()
                    verified = bool(hidden.get("success", True))
                else:
                    verified = bool(req.outcome_verified)
                normal_rgb, precursor_rgb = self._get_normal_and_precursor_frames(req.camera)
                active_card = self._exp_context.primary_card
                level = self.lease.snapshot().get("human_level", "M2")
                if level == "M0":
                    level = "M2"
                res = self.compiler.compile_from_intervention(
                    task_name=self.task_name,
                    sub_phase=str(self._sanitized_state.get("phase", "execution")),
                    intervention_level=level,  # type: ignore[arg-type]
                    human_hint=hint,
                    normal_rgb=normal_rgb,
                    precursor_rgb=precursor_rgb,
                    outcome_verified=verified,
                    head_rgb=self._head_rgb,
                    wrist_rgb=self._wrist_rgb,
                    camera=req.camera if req.camera in ("head", "wrist") else "wrist",  # type: ignore[arg-type]
                    condition_tag=req.condition_tag,
                    active_card_id=active_card.card_id if active_card else None,
                    roi_focus_hint=self._watchpoint_override,
                    demo_actions=list(self._active_demo_actions or self._last_human_demo_summary),
                )
                compiled_info = {
                    "accepted": res.accepted,
                    "reason": res.reason,
                    "card_id": res.card.card_id if res.card else None,
                    "store_action": res.store_action,
                    "unlocked_macro_id": res.unlocked_macro_id,
                }
                self.lease.log_interaction("compiler", f"{level}_release_compile", compiled_info)
            self._pre_intervention_pair = None
            if self._active_demo_actions:
                self._last_human_demo_summary = list(self._active_demo_actions)
            self._active_demo_actions = []
            snap = self.lease.human_release()
            if hasattr(self.env, "set_human_takeover"):
                self.env.set_human_takeover(False, owner="human_m2")
            self._refresh_from_env(self.env.get_ai_observation())
            return {"lease": snap, "compiled": compiled_info, "state": self.get_ai_state()}

    def human_estop(self, rollback: bool = False) -> Dict[str, Any]:
        # Lock-free E-STOP preemption BEFORE acquiring self._lock so in-flight AI motion stops within one control chunk!
        snap = self.lease.trigger_estop()
        if hasattr(self.env, "interrupt_motion"):
            try:
                self.env.interrupt_motion(reason="human_m4_estop", lease_id=None, owner="human_m4", trigger_estop=True)
            except TypeError:
                self.env.interrupt_motion(reason="human_m4_estop", lease_id=None)

        with self._lock:
            self._snapshot_pre_intervention_frames("wrist")
            raw = self.env.step_action({"cmd_type": "stop", "owner": "human_m4"})
            if rollback and self._last_safe_ee_pose is not None and isinstance(self._sanitized_state.get("ee_pose"), dict):
                if hasattr(self.env, "clear_estop"):
                    self.env.clear_estop(owner="human_m4")
                cur_ee = self._sanitized_state["ee_pose"]
                dx = float(np.clip(self._last_safe_ee_pose["x"] - cur_ee["x"], -0.04, 0.04))
                dy = float(np.clip(self._last_safe_ee_pose["y"] - cur_ee["y"], -0.04, 0.04))
                dz = float(np.clip(self._last_safe_ee_pose["z"] - cur_ee["z"], -0.04, 0.04))
                raw = self.env.step_action(
                    {
                        "cmd_type": "move_delta",
                        "dx": dx,
                        "dy": dy,
                        "dz": dz,
                        "frame": "base",
                        "speed_mode": "ultra_slow",
                        "keep_level": True,
                        "owner": "human_m4",
                    }
                )
                if hasattr(self.env, "interrupt_motion"):
                    try:
                        self.env.interrupt_motion(reason="human_m4_estop_post_rollback", lease_id=str(snap["lease_id"]), owner="human_m4", trigger_estop=True)
                    except TypeError:
                        pass
            self._refresh_from_env(raw)
            return {"lease": self.lease.snapshot(), "state": self.get_ai_state()}

    def human_clear_estop(self) -> Dict[str, Any]:
        with self._lock:
            if hasattr(self.env, "clear_estop"):
                self.env.clear_estop(owner="human_m4")
            if hasattr(self.env, "set_human_takeover"):
                self.env.set_human_takeover(False, owner="human_m4")
            snap = self.lease.clear_estop_to_ready()
            self._refresh_from_env(self.env.get_ai_observation())
            return {"lease": snap, "state": self.get_ai_state()}

    def human_set_watchpoint(self, req: HumanWatchpointRequest) -> Dict[str, Any]:
        with self._lock:
            if req.clear:
                self._watchpoint_override = None
            else:
                self._watchpoint_override = {
                    "camera": req.camera if req.camera in ("head", "wrist") else "wrist",
                    "region_preset": req.region_preset or "wrist_center",
                    "zoom": float(np.clip(req.zoom, 1.2, 5.0)),
                    "norm_box": req.norm_box,
                    "reason": "Human mentor pixel-space watchpoint ROI",
                }
            return {"watchpoint_roi": self._active_watchpoint_spec(), "state": self.get_ai_state()}

    def human_reset(self, req: HumanResetRequest) -> Dict[str, Any]:
        with self._lock:
            target_task = req.task_name or self.task_name
            if target_task != self.task_name and self.env_factory is not None:
                try:
                    self.env.close()
                except Exception:
                    pass
                self.env = self.env_factory(target_task)
                self.task_name = target_task
            self.seed = req.seed
            self.variant = req.variant
            self._rgb_history.clear()
            self._pre_intervention_pair = None
            self._active_demo_actions = []
            self.lease.clear_estop_to_ready()
            # Preserve an uncompiled M1 hint across reset if no ExperienceCard exists yet for this task
            if self.store.list_cards(task_name=self.task_name, include_inactive=False):
                self.lease.set_human_hint("")
            self.lease.set_step_scale("medium")
            self.lease.set_speed_mode("normal")
            self.lease.log_interaction("human", "reset_task", {"task_name": self.task_name})
            raw = self.env.reset(seed=self.seed, variant=self.variant)
            self._refresh_from_env(raw)
            return {"task_name": self.task_name, "seed": self.seed, "variant": self.variant, "state": self.get_ai_state()}

    def get_researcher_eval_snapshot(self) -> Dict[str, Any]:
        """Strictly isolated researcher-only evaluation telemetry (NEVER callable from /ai)."""
        with self._lock:
            return {
                "channel": "RESEARCHER_ONLY_HIDDEN_EVAL",
                "task_name": self.task_name,
                "seed": self.seed,
                "variant": self.variant,
                "hidden_eval_metrics": self._call_env_hidden_metrics(),
                "hil_buffer_stats": self.hil_buffer.stats(),
                "lease": self.lease.snapshot(),
                "recent_interactions": self.lease.recent_logs(limit=30),
                "experience_dag": self.store.get_dag_snapshot(),
            }


def _render_html_view(view_mode: str) -> str:
    html_path = STATIC_DIR / "index.html"
    content = html_path.read_text(encoding="utf-8")
    return content.replace("__VIEW_MODE__", view_mode)


def create_app(controller: Optional[CockpitController] = None) -> FastAPI:
    if controller is None:
        controller = CockpitController(
            env=MockDummyEnv("water_carry"),
            exp_dir=Path.cwd() / "experience_data",
            env_factory=lambda t: MockDummyEnv(t),
        )

    app = FastAPI(title="RUA AI-Friendly Robotic Cockpit & Experience Engine", version="1.0.0")
    app.state.controller = controller

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ---------------- HTML VIEWS ----------------
    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ai", status_code=307)

    @app.get("/ai", response_class=HTMLResponse)
    def ai_cockpit_page() -> HTMLResponse:
        return HTMLResponse(content=_render_html_view("ai"))

    @app.get("/mentor", response_class=HTMLResponse)
    def mentor_console_page() -> HTMLResponse:
        return HTMLResponse(content=_render_html_view("mentor"))

    @app.get("/eval", response_class=HTMLResponse)
    def eval_dashboard_page() -> HTMLResponse:
        return HTMLResponse(content=_render_html_view("eval"))

    # ---------------- AI-FACING API (STRICT ZERO-PRIVILEGED FIREWALL) ----------------
    @app.get("/v1/ai/state")
    @app.get("/v1/ai/observation")
    def api_ai_state() -> JSONResponse:
        return JSONResponse(content=controller.get_ai_state())

    @app.get("/v1/ai/prompt")
    def api_ai_prompt() -> JSONResponse:
        return JSONResponse(content=controller.get_ai_prompt())

    @app.get("/v1/ai/panel.jpg")
    def api_ai_panel_jpg() -> Response:
        panel_rgb = controller.render_panel_rgb()
        return Response(content=encode_rgb_jpeg(panel_rgb, quality=90), media_type="image/jpeg")

    @app.get("/v1/ai/camera/{cam}.jpg")
    def api_ai_camera_jpg(cam: str) -> Response:
        if cam not in ("head", "wrist", "roi"):
            raise HTTPException(status_code=404, detail="Camera must be head, wrist, or roi")
        return Response(content=controller.get_camera_jpeg(cam), media_type="image/jpeg")

    @app.get("/v1/ai/stream/{cam}.mjpg")
    def api_ai_stream_mjpg(cam: str) -> StreamingResponse:
        if cam not in ("head", "wrist", "roi"):
            raise HTTPException(status_code=404, detail="Camera must be head, wrist, or roi")

        def frame_gen():
            for _ in range(1200):
                jpg = controller.get_camera_jpeg(cam)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n" + jpg + b"\r\n"
                )
                time.sleep(0.12)

        return StreamingResponse(frame_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/v1/ai/action")
    def api_ai_action(req: AIActionRequest) -> JSONResponse:
        code, body = controller.execute_ai_action(req)
        return JSONResponse(status_code=code, content=body)

    async def _serve_ai_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                await websocket.send_text(json.dumps(controller.get_ai_state(), ensure_ascii=False))
                await asyncio.sleep(0.25)
        except WebSocketDisconnect:
            return

    @app.websocket("/ws/ai")
    async def ws_ai_feed(websocket: WebSocket) -> None:
        await _serve_ai_ws(websocket)

    @app.websocket("/v1/ai/stream")
    async def ws_ai_stream_alias(websocket: WebSocket) -> None:
        await _serve_ai_ws(websocket)

    # ---------------- HUMAN MENTOR 5-LEVEL INTERVENTION API ----------------
    @app.post("/v1/human/mode")
    def api_human_mode(req: HumanModeRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_set_mode(req.level))

    @app.post("/v1/human/hint")
    def api_human_hint(req: HumanHintRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_hint(req))

    @app.post("/v1/human/takeover")
    def api_human_takeover(req: HumanTakeoverRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_takeover(req.level))

    @app.post("/v1/human/action")
    def api_human_action(req: AIActionRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_action(req))

    @app.post("/v1/human/release")
    def api_human_release(req: HumanReleaseRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_release(req))

    @app.post("/v1/human/estop")
    def api_human_estop(req: HumanEStopRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_estop(rollback=req.rollback))

    @app.post("/v1/human/clear_estop")
    def api_human_clear_estop() -> JSONResponse:
        return JSONResponse(content=controller.human_clear_estop())

    @app.post("/v1/human/watchpoint")
    @app.post("/v1/human/roi")
    def api_human_watchpoint(req: HumanWatchpointRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_set_watchpoint(req))

    @app.post("/v1/human/reset")
    def api_human_reset(req: HumanResetRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_reset(req))

    # ---------------- EXPERIENCE & VAULT ----------------
    @app.get("/v1/experience/cards")
    def api_experience_cards() -> JSONResponse:
        return JSONResponse(content=controller.store.get_dag_snapshot())

    @app.get("/v1/experience/hil_stats")
    def api_experience_hil_stats() -> JSONResponse:
        return JSONResponse(content=controller.hil_buffer.stats())

    @app.get("/v1/vault/{filename}")
    def api_vault_image(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = controller.store.vault_dir / safe_name
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Vault image not found")
        return FileResponse(str(target), media_type="image/png")

    # ---------------- RESEARCHER-ONLY ISOLATED EVAL ----------------
    @app.get("/v1/eval/metrics")
    @app.get("/v1/eval/telemetry")
    def api_researcher_eval_metrics() -> JSONResponse:
        return JSONResponse(
            content=controller.get_researcher_eval_snapshot(),
            headers={"X-Privileged-Channel": "researcher-only"},
        )

    return app
