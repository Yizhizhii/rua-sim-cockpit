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
from experience.schema import ExperienceContext, InterventionLevel, get_task_family, normalize_semantic_sub_phase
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
    delta_mm: Optional[float] = None
    force_scale: Optional[float] = None
    duration_s: Optional[float] = None
    duration_sec: Optional[float] = None
    keep_level: bool = False
    macro_id: Optional[str] = None
    reason: Optional[str] = None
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


class HumanClearCardsRequest(BaseModel):
    task_name: Optional[str] = None
    clear_hint: bool = True
    clear_interventions: bool = False


class HumanTaskFailRequest(BaseModel):
    reason: str = ""
    camera: str = "wrist"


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
                self.gripper = {"width_mm": 48.0, "load_ratio": 0.92, "contact_detected": True, "mode": "firm_close"}
            elif mode == "tighten":
                cur_w = float(self.gripper.get("width_mm", 56.0))
                cur_l = float(self.gripper.get("load_ratio", 0.15))
                nw = float(np.clip(cur_w - float(cmd.get("delta_mm", 5.0)), 2.0, 80.0))
                nl = float(np.clip(cur_l + 0.12, 0.0, 1.0))
                self.gripper = {"width_mm": nw, "load_ratio": round(nl, 3), "contact_detected": nl > 0.18, "mode": "tighten"}
            elif mode == "loosen":
                cur_w = float(self.gripper.get("width_mm", 56.0))
                cur_l = float(self.gripper.get("load_ratio", 0.35))
                nw = float(np.clip(cur_w + float(cmd.get("delta_mm", 5.0)), 2.0, 80.0))
                nl = float(np.clip(cur_l - 0.12, 0.0, 1.0))
                self.gripper = {"width_mm": nw, "load_ratio": round(nl, 3), "contact_detected": nl > 0.18, "mode": "loosen"}
            elif mode == "width_mm":
                wmm = float(np.clip(cmd.get("width_mm", 60.0), 0.0, 80.0))
                self.gripper = {"width_mm": wmm, "load_ratio": 0.3, "contact_detected": wmm < 66.0, "mode": "width_mm"}
        elif ctype in ("hold_settle", "wait_observe"):
            msg = f"settled {cmd.get('duration_s', 0.35)}s"
        elif ctype == "task_done":
            self._success = True
            self.phase = "DONE"
            msg = "task_done"
        elif ctype == "task_fail":
            self._success = False
            self.phase = "FAILED"
            msg = "task_fail"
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
        if self.task_name == "water_carry":
            instr = "Pick up the open cup of blue water from the dark start pad, carry it smoothly without spilling onto the green goal tray on the right, and set it down upright."
        elif self.task_name == "mallet_grasp":
            instr = "Grasp the heavy-headed cylindrical mallet steadily from the dark start pad, lift and carry it balanced onto the green goal tray on the right, and set it down."
        elif self.task_name == "saucepan_grasp":
            instr = "Grasp the round lidded saucepan by its handle steadily without dropping the lid from the dark start pad, carry it onto the green goal tray on the right, and set it down."
        elif self.task_name == "fragile_cylinder_grasp":
            instr = "Pick up the smooth fragile porcelain cylinder by centering on its narrow middle band and applying just enough controlled grip force (too light slips, too hard shatters it), then carry it smoothly onto the green goal tray on the right."
        elif self.task_name == "fragile_flask_grasp":
            instr = "Pick up the delicate smoked-amber glass flask by centering on its narrow frosted white waist collar and applying controlled mid-range grip force (too light slips, too hard shatters the glass), then carry it smoothly onto the green goal tray."
        elif self.task_name == "giftbox_grasp":
            instr = "Grasp the rectangular teal-lidded gift box securely with its lid intact from the dark start pad, lift and carry it onto the green goal tray on the right, and set it down."
        else:
            instr = "Grasp the rectangular lunchbox securely with its lid intact from the dark start pad, lift and carry it onto the green goal tray on the right, and set it down."
        return {
            "task_name": self.task_name,
            "task_instruction": instr,
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "sim_time_s": round(self.sim_time_s, 3),
            "phase": self.phase,
            "head_rgb": self._render_dummy_rgb("head"),
            "side_rgb": self._render_dummy_rgb("side"),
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
        self._rgb_history: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=32)
        self._prev_wrist_rgb: Optional[np.ndarray] = None
        self._takeover_entry_frames: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._pre_intervention_frames: Optional[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None
        self._last_safe_ee_pose: Optional[Dict[str, float]] = None
        self._active_demo_actions: List[str] = []
        self._last_human_demo_summary: List[str] = []
        self._episode_actions: List[str] = []
        self._episode_last_gripper_mode: str = ""
        self._episode_peak_load_ratio: float = 0.0
        self._episode_prev_grip_width_mm: float = 80.0
        self._episode_prev_grip_load: float = 0.0
        self._episode_prev_grip_contact: bool = False
        self._episode_crush_detected: bool = False
        self._episode_had_contact: bool = False
        self._episode_lost_contact_on_lift: bool = False
        self._episode_used_fast_move: bool = False
        self._last_compiled_failure: Optional[Dict[str, Any]] = None

        self._sanitized_state: Dict[str, Any] = {}
        self._head_rgb: Optional[np.ndarray] = None
        self._side_rgb: Optional[np.ndarray] = None
        self._wrist_rgb: Optional[np.ndarray] = None
        self._exp_context = ExperienceContext(task_name=self.task_name, sub_phase="execution")
        self._refresh_from_env(self.env.reset(seed=self.seed, variant=self.variant))

    @staticmethod
    def _frame_diff(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None or a.shape != b.shape:
            return 0.0
        return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))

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
        self._side_rgb = obs.get("side_rgb") if isinstance(obs, dict) else None
        self._wrist_rgb = wrist_rgb
        if head_rgb is not None and wrist_rgb is not None:
            should_append = not self._rgb_history
            if not should_append:
                prev_h, prev_w = self._rgb_history[-1]
                should_append = (
                    self._frame_diff(prev_h, head_rgb) >= 0.4
                    or self._frame_diff(prev_w, wrist_rgb) >= 0.4
                )
            if should_append:
                self._rgb_history.append((head_rgb.copy(), wrist_rgb.copy()))
        self.macro_registry.sync_from_store(self.store)
        self._exp_context = self.retriever.build_context(
            task_name=self.task_name,
            sub_phase=normalize_semantic_sub_phase(str(safe_state.get("phase", ""))),
            head_rgb=self._head_rgb,
            wrist_rgb=self._wrist_rgb,
            active_human_hint=self.lease.snapshot().get("active_hint", ""),
            unlocked_macros=[m.to_ai_safe_dict() for m in self.macro_registry.list_unlocked()],
        )
        demo_trace: List[str] = list(
            self._active_demo_actions[-6:] if self._active_demo_actions else self._last_human_demo_summary[-6:]
        )
        if not demo_trace and self._exp_context.primary_card is not None:
            for st in self._exp_context.primary_card.action_principle.corrective_steps:
                if st.startswith("人类示范动作序："):
                    raw_seq = st.split("：", 1)[1].strip()
                    if raw_seq:
                        demo_trace = [p.strip() for p in raw_seq.split("->") if p.strip()][-6:]
                    break
        self._exp_context.recent_human_demo = demo_trace

    def _get_normal_and_precursor_frames(
        self,
        camera: str,
        prefer_current_as_normal: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cam_idx = 0 if camera == "head" else 1
        cur = self._head_rgb if camera == "head" else self._wrist_rgb

        # Case 1 (M2/M3 Release + Compile): compare human-corrected final frame (NORMAL)
        # against the AI mistake snapshot captured when human took over (PRECURSOR).
        if prefer_current_as_normal and self._takeover_entry_frames is not None and cur is not None:
            entry_frame = self._takeover_entry_frames[cam_idx]
            if self._frame_diff(cur, entry_frame) >= 1.0:
                return cur, entry_frame

        # Case 2: Use snapshotted pre-intervention distinct pair if available
        if self._pre_intervention_frames is not None:
            norm_f = self._pre_intervention_frames[0][cam_idx]
            prec_f = self._pre_intervention_frames[1][cam_idx]
            if self._frame_diff(norm_f, prec_f) >= 1.0:
                return norm_f, prec_f

        # Case 3: Search deduplicated RGB history for the most informative distinct pair
        if len(self._rgb_history) >= 2:
            latest = self._rgb_history[-1][cam_idx]
            best_cand = self._rgb_history[max(0, len(self._rgb_history) - 6)][cam_idx]
            best_diff = self._frame_diff(best_cand, latest)
            for idx in range(len(self._rgb_history) - 2, -1, -1):
                cand = self._rgb_history[idx][cam_idx]
                d = self._frame_diff(cand, latest)
                if d > best_diff:
                    best_diff = d
                    best_cand = cand
                if d >= 2.0 and (len(self._rgb_history) - 1 - idx) >= 2:
                    return cand, latest
            return best_cand, latest

        fallback = cur if cur is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        return fallback, fallback

    def _snapshot_pre_intervention_frames(self, camera: str = "wrist", force: bool = False) -> None:
        if not force and self._takeover_entry_frames is not None:
            return
        if self._head_rgb is not None and self._wrist_rgb is not None:
            self._takeover_entry_frames = (self._head_rgb.copy(), self._wrist_rgb.copy())
        if len(self._rgb_history) >= 2:
            cam_idx = 0 if camera == "head" else 1
            latest_pair = self._rgb_history[-1]
            best_pair = self._rgb_history[max(0, len(self._rgb_history) - 6)]
            best_diff = self._frame_diff(best_pair[cam_idx], latest_pair[cam_idx])
            for idx in range(len(self._rgb_history) - 2, -1, -1):
                cand_pair = self._rgb_history[idx]
                d = self._frame_diff(cand_pair[cam_idx], latest_pair[cam_idx])
                if d > best_diff:
                    best_diff = d
                    best_pair = cand_pair
                if d >= 2.0 and (len(self._rgb_history) - 1 - idx) >= 2:
                    best_pair = cand_pair
                    break
            self._pre_intervention_frames = (
                (best_pair[0].copy(), best_pair[1].copy()),
                (latest_pair[0].copy(), latest_pair[1].copy()),
            )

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
        if get_task_family(self.task_name) in ("asymmetric_handle_grasp", "lidded_box_grasp", "fragile_force_grasp"):
            return {
                "camera": "wrist",
                "region_preset": "wrist_finger_contact",
                "zoom": 1.4 if get_task_family(self.task_name) == "fragile_force_grasp" else 1.35,
                "norm_box": None,
                "reason": "Default eye-in-hand finger-to-object centering monitor",
            }
        if self.task_name == "water_carry":
            return {
                "camera": "wrist",
                "region_preset": "wrist_rim_top",
                "zoom": 1.6,
                "norm_box": None,
                "reason": "Default eye-in-hand cup rim liquid monitor",
            }
        return {
            "camera": "wrist",
            "region_preset": "wrist_center",
            "zoom": 1.5,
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
                side_rgb=self._side_rgb,
            )

    def get_camera_jpeg(self, cam: str) -> bytes:
        with self._lock:
            if cam == "head":
                img = self._head_rgb if self._head_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                return encode_rgb_jpeg(img)
            if cam == "side":
                img = self._side_rgb if self._side_rgb is not None else (self._head_rgb if self._head_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8))
                return encode_rgb_jpeg(img)
            if cam == "wrist":
                img = self._wrist_rgb if self._wrist_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                return encode_rgb_jpeg(img)
            if cam == "roi":
                spec = self._active_watchpoint_spec()
                cam_name = spec.get("camera", "wrist")
                if cam_name == "head":
                    src = self._head_rgb
                elif cam_name == "side":
                    src = self._side_rgb if self._side_rgb is not None else self._head_rgb
                else:
                    src = self._wrist_rgb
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
            if raw_cmd.get("delta_mm") is not None:
                sim_cmd["delta_mm"] = float(raw_cmd["delta_mm"])
            if raw_cmd.get("force_scale") is not None:
                sim_cmd["force_scale"] = float(raw_cmd["force_scale"])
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
        if ctype == "task_fail":
            return "TaskFail"
        return ctype or "Action"

    def _record_episode_proprio_step(self, cmd: Dict[str, Any], next_safe: Dict[str, Any]) -> None:
        """Track strictly real-robot proprioception & qualitative action history for failure distillation."""
        lbl = self._qualitative_demo_label(cmd)
        if not self._episode_actions or self._episode_actions[-1] != lbl:
            self._episode_actions.append(lbl)
            if len(self._episode_actions) > 16:
                self._episode_actions = self._episode_actions[-16:]

        ctype = str(cmd.get("cmd_type") or cmd.get("type") or "")
        if ctype == "gripper":
            self._episode_last_gripper_mode = str(cmd.get("mode", "")).lower()
        elif ctype == "move_delta":
            spd = str(cmd.get("speed_mode") or self.lease.snapshot().get("speed_mode") or "normal").lower()
            if spd == "normal" and abs(float(cmd.get("dy", 0.0))) + abs(float(cmd.get("dx", 0.0))) > 0.03:
                self._episode_used_fast_move = True

        grip = next_safe.get("gripper") if isinstance(next_safe.get("gripper"), dict) else {}
        cur_w = float(grip.get("width_mm", 80.0) or 80.0)
        load_r = float(grip.get("load_ratio", 0.0) or 0.0)
        contact = bool(grip.get("contact_detected", False))
        if load_r > self._episode_peak_load_ratio:
            self._episode_peak_load_ratio = load_r
        # Strictly real-robot proprioceptive crush signature (zero sim privilege):
        # 1) High closing load >= 62% during firm_close/tighten, OR
        # 2) Brittle encoder collapse: jaws were holding a rigid object (width >= 32mm,
        #    load >= 12% or contact_detected) and suddenly collapsed >= 6mm inward with load loss
        #    during either a closing command (firm_close/tighten) OR a non-lift press (dz <= 2mm)!
        was_holding = self._episode_prev_grip_width_mm >= 32.0 and (
            self._episode_prev_grip_load >= 0.12 or self._episode_prev_grip_contact
        )
        collapsed_inward = cur_w <= self._episode_prev_grip_width_mm - 6.0 and (
            not contact or load_r < 0.05
        )
        if ctype == "gripper" and self._episode_last_gripper_mode in ("firm_close", "tighten"):
            if load_r >= 0.62:
                self._episode_crush_detected = True
            elif was_holding and collapsed_inward:
                self._episode_crush_detected = True
        elif (
            ctype == "move_delta"
            and float(cmd.get("dz", 0.0) or 0.0) <= 0.002
            and self._episode_last_gripper_mode in ("soft_close", "tighten", "firm_close")
            and was_holding
            and collapsed_inward
        ):
            self._episode_crush_detected = True
        self._episode_prev_grip_width_mm = cur_w
        self._episode_prev_grip_load = load_r
        self._episode_prev_grip_contact = contact
        if contact:
            self._episode_had_contact = True
        elif self._episode_had_contact and ctype == "move_delta" and float(cmd.get("dz", 0.0) or 0.0) > 0.01:
            self._episode_lost_contact_on_lift = True

    def _compile_task_failure(
        self,
        reason: str = "",
        camera: str = "wrist",
        source: str = "task_fail",
    ) -> Dict[str, Any]:
        """Persist a zero-privileged Failure-Avoidance ExperienceCard to disk."""
        cam_norm = camera if camera in ("head", "side", "wrist") else "wrist"
        normal_rgb, precursor_rgb = self._get_normal_and_precursor_frames(
            "head" if cam_norm == "head" else "wrist",
            prefer_current_as_normal=False,
        )
        # Ensure precursor_rgb captures the current failure moment whenever available
        if cam_norm == "side" and self._side_rgb is not None:
            precursor_rgb = self._side_rgb.copy()
        elif cam_norm == "head" and self._head_rgb is not None:
            precursor_rgb = self._head_rgb.copy()
        elif self._wrist_rgb is not None:
            precursor_rgb = self._wrist_rgb.copy()

        active_card = self._exp_context.primary_card
        proprio_flags = {
            "last_gripper_mode": self._episode_last_gripper_mode,
            "high_load_peak": self._episode_peak_load_ratio >= 0.62,
            "crush_detected": self._episode_crush_detected,
            "lost_contact_on_lift": self._episode_lost_contact_on_lift,
            "used_fast_move": self._episode_used_fast_move,
        }
        res = self.compiler.compile_from_failure(
            task_name=self.task_name,
            sub_phase=normalize_semantic_sub_phase(str(self._sanitized_state.get("phase", "execution"))),
            failure_reason=reason,
            normal_rgb=normal_rgb,
            precursor_rgb=precursor_rgb,
            head_rgb=self._head_rgb,
            wrist_rgb=self._wrist_rgb,
            camera=cam_norm,  # type: ignore[arg-type]
            active_card_id=active_card.card_id if active_card else None,
            roi_focus_hint=self._watchpoint_override,
            recent_actions=list(self._episode_actions[-8:]),
            proprio_flags=proprio_flags,
        )
        compiled_info = {
            "accepted": res.accepted,
            "reason": res.reason,
            "card_id": res.card.card_id if res.card else None,
            "condition_tag": res.card.intent_scope.condition_tag if res.card else None,
            "store_action": res.store_action,
            "unlocked_macro_id": None,
            "source": source,
        }
        self._last_compiled_failure = compiled_info
        self.lease.log_interaction("compiler", "task_fail_compile", compiled_info)
        return compiled_info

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
        self._record_episode_proprio_step(sim_cmd, self._sanitized_state)

        done_flag = sim_cmd["cmd_type"] in ("task_done", "task_fail")
        reward_val = 1.0 if sim_cmd["cmd_type"] == "task_done" else (-1.0 if sim_cmd["cmd_type"] == "task_fail" else 0.0)
        self.hil_buffer.add_transition(
            obs_ai=prev_safe,
            action=sim_cmd,
            next_obs_ai=self._sanitized_state,
            reward=reward_val,
            done=done_flag,
            is_human_intervention=is_human,
            intervention_level=human_level,
            task_name=self.task_name,
        )
        if sim_cmd["cmd_type"] == "task_fail":
            # Never copy stale positive M1 active_hint into failure avoidance lesson!
            fail_reason = str(cmd.get("reason") or "").strip()
            self._compile_task_failure(
                reason=fail_reason,
                camera="wrist",
                source="human_pad_task_fail" if is_human else "ai_task_fail",
            )
            self._refresh_from_env(self.env.get_ai_observation())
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
            cleaned_hint = (req.hint_text or "").strip()
            if cleaned_hint:
                self._snapshot_pre_intervention_frames(req.camera, force=False)
            snap = self.lease.set_human_hint(cleaned_hint)
            compiled_info = None
            if req.compile_now and cleaned_hint:
                normal_rgb, precursor_rgb = self._get_normal_and_precursor_frames(
                    req.camera,
                    prefer_current_as_normal=bool(self._active_demo_actions),
                )
                active_card = self._exp_context.primary_card
                res = self.compiler.compile_from_intervention(
                    task_name=self.task_name,
                    sub_phase=normalize_semantic_sub_phase(str(self._sanitized_state.get("phase", "execution"))),
                    intervention_level="M1",
                    human_hint=cleaned_hint,
                    normal_rgb=normal_rgb,
                    precursor_rgb=precursor_rgb,
                    outcome_verified=req.outcome_verified,
                    head_rgb=self._head_rgb,
                    wrist_rgb=self._wrist_rgb,
                    camera=req.camera if req.camera in ("head", "wrist") else "wrist",  # type: ignore[arg-type]
                    condition_tag=req.condition_tag,
                    active_card_id=active_card.card_id if active_card else None,
                    roi_focus_hint=(
                        self._watchpoint_override
                        if self._watchpoint_override
                        and (
                            self._watchpoint_override.get("norm_box") is not None
                            or self._watchpoint_override.get("camera") == (req.camera if req.camera in ("head", "wrist") else "wrist")
                        )
                        else None
                    ),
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
            self._snapshot_pre_intervention_frames("wrist", force=True)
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
                normal_rgb, precursor_rgb = self._get_normal_and_precursor_frames(
                    req.camera,
                    prefer_current_as_normal=True,
                )
                active_card = self._exp_context.primary_card
                level = self.lease.snapshot().get("human_level", "M2")
                if level == "M0":
                    level = "M2"
                res = self.compiler.compile_from_intervention(
                    task_name=self.task_name,
                    sub_phase=normalize_semantic_sub_phase(str(self._sanitized_state.get("phase", "execution"))),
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
                    roi_focus_hint=(
                        self._watchpoint_override
                        if self._watchpoint_override
                        and (
                            self._watchpoint_override.get("norm_box") is not None
                            or self._watchpoint_override.get("camera") == (req.camera if req.camera in ("head", "wrist") else "wrist")
                        )
                        else None
                    ),
                    demo_actions=list(self._active_demo_actions or self._last_human_demo_summary),
                )
                compiled_info = {
                    "accepted": res.accepted,
                    "reason": res.reason,
                    "card_id": res.card.card_id if res.card else None,
                    "store_action": res.store_action,
                    "unlocked_macro_id": res.unlocked_macro_id,
                }
                if res.accepted and hint:
                    self.lease.set_human_hint(hint)
                self.lease.log_interaction("compiler", f"{level}_release_compile", compiled_info)
            self._takeover_entry_frames = None
            self._pre_intervention_frames = None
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
                    "camera": req.camera if req.camera in ("head", "side", "wrist") else "wrist",
                    "region_preset": req.region_preset or "wrist_center",
                    "zoom": float(np.clip(req.zoom, 1.2, 5.0)),
                    "norm_box": req.norm_box,
                    "reason": "Human mentor pixel-space watchpoint ROI",
                }
            return {"watchpoint_roi": self._active_watchpoint_spec(), "state": self.get_ai_state()}

    def human_reset(self, req: HumanResetRequest) -> Dict[str, Any]:
        with self._lock:
            prev_task = self.task_name
            target_task = req.task_name or self.task_name
            task_changed = target_task != prev_task
            if task_changed and self.env_factory is not None:
                try:
                    self.env.close()
                except Exception:
                    pass
                self.env = self.env_factory(target_task)
                self.task_name = target_task
            self.seed = req.seed
            self.variant = req.variant
            self._rgb_history.clear()
            self._takeover_entry_frames = None
            self._pre_intervention_frames = None
            self._active_demo_actions = []
            self._episode_actions = []
            self._episode_last_gripper_mode = ""
            self._episode_peak_load_ratio = 0.0
            self._episode_prev_grip_width_mm = 80.0
            self._episode_prev_grip_load = 0.0
            self._episode_prev_grip_contact = False
            self._episode_crush_detected = False
            self._episode_had_contact = False
            self._episode_lost_contact_on_lift = False
            self._episode_used_fast_move = False
            self._last_compiled_failure = None
            self.lease.clear_estop_to_ready()
            if task_changed:
                # Never leak hints, demo traces, or manual ROI across different tasks
                self._last_human_demo_summary = []
                self._watchpoint_override = None
                self.lease.set_human_hint("")
            self.lease.set_step_scale("medium")
            self.lease.set_speed_mode("normal")
            self.lease.log_interaction("human", "reset_task", {"task_name": self.task_name, "task_changed": task_changed})
            raw = self.env.reset(seed=self.seed, variant=self.variant)
            self._refresh_from_env(raw)
            return {"task_name": self.task_name, "seed": self.seed, "variant": self.variant, "state": self.get_ai_state()}

    def human_delete_card(self, card_id: str) -> Dict[str, Any]:
        with self._lock:
            res = self.store.delete_card(card_id)
            if res.get("deleted"):
                self.macro_registry.sync_from_store(self.store)
                if not self.store.list_cards(task_name=self.task_name, include_inactive=False):
                    self._last_human_demo_summary = []
                self.lease.log_interaction("human", "delete_card", res)
                self._refresh_from_env(self.env.get_ai_observation())
            return {
                "result": res,
                "state": self.get_ai_state(),
                "experience_dag": self.store.get_dag_snapshot(),
            }

    def human_clear_cards(self, req: HumanClearCardsRequest) -> Dict[str, Any]:
        with self._lock:
            target_task = (req.task_name or "").strip() or None
            res = self.store.clear_cards(
                task_name=target_task,
                clear_interventions=req.clear_interventions,
            )
            self.macro_registry.sync_from_store(self.store)
            if target_task is None or target_task == self.task_name:
                self._active_demo_actions = []
                self._last_human_demo_summary = []
                if req.clear_hint:
                    self.lease.set_human_hint("")
            self.lease.log_interaction("human", "clear_cards", res)
            self._refresh_from_env(self.env.get_ai_observation())
            return {
                "result": res,
                "state": self.get_ai_state(),
                "experience_dag": self.store.get_dag_snapshot(),
            }

    def human_task_fail(self, req: HumanTaskFailRequest) -> Dict[str, Any]:
        """Mentor-triggered Task Fail: halts arm, logs failure transition, and persists Failure-Avoidance card."""
        if hasattr(self.env, "interrupt_motion"):
            try:
                self.env.interrupt_motion(reason="human_task_fail", lease_id=None, owner="human_m1", lock_owner=False)
            except TypeError:
                self.env.interrupt_motion(reason="human_task_fail", lease_id=None)

        with self._lock:
            prev_safe = dict(self._sanitized_state)
            raw = self.env.step_action({"cmd_type": "task_fail", "owner": "human_m1"})
            self._refresh_from_env(raw)
            self.hil_buffer.add_transition(
                obs_ai=prev_safe,
                action={"cmd_type": "task_fail", "owner": "human_m1"},
                next_obs_ai=self._sanitized_state,
                reward=-1.0,
                done=True,
                is_human_intervention=True,
                intervention_level="M1",
                task_name=self.task_name,
            )
            # Never reuse stale positive M1 active_hint as a Task Fail reason!
            fail_reason = (req.reason or "").strip()
            compiled_info = self._compile_task_failure(
                reason=fail_reason,
                camera=req.camera,
                source="mentor_task_fail",
            )
            self._refresh_from_env(self.env.get_ai_observation())
            return {
                "compiled": compiled_info,
                "state": self.get_ai_state(),
                "experience_dag": self.store.get_dag_snapshot(),
            }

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
        if cam not in ("head", "side", "wrist", "roi"):
            raise HTTPException(status_code=404, detail="Camera must be head, side, wrist, or roi")
        return Response(content=controller.get_camera_jpeg(cam), media_type="image/jpeg")

    @app.get("/v1/ai/stream/{cam}.mjpg")
    def api_ai_stream_mjpg(cam: str) -> StreamingResponse:
        if cam not in ("head", "side", "wrist", "roi"):
            raise HTTPException(status_code=404, detail="Camera must be head, side, wrist, or roi")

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

    @app.delete("/v1/human/experience/cards/{card_id}")
    def api_human_delete_card(card_id: str) -> JSONResponse:
        out = controller.human_delete_card(card_id)
        if not out["result"].get("deleted"):
            raise HTTPException(status_code=404, detail=out["result"].get("reason", "Card not found"))
        return JSONResponse(content=out)

    @app.post("/v1/human/experience/clear")
    def api_human_clear_cards(req: HumanClearCardsRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_clear_cards(req))

    @app.post("/v1/human/task_fail")
    def api_human_task_fail(req: HumanTaskFailRequest) -> JSONResponse:
        return JSONResponse(content=controller.human_task_fail(req))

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
