"""Plug-and-Play Skydive Bridge, Strict Zero-Privileged Firewall, and Motion Lease Manager.

Aligned 100% with env_spec.json (observation_firewall & action_contract):
- Mode A (Zero-config Browser Direct): External Skydive operates http://127.0.0.1:8765/ai
  using mouse/keyboard while this bridge tracks live state and click/hotkey logs.
- Mode B (Headless API): Exposes sanitized /v1/ai/panel.jpg, /v1/ai/prompt, /v1/ai/action,
  and an MIT-clean OpenAI VisionChat / external Skydive adapter client (zero GPL code).
"""

from __future__ import annotations

import base64
import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from experience.schema import ExperienceContext, InterventionLevel, utc_now_iso

# Exact forbidden keys & substrings matching env_spec.json forbidden_ai_keys.
FORBIDDEN_EXACT_KEYS = {
    "cup_pos",
    "cup_pos_xyz",
    "cup_quat",
    "cup_tilt_deg",
    "lunchbox_pos",
    "box_pos",
    "box_pos_xyz",
    "box_yaw_deg",
    "lid_pos",
    "lid_pos_xyz",
    "lid_separation_mm",
    "lid_detached",
    "lid_only_lifted",
    "target_pos",
    "target_pos_xyz",
    "object_pos",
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
}

FORBIDDEN_KEY_SUBSTRINGS = (
    "object_pos",
    "cup_pos",
    "cup_tilt",
    "box_pos",
    "box_yaw",
    "lunchbox_pos",
    "lid_pos",
    "lid_sep",
    "lid_detach",
    "lid_only",
    "target_pos",
    "goal_pos",
    "dist_to_",
    "distance_to_",
    "ee_to_object",
    "object_to_target",
    "slosh_angle",
    "slosh_peak",
    "spill_count",
    "spill_ratio",
    "water_particles",
    "spilled",
    "grasp_yaw_alignment",
    "grasp_z_offset",
    "ground_truth",
    "hidden_eval",
    "eval_metric",
    "eval_telemetry",
    "privileged",
    "true_com",
    "object_yaw",
    "object_quat",
)


class FirewallViolationError(RuntimeError):
    """Raised whenever privileged simulator state tries to enter the AI channel."""


class FirewallSanitizer:
    """Enforces the zero-privileged-info boundary between simulation and AI cockpit/API."""

    @classmethod
    def assert_ai_payload_clean(cls, payload: Any, path: str = "root") -> None:
        """Recursively verify zero forbidden/privileged keys exist in an AI payload."""
        if isinstance(payload, dict):
            for k, v in payload.items():
                kl = str(k).lower()
                if (
                    kl in FORBIDDEN_EXACT_KEYS
                    or kl.startswith(("gt_", "hidden_", "true_"))
                    or any(sub in kl for sub in FORBIDDEN_KEY_SUBSTRINGS)
                ):
                    raise FirewallViolationError(
                        f"Zero-privileged-info firewall blocked key '{path}.{k}' in AI channel!"
                    )
                cls.assert_ai_payload_clean(v, f"{path}.{k}")
        elif isinstance(payload, (list, tuple)):
            for idx, item in enumerate(payload):
                cls.assert_ai_payload_clean(item, f"{path}[{idx}]")

    @classmethod
    def sanitize_observation(
        cls,
        raw_obs: Dict[str, Any],
        task_name_fallback: str = "unknown",
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
        """Convert raw env.get_ai_observation() into strictly allowlisted proprioception + pure RGB.

        Output strictly matches env_spec.json ai_observation_whitelist:
        - ee_pose: {x, y, z (m), roll, pitch, yaw (deg)}
        - gripper: {width_mm, load_ratio, contact_detected, mode}
        """
        cls.assert_ai_payload_clean(raw_obs, path="raw_ai_obs")

        head_rgb = raw_obs.get("head_rgb")
        wrist_rgb = raw_obs.get("wrist_rgb")

        # Normalize ee_pose dict (x,y,z in m; roll,pitch,yaw in deg)
        ee_raw = raw_obs.get("ee_pose")
        if isinstance(ee_raw, dict):
            ee_pose = {
                "x": round(float(ee_raw.get("x", 0.0)), 5),
                "y": round(float(ee_raw.get("y", 0.0)), 5),
                "z": round(float(ee_raw.get("z", 0.0)), 5),
                "roll": round(float(ee_raw.get("roll", 0.0)), 2),
                "pitch": round(float(ee_raw.get("pitch", 0.0)), 2),
                "yaw": round(float(ee_raw.get("yaw", 0.0)), 2),
            }
        elif isinstance(ee_raw, (list, tuple)) and len(ee_raw) >= 6:
            ee_pose = {
                "x": round(float(ee_raw[0]), 5),
                "y": round(float(ee_raw[1]), 5),
                "z": round(float(ee_raw[2]), 5),
                "roll": round(float(ee_raw[3]), 2),
                "pitch": round(float(ee_raw[4]), 2),
                "yaw": round(float(ee_raw[5]), 2),
            }
        else:
            ee_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}

        # Normalize gripper dict
        grip_raw = raw_obs.get("gripper")
        if isinstance(grip_raw, dict):
            gripper = {
                "width_mm": round(float(grip_raw.get("width_mm", 0.0)), 2),
                "load_ratio": round(float(grip_raw.get("load_ratio", 0.0)), 4),
                "contact_detected": bool(grip_raw.get("contact_detected", False)),
                "mode": str(grip_raw.get("mode", "open")),
            }
        else:
            load_v = float(raw_obs.get("gripper_load", 0.0))
            gripper = {
                "width_mm": round(float(raw_obs.get("gripper_width_mm", 0.0)), 2),
                "load_ratio": round(load_v, 4),
                "contact_detected": bool(raw_obs.get("gripper_contact", load_v > 0.18)),
                "mode": str(raw_obs.get("gripper_mode", "open")),
            }

        receipt = raw_obs.get("last_receipt", raw_obs.get("action_receipt", {"status": "OK", "message": "READY"}))
        if isinstance(receipt, dict):
            cls.assert_ai_payload_clean(receipt, path="last_receipt")

        joints = raw_obs.get("joint_positions_rad")
        joint_list = [round(float(j), 5) for j in joints] if isinstance(joints, (list, tuple, np.ndarray)) else []

        safe_state: Dict[str, Any] = {
            "task_name": str(raw_obs.get("task_name") or task_name_fallback),
            "task_instruction": str(raw_obs.get("task_instruction") or ""),
            "episode_id": str(raw_obs.get("episode_id") or ""),
            "phase": str(raw_obs.get("phase") or "READY"),
            "step_count": int(raw_obs.get("step_count", 0)),
            "sim_time_s": round(float(raw_obs.get("sim_time_s", 0.0)), 4),
            "ee_pose": ee_pose,
            "joint_positions_rad": joint_list,
            "gripper": gripper,
            "active_lease_id": raw_obs.get("active_lease_id"),
            "last_receipt": receipt,
        }
        cls.assert_ai_payload_clean(safe_state, path="sanitized_ai_state")
        return safe_state, head_rgb, wrist_rgb


@dataclass
class LeaseState:
    lease_id: int = 1
    owner: str = "idle"  # "idle" | "ai" | "human"
    status_badge: str = "READY"  # "READY" | "MOVING" | "HUMAN_TAKEOVER" | "ESTOP"
    human_level: InterventionLevel = "M0"
    estop_active: bool = False
    active_hint: str = ""
    hint_updated_at: str = ""
    step_scale: str = "medium"  # "coarse" | "medium" | "fine"
    speed_mode: str = "normal"  # "normal" | "slow" | "ultra_slow"
    interaction_log: List[Dict[str, Any]] = field(default_factory=list)


class MotionLeaseManager:
    """Coordinates smooth preemption between autonomous AI actions and 5-level human intervention."""

    # Exact presets from env_spec.json action_contract.step_size_presets
    STEP_SCALE_METERS = {
        "coarse": 0.06,
        "medium": 0.025,
        "fine": 0.008,
    }
    ROT_SCALE_DEG = {
        "coarse": 20.0,
        "medium": 8.0,
        "fine": 3.0,
    }

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._state = LeaseState()
        self._log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "lease_id": self._state.lease_id,
                "owner": self._state.owner,
                "status_badge": self._state.status_badge,
                "human_level": self._state.human_level,
                "estop_active": self._state.estop_active,
                "active_hint": self._state.active_hint,
                "hint_updated_at": self._state.hint_updated_at,
                "step_scale": self._state.step_scale,
                "speed_mode": self._state.speed_mode,
            }

    def set_step_scale(self, scale: str) -> str:
        if scale not in self.STEP_SCALE_METERS:
            raise ValueError(f"Invalid step_scale: {scale}")
        with self._lock:
            self._state.step_scale = scale
            return scale

    def set_speed_mode(self, speed: str) -> str:
        if speed not in ("normal", "slow", "ultra_slow"):
            raise ValueError(f"Invalid speed_mode: {speed}")
        with self._lock:
            self._state.speed_mode = speed
            return speed

    def acquire_ai_lease(self, expected_lease_id: Optional[int] = None) -> Tuple[bool, int, str]:
        """Attempt to acquire motion lease for an AI action; blocked if human owns or E-STOP active."""
        with self._lock:
            if self._state.estop_active:
                return False, self._state.lease_id, "ESTOP_ACTIVE"
            if self._state.owner == "human":
                return False, self._state.lease_id, "HUMAN_TAKEOVER_ACTIVE"
            if expected_lease_id is not None and expected_lease_id != self._state.lease_id:
                return False, self._state.lease_id, "STALE_LEASE_PREEMPTED"
            self._state.lease_id += 1
            self._state.owner = "ai"
            self._state.status_badge = "MOVING"
            return True, self._state.lease_id, "OK"

    def finish_ai_lease(self, lease_id: int) -> None:
        with self._lock:
            if self._state.lease_id == lease_id and self._state.owner == "ai" and not self._state.estop_active:
                self._state.owner = "idle"
                self._state.status_badge = "READY"

    def set_human_mode(self, level: InterventionLevel) -> Dict[str, Any]:
        with self._lock:
            self._state.human_level = level
            if level in ("M2", "M3"):
                self._state.lease_id += 1
                self._state.owner = "human"
                self._state.estop_active = False
                self._state.status_badge = "HUMAN_TAKEOVER"
            elif level == "M4":
                self._state.lease_id += 1
                self._state.owner = "human"
                self._state.estop_active = True
                self._state.status_badge = "ESTOP"
            elif level in ("M0", "M1"):
                if self._state.owner == "human" and not self._state.estop_active:
                    self._state.owner = "idle"
                    self._state.status_badge = "READY"
            return self.snapshot()

    def set_human_hint(self, hint_text: str) -> Dict[str, Any]:
        with self._lock:
            self._state.active_hint = hint_text.strip()
            self._state.hint_updated_at = utc_now_iso()
            if self._state.human_level == "M0" and self._state.active_hint:
                self._state.human_level = "M1"
            self._append_log("human", "M1_hint", {"hint": self._state.active_hint})
            return self.snapshot()

    def human_takeover(self, level: InterventionLevel = "M2") -> Dict[str, Any]:
        with self._lock:
            self._state.lease_id += 1
            self._state.owner = "human"
            self._state.estop_active = False
            self._state.human_level = level if level in ("M2", "M3") else "M2"
            self._state.status_badge = "HUMAN_TAKEOVER"
            self._append_log("human", f"{self._state.human_level}_takeover", {"lease_id": self._state.lease_id})
            return self.snapshot()

    def human_release(self) -> Dict[str, Any]:
        with self._lock:
            self._state.lease_id += 1
            self._state.owner = "idle"
            self._state.estop_active = False
            self._state.human_level = "M0"
            self._state.status_badge = "READY"
            self._append_log("human", "release_to_ai", {"lease_id": self._state.lease_id})
            return self.snapshot()

    def trigger_estop(self) -> Dict[str, Any]:
        with self._lock:
            self._state.lease_id += 1
            self._state.owner = "human"
            self._state.estop_active = True
            self._state.human_level = "M4"
            self._state.status_badge = "ESTOP"
            self._append_log("human", "M4_estop", {"lease_id": self._state.lease_id})
            return self.snapshot()

    def clear_estop_to_ready(self) -> Dict[str, Any]:
        with self._lock:
            self._state.lease_id += 1
            self._state.owner = "idle"
            self._state.estop_active = False
            self._state.human_level = "M0"
            self._state.status_badge = "READY"
            self._append_log("human", "clear_estop", {"lease_id": self._state.lease_id})
            return self.snapshot()

    def log_interaction(self, actor: str, kind: str, detail: Dict[str, Any]) -> None:
        with self._lock:
            self._append_log(actor, kind, detail)

    def _append_log(self, actor: str, kind: str, detail: Dict[str, Any]) -> None:
        entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": utc_now_iso(),
            "actor": actor,
            "kind": kind,
            "detail": detail,
        }
        self._state.interaction_log.append(entry)
        if len(self._state.interaction_log) > 200:
            self._state.interaction_log = self._state.interaction_log[-200:]
        if self._log_path is not None:
            try:
                with open(self._log_path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass

    def recent_logs(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._state.interaction_log[-limit:])


def build_ai_prompt(
    sanitized_state: Dict[str, Any],
    lease_snapshot: Dict[str, Any],
    experience_context: ExperienceContext,
    base_url: str = "http://127.0.0.1:8765",
) -> Dict[str, Any]:
    """Construct the Mode B headless Skydive / VisionChat prompt strictly without privileged info."""
    cards_safe = [r.to_ai_safe_dict() for r in experience_context.retrieved]
    for card_item in cards_safe:
        p_img = card_item.get("visual_precursor", {}).get("pair_image_path", "")
        if p_img:
            card_item["visual_precursor"]["pair_image_url"] = f"{base_url}/v1/vault/{p_img}"

    system_prompt = (
        "You are controlling a real-robot-equivalent 7-DoF Franka Panda arm with parallel gripper through the RUA AI Cockpit.\n"
        "You simultaneously observe FOUR pure-RGB views: HEAD CAMERA (3/4 workspace), SIDE CAMERA (low-elevation Z-height & lid-seam profile), "
        "WRIST CAMERA (top-down eye-in-hand centered on gripper TCP), and WATCHPOINT ROI (pure RGB zoom), plus MANDATORY MENTOR RULES "
        "and real-robot proprioception (end-effector FK x/y/z in meters, roll/pitch/yaw in degrees, gripper width_mm and load_ratio).\n"
        "CRITICAL: Cross-check ALL camera views together (WRIST for XY centering & yaw, SIDE for exact Z height below lid seam, HEAD for goal tray travel). "
        "Before EVERY action, read MANDATORY MENTOR RULES, active_human_hint, corrective_steps, and recent_human_demo strictly and obey them first. "
        "Prefer unlocked L-C Closed-Loop Macros (F1-F5) whenever they match the active rule.\n"
        "Never assume hidden object coordinates; judge alignment, liquid calm, and grasp contact visually.\n"
        "Respond with a single valid JSON object matching the action_schema below."
    )

    action_schema = {
        "supported_actions": [
            {"cmd_type": "move_delta", "dx": "float m", "dy": "float m", "dz": "float m", "frame": "base|tool", "speed_mode": "normal|slow|ultra_slow", "keep_level": "bool"},
            {"cmd_type": "rotate_delta", "droll": "float deg", "dpitch": "float deg", "dyaw": "float deg", "speed_mode": "normal|slow|ultra_slow"},
            {"cmd_type": "keep_level_wrist", "speed_mode": "slow|ultra_slow"},
            {"cmd_type": "gripper", "mode": "open|soft_close|firm_close|tighten|loosen|width_mm", "width_mm": "optional float 0..80"},
            {"cmd_type": "hold_settle", "duration_s": "float seconds"},
            {"cmd_type": "set_step_scale", "scale": "coarse|medium|fine"},
            {"cmd_type": "set_speed", "speed_mode": "normal|slow|ultra_slow"},
            {"cmd_type": "run_macro", "macro_id": "unlocked L-C macro id", "params": "optional relative dict"},
            {"cmd_type": "task_done"},
            {"cmd_type": "task_fail"},
            {"cmd_type": "stop"},
        ]
    }

    payload = {
        "system_prompt": system_prompt,
        "panel_image_url": f"{base_url}/v1/ai/panel.jpg",
        "camera_urls": {
            "head": f"{base_url}/v1/ai/camera/head.jpg",
            "side": f"{base_url}/v1/ai/camera/side.jpg",
            "wrist": f"{base_url}/v1/ai/camera/wrist.jpg",
            "watchpoint_roi": f"{base_url}/v1/ai/camera/roi.jpg",
        },
        "proprioception": sanitized_state,
        "cockpit_status": {
            "status_badge": lease_snapshot["status_badge"],
            "lease_id": lease_snapshot["lease_id"],
            "step_scale": lease_snapshot["step_scale"],
            "speed_mode": lease_snapshot["speed_mode"],
        },
        "active_human_hint": experience_context.active_human_hint,
        "retrieved_experience_cards": cards_safe,
        "unlocked_macros": list(experience_context.unlocked_macros),
        "action_schema": action_schema,
    }

    FirewallSanitizer.assert_ai_payload_clean(payload, path="ai_prompt")
    return payload


class OpenAIVisionSkydiveClient:
    """Clean, zero-GPL plug-in client connecting external Skydive / OpenAI VisionChat to the cockpit."""

    def __init__(
        self,
        cockpit_url: str = "http://127.0.0.1:8765",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        decision_fn: Optional[Callable[[bytes, Dict[str, Any]], Dict[str, Any]]] = None,
        timeout_sec: float = 20.0,
    ) -> None:
        self.cockpit_url = cockpit_url.rstrip("/")
        self.api_base = (api_base or os.environ.get("SKYDIVE_API_BASE", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("SKYDIVE_API_KEY", "")
        self.model = model or os.environ.get("SKYDIVE_MODEL", "gpt-4o-mini")
        self.decision_fn = decision_fn
        self.timeout_sec = timeout_sec

    def _http_get_bytes(self, path: str) -> bytes:
        req = urllib.request.Request(f"{self.cockpit_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return resp.read()

    def _http_get_json(self, path: str) -> Dict[str, Any]:
        return json.loads(self._http_get_bytes(path).decode("utf-8"))

    def _http_post_json(self, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.cockpit_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(err_body)
            except Exception:
                parsed = {"detail": err_body}
            return exc.code, parsed

    def fetch_panel_and_prompt(self) -> Tuple[bytes, Dict[str, Any]]:
        panel_jpg = self._http_get_bytes("/v1/ai/panel.jpg")
        prompt_payload = self._http_get_json("/v1/ai/prompt")
        return panel_jpg, prompt_payload

    def query_vision_model(self, panel_jpg: bytes, prompt_payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.decision_fn is not None:
            return self.decision_fn(panel_jpg, prompt_payload)
        if not self.api_key:
            raise RuntimeError(
                "SKYDIVE_API_KEY is not set. Pass api_key/decision_fn or export SKYDIVE_API_KEY."
            )

        img_b64 = base64.b64encode(panel_jpg).decode("ascii")
        user_text = json.dumps(
            {
                "proprioception": prompt_payload.get("proprioception"),
                "cockpit_status": prompt_payload.get("cockpit_status"),
                "active_human_hint": prompt_payload.get("active_human_hint"),
                "retrieved_experience_cards": prompt_payload.get("retrieved_experience_cards"),
                "unlocked_macros": prompt_payload.get("unlocked_macros"),
                "action_schema": prompt_payload.get("action_schema"),
            },
            ensure_ascii=False,
        )
        req_body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": prompt_payload["system_prompt"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        content = out["choices"][0]["message"]["content"]
        return json.loads(content)

    def step_once(self) -> Dict[str, Any]:
        """Run one full perceive -> decide -> act loop against the cockpit REST API."""
        panel_jpg, prompt_payload = self.fetch_panel_and_prompt()
        status_badge = prompt_payload.get("cockpit_status", {}).get("status_badge", "READY")
        if status_badge in ("HUMAN_TAKEOVER", "ESTOP", "E_STOP"):
            return {"status": "yielded_to_human", "status_badge": status_badge}

        action_cmd = self.query_vision_model(panel_jpg, prompt_payload)
        action_cmd.setdefault("expected_lease_id", prompt_payload.get("cockpit_status", {}).get("lease_id"))
        code, result = self._http_post_json("/v1/ai/action", action_cmd)
        return {"http_status": code, "action": action_cmd, "response": result}
