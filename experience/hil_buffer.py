"""HIL-SERL Dual Replay Buffer (D_demo + D_RL).

Strict HIL-SERL invariant:
- Human intervention transitions (is_human_intervention=True) are DUAL-WRITTEN to BOTH
  D_demo and D_RL.
- Autonomous policy exploration transitions (is_human_intervention=False) are WRITTEN
  ONLY to D_RL (D_demo remains strictly untouched).
- Strict zero-privileged-info firewall aligned with env_spec.json forbidden_ai_keys.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from experience.schema import utc_now_iso

FORBIDDEN_PRIVILEGED_KEYS = {
    "object_pos",
    "object_pos_xyz",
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
    "lid_separation",
    "lid_detached",
    "lid_only_lifted",
    "target_pos",
    "target_pos_xyz",
    "ee_to_object_dist_m",
    "object_to_target_xy_dist_m",
    "dist_to_target",
    "slosh_angle",
    "slosh_angle_deg",
    "slosh_angle_rad",
    "slosh_peak_deg",
    "spill_count",
    "water_particles_spilled",
    "spilled_particles",
    "spill_ratio",
    "grasp_yaw_alignment_err_deg",
    "grasp_z_offset_from_box_center_mm",
    "success",
    "failed",
    "failure_reasons",
    "reward",
    "depth",
    "segmentation",
    "ground_truth",
    "hidden_eval",
    "hidden_eval_metrics",
    "eval_telemetry",
    "object_yaw",
    "true_com",
}


def sanitize_ai_obs_for_buffer(ai_obs: Dict[str, Any]) -> Dict[str, Any]:
    """Extract strictly real-robot-accessible proprioception + RGB shape metadata (zero truth)."""
    for k in ai_obs.keys():
        kl = str(k).lower()
        if kl in FORBIDDEN_PRIVILEGED_KEYS or kl.startswith(("gt_", "hidden_", "true_")):
            raise ValueError(f"Privileged simulator key '{k}' is strictly forbidden in HIL replay buffer!")

    ee_raw = ai_obs.get("ee_pose", ai_obs.get("ee_pose_6d"))
    if isinstance(ee_raw, dict):
        ee_pose = {
            "x": float(ee_raw.get("x", 0.0)),
            "y": float(ee_raw.get("y", 0.0)),
            "z": float(ee_raw.get("z", 0.0)),
            "roll": float(ee_raw.get("roll", 0.0)),
            "pitch": float(ee_raw.get("pitch", 0.0)),
            "yaw": float(ee_raw.get("yaw", 0.0)),
        }
    elif isinstance(ee_raw, (list, tuple)) and len(ee_raw) >= 6:
        ee_pose = {
            "x": float(ee_raw[0]),
            "y": float(ee_raw[1]),
            "z": float(ee_raw[2]),
            "roll": float(ee_raw[3]),
            "pitch": float(ee_raw[4]),
            "yaw": float(ee_raw[5]),
        }
    else:
        ee_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}

    grip_raw = ai_obs.get("gripper")
    if isinstance(grip_raw, dict):
        gripper_width_mm = float(grip_raw.get("width_mm", 0.0))
        gripper_load = float(grip_raw.get("load_ratio", 0.0))
        contact = bool(grip_raw.get("contact_detected", False))
    else:
        gripper_width_mm = float(ai_obs.get("gripper_width_mm", 0.0))
        gripper_load = float(ai_obs.get("gripper_load", 0.0))
        contact = bool(ai_obs.get("gripper_contact", False))

    safe: Dict[str, Any] = {
        "ee_pose": ee_pose,
        "gripper": {
            "width_mm": round(gripper_width_mm, 3),
            "load_ratio": round(gripper_load, 4),
            "contact_detected": contact,
        },
        "phase": str(ai_obs.get("phase", "READY")),
        "step_count": int(ai_obs.get("step_count", 0)),
    }
    for cam in ("head_rgb", "wrist_rgb"):
        if cam in ai_obs and ai_obs[cam] is not None:
            shape = getattr(ai_obs[cam], "shape", None)
            if shape is not None:
                safe[f"{cam}_shape"] = list(shape)
    return safe


class HILReplayBuffer:
    """Persistent dual buffer implementing HIL-SERL dual-write & 50/50 balanced sampling."""

    def __init__(self, buffer_dir: str | Path) -> None:
        self.buffer_dir = Path(buffer_dir)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.demo_path = self.buffer_dir / "d_demo.jsonl"
        self.rl_path = self.buffer_dir / "d_rl.jsonl"
        self._d_demo: List[Dict[str, Any]] = []
        self._d_rl: List[Dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if self.demo_path.exists():
            self._d_demo = [
                json.loads(line)
                for line in self.demo_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if self.rl_path.exists():
            self._d_rl = [
                json.loads(line)
                for line in self.rl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    @staticmethod
    def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def add_transition(
        self,
        obs_ai: Dict[str, Any],
        action: Dict[str, Any],
        next_obs_ai: Dict[str, Any],
        reward: float,
        done: bool,
        is_human_intervention: bool,
        intervention_level: str = "M0",
        task_name: str = "",
        round_index: int = 0,
    ) -> Dict[str, Any]:
        """Record a transition. Human intervention -> D_demo + D_RL; Policy trial -> D_RL only."""
        record = {
            "timestamp": utc_now_iso(),
            "task_name": task_name,
            "round_index": int(round_index),
            "is_human_intervention": bool(is_human_intervention),
            "intervention_level": intervention_level if is_human_intervention else "M0",
            "obs": sanitize_ai_obs_for_buffer(obs_ai),
            "action": dict(action),
            "next_obs": sanitize_ai_obs_for_buffer(next_obs_ai),
            "reward": float(reward),
            "done": bool(done),
        }

        # Policy trial AND human intervention ALWAYS write to D_RL
        self._d_rl.append(record)
        self._append_jsonl(self.rl_path, record)

        # ONLY human intervention transitions dual-write into D_demo
        if is_human_intervention:
            self._d_demo.append(record)
            self._append_jsonl(self.demo_path, record)

        return record

    def sample_hil_batch(
        self,
        batch_size: int = 16,
        rng: Optional[random.Random] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Sample a 50/50 HIL-SERL batch combining D_demo and D_RL."""
        gen = rng or random.Random()
        n_demo = min(batch_size // 2, len(self._d_demo))
        n_rl = min(batch_size - n_demo, len(self._d_rl))
        demo_samples = [gen.choice(self._d_demo) for _ in range(n_demo)] if n_demo > 0 else []
        rl_samples = [gen.choice(self._d_rl) for _ in range(n_rl)] if n_rl > 0 else []
        batch = demo_samples + rl_samples
        gen.shuffle(batch)
        return batch, {"demo_count": len(demo_samples), "rl_count": len(rl_samples)}

    @property
    def d_demo_size(self) -> int:
        return len(self._d_demo)

    @property
    def d_rl_size(self) -> int:
        return len(self._d_rl)

    def stats(self) -> Dict[str, Any]:
        n_demo = len(self._d_demo)
        n_rl = len(self._d_rl)
        n_auto = max(0, n_rl - n_demo)
        return {
            "d_demo_size": n_demo,
            "d_rl_size": n_rl,
            "autonomous_only_size": n_auto,
            "human_ratio": round(n_demo / n_rl, 4) if n_rl > 0 else 0.0,
            "demo_path": str(self.demo_path),
            "rl_path": str(self.rl_path),
        }
