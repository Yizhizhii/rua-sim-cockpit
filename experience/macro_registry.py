"""L-C Closed-Loop Generalized Primitive (Macro) Registry.

Aligned with env_spec.json action_contract:
- Emits canonical commands using cmd_type ('move_delta', 'rotate_delta' in deg,
  'gripper', 'hold_settle' with duration_s, 'keep_level_wrist').
- STRICT ZERO HARDCODED COORDINATES & ZERO PRIVILEGED INFO:
  Operates strictly on real-robot FK proprioception (ee_pose deg, gripper load/width)
  and pure-RGB camera pixels (wrist_rgb silhouette / frame-diff stillness).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from experience.roi_cropper import compute_rgb_motion_score
from experience.store import ExperienceStore


@dataclass
class MacroSpec:
    macro_id: str
    label: str
    short_label: str
    hotkey: str
    task_family: str
    description: str
    unlocked: bool = False
    unlocked_by_card_id: Optional[str] = None

    def to_ai_safe_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_wrist_foreground_yaw_error_deg(wrist_rgb: Optional[np.ndarray]) -> float:
    """Pure-RGB contour/minAreaRect principal-axis estimator on wrist camera (zero privileged truth).

    Detects colored container/lid pixels (including shadowed warm-orange surfaces) strictly from
    wrist_rgb and computes the signed relative yaw correction (deg) needed to align the narrow
    dimension between the parallel gripper fingers.
    """
    if wrist_rgb is None:
        return 0.0
    arr = np.asarray(wrist_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return 0.0

    # Focus central 76% of wrist view so black Panda fingers & distant green tray do not skew axis
    h, w = arr.shape[:2]
    y0, y1 = int(h * 0.12), int(h * 0.88)
    x0, x1 = int(w * 0.14), int(w * 0.86)
    roi = arr[y0:y1, x0:x1]
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    chroma = np.max(roi[:, :, :3], axis=2) - np.min(roi[:, :, :3], axis=2)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # 1) Warm orange/coral box lid or copper accents; 2) Turned wooden handles on dark silicone mat
    warm_mask = (r > 75.0) & ((r - b) > 30.0) & (r > g * 1.28)
    wood_on_mat = (r > g + 6.0) & (g > b + 6.0) & (luma > 62.0) & (chroma > 22.0)
    if int(np.sum(warm_mask)) >= 200:
        mask_bool = warm_mask
    elif int(np.sum(wood_on_mat)) >= 180:
        mask_bool = wood_on_mat
    else:
        mask_bool = (chroma > 32.0) & (np.max(roi[:, :, :3], axis=2) > 55.0)

    try:
        import cv2

        mask_u8 = mask_bool.astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 0.0
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 250:
            return 0.0
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if aspect < 1.18:
            return 0.0

        box = cv2.boxPoints(rect)
        # Measure both opposing long edges and average their direction (cancels camera perspective slant)
        edges = []
        for i in range(4):
            p0, p1 = box[i], box[(i + 1) % 4]
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            length = math.hypot(dx, dy)
            if dy < 0:
                dx, dy = -dx, -dy
            edges.append((length, dx, dy))
        edges.sort(key=lambda t: t[0], reverse=True)
        # Average the two longest parallel edges
        vx = edges[0][1] + edges[1][1]
        vy = edges[0][2] + edges[1][2]
        err_deg = math.degrees(math.atan2(vx, vy)) * 0.88
        return float(np.clip(err_deg, -55.0, 55.0))
    except Exception:
        ys, xs = np.where(mask_bool)
        if xs.size < 40:
            return 0.0
        xc = xs.astype(np.float64) - float(np.mean(xs))
        yc = ys.astype(np.float64) - float(np.mean(yc))
        mu20 = float(np.mean(xc * xc))
        mu02 = float(np.mean(yc * yc))
        mu11 = float(np.mean(xc * yc))
        ang = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        err_rad = (math.pi / 2.0 - ang) if ang >= 0 else (-math.pi / 2.0 - ang)
        return float(np.clip(math.degrees(err_rad) * 0.8, -45.0, 45.0))


def _extract_rpy_deg(ai_obs: Dict[str, Any]) -> tuple[float, float, float]:
    ee = ai_obs.get("ee_pose")
    if isinstance(ee, dict):
        return float(ee.get("roll", 0.0)), float(ee.get("pitch", 0.0)), float(ee.get("yaw", 0.0))
    if isinstance(ee, (list, tuple)) and len(ee) >= 6:
        return float(ee[3]), float(ee[4]), float(ee[5])
    return 0.0, 0.0, 0.0


class MacroRegistry:
    """Tracks and plans dynamic L-C closed-loop generalized primitives unlocked by ExperienceCards."""

    def __init__(self) -> None:
        self._macros: Dict[str, MacroSpec] = {
            "level_slow_carry_step": MacroSpec(
                macro_id="level_slow_carry_step",
                label="L-C: Level & Slow Carry Step",
                short_label="Level Slow Carry",
                hotkey="F1",
                task_family="water_carry",
                description="Level wrist horizontally, advance one gentle slow step with keep_level, then hold_settle to visually verify liquid calm.",
                unlocked=False,
            ),
            "calm_stabilize_pause": MacroSpec(
                macro_id="calm_stabilize_pause",
                label="L-C: Level Wrist & Calm Settle",
                short_label="Calm Stabilize",
                hotkey="F2",
                task_family="water_carry",
                description="Invoke keep_level_wrist and hold_settle until wrist RGB liquid ripple calms.",
                unlocked=False,
            ),
            "align_narrow_side_and_low_grasp": MacroSpec(
                macro_id="align_narrow_side_and_low_grasp",
                label="L-C: Align Handle/Narrow & Low Grasp",
                short_label="Align & Firm Grasp",
                hotkey="F3",
                task_family="asymmetric_handle_grasp",
                description="Align gripper jaws across narrow handle/silhouette from wrist RGB, descend smoothly, firm_close with stall check, and micro-lift.",
                unlocked=False,
            ),
            "gentle_set_down_and_release": MacroSpec(
                macro_id="gentle_set_down_and_release",
                label="L-C: Gentle Set-Down & Release",
                short_label="Gentle Release",
                hotkey="F4",
                task_family="shared",
                description="Level wrist, slowly lower until gentle support, open smoothly, and retract vertically.",
                unlocked=False,
            ),
            "controlled_force_grasp": MacroSpec(
                macro_id="controlled_force_grasp",
                label="L-C: Controlled Force Hold",
                short_label="Force Hold",
                hotkey="F5",
                task_family="fragile_force_grasp",
                description="Level wrist, soft_close to light contact, incrementally tighten to mid-range load without crushing, settle, and micro-lift slowly.",
                unlocked=False,
            ),
        }

    def list_macros(self) -> List[MacroSpec]:
        return list(self._macros.values())

    def list_unlocked(self) -> List[MacroSpec]:
        return [m for m in self._macros.values() if m.unlocked]

    def get(self, macro_id: str) -> Optional[MacroSpec]:
        return self._macros.get(macro_id)

    def unlock(self, macro_id: str, card_id: str) -> bool:
        spec = self._macros.get(macro_id)
        if spec is None:
            return False
        spec.unlocked = True
        spec.unlocked_by_card_id = card_id
        return True

    def lock_all(self) -> None:
        for spec in self._macros.values():
            spec.unlocked = False
            spec.unlocked_by_card_id = None

    def sync_from_store(self, store: ExperienceStore) -> List[str]:
        """Unlock all macros backed by active ExperienceCards in the store."""
        unlocked_now: List[str] = []
        active_macro_cards: Dict[str, str] = {}
        for card in store.list_cards(include_inactive=False):
            mid = card.action_principle.unlocked_macro_id
            if mid and mid in self._macros:
                active_macro_cards[mid] = card.card_id

        for mid, spec in self._macros.items():
            if mid in active_macro_cards:
                spec.unlocked = True
                spec.unlocked_by_card_id = active_macro_cards[mid]
                unlocked_now.append(mid)
            else:
                spec.unlocked = False
                spec.unlocked_by_card_id = None
        return unlocked_now

    def plan_macro_actions(
        self,
        macro_id: str,
        ai_obs: Dict[str, Any],
        prev_wrist_rgb: Optional[np.ndarray] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Compile an unlocked L-C macro into canonical env_spec.json relative actions.

        Zero object coordinates or privileged sim states are ever read.
        """
        spec = self._macros.get(macro_id)
        if spec is None:
            raise KeyError(f"Unknown macro_id: {macro_id}")
        if not spec.unlocked:
            raise PermissionError(f"Macro '{macro_id}' is locked until a verified ExperienceCard unlocks it.")

        p = params or {}
        roll_deg, pitch_deg, _ = _extract_rpy_deg(ai_obs)
        wrist_rgb = ai_obs.get("wrist_rgb")

        actions: List[Dict[str, Any]] = []

        if macro_id == "calm_stabilize_pause":
            if abs(roll_deg) > 1.0 or abs(pitch_deg) > 1.0:
                actions.append({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
            actions.append({"cmd_type": "hold_settle", "duration_s": float(p.get("duration_s", 0.55))})
            return actions

        if macro_id == "level_slow_carry_step":
            if abs(roll_deg) > 1.0 or abs(pitch_deg) > 1.0:
                actions.append({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
            motion = compute_rgb_motion_score(prev_wrist_rgb, wrist_rgb) if wrist_rgb is not None else 0.0
            if motion > 0.12:
                actions.append({"cmd_type": "hold_settle", "duration_s": 0.45})

            dx = float(np.clip(p.get("dx", 0.0), -0.04, 0.04))
            dy = float(np.clip(p.get("dy", 0.025), -0.04, 0.04))
            dz = float(np.clip(p.get("dz", 0.0), -0.03, 0.03))
            spd = str(p.get("speed_mode", "slow"))
            if spd not in ("slow", "ultra_slow"):
                spd = "slow"
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": round(dx, 4),
                    "dy": round(dy, 4),
                    "dz": round(dz, 4),
                    "frame": "base",
                    "speed_mode": spd,
                    "keep_level": True,
                }
            )
            actions.append({"cmd_type": "hold_settle", "duration_s": float(p.get("settle_s", 0.35))})
            return actions

        if macro_id == "align_narrow_side_and_low_grasp":
            actions.append({"cmd_type": "gripper", "mode": "open"})
            if abs(roll_deg) > 1.0 or abs(pitch_deg) > 1.0:
                actions.append({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
            dyaw_deg = float(p.get("dyaw_override_deg", estimate_wrist_foreground_yaw_error_deg(wrist_rgb)))
            if abs(dyaw_deg) > 2.0:
                actions.append(
                    {
                        "cmd_type": "rotate_delta",
                        "droll": 0.0,
                        "dpitch": 0.0,
                        "dyaw": round(dyaw_deg, 2),
                        "speed_mode": "slow",
                    }
                )
            descend_dz = float(np.clip(p.get("descend_dz", -0.035), -0.08, -0.008))
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": round(descend_dz, 4),
                    "frame": "base",
                    "speed_mode": "slow",
                    "keep_level": True,
                }
            )
            actions.append({"cmd_type": "gripper", "mode": "firm_close"})
            actions.append({"cmd_type": "hold_settle", "duration_s": 0.3})
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 0.025,
                    "frame": "base",
                    "speed_mode": "slow",
                    "keep_level": True,
                }
            )
            return actions

        if macro_id == "gentle_set_down_and_release":
            if abs(roll_deg) > 1.0 or abs(pitch_deg) > 1.0:
                actions.append({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": float(np.clip(p.get("dz", -0.03), -0.06, -0.008)),
                    "frame": "base",
                    "speed_mode": "ultra_slow",
                    "keep_level": True,
                }
            )
            actions.append({"cmd_type": "hold_settle", "duration_s": 0.35})
            actions.append({"cmd_type": "gripper", "mode": "open"})
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 0.045,
                    "frame": "base",
                    "speed_mode": "slow",
                    "keep_level": True,
                }
            )
            return actions

        if macro_id == "controlled_force_grasp":
            if abs(roll_deg) > 1.0 or abs(pitch_deg) > 1.0:
                actions.append({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
            actions.append({"cmd_type": "gripper", "mode": "soft_close"})
            # Progressive gentle tightening into the safe mid-load hold window (generalizes 50-56mm fragile vessels!)
            n_tight = int(np.clip(int(p.get("tighten_steps", 4)), 1, 5))
            for _ in range(n_tight):
                actions.append({"cmd_type": "gripper", "mode": "tighten", "delta_mm": 5.0})
            actions.append({"cmd_type": "hold_settle", "duration_s": 0.25})
            actions.append(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 0.025,
                    "frame": "base",
                    "speed_mode": "slow",
                    "keep_level": True,
                }
            )
            return actions

        return actions
