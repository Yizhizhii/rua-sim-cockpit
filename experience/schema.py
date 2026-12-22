"""Core data schemas for the 5-slot de-parameterized ExperienceCard and intervention lifecycle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

CardStatus = Literal["active", "deprecated", "split"]
CameraName = Literal["head", "side", "wrist"]
InterventionLevel = Literal["M0", "M1", "M2", "M3", "M4", "FAIL"]

# Task-family grouping enabling zero-hardcode cross-task ExperienceCard transfer
# across physically related manipulation tasks while preventing unrelated leakage.
TASK_FAMILY_MAP: Dict[str, str] = {
    "water_carry": "liquid_carry",
    "mallet_grasp": "asymmetric_handle_grasp",
    "saucepan_grasp": "asymmetric_handle_grasp",
    "fragile_cylinder_grasp": "fragile_force_grasp",
    "fragile_flask_grasp": "fragile_force_grasp",
    "lunchbox_grasp": "lidded_box_grasp",
    "giftbox_grasp": "lidded_box_grasp",
}


def get_task_family(task_name: Optional[str]) -> str:
    """Resolve the semantic manipulation family for cross-task experience generalization."""
    key = (task_name or "").strip().lower()
    if key in TASK_FAMILY_MAP:
        return TASK_FAMILY_MAP[key]
    if any(tok in key for tok in ("water", "cup", "liquid", "pour")):
        return "liquid_carry"
    if any(tok in key for tok in ("fragile", "porcelain", "cylinder", "flask", "vial", "beaker", "glass", "delicate", "egg")):
        return "fragile_force_grasp"
    if any(tok in key for tok in ("mallet", "hammer", "saucepan", "pot", "pan", "handle")):
        return "asymmetric_handle_grasp"
    if any(tok in key for tok in ("box", "parcel", "container", "bento", "gift")):
        return "lidded_box_grasp"
    return key or "general"

# Control/lease runtime badges that should NOT fragment semantic sub_phase scoping.
TRANSIENT_CONTROL_PHASES = {
    "",
    "ready",
    "moving",
    "human_takeover",
    "estop",
    "e_stop",
    "done",
    "failed",
    "idle",
}


def normalize_semantic_sub_phase(sub_phase: Optional[str]) -> str:
    """Map transient lease/runtime status badges to a shared semantic execution phase."""
    cleaned = (sub_phase or "").strip()
    if cleaned.lower() in TRANSIENT_CONTROL_PHASES:
        return "execution"
    return cleaned


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class IntentScopeSlot:
    """Slot 1: When and for which task/sub-phase this qualitative experience applies."""

    task_name: str
    sub_phase: str
    condition_tag: str = "default"
    applicability: str = ""


@dataclass
class VisualPrecursorSlot:
    """Slot 2: Pure-RGB observable visual warning sign (no privileged ground-truth metrics)."""

    camera: CameraName
    normal_cue: str
    precursor_cue: str
    pair_image_path: str = ""


@dataclass
class ActionPrincipleSlot:
    """Slot 3: Qualitative, relative, de-parameterized control principle (<= 100 chars summary)."""

    summary: str
    corrective_steps: List[str] = field(default_factory=list)
    recommended_speed: Literal["normal", "slow", "ultra_slow"] = "slow"
    recommended_step_scale: Literal["coarse", "medium", "fine"] = "fine"
    unlocked_macro_id: Optional[str] = None


@dataclass
class WatchpointROISlot:
    """Slot 4: Pure pixel-space camera ROI focus preset or normalized box (never world XYZ)."""

    camera: CameraName = "wrist"
    region_preset: str = "wrist_center"
    zoom: float = 2.5
    # Optional normalized pixel-space box [u0, v0, u1, v1] in [0, 1] from RGB salience or human drag.
    norm_box: Optional[List[float]] = None
    reason: str = ""


@dataclass
class VerificationOutcomeSlot:
    """Slot 5: Purely observable physical outcome check confirming the fix worked."""

    success_visual_cue: str
    failure_visual_cue: str
    outcome_gate_passed: bool = True


@dataclass
class ExperienceCard:
    """Standard 5-slot de-parameterized ExperienceCard stored in cards/*.json and indexed in SQLite."""

    card_id: str
    intent_scope: IntentScopeSlot
    visual_precursor: VisualPrecursorSlot
    action_principle: ActionPrincipleSlot
    watchpoint_roi: WatchpointROISlot
    verification_outcome: VerificationOutcomeSlot
    parent_id: Optional[str] = None
    status: CardStatus = "active"
    hit_count: int = 0
    success_count: int = 0
    repeat_intervention_count: int = 0
    consecutive_repeat_interventions: int = 0
    source_hint: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperienceCard":
        return cls(
            card_id=data["card_id"],
            intent_scope=IntentScopeSlot(**data["intent_scope"]),
            visual_precursor=VisualPrecursorSlot(**data["visual_precursor"]),
            action_principle=ActionPrincipleSlot(**data["action_principle"]),
            watchpoint_roi=WatchpointROISlot(**data["watchpoint_roi"]),
            verification_outcome=VerificationOutcomeSlot(**data["verification_outcome"]),
            parent_id=data.get("parent_id"),
            status=data.get("status", "active"),
            hit_count=int(data.get("hit_count", 0)),
            success_count=int(data.get("success_count", 0)),
            repeat_intervention_count=int(data.get("repeat_intervention_count", 0)),
            consecutive_repeat_interventions=int(data.get("consecutive_repeat_interventions", 0)),
            source_hint=data.get("source_hint", ""),
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
        )

    def all_text_for_embedding(self) -> str:
        parts = [
            self.intent_scope.task_name,
            self.intent_scope.sub_phase,
            self.intent_scope.condition_tag,
            self.intent_scope.applicability,
            self.visual_precursor.normal_cue,
            self.visual_precursor.precursor_cue,
            self.action_principle.summary,
            " ".join(self.action_principle.corrective_steps),
            self.watchpoint_roi.reason,
            self.verification_outcome.success_visual_cue,
        ]
        return " | ".join(p.strip() for p in parts if p and p.strip())


@dataclass
class InterventionEvent:
    """Recorded human intervention event across M1-M4."""

    event_id: str
    task_name: str
    sub_phase: str
    level: InterventionLevel
    hint_text: str = ""
    active_card_id: Optional[str] = None
    camera: CameraName = "wrist"
    outcome_verified: bool = False
    compiled_card_id: Optional[str] = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    """Ranked experience card returned by dual-key (image + text) retrieval."""

    card: ExperienceCard
    score: float
    image_sim: float
    text_sim: float
    condition_bonus: float
    reliability_weight: float
    transferred_from: Optional[str] = None

    def to_ai_safe_dict(self) -> Dict[str, Any]:
        return {
            "card_id": self.card.card_id,
            "task_name": self.card.intent_scope.task_name,
            "transferred_from": self.transferred_from,
            "sub_phase": self.card.intent_scope.sub_phase,
            "condition_tag": self.card.intent_scope.condition_tag,
            "is_failure_avoidance": self.card.intent_scope.condition_tag.startswith("failure_avoidance"),
            "status": self.card.status,
            "score": round(self.score, 4),
            "source_hint": self.card.source_hint,
            "principle_summary": self.card.action_principle.summary,
            "corrective_steps": list(self.card.action_principle.corrective_steps),
            "recommended_speed": self.card.action_principle.recommended_speed,
            "recommended_step_scale": self.card.action_principle.recommended_step_scale,
            "unlocked_macro_id": self.card.action_principle.unlocked_macro_id,
            "visual_precursor": {
                "camera": self.card.visual_precursor.camera,
                "normal_cue": self.card.visual_precursor.normal_cue,
                "precursor_cue": self.card.visual_precursor.precursor_cue,
                "pair_image_path": self.card.visual_precursor.pair_image_path,
            },
            "watchpoint_roi": {
                "camera": self.card.watchpoint_roi.camera,
                "region_preset": self.card.watchpoint_roi.region_preset,
                "zoom": self.card.watchpoint_roi.zoom,
                "norm_box": self.card.watchpoint_roi.norm_box,
                "reason": self.card.watchpoint_roi.reason,
            },
            "verification_outcome": {
                "success_visual_cue": self.card.verification_outcome.success_visual_cue,
                "failure_visual_cue": self.card.verification_outcome.failure_visual_cue,
            },
            "hit_count": self.card.hit_count,
            "repeat_intervention_count": self.card.repeat_intervention_count,
        }


@dataclass
class ExperienceContext:
    """Aggregated AI-safe experience context injected into cockpit HUD and /v1/ai/prompt."""

    task_name: str
    sub_phase: str
    retrieved: List[RetrievalResult] = field(default_factory=list)
    active_human_hint: str = ""
    unlocked_macros: List[Dict[str, Any]] = field(default_factory=list)
    recent_human_demo: List[str] = field(default_factory=list)

    @property
    def primary_card(self) -> Optional[ExperienceCard]:
        return self.retrieved[0].card if self.retrieved else None

    def to_ai_safe_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "sub_phase": self.sub_phase,
            "active_human_hint": self.active_human_hint,
            "recent_human_demo": list(self.recent_human_demo),
            "cards": [r.to_ai_safe_dict() for r in self.retrieved],
            "unlocked_macros": list(self.unlocked_macros),
        }
