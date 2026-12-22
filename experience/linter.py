"""Hard De-parameterization Linter for ExperienceCards.

Programmatically rejects object-level magic numbers (e.g., '<=38%', '3850', '145mm',
'z < 0.12m', '35 deg', coordinate tuples) AND privileged simulator terms, enforcing
concise qualitative visual-action principles that generalize across task variants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from experience.schema import ExperienceCard


@dataclass
class LintViolation:
    field_name: str
    rule_id: str
    matched_text: str
    message: str


@dataclass
class LintResult:
    passed: bool
    violations: List[LintViolation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return "PASS: de-parameterized qualitative rule verified."
        lines = [f"FAIL ({len(self.violations)} violation(s)):"]
        for v in self.violations:
            lines.append(f"  - [{v.rule_id}] {v.field_name}: '{v.matched_text}' -> {v.message}")
        return "\n".join(lines)


class ExperienceLinter:
    """Strict rule validator blocking magic thresholds and privileged simulator leakage."""

    MAX_SUMMARY_CHARS = 100

    # Forbidden numeric / threshold / magic-number patterns in rule text.
    FORBIDDEN_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
        (
            "NO_PERCENT_THRESHOLD",
            re.compile(r"(?:<=|>=|<|>|==|=|≤|≥)?\s*\d+(?:\.\d+)?\s*%", re.IGNORECASE),
            "Percentage magic threshold forbidden; describe relative visual proportion qualitatively.",
        ),
        (
            "NO_COMPARISON_NUMBER",
            re.compile(r"(?:<=|>=|<|>|==|≤|≥)\s*-?\d+(?:\.\d+)?", re.IGNORECASE),
            "Numeric inequality threshold forbidden; use relative qualitative cues.",
        ),
        (
            "NO_PHYSICAL_UNIT_NUMBER",
            re.compile(
                r"\b-?\d+(?:\.\d+)?\s*(?:mm|cm|m|deg|rad|px|pixel|pixels|ms|sec|hz|nm|n|kg|g|ml|ma|a|°|度|毫米|厘米|像素)\b",
                re.IGNORECASE,
            ),
            "Hardcoded physical/pixel measurement forbidden; use relative visual alignment.",
        ),
        (
            "NO_DECIMAL_CONSTANT",
            re.compile(r"(?<![a-zA-Z0-9_])-?\d+\.\d+(?![a-zA-Z0-9_])"),
            "Floating-point constant forbidden in experience rules.",
        ),
        (
            "NO_COORD_TUPLE",
            re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)?\s*\)"),
            "Hardcoded coordinate tuple forbidden; never store object or world coordinates.",
        ),
        (
            "NO_AXIS_ASSIGNMENT",
            re.compile(r"\b(?:x|y|z|roll|pitch|yaw|width|height|depth|angle|force|current)\s*(?:=|<=|>=|<|>|:)\s*-?\d+", re.IGNORECASE),
            "Hardcoded axis/sensor numeric threshold forbidden.",
        ),
        (
            "NO_LARGE_MAGIC_INT",
            re.compile(r"\b\d{2,}\b"),
            "Raw multi-digit magic integer (e.g. ADC/encoder/pixel value like 3850) forbidden.",
        ),
        (
            "NO_CHINESE_UNIT_NUMBER",
            re.compile(r"\d+(?:\.\d+)?\s*(?:毫米|厘米|米|度|像素|秒|牛|毫安|百分)"),
            "Hardcoded numeric measurement in Chinese forbidden.",
        ),
    ]

    # Privileged simulation terms that must NEVER appear inside AI-visible experience cards.
    PRIVILEGED_TERMS: List[Tuple[str, re.Pattern[str]]] = [
        ("NO_PRIVILEGED_OBJECT_XYZ", re.compile(r"\b(?:object_pos|cup_pos|lunchbox_pos|target_pos|box_xyz|cup_xyz|world_coord)\b", re.IGNORECASE)),
        ("NO_PRIVILEGED_SIM_TRUTH", re.compile(r"\b(?:slosh_angle|spill_count|spilled_particles|lid_separation|ground_truth|hidden_eval|dist_to_target)\b", re.IGNORECASE)),
        ("NO_PRIVILEGED_ZH_TRUTH", re.compile(r"(?:真值晃动角|洒水粒子数|物体真值坐标|特权坐标|上帝视角)")),
    ]

    # Qualitative vocabulary check to confirm the action summary actually states an actionable cue.
    QUALITATIVE_HINTS = re.compile(
        r"(?:slow|fine|level|horizontal|align|narrow|short|lower|bottom|center|pause|wait|settle|gentle|firm|soft|observe|steady|smooth|straight|vertical|"
        r"慢|小步|微调|水平|平端|对准|窄边|短边|放低|下探|下半|居中|停顿|观察|平稳|轻|稳夹|柔|垂直|居中|回稳)",
        re.IGNORECASE,
    )

    def lint_text(self, text: str, field_name: str) -> List[LintViolation]:
        violations: List[LintViolation] = []
        if not text:
            return violations

        for rule_id, pattern, message in self.FORBIDDEN_PATTERNS:
            for match in pattern.finditer(text):
                violations.append(
                    LintViolation(
                        field_name=field_name,
                        rule_id=rule_id,
                        matched_text=match.group(0).strip(),
                        message=message,
                    )
                )

        for rule_id, pattern in self.PRIVILEGED_TERMS:
            for match in pattern.finditer(text):
                violations.append(
                    LintViolation(
                        field_name=field_name,
                        rule_id=rule_id,
                        matched_text=match.group(0).strip(),
                        message="Privileged simulator telemetry term is strictly banned from AI experience cards.",
                    )
                )

        return violations

    def validate_card(self, card: ExperienceCard) -> LintResult:
        violations: List[LintViolation] = []
        warnings: List[str] = []

        # 1. Required non-empty qualitative slots
        summary = (card.action_principle.summary or "").strip()
        if not summary:
            violations.append(
                LintViolation(
                    field_name="action_principle.summary",
                    rule_id="EMPTY_PRINCIPLE",
                    matched_text="",
                    message="Action principle summary must be non-empty.",
                )
            )
        elif len(summary) > self.MAX_SUMMARY_CHARS:
            violations.append(
                LintViolation(
                    field_name="action_principle.summary",
                    rule_id="SUMMARY_TOO_LONG",
                    matched_text=f"len={len(summary)}",
                    message=f"Action principle summary must be <= {self.MAX_SUMMARY_CHARS} characters for AI cockpit clarity.",
                )
            )

        if summary and not self.QUALITATIVE_HINTS.search(summary):
            violations.append(
                LintViolation(
                    field_name="action_principle.summary",
                    rule_id="MISSING_QUALITATIVE_ACTION_CUE",
                    matched_text=summary,
                    message="Summary must contain an actionable qualitative control principle (e.g. slow/level/align/lower/pause).",
                )
            )

        if not (card.visual_precursor.normal_cue or "").strip() or not (card.visual_precursor.precursor_cue or "").strip():
            violations.append(
                LintViolation(
                    field_name="visual_precursor",
                    rule_id="INCOMPLETE_PRECURSOR",
                    matched_text="",
                    message="Both normal_cue and precursor_cue must be specified using pure-RGB visual observations.",
                )
            )

        # 2. Lint all textual fields for magic numbers and privileged leakage
        text_fields = [
            ("intent_scope.sub_phase", card.intent_scope.sub_phase),
            ("intent_scope.condition_tag", card.intent_scope.condition_tag),
            ("intent_scope.applicability", card.intent_scope.applicability),
            ("visual_precursor.normal_cue", card.visual_precursor.normal_cue),
            ("visual_precursor.precursor_cue", card.visual_precursor.precursor_cue),
            ("action_principle.summary", card.action_principle.summary),
            ("watchpoint_roi.reason", card.watchpoint_roi.reason),
            ("verification_outcome.success_visual_cue", card.verification_outcome.success_visual_cue),
            ("verification_outcome.failure_visual_cue", card.verification_outcome.failure_visual_cue),
        ]
        for idx, step_text in enumerate(card.action_principle.corrective_steps):
            text_fields.append((f"action_principle.corrective_steps[{idx}]", step_text))

        for fname, content in text_fields:
            violations.extend(self.lint_text(content, fname))

        # 3. Validate watchpoint_roi is pure pixel-space metadata
        if card.watchpoint_roi.camera not in ("head", "side", "wrist"):
            violations.append(
                LintViolation(
                    field_name="watchpoint_roi.camera",
                    rule_id="INVALID_CAMERA",
                    matched_text=str(card.watchpoint_roi.camera),
                    message="Watchpoint ROI camera must be 'head', 'side', or 'wrist'.",
                )
            )
        if card.watchpoint_roi.norm_box is not None:
            box = card.watchpoint_roi.norm_box
            if len(box) != 4 or not all(0.0 <= float(v) <= 1.0 for v in box) or box[0] >= box[2] or box[1] >= box[3]:
                violations.append(
                    LintViolation(
                        field_name="watchpoint_roi.norm_box",
                        rule_id="INVALID_PIXEL_ROI_BOX",
                        matched_text=str(box),
                        message="Watchpoint ROI norm_box must be normalized [u0, v0, u1, v1] inside [0, 1].",
                    )
                )

        if not card.action_principle.corrective_steps:
            warnings.append("No corrective_steps listed; adding 2-3 qualitative steps improves AI adherence.")

        return LintResult(passed=len(violations) == 0, violations=violations, warnings=warnings)

    def sanitize_raw_hint(self, raw_hint: str) -> str:
        """Strip incidental numeric literals from free-form human hints before distillation."""
        cleaned = raw_hint.strip()
        # Replace explicit numeric threshold fragments with qualitative placeholders
        cleaned = re.sub(r"(?:<=|>=|<|>|==|≤|≥)?\s*-?\d+(?:\.\d+)?\s*(?:%|mm|cm|m|deg|rad|px|°|度|毫米|厘米|像素)", "适度幅度", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)?\s*\)", "目标视觉区域", cleaned)
        cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", "", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned
