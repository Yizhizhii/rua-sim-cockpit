"""De-parameterized Experience Compiler.

Compiles human interventions (M1 hint + M2/M3 recovery trajectory + pre/trigger pure RGB
frames) into validated 5-slot ExperienceCards AFTER physical outcome gating passes,
auto-extracts 256x256 [Normal | Precursor] RGB comparison crops to vault/, writes dual-key
embeddings + condition-splitting DAG nodes, and unlocks matching L-C closed-loop macros.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from experience.linter import ExperienceLinter
from experience.macro_registry import MacroRegistry
from experience.roi_cropper import extract_precursor_pair
from experience.schema import (
    ActionPrincipleSlot,
    CameraName,
    ExperienceCard,
    IntentScopeSlot,
    InterventionEvent,
    InterventionLevel,
    VerificationOutcomeSlot,
    VisualPrecursorSlot,
    WatchpointROISlot,
)
from experience.store import ExperienceStore, compute_image_embedding, compute_text_embedding


@dataclass
class CompilationResult:
    accepted: bool
    reason: str
    card: Optional[ExperienceCard] = None
    store_action: str = ""
    unlocked_macro_id: Optional[str] = None
    pair_image_path: str = ""
    event_id: str = ""


class ExperienceCompiler:
    """Outcome-gated experience distiller ensuring zero magic numbers & pure-RGB precursors."""

    def __init__(
        self,
        store: ExperienceStore,
        macro_registry: Optional[MacroRegistry] = None,
        linter: Optional[ExperienceLinter] = None,
    ) -> None:
        self.store = store
        self.macro_registry = macro_registry or MacroRegistry()
        self.linter = linter or store.linter

    @staticmethod
    def _split_hint_clauses(hint_text: str) -> List[str]:
        import re

        raw_parts = re.split(r"[。；;！!\n]+", (hint_text or "").strip())
        clauses: List[str] = []
        for p in raw_parts:
            c = p.strip(" ，,、")
            if len(c) >= 4:
                clauses.append(c)
        return clauses[:4]

    @staticmethod
    def _summarize_demo_actions(demo_actions: Optional[List[str]]) -> Optional[str]:
        if not demo_actions:
            return None
        deduped: List[str] = []
        for act in demo_actions:
            lbl = str(act or "").strip()
            if not lbl:
                continue
            if not deduped or deduped[-1] != lbl:
                deduped.append(lbl)
        if not deduped:
            return None
        return "人类示范动作序：" + " -> ".join(deduped[:7])

    def _distill_slots(
        self,
        task_name: str,
        sub_phase: str,
        human_hint: str,
        condition_tag: str,
        camera: CameraName,
        roi_focus_hint: Optional[Dict[str, Any]],
        override_principle: Optional[str] = None,
        override_macro_id: Optional[str] = None,
        demo_actions: Optional[List[str]] = None,
    ) -> Tuple[IntentScopeSlot, VisualPrecursorSlot, ActionPrincipleSlot, WatchpointROISlot, VerificationOutcomeSlot]:
        hint_clean = self.linter.sanitize_raw_hint(human_hint)
        hint_lower = f"{task_name} {sub_phase} {human_hint}".lower()

        # 1) Determine task-aware visual precursor cues, ROI defaults & macro unlock
        if "water" in hint_lower or "水" in hint_lower or "slosh" in hint_lower or "晃" in hint_lower:
            default_summary = "保持手腕水平、切小步慢速移动，见液面爬壁即停顿回稳后再推进。"
            default_steps = [
                "先将手腕保持水平姿态再起步搬运",
                "切换细步长与慢速模式平稳横移",
                "若腕部局部窗见液面倾斜晃动，立刻停顿观察待水面回平再继续",
                "抵达目标托盘上方后缓降轻放并平稳松爪",
            ]
            normal_cue = "杯口液面水平安静，水面线远离杯沿且无涟漪爬升"
            precursor_cue = "液面明显倾斜爬向杯沿并出现剧烈波动反光"
            roi_preset = "wrist_rim_top"
            roi_reason = "紧盯腕部视角杯口液面与杯沿相对位置，及早发现晃动前兆"
            success_cue = "水杯稳立目标托盘内，桌面与杯沿干爽无洒水迹"
            failure_cue = "杯口液面翻涌溢出或在桌面留下水滴痕迹"
            macro_id = override_macro_id or "level_slow_carry_step"
            rec_speed = "ultra_slow"
            rec_scale = "fine"
        elif "lunch" in hint_lower or "box" in hint_lower or "饭盒" in hint_lower or "盖" in hint_lower or "窄" in hint_lower:
            default_summary = "先旋转手腕对准饭盒窄边，放低夹爪至盒身下半段居中稳夹，微抬确认不掀盖再搬运。"
            default_steps = [
                "通过腕部视角观察饭盒长短边轮廓，旋转手腕使夹爪跨向较窄一侧",
                "打开夹爪居中对齐盒身，慢速下探至盒盖接缝下方的盒身下半段",
                "使用稳夹闭合后先微抬停顿观察，确认盒身与盒盖整体随起无滑移",
                "保持平稳搬运至目标托盘后缓降释放",
            ]
            normal_cue = "夹爪指尖跨于饭盒窄边两侧并低位贴合盒身中下段"
            precursor_cue = "夹爪顶在长边外侧或停在盒盖上沿，起升时仅盒盖被掀动分离"
            roi_preset = "wrist_finger_contact"
            roi_reason = "聚焦腕部夹爪指尖与饭盒侧壁/盒盖接缝接触区，防止长边顶开或只掀盒盖"
            success_cue = "盒盖与盒身完整稳妥搬运至右侧目标托盘且无分离倾翻"
            failure_cue = "夹爪空夹打滑，或仅抓起盒盖而盒身滞留原地"
            macro_id = override_macro_id or "align_narrow_side_and_low_grasp"
            rec_speed = "slow"
            rec_scale = "fine"
        else:
            default_summary = "保持姿态水平、切小步慢速精准对齐后再稳步执行。"
            default_steps = [
                "放慢移动速度并切换小步长微调",
                "依据局部放大窗观察接触与对齐状态后再推进",
                "异常前兆出现时立即停顿回稳",
            ]
            normal_cue = "操作区域视觉对齐平稳，接触关系清晰稳定"
            precursor_cue = "局部画面出现偏移、倾斜或不稳定晃动前兆"
            roi_preset = "wrist_center" if camera == "wrist" else "head_work_zone"
            roi_reason = "放大关注操作接触区域纯RGB画面以便提前发现视觉异常"
            success_cue = "目标物体平稳到达目标位置且状态完整"
            failure_cue = "操作偏移、滑脱或状态不稳定"
            macro_id = override_macro_id or "gentle_set_down_and_release"
            rec_speed = "slow"
            rec_scale = "fine"

        # 2) PRESERVE real human M1 wording (never silently discard it with boilerplate!)
        if override_principle:
            summary = override_principle.strip()
        elif hint_clean:
            summary = hint_clean
            if not ExperienceLinter.QUALITATIVE_HINTS.search(summary):
                summary = f"慢速小步观察执行：{summary}"
        else:
            summary = default_summary

        if len(summary) > ExperienceLinter.MAX_SUMMARY_CHARS:
            summary = summary[: ExperienceLinter.MAX_SUMMARY_CHARS - 1].rstrip(" ，,；;") + "。"

        # 3) Build corrective_steps prioritizing human's real clauses + qualitative M2 demo trace
        steps: List[str] = []
        demo_summary = self._summarize_demo_actions(demo_actions)
        if demo_summary:
            steps.append(demo_summary)
        for cl in self._split_hint_clauses(hint_clean):
            if cl not in steps:
                steps.append(cl)
        for ds in default_steps:
            if len(steps) >= 4:
                break
            if ds not in steps:
                steps.append(ds)
        steps = steps[:4]

        intent_slot = IntentScopeSlot(
            task_name=task_name,
            sub_phase=sub_phase or "execution",
            condition_tag=condition_tag or "default",
            applicability=hint_clean or summary,
        )
        precursor_slot = VisualPrecursorSlot(
            camera=camera,
            normal_cue=normal_cue,
            precursor_cue=precursor_cue,
            pair_image_path="",
        )
        principle_slot = ActionPrincipleSlot(
            summary=summary,
            corrective_steps=steps,
            recommended_speed=rec_speed,  # type: ignore[arg-type]
            recommended_step_scale=rec_scale,  # type: ignore[arg-type]
            unlocked_macro_id=macro_id,
        )
        roi_slot = WatchpointROISlot(
            camera=camera,
            region_preset=(roi_focus_hint or {}).get("region_preset", roi_preset),
            zoom=float((roi_focus_hint or {}).get("zoom", 2.8)),
            norm_box=(roi_focus_hint or {}).get("norm_box"),
            reason=roi_reason,
        )
        verif_slot = VerificationOutcomeSlot(
            success_visual_cue=success_cue,
            failure_visual_cue=failure_cue,
            outcome_gate_passed=True,
        )
        return intent_slot, precursor_slot, principle_slot, roi_slot, verif_slot

    def compile_from_intervention(
        self,
        task_name: str,
        sub_phase: str,
        intervention_level: InterventionLevel,
        human_hint: str,
        normal_rgb: np.ndarray,
        precursor_rgb: np.ndarray,
        outcome_verified: bool,
        head_rgb: Optional[np.ndarray] = None,
        wrist_rgb: Optional[np.ndarray] = None,
        camera: CameraName = "wrist",
        condition_tag: str = "default",
        active_card_id: Optional[str] = None,
        roi_focus_hint: Optional[Dict[str, Any]] = None,
        override_principle: Optional[str] = None,
        override_macro_id: Optional[str] = None,
        demo_actions: Optional[List[str]] = None,
        strict_hint_lint: bool = True,
    ) -> CompilationResult:
        """Outcome-gated compilation: only distills & unlocks macro if physical outcome passed."""
        event_id = f"int_{uuid.uuid4().hex[:10]}"

        # Always log the intervention event
        if not outcome_verified:
            self.store.log_intervention(
                InterventionEvent(
                    event_id=event_id,
                    task_name=task_name,
                    sub_phase=sub_phase,
                    level=intervention_level,
                    hint_text=human_hint,
                    active_card_id=active_card_id,
                    camera=camera,
                    outcome_verified=False,
                    compiled_card_id=None,
                )
            )
            if active_card_id:
                self.store.record_card_outcome(active_card_id, human_intervened=True, task_succeeded=False)
            return CompilationResult(
                accepted=False,
                reason="Physical outcome gate did not pass; experience card not committed.",
                event_id=event_id,
            )

        # Reject raw M1 hints that explicitly contain magic numbers or privileged terms
        if strict_hint_lint and (human_hint or "").strip():
            raw_violations = self.linter.lint_text(human_hint, "human_hint")
            if raw_violations:
                bad_tokens = ", ".join(sorted({v.matched_text for v in raw_violations}))
                suggested = self.linter.sanitize_raw_hint(human_hint)
                self.store.log_intervention(
                    InterventionEvent(
                        event_id=event_id,
                        task_name=task_name,
                        sub_phase=sub_phase,
                        level=intervention_level,
                        hint_text=human_hint,
                        active_card_id=active_card_id,
                        camera=camera,
                        outcome_verified=False,
                        compiled_card_id=None,
                    )
                )
                return CompilationResult(
                    accepted=False,
                    reason=f"Rejected by de-parameterization linter (forbidden literal: {bad_tokens}). Suggested qualitative rewrite: {suggested}",
                    event_id=event_id,
                )

        # If an existing card was active and still required human intervention, track repeat stats
        if active_card_id:
            self.store.record_card_outcome(active_card_id, human_intervened=True, task_succeeded=True)

        card_id = f"exp_{task_name}_{uuid.uuid4().hex[:8]}"
        pair_filename = f"{card_id}_precursor.png"
        pair_path = self.store.vault_dir / pair_filename

        # Auto-extract 256x256 [Normal | Precursor] pure-RGB frame-diff comparison card
        _, crop_meta = extract_precursor_pair(
            normal_rgb=normal_rgb,
            precursor_rgb=precursor_rgb,
            camera=camera,
            focus_hint=roi_focus_hint,
            save_path=pair_path,
        )

        intent_slot, precursor_slot, principle_slot, roi_slot, verif_slot = self._distill_slots(
            task_name=task_name,
            sub_phase=sub_phase,
            human_hint=human_hint,
            condition_tag=condition_tag,
            camera=camera,
            roi_focus_hint=roi_focus_hint or {"norm_box": crop_meta["norm_box"]},
            override_principle=override_principle,
            override_macro_id=override_macro_id,
            demo_actions=demo_actions,
        )
        precursor_slot.pair_image_path = pair_filename

        card = ExperienceCard(
            card_id=card_id,
            intent_scope=intent_slot,
            visual_precursor=precursor_slot,
            action_principle=principle_slot,
            watchpoint_roi=roi_slot,
            verification_outcome=verif_slot,
            source_hint=self.linter.sanitize_raw_hint(human_hint),
        )

        # Hard de-parameterization lint check
        lint_res = self.linter.validate_card(card)
        if not lint_res.passed:
            return CompilationResult(
                accepted=False,
                reason=f"Rejected by de-parameterization linter: {lint_res.summary()}",
                event_id=event_id,
            )

        # Compute dual-key pure-RGB image + qualitative text embeddings
        img_vec = compute_image_embedding(
            head_rgb if head_rgb is not None else normal_rgb,
            wrist_rgb if wrist_rgb is not None else precursor_rgb,
        )
        txt_vec = compute_text_embedding(card.all_text_for_embedding())

        stored_card, store_action = self.store.upsert_or_split_card(card, image_vec=img_vec, text_vec=txt_vec)

        # Unlock L-C closed-loop macro dynamically
        unlocked_macro_id = stored_card.action_principle.unlocked_macro_id
        if unlocked_macro_id:
            self.macro_registry.unlock(unlocked_macro_id, stored_card.card_id)

        self.store.log_intervention(
            InterventionEvent(
                event_id=event_id,
                task_name=task_name,
                sub_phase=sub_phase,
                level=intervention_level,
                hint_text=human_hint,
                active_card_id=active_card_id,
                camera=camera,
                outcome_verified=True,
                compiled_card_id=stored_card.card_id,
            )
        )

        return CompilationResult(
            accepted=True,
            reason=f"Compiled & stored ({store_action})",
            card=stored_card,
            store_action=store_action,
            unlocked_macro_id=unlocked_macro_id,
            pair_image_path=str(pair_path),
            event_id=event_id,
        )
