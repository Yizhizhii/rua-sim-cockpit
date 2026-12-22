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
    normalize_semantic_sub_phase,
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

        # 1) Determine generalizable, object-agnostic physical principle defaults & ROI
        if "water" in hint_lower or "水" in hint_lower or "slosh" in hint_lower or "晃" in hint_lower or "液" in hint_lower:
            default_summary = "搬运开放盛液容器须全程保持手腕水平与低速细步，见液面晃动即停顿回稳后再推进。"
            default_steps = [
                "起步与搬运全程保持手腕水平姿态，避免倾斜引发液面振荡",
                "使用低速与细步长平稳移动，见液面爬壁晃动立即停顿待其回平",
                "抵达目标区域后缓降轻放并平稳松爪",
            ]
            normal_cue = "容器内液面水平平稳，水面线远离器沿且无明显涟漪爬升"
            precursor_cue = "液面明显倾斜爬向器沿并出现剧烈波动反光"
            roi_preset = "wrist_rim_top"
            roi_zoom = 1.6
            roi_reason = "聚焦腕部视角液面与器沿相对状态，及时察觉晃动前兆"
            success_cue = "盛液容器稳立目标托盘内，器沿与桌面干爽无洒水迹"
            failure_cue = "液面翻涌溢出或在桌面留下水滴痕迹"
            macro_id = override_macro_id or "level_slow_carry_step"
            rec_speed = "ultra_slow"
            rec_scale = "fine"
        elif any(tok in hint_lower for tok in ("fragile", "porcelain", "cylinder", "flask", "vial", "glass", "圆柱", "玻璃", "瓶", "光滑", "易碎", "夹碎", "滑落", "陶瓷")):
            default_summary = "光滑易碎物体须居中对准稳固握持区，力度不能过小（防滑落）也不能过大（防夹碎），渐进控力慢速搬运。"
            default_steps = [
                "先多视角核对，将夹爪精确居中对准物体表面摩擦较好、受力对称的稳固区域",
                "控制夹爪力度处于适中区间：力太小光滑表面会打滑，力太大易碎物体会破损",
                "先轻触接触再逐级微调夹力，确认稳固且负载适中后慢速试抬并平稳搬运",
            ]
            normal_cue = "夹爪居中对准物体稳固握持区，以适中力度贴合且物体随起平稳无滑移变形"
            precursor_cue = "夹爪偏离稳固区、夹力过轻导致物体下滑，或夹力过大导致负载飙高破损"
            roi_preset = "wrist_finger_contact"
            roi_zoom = 1.4
            roi_reason = "聚焦腕部居中对齐与接触区域，防止偏抓打滑或夹力过大损坏易碎物体"
            success_cue = "物体完整无损、平稳直立放稳于目标托盘内"
            failure_cue = "物体在指间向下滑脱、受压破损碎裂，或倾倒偏离目标区"
            macro_id = override_macro_id or "controlled_force_grasp"
            rec_speed = "slow"
            rec_scale = "fine"
        elif any(tok in hint_lower for tok in ("mallet", "hammer", "saucepan", "pot", "木锤", "锤", "奶锅", "铜锅", "锅", "柄", "重心", "颈部")):
            default_summary = "抓持偏心重物或带松盖器皿时，须先对正主轴并靠近重心平衡区稳固夹持，保持水平慢速搬运。"
            default_steps = [
                "先水平归正手腕并旋转对齐，令夹爪垂直跨过靠近重心平衡区的稳固握持位",
                "避免强夹超宽重端、偏抓长柄远端或只抓独立上盖，防止力矩失衡翻倾与脱盖",
                "稳固夹紧后微抬试稳，确认整体水平无下垂倾翻再平稳搬运至目标托盘",
            ]
            normal_cue = "两指垂直对称跨于靠近重心平衡区的稳固部位，抬起时器身保持水平"
            precursor_cue = "抓取点偏离重心导致重端下垂翻倾、硬夹过宽部位打滑，或仅抓起独立上盖"
            roi_preset = "wrist_finger_contact"
            roi_zoom = 1.35
            roi_reason = "观察夹爪与重心平衡握持区的居中与垂直对正，防止失衡翻倾或只掀上盖"
            success_cue = "整件物体保持水平与完整，平稳落位目标托盘内"
            failure_cue = "重端因力矩过大下垂翻倾、夹爪打滑，或松盖与主体分离"
            macro_id = override_macro_id or "align_narrow_side_and_low_grasp"
            rec_speed = "slow"
            rec_scale = "fine"
        elif any(tok in hint_lower for tok in ("lunch", "gift", "box", "饭盒", "礼盒", "盒", "盖", "窄")):
            default_summary = "先对正物体窄边与中心平衡位，慢速下探至主体下方稳固夹持，避免偏抓一侧或只抓松盖。"
            default_steps = [
                "将物体居中对准夹爪中心，旋转手腕使两指对称跨过窄边中部",
                "慢速下探至主体稳固区域再闭合夹紧，避免停留在上盖高度只掀盖子",
                "夹紧后微抬停顿确认整体随起无滑移倾斜，再平稳搬运至目标托盘",
            ]
            normal_cue = "两指对称跨于物体窄边正中且落于主体稳固部位"
            precursor_cue = "夹爪偏离物体中心抓偏一侧，或下探不足仅夹住顶部松盖"
            roi_preset = "wrist_finger_contact"
            roi_zoom = 1.35
            roi_reason = "观察两指与物体窄边中心及接触高度，防止偏抓打滑或只掀上盖"
            success_cue = "主体与盖子完整稳妥搬运至目标托盘内"
            failure_cue = "偏抓一侧翻倾打滑，或仅提起了独立上盖"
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
            roi_zoom = 1.5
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
            sub_phase=normalize_semantic_sub_phase(sub_phase),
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
        hint_cam = (roi_focus_hint or {}).get("camera")
        roi_camera: CameraName = hint_cam if hint_cam in ("head", "side", "wrist") else camera
        roi_preset_final = str((roi_focus_hint or {}).get("region_preset") or roi_preset)
        if roi_camera == "wrist" and roi_preset_final.startswith(("head_", "side_")):
            roi_preset_final = roi_preset
        elif roi_camera == "head" and roi_preset_final.startswith(("wrist_", "side_")):
            roi_preset_final = "head_work_zone"
        elif roi_camera == "side" and roi_preset_final.startswith(("wrist_", "head_")):
            roi_preset_final = "side_work_zone"
        roi_slot = WatchpointROISlot(
            camera=roi_camera,
            region_preset=roi_preset_final,
            zoom=float((roi_focus_hint or {}).get("zoom", roi_zoom)),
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

        norm_phase = normalize_semantic_sub_phase(sub_phase)
        # Only freeze an explicit norm_box into WatchpointROI when mentor explicitly selected one;
        # otherwise use the clean task-wide semantic preset so gripper jaws stay in view.
        intent_slot, precursor_slot, principle_slot, roi_slot, verif_slot = self._distill_slots(
            task_name=task_name,
            sub_phase=norm_phase,
            human_hint=human_hint,
            condition_tag=condition_tag,
            camera=camera,
            roi_focus_hint=roi_focus_hint,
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

    def compile_from_failure(
        self,
        task_name: str,
        sub_phase: str,
        failure_reason: str,
        normal_rgb: np.ndarray,
        precursor_rgb: np.ndarray,
        head_rgb: Optional[np.ndarray] = None,
        wrist_rgb: Optional[np.ndarray] = None,
        camera: CameraName = "wrist",
        active_card_id: Optional[str] = None,
        roi_focus_hint: Optional[Dict[str, Any]] = None,
        recent_actions: Optional[List[str]] = None,
        proprio_flags: Optional[Dict[str, Any]] = None,
    ) -> CompilationResult:
        """Distill & persist a qualitative Failure-Avoidance ExperienceCard to disk.

        Triggered when Skydive or the Human Mentor marks a run as ``Task Fail``.
        Strictly zero-privileged (uses ONLY pure RGB + real-robot proprioception flags +
        optional sanitized operator reason), NEVER unlocks an L-C macro, and writes a
        persistent ``failure_avoidance`` branch into the Experience DAG so future episodes
        surface the warning before repeating the same mistake.
        """
        event_id = f"fail_int_{uuid.uuid4().hex[:10]}"
        flags = proprio_flags or {}
        reason_clean = self.linter.sanitize_raw_hint((failure_reason or "").strip())
        low_ctx = f"{task_name} {failure_reason}".lower()
        last_grip = str(flags.get("last_gripper_mode", "")).lower()
        high_load = bool(flags.get("high_load_peak", False))
        crush_sig = bool(flags.get("crush_detected", False))
        lost_contact = bool(flags.get("lost_contact_on_lift", False))
        used_fast = bool(flags.get("used_fast_move", False))

        # 1) Distill concise, object-agnostic, high-generalization physical principles (NOT single-instance logs!)
        if any(k in low_ctx for k in ("fragile", "cylinder", "porcelain", "flask", "vial", "glass", "圆柱", "玻璃", "瓶", "光滑", "易碎", "夹碎", "滑落")):
            is_crush = (
                crush_sig
                or last_grip == "firm_close"
                or high_load
                or any(k in low_ctx for k in ("crush", "shatter", "break", "碎", "太大", "过大", "过重", "夹破", "压碎"))
            )
            if is_crush and not any(k in low_ctx for k in ("滑落", "打滑", "太小", "太轻", "slip")):
                cond_tag = "failure_avoidance_crush"
                auto_summary = "【通用避坑】物体易碎，不能用过大的力度夹取，应轻触后小幅渐进微调夹力，够稳即停。"
                avoid_steps = [
                    "物体易碎，严禁使用过大的夹爪力度硬夹或连续过度加力",
                    "先轻柔闭合接触物体，再小步渐进微调夹力，负载适中即停",
                    "若负载偏高先微松卸载，全程慢速平稳搬运",
                ]
                precursor_override = "夹爪力度过大或负载过高，导致易碎物体受压破损碎裂"
            else:
                cond_tag = "failure_avoidance_slip"
                auto_summary = "【通用避坑】物体表面光滑易滑落，需要尝试更大的夹爪力度来夹紧，并对准受力稳固区域。"
                avoid_steps = [
                    "物体表面很滑容易滑脱，需尝试更大的夹爪力度逐步加紧至稳固接触",
                    "将夹爪居中对准物体表面摩擦较好、受力对称的稳固握持区",
                    "夹紧后先小幅慢抬确认物体无下溜滑移，再平稳搬运",
                ]
                precursor_override = "夹持力度不足或偏离稳固接触区，抬起时光滑物体在指间向下滑落"
        elif "water" in low_ctx or "水" in low_ctx or "液" in low_ctx:
            cond_tag = "failure_avoidance_spill"
            auto_summary = "【通用避坑】开放盛液容器怕急加速与倾斜，移动过快会晃动洒出，须保持水平并低速分段搬运。"
            avoid_steps = [
                "盛液容器不可高速移动或手腕歪斜，易引起液面剧烈晃动溢出",
                "全程保持手腕水平，切换慢速细步长并见晃动即停顿回稳",
            ]
            precursor_override = "液面剧烈爬壁晃动并溢出器沿"
        elif any(k in low_ctx for k in ("mallet", "saucepan", "hammer", "pot", "锤", "锅", "重心", "偏心")):
            cond_tag = "failure_avoidance_tip"
            auto_summary = "【通用避坑】偏心重物或带松盖器皿不可抓偏远端或只抓上盖，须靠近重心平衡位对正稳夹并保持水平。"
            avoid_steps = [
                "偏心物体抓点远离重心会产生过大倾覆力矩，应尽量靠近重端平衡位夹取",
                "带独立松盖的器皿不可只夹顶部盖钮，须稳固夹持主体并保持水平搬运",
            ]
            precursor_override = "抓点偏离重心导致重端下垂翻倾，或仅抓起独立松盖导致分离"
        else:
            cond_tag = "failure_avoidance"
            if used_fast:
                auto_summary = "【通用避坑】高速或粗步长移动易引发碰撞与失稳，精细阶段应降速切细步并多视角确认。"
            elif lost_contact:
                auto_summary = "【通用避坑】物体易滑脱或未抓实，应精准居中对正并适当增大夹持力度，试抬确认稳固再搬运。"
            else:
                auto_summary = "【通用避坑】操作对齐或夹持力度欠妥导致失败，应多视角居中对正并以慢速细步稳妥控制。"
            avoid_steps = [
                "先通过多视角确认夹爪正对物体稳固平衡位置再执行抓取",
                "慢速小步微调并结合夹爪负载与微抬反馈确认稳固后再搬运",
            ]
            precursor_override = "执行阶段出现偏移、滑脱、翻倾或破损等失败前兆"

        # Preserve operator's real sanitized failure lesson first when explicitly provided
        if reason_clean:
            summary = reason_clean if reason_clean.startswith("【") else f"【通用避坑】{reason_clean}"
            if not self.linter.QUALITATIVE_HINTS.search(summary):
                summary = f"{summary}（慢速细致观察执行）"
        else:
            summary = auto_summary
        if len(summary) > ExperienceLinter.MAX_SUMMARY_CHARS:
            summary = summary[: ExperienceLinter.MAX_SUMMARY_CHARS - 1].rstrip(" ，,；;") + "。"

        norm_phase = normalize_semantic_sub_phase(sub_phase)
        intent_slot, precursor_slot, principle_slot, roi_slot, verif_slot = self._distill_slots(
            task_name=task_name,
            sub_phase=norm_phase,
            human_hint=reason_clean or auto_summary,
            condition_tag=cond_tag,
            camera=camera,
            roi_focus_hint=roi_focus_hint,
            override_principle=summary,
            override_macro_id=None,
            demo_actions=None,
        )

        # Explicitly configure as pure, generalizable Failure-Avoidance card (no raw episode trace, no macro unlock!)
        precursor_slot.precursor_cue = precursor_override
        steps: List[str] = []
        if reason_clean:
            for cl in self._split_hint_clauses(reason_clean):
                if cl not in steps:
                    steps.append(cl)
        for s in avoid_steps:
            if len(steps) >= 3:
                break
            if s not in steps:
                steps.append(s)
        principle_slot.summary = summary
        principle_slot.corrective_steps = steps[:3]
        principle_slot.unlocked_macro_id = None
        verif_slot.outcome_gate_passed = False

        card_id = f"fail_{task_name}_{uuid.uuid4().hex[:8]}"
        pair_filename = f"{card_id}_precursor.png"
        pair_path = self.store.vault_dir / pair_filename
        extract_precursor_pair(
            normal_rgb=normal_rgb,
            precursor_rgb=precursor_rgb,
            camera=camera,
            focus_hint=roi_focus_hint,
            save_path=pair_path,
        )
        precursor_slot.pair_image_path = pair_filename

        card = ExperienceCard(
            card_id=card_id,
            intent_scope=intent_slot,
            visual_precursor=precursor_slot,
            action_principle=principle_slot,
            watchpoint_roi=roi_slot,
            verification_outcome=verif_slot,
            source_hint=reason_clean,
        )

        lint_res = self.linter.validate_card(card)
        if not lint_res.passed:
            # Fallback to guaranteed-clean auto summary if sanitized reason still tripped linter
            card.action_principle.summary = auto_summary
            card.action_principle.corrective_steps = avoid_steps[:3]
            card.source_hint = ""
            lint_res = self.linter.validate_card(card)
            if not lint_res.passed:
                return CompilationResult(
                    accepted=False,
                    reason=f"Rejected by de-parameterization linter: {lint_res.summary()}",
                    event_id=event_id,
                )

        # Only penalize an active card if it is NOT already the exact same failure_avoidance lesson
        # (prevents repeated Task Fail clicks from auto-deprecating and cloning the same avoidance card!)
        if active_card_id:
            active_obj = self.store.get_card(active_card_id)
            if active_obj is not None and active_obj.intent_scope.condition_tag != cond_tag:
                self.store.record_card_outcome(active_card_id, human_intervened=True, task_succeeded=False)

        img_vec = compute_image_embedding(
            head_rgb if head_rgb is not None else normal_rgb,
            wrist_rgb if wrist_rgb is not None else precursor_rgb,
        )
        txt_vec = compute_text_embedding(card.all_text_for_embedding())
        stored_card, store_action = self.store.upsert_or_split_card(card, image_vec=img_vec, text_vec=txt_vec)

        self.store.log_intervention(
            InterventionEvent(
                event_id=event_id,
                task_name=task_name,
                sub_phase=sub_phase,
                level="FAIL",
                hint_text=reason_clean or summary,
                active_card_id=active_card_id,
                camera=camera,
                outcome_verified=False,
                compiled_card_id=stored_card.card_id,
            )
        )

        return CompilationResult(
            accepted=True,
            reason=f"Failure lesson persisted ({cond_tag}) via {store_action}.",
            card=stored_card,
            store_action=store_action,
            unlocked_macro_id=None,
            pair_image_path=str(pair_path),
            event_id=event_id,
        )
