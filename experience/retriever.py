"""Dual-key (pure-RGB image + qualitative text) & Condition-DAG Experience Retriever."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from experience.schema import ExperienceContext, RetrievalResult, get_task_family, normalize_semantic_sub_phase
from experience.store import ExperienceStore, compute_image_embedding, compute_text_embedding


class ExperienceRetriever:
    """Retrieves active, reliable ExperienceCards via dual-key embeddings and DAG specificity."""

    def __init__(
        self,
        store: ExperienceStore,
        image_weight: float = 0.40,
        text_weight: float = 0.60,
    ) -> None:
        self.store = store
        self.image_weight = image_weight
        self.text_weight = text_weight

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def retrieve(
        self,
        task_name: str,
        sub_phase: str = "",
        head_rgb: Optional[np.ndarray] = None,
        wrist_rgb: Optional[np.ndarray] = None,
        query_text: str = "",
        condition_hint: str = "",
        top_k: int = 3,
    ) -> List[RetrievalResult]:
        target_family = get_task_family(task_name)
        all_active = self.store.list_cards(include_inactive=False)
        active_cards = [
            c
            for c in all_active
            if c.intent_scope.task_name == task_name
            or get_task_family(c.intent_scope.task_name) == target_family
        ]
        if not active_cards:
            return []

        q_img = compute_image_embedding(head_rgb, wrist_rgb)
        norm_query_phase = normalize_semantic_sub_phase(sub_phase)
        full_query = " | ".join(p for p in (task_name, norm_query_phase, condition_hint, query_text) if p)
        q_txt = compute_text_embedding(full_query)
        img_map, txt_map = self.store.get_embeddings_maps()

        # Recency rank map: newer mentor corrections get a modest freshness tie-breaker
        ordered_by_recency = sorted(active_cards, key=lambda c: (c.updated_at or "", c.created_at or "", c.card_id))
        n_active = len(ordered_by_recency)
        recency_rank = {c.card_id: idx for idx, c in enumerate(ordered_by_recency)}

        results: List[RetrievalResult] = []
        cond_lower = (condition_hint or "").lower().strip()
        phase_lower = norm_query_phase.lower().strip()

        for card in active_cards:
            c_img = img_map.get(card.card_id)
            c_txt = txt_map.get(card.card_id)
            img_sim = self._cosine(q_img, c_img) if c_img is not None else 0.0
            txt_sim = self._cosine(q_txt, c_txt) if c_txt is not None else 0.0

            # Condition & sub-phase specificity bonus (prefers specialized child branches when matched)
            cond_bonus = 0.0
            card_cond = card.intent_scope.condition_tag.lower()
            if cond_lower and (cond_lower in card_cond or card_cond in cond_lower):
                cond_bonus += 0.35
            elif card.parent_id is not None and not cond_lower and "refined" in card_cond:
                cond_bonus += 0.12

            card_phase_lower = normalize_semantic_sub_phase(card.intent_scope.sub_phase).lower().strip()
            if phase_lower and (phase_lower in card_phase_lower or card_phase_lower in phase_lower):
                cond_bonus += 0.15

            is_same_task = card.intent_scope.task_name == task_name
            if is_same_task:
                # Prefer direct same-task cards once taught, while allowing same-family transfer on cold start
                cond_bonus += 0.14

            recency_bonus = 0.06 * (recency_rank[card.card_id] / max(n_active - 1, 1)) if n_active > 1 else 0.0

            # Reliability prior: penalize repeated human interventions on this card
            reliability = 1.0 / (1.0 + 0.35 * card.repeat_intervention_count)
            base_score = self.image_weight * max(img_sim, 0.0) + self.text_weight * max(txt_sim, 0.0) + cond_bonus + recency_bonus
            final_score = base_score * reliability

            results.append(
                RetrievalResult(
                    card=card,
                    score=final_score,
                    image_sim=img_sim,
                    text_sim=txt_sim,
                    condition_bonus=cond_bonus,
                    reliability_weight=reliability,
                    transferred_from=None if is_same_task else card.intent_scope.task_name,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def build_context(
        self,
        task_name: str,
        sub_phase: str,
        head_rgb: Optional[np.ndarray],
        wrist_rgb: Optional[np.ndarray],
        active_human_hint: str = "",
        condition_hint: str = "",
        unlocked_macros: Optional[List[dict]] = None,
        top_k: int = 3,
    ) -> ExperienceContext:
        retrieved = self.retrieve(
            task_name=task_name,
            sub_phase=sub_phase,
            head_rgb=head_rgb,
            wrist_rgb=wrist_rgb,
            query_text=active_human_hint,
            condition_hint=condition_hint,
            top_k=top_k,
        )
        return ExperienceContext(
            task_name=task_name,
            sub_phase=sub_phase,
            retrieved=retrieved,
            active_human_hint=active_human_hint,
            unlocked_macros=list(unlocked_macros or []),
        )
