"""Three-component hybrid Experience Store:
1) graph.sqlite  - Condition-splitting DAG + hit / repeat-intervention statistics
2) embeddings.npz - Dual-key (pure-RGB image + qualitative text) L2-normalized vectors
3) cards/*.json  - Validated 5-slot de-parameterized ExperienceCard JSON files
4) vault/*.png   - 256x256 [Normal | Precursor] RGB comparison thumbnails
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image

from experience.linter import ExperienceLinter
from experience.schema import ExperienceCard, InterventionEvent, normalize_semantic_sub_phase, utc_now_iso

IMAGE_EMBED_DIM = 128
TEXT_EMBED_DIM = 256


def compute_image_embedding(
    head_rgb: Optional[np.ndarray],
    wrist_rgb: Optional[np.ndarray],
) -> np.ndarray:
    """Pure-RGB offline deterministic 128-dim visual feature vector (zero external API)."""
    parts: List[np.ndarray] = []
    for img in (head_rgb, wrist_rgb):
        if img is None:
            parts.append(np.zeros(64, dtype=np.float32))
            continue
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] < 3:
            parts.append(np.zeros(64, dtype=np.float32))
            continue
        small = np.asarray(
            Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB").resize((32, 32), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        # 1) 4x4 spatial mean RGB (48 dims -> compress to 24 dims via 2x2 + center)
        # 2x2 quadrants RGB mean (12) + center 16x16 RGB mean/std (6)
        q_feats = []
        for r0, r1 in ((0, 16), (16, 32)):
            for c0, c1 in ((0, 16), (16, 32)):
                q_feats.append(small[r0:r1, c0:c1].mean(axis=(0, 1)))
        center = small[8:24, 8:24]
        q_feats.append(center.mean(axis=(0, 1)))
        q_feats.append(center.std(axis=(0, 1)))
        spatial = np.concatenate(q_feats)  # 18 dims

        # 2) Color histograms per RGB channel (3 x 10 = 30 dims)
        hists = [np.histogram(small[:, :, ch], bins=10, range=(0.0, 1.0))[0].astype(np.float32) for ch in range(3)]
        hist_vec = np.concatenate(hists)
        hist_vec /= max(float(np.sum(hist_vec)), 1e-6)

        # 3) Edge-orientation / gradient energy in 4x4 grid (16 dims)
        gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        grad = gx + gy
        grad_grid = grad.reshape(4, 8, 4, 8).mean(axis=(1, 3)).reshape(-1)  # 16 dims

        feat = np.concatenate([spatial, hist_vec, grad_grid]).astype(np.float32)  # 18+30+16 = 64 dims
        parts.append(feat)

    vec = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def compute_text_embedding(text: str) -> np.ndarray:
    """Offline multilingual (Chinese + English) 256-dim hashed n-gram L2 vector."""
    vec = np.zeros(TEXT_EMBED_DIM, dtype=np.float32)
    clean = " ".join((text or "").lower().strip().split())
    if not clean:
        return vec

    tokens: List[str] = []
    # Word tokens
    for tok in clean.replace("|", " ").replace(",", " ").replace("，", " ").replace("。", " ").split():
        if tok:
            tokens.append(f"w:{tok}")
    # Character bigrams & trigrams (handles Chinese & English subwords seamlessly)
    compact = clean.replace(" ", "")
    for n in (2, 3):
        for i in range(max(0, len(compact) - n + 1)):
            tokens.append(f"c{n}:{compact[i : i + n]}")

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "little")
        idx = h_int % TEXT_EMBED_DIM
        sign = 1.0 if ((h_int >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


class ExperienceStore:
    """Manages graph.sqlite, embeddings.npz, cards/*.json, and vault/*.png."""

    AUTO_DEPRECATE_REPEAT_THRESHOLD = 2

    def __init__(self, root_dir: str | Path, linter: Optional[ExperienceLinter] = None) -> None:
        self.root_dir = Path(root_dir)
        self.cards_dir = self.root_dir / "cards"
        self.vault_dir = self.root_dir / "vault"
        self.db_path = self.root_dir / "graph.sqlite"
        self.emb_path = self.root_dir / "embeddings.npz"
        self.linter = linter or ExperienceLinter()

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.cards_dir.mkdir(parents=True, exist_ok=True)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        if not self.emb_path.exists():
            self._save_embeddings({}, {})

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cards (
                    card_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    task_name TEXT NOT NULL,
                    sub_phase TEXT NOT NULL,
                    condition_tag TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    repeat_intervention_count INTEGER NOT NULL DEFAULT 0,
                    consecutive_repeat_interventions INTEGER NOT NULL DEFAULT 0,
                    macro_id TEXT,
                    precursor_pair_path TEXT,
                    card_json_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dag_edges (
                    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_id TEXT NOT NULL,
                    child_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    condition_predicate TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS intervention_logs (
                    event_id TEXT PRIMARY KEY,
                    task_name TEXT NOT NULL,
                    sub_phase TEXT NOT NULL,
                    level TEXT NOT NULL,
                    hint_text TEXT,
                    active_card_id TEXT,
                    camera TEXT,
                    outcome_verified INTEGER NOT NULL DEFAULT 0,
                    compiled_card_id TEXT,
                    timestamp TEXT NOT NULL
                );
                """
            )

    def _load_embeddings(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if not self.emb_path.exists():
            return {}, {}
        with np.load(str(self.emb_path), allow_pickle=False) as data:
            ids = list(data["card_ids"].tolist()) if "card_ids" in data and data["card_ids"].size > 0 else []
            img_arr = data["image_vecs"] if "image_vecs" in data else np.zeros((0, IMAGE_EMBED_DIM), dtype=np.float32)
            txt_arr = data["text_vecs"] if "text_vecs" in data else np.zeros((0, TEXT_EMBED_DIM), dtype=np.float32)
        img_map = {cid: img_arr[i].astype(np.float32) for i, cid in enumerate(ids)}
        txt_map = {cid: txt_arr[i].astype(np.float32) for i, cid in enumerate(ids)}
        return img_map, txt_map

    def _save_embeddings(self, img_map: Dict[str, np.ndarray], txt_map: Dict[str, np.ndarray]) -> None:
        ids = sorted(set(img_map.keys()) | set(txt_map.keys()))
        if ids:
            img_arr = np.stack([img_map.get(cid, np.zeros(IMAGE_EMBED_DIM, dtype=np.float32)) for cid in ids], axis=0)
            txt_arr = np.stack([txt_map.get(cid, np.zeros(TEXT_EMBED_DIM, dtype=np.float32)) for cid in ids], axis=0)
            id_arr = np.array(ids, dtype="<U128")
        else:
            img_arr = np.zeros((0, IMAGE_EMBED_DIM), dtype=np.float32)
            txt_arr = np.zeros((0, TEXT_EMBED_DIM), dtype=np.float32)
            id_arr = np.array([], dtype="<U128")
        np.savez(str(self.emb_path), card_ids=id_arr, image_vecs=img_arr, text_vecs=txt_arr)

    def _write_card_json(self, card: ExperienceCard) -> Path:
        path = self.cards_dir / f"{card.card_id}.json"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(card.to_dict(), ensure_ascii=False, indent=2) + "\n")
        return path

    def get_card(self, card_id: str) -> Optional[ExperienceCard]:
        path = self.cards_dir / f"{card_id}.json"
        if not path.exists():
            return None
        return ExperienceCard.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_cards(self, task_name: Optional[str] = None, include_inactive: bool = True) -> List[ExperienceCard]:
        sql = "SELECT card_id FROM cards"
        params: List[Any] = []
        clauses: List[str] = []
        if task_name:
            clauses.append("task_name = ?")
            params.append(task_name)
        if not include_inactive:
            clauses.append("status = 'active'")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        cards: List[ExperienceCard] = []
        for row in rows:
            c = self.get_card(row["card_id"])
            if c is not None:
                cards.append(c)
        return cards

    def list_edges(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT edge_id, parent_id, child_id, edge_type, condition_predicate, created_at FROM dag_edges ORDER BY edge_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def _upsert_card_record(
        self,
        card: ExperienceCard,
        image_vec: Optional[np.ndarray] = None,
        text_vec: Optional[np.ndarray] = None,
    ) -> None:
        json_path = self._write_card_json(card)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cards (
                    card_id, parent_id, task_name, sub_phase, condition_tag, status,
                    hit_count, success_count, repeat_intervention_count,
                    consecutive_repeat_interventions, macro_id, precursor_pair_path,
                    card_json_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(card_id) DO UPDATE SET
                    parent_id=excluded.parent_id,
                    condition_tag=excluded.condition_tag,
                    status=excluded.status,
                    hit_count=excluded.hit_count,
                    success_count=excluded.success_count,
                    repeat_intervention_count=excluded.repeat_intervention_count,
                    consecutive_repeat_interventions=excluded.consecutive_repeat_interventions,
                    macro_id=excluded.macro_id,
                    precursor_pair_path=excluded.precursor_pair_path,
                    card_json_path=excluded.card_json_path,
                    updated_at=excluded.updated_at
                """,
                (
                    card.card_id,
                    card.parent_id,
                    card.intent_scope.task_name,
                    card.intent_scope.sub_phase,
                    card.intent_scope.condition_tag,
                    card.status,
                    card.hit_count,
                    card.success_count,
                    card.repeat_intervention_count,
                    card.consecutive_repeat_interventions,
                    card.action_principle.unlocked_macro_id,
                    card.visual_precursor.pair_image_path,
                    str(json_path),
                    card.created_at,
                    card.updated_at,
                ),
            )
        img_map, txt_map = self._load_embeddings()
        if image_vec is not None:
            img_map[card.card_id] = image_vec.astype(np.float32)
        elif card.card_id not in img_map:
            img_map[card.card_id] = np.zeros(IMAGE_EMBED_DIM, dtype=np.float32)
        txt_map[card.card_id] = (
            text_vec.astype(np.float32) if text_vec is not None else compute_text_embedding(card.all_text_for_embedding())
        )
        self._save_embeddings(img_map, txt_map)

    def _add_edge(self, parent_id: str, child_id: str, edge_type: str, condition_predicate: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dag_edges (parent_id, child_id, edge_type, condition_predicate, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (parent_id, child_id, edge_type, condition_predicate, utc_now_iso()),
            )

    @staticmethod
    def _is_conflicting(existing: ExperienceCard, incoming: ExperienceCard) -> bool:
        """Detect whether two cards in the same scope prescribe distinct/conflicting behavior."""
        if existing.card_id == incoming.card_id:
            return False
        same_summary = existing.action_principle.summary.strip() == incoming.action_principle.summary.strip()
        same_speed = existing.action_principle.recommended_speed == incoming.action_principle.recommended_speed
        same_scale = existing.action_principle.recommended_step_scale == incoming.action_principle.recommended_step_scale
        same_macro = existing.action_principle.unlocked_macro_id == incoming.action_principle.unlocked_macro_id
        return not (same_summary and same_speed and same_scale and same_macro)

    def upsert_or_split_card(
        self,
        card: ExperienceCard,
        image_vec: Optional[np.ndarray] = None,
        text_vec: Optional[np.ndarray] = None,
    ) -> Tuple[ExperienceCard, str]:
        """Validate card via hard linter, then insert or perform DAG condition-split on conflict.

        Returns (stored_card, action_taken) where action_taken in:
          'inserted', 'updated_same', 'split_conflict_node', 'split_specialized_branch'.
        """
        lint_res = self.linter.validate_card(card)
        if not lint_res.passed:
            raise ValueError(f"ExperienceCard rejected by de-parameterization linter:\n{lint_res.summary()}")

        target_phase = normalize_semantic_sub_phase(card.intent_scope.sub_phase)
        existing_active = [
            c
            for c in self.list_cards(task_name=card.intent_scope.task_name, include_inactive=False)
            if normalize_semantic_sub_phase(c.intent_scope.sub_phase) == target_phase
            and c.card_id != card.card_id
        ]

        # Case 1: Existing active card with same condition_tag -> check conflict
        same_cond = [c for c in existing_active if c.intent_scope.condition_tag == card.intent_scope.condition_tag]
        if same_cond:
            prev = same_cond[-1]
            if not self._is_conflicting(prev, card):
                # Same principle; merge latest corrective steps, source hint, ROI & precursor image cleanly
                prev.updated_at = utc_now_iso()
                prev.intent_scope.sub_phase = target_phase
                if card.source_hint:
                    prev.source_hint = card.source_hint
                if card.action_principle.corrective_steps:
                    prev.action_principle.corrective_steps = list(card.action_principle.corrective_steps)
                prev.watchpoint_roi = card.watchpoint_roi
                if card.visual_precursor.pair_image_path:
                    prev.visual_precursor.pair_image_path = card.visual_precursor.pair_image_path
                self._upsert_card_record(prev, image_vec=image_vec, text_vec=text_vec)
                return prev, "updated_same"

            # Conflict detected -> DO NOT OVERWRITE! Split parent into two condition branches.
            now = utc_now_iso()
            prev.status = "split"
            prev.updated_at = now
            self._upsert_card_record(prev)

            # Preserve prior behavior as a dedicated sibling child node
            prior_child_dict = prev.to_dict()
            prior_child_dict["card_id"] = f"{prev.card_id}_branch_a"
            prior_child_dict["parent_id"] = prev.card_id
            prior_child_dict["status"] = "active"
            prior_child_dict["intent_scope"]["condition_tag"] = f"{prev.intent_scope.condition_tag}_prior"
            prior_child_dict["updated_at"] = now
            prior_child = ExperienceCard.from_dict(prior_child_dict)

            # Incoming conflicting rule becomes sibling branch B with distinct condition tag
            card.parent_id = prev.card_id
            card.status = "active"
            if card.intent_scope.condition_tag == prev.intent_scope.condition_tag:
                card.intent_scope.condition_tag = f"{card.intent_scope.condition_tag}_refined"
            card.updated_at = now

            img_map, _ = self._load_embeddings()
            prior_img_vec = img_map.get(prev.card_id)
            self._upsert_card_record(prior_child, image_vec=prior_img_vec)
            self._upsert_card_record(card, image_vec=image_vec, text_vec=text_vec)

            self._add_edge(prev.card_id, prior_child.card_id, "split_condition", prior_child.intent_scope.condition_tag)
            self._add_edge(prev.card_id, card.card_id, "split_condition", card.intent_scope.condition_tag)
            return card, "split_conflict_node"

        # Case 2: Existing active card in same phase with DIFFERENT condition_tag -> add specialized child node
        if existing_active:
            parent = existing_active[0]
            card.parent_id = parent.card_id
            card.status = "active"
            card.updated_at = utc_now_iso()
            self._upsert_card_record(card, image_vec=image_vec, text_vec=text_vec)
            self._add_edge(parent.card_id, card.card_id, "split_condition", card.intent_scope.condition_tag)
            return card, "split_specialized_branch"

        # Case 3: Fresh root node
        card.status = "active"
        card.updated_at = utc_now_iso()
        self._upsert_card_record(card, image_vec=image_vec, text_vec=text_vec)
        return card, "inserted"

    def record_card_outcome(
        self,
        card_id: str,
        human_intervened: bool,
        task_succeeded: bool,
    ) -> Optional[ExperienceCard]:
        """Update hit/repeat-intervention stats and self-heal (auto-deprecate after 2 consecutive repeats)."""
        card = self.get_card(card_id)
        if card is None:
            return None

        card.hit_count += 1
        if human_intervened:
            card.repeat_intervention_count += 1
            card.consecutive_repeat_interventions += 1
            if card.consecutive_repeat_interventions >= self.AUTO_DEPRECATE_REPEAT_THRESHOLD:
                card.status = "deprecated"
        else:
            if task_succeeded:
                card.success_count += 1
                card.consecutive_repeat_interventions = 0

        card.updated_at = utc_now_iso()
        self._upsert_card_record(card)
        return card

    def log_intervention(self, event: InterventionEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO intervention_logs (
                    event_id, task_name, sub_phase, level, hint_text,
                    active_card_id, camera, outcome_verified, compiled_card_id, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.task_name,
                    event.sub_phase,
                    event.level,
                    event.hint_text,
                    event.active_card_id,
                    event.camera,
                    1 if event.outcome_verified else 0,
                    event.compiled_card_id,
                    event.timestamp,
                ),
            )

    def list_interventions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM intervention_logs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_embeddings_maps(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        return self._load_embeddings()

    def delete_card(self, card_id: str) -> Dict[str, Any]:
        """Delete a single ExperienceCard across SQLite, JSON, embeddings.npz, DAG edges, and unreferenced vault PNG."""
        safe_id = Path(str(card_id or "")).name
        if not safe_id or safe_id != str(card_id):
            return {"deleted": False, "card_id": str(card_id), "reason": "Invalid card_id"}

        with self._connect() as conn:
            row = conn.execute(
                "SELECT card_id, task_name, precursor_pair_path, card_json_path FROM cards WHERE card_id = ?",
                (safe_id,),
            ).fetchone()
            if row is None:
                return {"deleted": False, "card_id": safe_id, "reason": "Card not found"}

            task_name = str(row["task_name"])
            pair_path = str(row["precursor_pair_path"] or "")
            child_rows = conn.execute("SELECT card_id FROM cards WHERE parent_id = ?", (safe_id,)).fetchall()
            child_ids = [str(r["card_id"]) for r in child_rows]

            conn.execute("UPDATE cards SET parent_id = NULL WHERE parent_id = ?", (safe_id,))
            conn.execute("DELETE FROM dag_edges WHERE parent_id = ? OR child_id = ?", (safe_id, safe_id))
            conn.execute("DELETE FROM cards WHERE card_id = ?", (safe_id,))

            remaining_pair_refs = 0
            if pair_path:
                remaining_pair_refs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM cards WHERE precursor_pair_path = ?",
                        (pair_path,),
                    ).fetchone()[0]
                )

        # Keep child JSON files consistent when parent is removed
        for cid in child_ids:
            child_card = self.get_card(cid)
            if child_card is not None and child_card.parent_id == safe_id:
                child_card.parent_id = None
                self._write_card_json(child_card)

        # Remove card JSON file
        json_file = self.cards_dir / f"{safe_id}.json"
        if json_file.exists():
            try:
                json_file.unlink()
            except OSError:
                pass

        # Remove from dual-key embeddings
        img_map, txt_map = self._load_embeddings()
        changed_emb = False
        if safe_id in img_map:
            del img_map[safe_id]
            changed_emb = True
        if safe_id in txt_map:
            del txt_map[safe_id]
            changed_emb = True
        if changed_emb:
            self._save_embeddings(img_map, txt_map)

        # Remove precursor PNG only when no other card references it
        removed_img = False
        if pair_path and remaining_pair_refs == 0:
            vault_target = self.vault_dir / Path(pair_path).name
            if vault_target.exists() and vault_target.is_file():
                try:
                    vault_target.unlink()
                    removed_img = True
                except OSError:
                    pass

        return {
            "deleted": True,
            "card_id": safe_id,
            "task_name": task_name,
            "removed_precursor_image": removed_img,
        }

    def clear_cards(
        self,
        task_name: Optional[str] = None,
        clear_interventions: bool = False,
    ) -> Dict[str, Any]:
        """Delete all ExperienceCards (optionally scoped to a single task_name) cleanly."""
        with self._connect() as conn:
            if task_name:
                rows = conn.execute("SELECT card_id FROM cards WHERE task_name = ?", (task_name,)).fetchall()
            else:
                rows = conn.execute("SELECT card_id FROM cards").fetchall()
        card_ids = [str(r["card_id"]) for r in rows]

        deleted_ids: List[str] = []
        for cid in card_ids:
            res = self.delete_card(cid)
            if res.get("deleted"):
                deleted_ids.append(cid)

        # Clean up any orphaned vault PNGs when clearing everything
        if task_name is None:
            with self._connect() as conn:
                ref_rows = conn.execute("SELECT precursor_pair_path FROM cards WHERE precursor_pair_path IS NOT NULL").fetchall()
            referenced = {Path(str(r["precursor_pair_path"])).name for r in ref_rows if r["precursor_pair_path"]}
            for png in self.vault_dir.glob("*.png"):
                if png.name not in referenced:
                    try:
                        png.unlink()
                    except OSError:
                        pass

        if clear_interventions:
            with self._connect() as conn:
                if task_name:
                    conn.execute("DELETE FROM intervention_logs WHERE task_name = ?", (task_name,))
                else:
                    conn.execute("DELETE FROM intervention_logs")

        return {
            "deleted_count": len(deleted_ids),
            "deleted_card_ids": deleted_ids,
            "task_name": task_name or "all",
            "cleared_interventions": bool(clear_interventions),
        }

    def get_dag_snapshot(self) -> Dict[str, Any]:
        cards = self.list_cards(include_inactive=True)
        return {
            "cards": [c.to_dict() for c in cards],
            "edges": self.list_edges(),
            "interventions": self.list_interventions(limit=30),
        }
