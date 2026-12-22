"""Comprehensive unit & integration tests for the De-parameterized Experience Engine,
HIL-SERL Dual Replay Buffer, L-C Closed-Loop Macros, Zero-Privileged Firewall, and FastAPI Cockpit.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cockpit.panel_renderer import PANEL_H, PANEL_W, render_ai_cockpit_panel
from cockpit.server import CockpitController, MockDummyEnv, create_app
from cockpit.skydive_bridge import FORBIDDEN_EXACT_KEYS, FirewallSanitizer, FirewallViolationError
from experience.compiler import ExperienceCompiler
from experience.hil_buffer import HILReplayBuffer
from experience.linter import ExperienceLinter
from experience.macro_registry import MacroRegistry
from experience.retriever import ExperienceRetriever
from experience.roi_cropper import crop_watchpoint_roi, extract_precursor_pair
from experience.schema import (
    ActionPrincipleSlot,
    ExperienceCard,
    IntentScopeSlot,
    VerificationOutcomeSlot,
    VisualPrecursorSlot,
    WatchpointROISlot,
)
from experience.store import ExperienceStore, compute_image_embedding, compute_text_embedding


def _make_card(
    card_id: str = "exp_test_01",
    task_name: str = "water_carry",
    sub_phase: str = "carry",
    condition_tag: str = "default",
    summary: str = "保持手腕水平并切小步慢速推进，见液面爬壁先停顿回稳再继续。",
    normal_cue: str = "杯口液面水平安静且远离杯沿",
    precursor_cue: str = "液面倾斜爬向杯沿并剧烈波动",
    macro_id: str | None = "level_slow_carry_step",
) -> ExperienceCard:
    return ExperienceCard(
        card_id=card_id,
        intent_scope=IntentScopeSlot(
            task_name=task_name,
            sub_phase=sub_phase,
            condition_tag=condition_tag,
            applicability="平稳搬运开口液体容器时使用",
        ),
        visual_precursor=VisualPrecursorSlot(
            camera="wrist",
            normal_cue=normal_cue,
            precursor_cue=precursor_cue,
            pair_image_path="",
        ),
        action_principle=ActionPrincipleSlot(
            summary=summary,
            corrective_steps=["先调平手腕姿态", "使用慢速细步长横移", "观察水面平静后再前进"],
            recommended_speed="ultra_slow",
            recommended_step_scale="fine",
            unlocked_macro_id=macro_id,
        ),
        watchpoint_roi=WatchpointROISlot(
            camera="wrist",
            region_preset="wrist_rim_top",
            zoom=2.8,
            reason="盯紧腕部纯RGB杯口水面变化",
        ),
        verification_outcome=VerificationOutcomeSlot(
            success_visual_cue="水杯稳立托盘且桌面干爽无洒水",
            failure_visual_cue="液面溢出或桌面出现水滴",
            outcome_gate_passed=True,
        ),
    )


def _synth_rgb_pair() -> tuple[np.ndarray, np.ndarray]:
    """Generate two distinct pure-RGB images simulating normal vs localized visual precursor."""
    normal = np.full((240, 320, 3), (40, 48, 60), dtype=np.uint8)
    normal[70:180, 100:220] = (205, 220, 235)
    normal[105:172, 110:210] = (20, 145, 240)  # calm flat blue liquid

    precursor = normal.copy()
    # Liquid climbs steeply toward top-right rim
    precursor[72:118, 165:214] = (5, 110, 255)
    precursor[64:78, 185:225] = (15, 190, 255)
    return normal, precursor


# ---------------------------------------------------------------------------
# 1. Hard De-parameterization Linter Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_summary",
    [
        "保持夹爪负载 <=38% 并慢速移动。",
        "编码器读数大于 3850 时停止下探并慢速微调。",
        "对准 145mm 长边以外的短边慢速下探至 6.6 cm。",
        "手腕倾角不得超过 15° 并保持水平慢移。",
        "当末端高度 z < 0.04m 时缓慢闭合夹爪。",
        "移动到坐标 (0.45, -0.18, 0.24) 后慢速平稳放下。",
        "当 slosh_angle 过大或 cup_pos 偏移时立刻停顿。",
    ],
)
def test_linter_rejects_magic_numbers_and_privileged_terms(bad_summary: str, tmp_path: Path) -> None:
    linter = ExperienceLinter()
    bad_card = _make_card(card_id="exp_bad", summary=bad_summary)
    res = linter.validate_card(bad_card)
    assert not res.passed, f"Linter MUST reject violating rule: {bad_summary}"
    assert len(res.violations) >= 1

    store = ExperienceStore(tmp_path / "exp_store")
    with pytest.raises(ValueError, match="rejected by de-parameterization linter"):
        store.upsert_or_split_card(bad_card)


def test_linter_accepts_clean_qualitative_card() -> None:
    linter = ExperienceLinter()
    good_card = _make_card()
    res = linter.validate_card(good_card)
    assert res.passed, res.summary()
    assert res.violations == []


# ---------------------------------------------------------------------------
# 2. Condition Splitting, Self-Healing, Dual-Key Retrieval & ROI Cropper
# ---------------------------------------------------------------------------
def test_store_condition_splitting_and_self_healing(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "exp_store")
    retriever = ExperienceRetriever(store)

    normal_rgb, prec_rgb = _synth_rgb_pair()
    img_vec = compute_image_embedding(normal_rgb, prec_rgb)

    # 1) Insert base card
    c1 = _make_card(card_id="exp_water_base", condition_tag="default")
    stored1, act1 = store.upsert_or_split_card(c1, image_vec=img_vec)
    assert act1 == "inserted"
    assert stored1.status == "active"

    # 2) Insert conflicting rule in SAME scope & SAME condition_tag -> MUST split, never overwrite!
    c2 = _make_card(
        card_id="exp_water_conflict",
        condition_tag="default",
        summary="先完全静止观察液面平稳后再极慢步推进，切勿连续跨步。",
        macro_id="calm_stabilize_pause",
    )
    stored2, act2 = store.upsert_or_split_card(c2, image_vec=img_vec)
    assert act2 == "split_conflict_node"
    assert stored2.parent_id == "exp_water_base"

    parent_after = store.get_card("exp_water_base")
    assert parent_after is not None and parent_after.status == "split"
    prior_sibling = store.get_card("exp_water_base_branch_a")
    assert prior_sibling is not None and prior_sibling.status == "active"

    edges = store.list_edges()
    assert len(edges) == 2
    assert all(e["edge_type"] == "split_condition" for e in edges)

    # 3) Insert specialized condition branch ('fuller_cup')
    c3 = _make_card(
        card_id="exp_water_fuller",
        condition_tag="fuller_cup",
        summary="满杯状态需极慢微步水平平移，每步后充分停顿待液面静止。",
        macro_id="level_slow_carry_step",
    )
    stored3, act3 = store.upsert_or_split_card(c3, image_vec=img_vec)
    assert act3 == "split_specialized_branch"
    assert stored3.parent_id is not None

    # Retrieval with condition_hint="fuller_cup" should rank c3 first
    ranked = retriever.retrieve(
        task_name="water_carry",
        sub_phase="carry",
        head_rgb=normal_rgb,
        wrist_rgb=prec_rgb,
        query_text="满杯 液面",
        condition_hint="fuller_cup",
    )
    assert len(ranked) >= 1
    assert ranked[0].card.card_id == "exp_water_fuller"

    # 4) Self-healing: 2 consecutive repeat human interventions auto-deprecate card!
    u1 = store.record_card_outcome("exp_water_fuller", human_intervened=True, task_succeeded=False)
    assert u1 is not None and u1.status == "active" and u1.consecutive_repeat_interventions == 1
    u2 = store.record_card_outcome("exp_water_fuller", human_intervened=True, task_succeeded=False)
    assert u2 is not None and u2.status == "deprecated" and u2.consecutive_repeat_interventions == 2

    ranked_after = retriever.retrieve(
        task_name="water_carry",
        sub_phase="carry",
        head_rgb=normal_rgb,
        wrist_rgb=prec_rgb,
        condition_hint="fuller_cup",
    )
    assert all(r.card.card_id != "exp_water_fuller" for r in ranked_after)


def test_pure_rgb_roi_cropper_and_precursor_pair(tmp_path: Path) -> None:
    normal_rgb, prec_rgb = _synth_rgb_pair()
    out_png = tmp_path / "vault" / "pair_test.png"

    comp_arr, meta = extract_precursor_pair(normal_rgb, prec_rgb, camera="wrist", save_path=out_png)
    assert comp_arr.shape == (256, 256, 3)
    assert comp_arr.dtype == np.uint8
    assert out_png.exists()
    with Image.open(out_png) as im:
        assert im.size == (256, 256)
    assert meta["mean_rgb_diff"] > 0.5
    assert len(meta["norm_box"]) == 4

    zoom_arr, zmeta = crop_watchpoint_roi(prec_rgb, {"camera": "wrist", "region_preset": "wrist_rim_top", "zoom": 3.0}, output_size=(320, 240))
    assert zoom_arr.shape == (240, 320, 3)
    assert zmeta["zoom"] == 3.0


# ---------------------------------------------------------------------------
# 3. HIL-SERL Dual Replay Buffer Strict Invariant Tests
# ---------------------------------------------------------------------------
def test_hil_buffer_strict_dual_write_and_firewall(tmp_path: Path) -> None:
    buf = HILReplayBuffer(tmp_path / "hil")
    safe_obs = {
        "ee_pose": {"x": 0.45, "y": -0.18, "z": 0.24, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width_mm": 62.0, "load_ratio": 0.25, "contact_detected": True},
        "phase": "READY",
        "step_count": 1,
    }

    # Autonomous exploration -> ONLY D_RL grows; D_demo stays 0!
    for i in range(4):
        buf.add_transition(
            obs_ai=safe_obs,
            action={"cmd_type": "move_delta", "dy": 0.02},
            next_obs_ai=safe_obs,
            reward=0.0,
            done=False,
            is_human_intervention=False,
            intervention_level="M0",
            task_name="water_carry",
        )
    assert buf.d_demo_size == 0
    assert buf.d_rl_size == 4

    # Human intervention -> DUAL-WRITE to BOTH D_demo AND D_RL!
    for i in range(2):
        buf.add_transition(
            obs_ai=safe_obs,
            action={"cmd_type": "move_delta", "dy": 0.01, "speed_mode": "slow", "keep_level": True},
            next_obs_ai=safe_obs,
            reward=1.0,
            done=(i == 1),
            is_human_intervention=True,
            intervention_level="M2",
            task_name="water_carry",
        )
    assert buf.d_demo_size == 2
    assert buf.d_rl_size == 6

    batch, counts = buf.sample_hil_batch(batch_size=4)
    assert len(batch) == 4
    assert counts["demo_count"] == 2
    assert counts["rl_count"] == 2

    # Reload from disk preserves exact counts
    buf_reloaded = HILReplayBuffer(tmp_path / "hil")
    assert buf_reloaded.d_demo_size == 2
    assert buf_reloaded.d_rl_size == 6

    # Firewall: privileged simulator keys MUST raise ValueError
    for bad_key in ("cup_pos_xyz", "slosh_angle_deg", "water_particles_spilled", "lid_separation_mm", "object_pos_xyz"):
        leaky = dict(safe_obs)
        leaky[bad_key] = 12.3
        with pytest.raises(ValueError, match="strictly forbidden"):
            buf.add_transition(leaky, {}, safe_obs, 0.0, False, True)


# ---------------------------------------------------------------------------
# 4. Zero-Privileged Firewall, Panel Renderer & FastAPI 5-Level Cockpit Tests
# ---------------------------------------------------------------------------
def test_firewall_blocks_all_forbidden_env_spec_keys() -> None:
    base_obs = MockDummyEnv("water_carry").reset()
    safe_state, head, wrist = FirewallSanitizer.sanitize_observation(base_obs)
    assert head is not None and wrist is not None
    FirewallSanitizer.assert_ai_payload_clean(safe_state)

    for bad_key in list(FORBIDDEN_EXACT_KEYS)[:15]:
        leaky = dict(base_obs)
        leaky[bad_key] = 0.0
        with pytest.raises(FirewallViolationError):
            FirewallSanitizer.sanitize_observation(leaky)


def test_cockpit_server_end_to_end_5_level_interventions(tmp_path: Path) -> None:
    env = MockDummyEnv("water_carry")
    controller = CockpitController(
        env=env,
        exp_dir=tmp_path / "exp_data",
        env_factory=lambda t: MockDummyEnv(t),
        task_name="water_carry",
    )
    app = create_app(controller)
    client = TestClient(app)

    # 1) HTML pages render cleanly; /ai has data-view="ai"
    r_ai = client.get("/ai")
    assert r_ai.status_code == 200
    assert 'data-view="ai"' in r_ai.text

    r_mentor = client.get("/mentor")
    assert r_mentor.status_code == 200
    assert 'data-view="mentor"' in r_mentor.text

    r_eval = client.get("/eval")
    assert r_eval.status_code == 200
    assert 'data-view="eval"' in r_eval.text

    # 2) AI state & prompt strictly zero privileged keys
    st = client.get("/v1/ai/state").json()
    FirewallSanitizer.assert_ai_payload_clean(st)
    assert client.get("/v1/ai/observation").status_code == 200

    prompt = client.get("/v1/ai/prompt").json()
    FirewallSanitizer.assert_ai_payload_clean(prompt)
    assert prompt["panel_image_url"].endswith("/v1/ai/panel.jpg")

    # 3) Server-rendered 1280x720 panel.jpg & camera streams
    panel_resp = client.get("/v1/ai/panel.jpg")
    assert panel_resp.status_code == 200
    with Image.open(io.BytesIO(panel_resp.content)) as pim:
        assert pim.size == (PANEL_W, PANEL_H)

    for cam in ("head", "wrist", "roi"):
        cr = client.get(f"/v1/ai/camera/{cam}.jpg")
        assert cr.status_code == 200 and len(cr.content) > 1000

    # 4) Locked macro rejected before ExperienceCard unlocks it (403)
    locked_resp = client.post("/v1/ai/action", json={"cmd_type": "run_macro", "macro_id": "level_slow_carry_step"})
    assert locked_resp.status_code == 403

    # 5) Autonomous AI step succeeds and writes ONLY to D_RL (D_demo == 0)
    a_resp = client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dy": 0.04, "speed_mode": "normal"})
    assert a_resp.status_code == 200
    hil_stats = client.get("/v1/experience/hil_stats").json()
    assert hil_stats["d_demo_size"] == 0
    assert hil_stats["d_rl_size"] == 1

    # 6) M2 Human Takeover preempts AI motion lease (AI gets 409!)
    t_resp = client.post("/v1/human/takeover", json={"level": "M2"})
    assert t_resp.status_code == 200
    assert t_resp.json()["lease"]["status_badge"] == "HUMAN_TAKEOVER"

    blocked_ai = client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dy": 0.04})
    assert blocked_ai.status_code == 409
    assert blocked_ai.json()["reason"] == "HUMAN_TAKEOVER_ACTIVE"

    # 7) M1 Hint + M2 Human recovery action dual-writes to D_demo + D_RL
    h_resp = client.post(
        "/v1/human/hint",
        json={"hint_text": "端水时保持手腕水平切小步慢速，见液面晃动先停顿观察回稳再继续"},
    )
    assert h_resp.status_code == 200
    ha_resp = client.post(
        "/v1/human/action",
        json={"cmd_type": "move_delta", "dy": 0.02, "speed_mode": "slow", "keep_level": True},
    )
    assert ha_resp.status_code == 200
    hil_after_human = client.get("/v1/experience/hil_stats").json()
    assert hil_after_human["d_demo_size"] == 1
    assert hil_after_human["d_rl_size"] == 2

    # 8) Release + Outcome-gated Experience Compilation -> unlocks L-C macro & saves 256x256 vault PNG!
    rel_resp = client.post(
        "/v1/human/release",
        json={"compile_experience": True, "outcome_verified": True, "camera": "wrist"},
    )
    assert rel_resp.status_code == 200
    compiled = rel_resp.json()["compiled"]
    assert compiled["accepted"] is True
    assert compiled["unlocked_macro_id"] == "level_slow_carry_step"

    st_after = client.get("/v1/ai/state").json()
    FirewallSanitizer.assert_ai_payload_clean(st_after)
    assert len(st_after["experience"]["cards"]) >= 1
    pair_file = st_after["experience"]["cards"][0]["visual_precursor"]["pair_image_path"]
    vault_resp = client.get(f"/v1/vault/{pair_file}")
    assert vault_resp.status_code == 200
    with Image.open(io.BytesIO(vault_resp.content)) as vim:
        assert vim.size == (256, 256)

    # 9) Unlocked L-C macro now executes cleanly via AI API!
    m_resp = client.post(
        "/v1/ai/action",
        json={"cmd_type": "run_macro", "macro_id": "level_slow_carry_step", "params": {"dy": 0.02}},
    )
    assert m_resp.status_code == 200

    # 10) M4 E-Stop + Rollback blocks AI until cleared
    e_resp = client.post("/v1/human/estop", json={"rollback": True})
    assert e_resp.status_code == 200
    assert e_resp.json()["lease"]["status_badge"] == "ESTOP"
    assert client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dy": 0.01}).status_code == 409
    assert client.post("/v1/human/clear_estop").status_code == 200
    assert client.post("/v1/ai/action", json={"cmd_type": "hold_settle", "duration_s": 0.2}).status_code == 200

    # 11) Watchpoint ROI update via /v1/human/roi alias
    wp_resp = client.post("/v1/human/roi", json={"camera": "wrist", "norm_box": [0.25, 0.25, 0.75, 0.75], "zoom": 2.5})
    assert wp_resp.status_code == 200

    # 12) Researcher-only /v1/eval/telemetry carries isolated header and hidden metrics
    ev_resp = client.get("/v1/eval/telemetry")
    assert ev_resp.status_code == 200
    assert ev_resp.headers.get("X-Privileged-Channel") == "researcher-only"
    assert "hidden_eval_metrics" in ev_resp.json()


def test_compiler_outcome_gate_rejects_unverified_intervention(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "exp_gate")
    registry = MacroRegistry()
    compiler = ExperienceCompiler(store, registry)
    normal_rgb, prec_rgb = _synth_rgb_pair()

    res = compiler.compile_from_intervention(
        task_name="water_carry",
        sub_phase="carry",
        intervention_level="M2",
        human_hint="端水时慢速平稳移动",
        normal_rgb=normal_rgb,
        precursor_rgb=prec_rgb,
        outcome_verified=False,
    )
    assert res.accepted is False
    assert store.list_cards(include_inactive=True) == []
    assert registry.list_unlocked() == []
    # Intervention is still logged in SQLite for auditability
    logs = store.list_interventions()
    assert len(logs) == 1 and logs[0]["outcome_verified"] == 0


def test_ai_frontend_static_firewall_audit() -> None:
    """Verify /ai HTML & app.js keep /v1/eval strictly gated inside VIEW_MODE === 'eval'."""
    app_js = (ROOT_DIR / "cockpit" / "static" / "app.js").read_text(encoding="utf-8")
    # Ensure eval endpoint is ONLY referenced inside startResearcherEvalLoop
    eval_occurrences = [line.strip() for line in app_js.splitlines() if "/v1/eval" in line]
    assert len(eval_occurrences) == 1
    assert 'if (VIEW_MODE === "eval")' in app_js
    # Ensure zero privileged field names appear in AI UI rendering code
    for forbidden in ("slosh_angle", "water_particles_spilled", "cup_pos_xyz", "lid_separation_mm", "box_yaw_deg"):
        assert forbidden not in app_js, f"Forbidden privileged key '{forbidden}' found in cockpit/static/app.js!"
    # Ensure F1-F5 L-C macro hotkeys are bound with preventDefault and no stale 0.035 fallback remains
    assert '["F1", "F2", "F3", "F4", "F5"]' in app_js
    assert "0.035" not in app_js


def test_skydive_bridge_prompt_and_macro_pure_rgb_estimator() -> None:
    """Verify wrist-camera pure-RGB silhouette yaw estimator works on elongated coral-orange lid."""
    from experience.macro_registry import estimate_wrist_foreground_yaw_error_deg

    # Create a pure-RGB synthetic top-down wrist view of an elongated tilted coral-orange lid
    img = np.full((240, 320, 3), (88, 92, 100), dtype=np.uint8)
    # Draw rotated rectangle tilted ~35 deg
    yy, xx = np.mgrid[0:240, 0:320]
    cx, cy = 160.0, 120.0
    ang = np.radians(35.0)
    xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
    yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
    box_mask = (np.abs(xr) <= 58) & (np.abs(yr) <= 24)
    img[box_mask] = (235, 82, 46)

    dyaw_deg = estimate_wrist_foreground_yaw_error_deg(img)
    assert abs(dyaw_deg) > 10.0, f"Expected non-trivial pure-RGB yaw alignment correction, got {dyaw_deg}"


def test_live_mujoco_cockpit_integration_and_firewall(tmp_path: Path) -> None:
    """End-to-end integration test binding FastAPI Cockpit directly to real Franka Panda MuJoCo."""
    from sim import make_env

    env = make_env("water_carry", render_width=640, render_height=480)
    try:
        controller = CockpitController(
            env=env,
            exp_dir=tmp_path / "live_exp",
            env_factory=lambda t: make_env(t, render_width=640, render_height=480),
            task_name="water_carry",
            seed=0,
            variant="standard",
        )
        client = TestClient(create_app(controller))

        st = client.get("/v1/ai/state").json()
        FirewallSanitizer.assert_ai_payload_clean(st)
        assert st["proprioception"]["task_name"] == "water_carry"

        pr = client.get("/v1/ai/prompt").json()
        FirewallSanitizer.assert_ai_payload_clean(pr)

        panel = client.get("/v1/ai/panel.jpg")
        assert panel.status_code == 200
        with Image.open(io.BytesIO(panel.content)) as im:
            assert im.size == (PANEL_W, PANEL_H)

        # Real physics step + M2 preemption + M4 E-stop
        r1 = client.post(
            "/v1/ai/action",
            json={"cmd_type": "move_delta", "dz": -0.02, "speed_mode": "slow", "keep_level": True},
        )
        assert r1.status_code == 200
        assert client.post("/v1/human/takeover", json={"level": "M2"}).status_code == 200
        assert client.post("/v1/ai/action", json={"cmd_type": "hold_settle", "duration_s": 0.2}).status_code == 409
        assert client.post("/v1/human/release", json={"compile_experience": False}).status_code == 200
        assert client.post("/v1/human/estop", json={"rollback": False}).status_code == 200
        assert client.post("/v1/ai/action", json={"cmd_type": "hold_settle", "duration_s": 0.2}).status_code == 409
        assert client.post("/v1/human/clear_estop").status_code == 200
    finally:
        env.close()


def test_sqlite_handles_closed_for_windows_cleanup(tmp_path: Path) -> None:
    """Verify ExperienceStore closes every sqlite3.Connection cleanly (zero WinError 32 on rmtree)."""
    import shutil

    store_dir = tmp_path / "win_cleanup_store"
    store = ExperienceStore(store_dir)
    store.upsert_or_split_card(_make_card(card_id="exp_win_cleanup"))
    assert len(store.list_cards()) == 1
    store.record_card_outcome("exp_win_cleanup", human_intervened=False, task_succeeded=True)
    # Deleting the directory immediately must succeed cleanly on Windows without WinError 32
    shutil.rmtree(store_dir)
    assert not store_dir.exists()


def test_concurrent_midflight_m2_and_m4_preemption_via_cockpit(tmp_path: Path) -> None:
    """Verify M2 takeover and M4 E-stop preempt an in-flight ultra_slow AI move mid-flight (lock-free)."""
    import threading
    import time
    from cockpit.server import AIActionRequest
    from sim import make_env

    env = make_env("water_carry", render_width=640, render_height=480)
    try:
        ctrl = CockpitController(
            env=env,
            exp_dir=tmp_path / "midflight_exp",
            task_name="water_carry",
            seed=0,
            variant="standard",
        )

        # 1) Mid-flight M2 Human Takeover during a long ultra_slow 14 cm move (~3.5s sim duration)
        ai_result: dict = {}

        def _run_slow_ai_move() -> None:
            code, body = ctrl.execute_ai_action(
                AIActionRequest(cmd_type="move_delta", dy=0.14, speed_mode="ultra_slow", keep_level=True)
            )
            ai_result["code"] = code
            ai_result["body"] = body

        t1 = threading.Thread(target=_run_slow_ai_move)
        t1.start()
        # Wait briefly until AI move is actively executing, then preempt with M2 takeover
        time.sleep(0.18)
        ctrl.human_takeover(level="M2")
        t1.join(timeout=10.0)

        assert not t1.is_alive()
        assert ai_result.get("code") == 200
        receipt = ai_result["body"]["state"]["proprioception"]["last_receipt"]
        assert receipt["interrupted"] is True, f"Expected mid-flight M2 interruption, got receipt={receipt}"
        assert receipt["status"] == "INTERRUPTED_BY_HUMAN"
        assert ctrl.lease.snapshot()["status_badge"] == "HUMAN_TAKEOVER"

        # Release back to AI, then verify mid-flight M4 E-stop preemption too!
        ctrl.human_release(
            __import__("cockpit.server", fromlist=["HumanReleaseRequest"]).HumanReleaseRequest(compile_experience=False)
        )
        ai_result2: dict = {}

        def _run_slow_ai_move_2() -> None:
            code, body = ctrl.execute_ai_action(
                AIActionRequest(cmd_type="move_delta", dy=0.14, speed_mode="ultra_slow", keep_level=True)
            )
            ai_result2["code"] = code
            ai_result2["body"] = body

        t2 = threading.Thread(target=_run_slow_ai_move_2)
        t2.start()
        time.sleep(0.18)
        ctrl.human_estop(rollback=False)
        t2.join(timeout=10.0)

        assert not t2.is_alive()
        assert ai_result2.get("code") == 200
        receipt2 = ai_result2["body"]["state"]["proprioception"]["last_receipt"]
        assert receipt2["interrupted"] is True, f"Expected mid-flight M4 E-stop interruption, got receipt={receipt2}"
        assert receipt2["status"] in ("ESTOP_ACTIVE", "INTERRUPTED_BY_HUMAN")
        assert ctrl.lease.snapshot()["status_badge"] == "ESTOP"
    finally:
        env.close()


def test_real_m1_wording_m2_demo_trace_strict_linter_and_session_log(tmp_path: Path) -> None:
    """Verify M1 wording is preserved (not boilerplate-overwritten), M2 demo actions surface on /ai,
    raw numeric M1 hints are explicitly rejected by Linter, and session_events.jsonl persists on disk.
    """
    exp_dir = tmp_path / "exp_real_m1"
    env = MockDummyEnv("water_carry")
    ctrl = CockpitController(env=env, exp_dir=exp_dir, env_factory=lambda t: MockDummyEnv(t), task_name="water_carry")
    client = TestClient(create_app(ctrl))

    # 1) Numeric magic threshold in raw M1 hint MUST be explicitly rejected with clear reason
    bad_resp = client.post(
        "/v1/human/hint",
        json={"hint_text": "端水时倾斜别超 15°，握力 <=38%", "compile_now": True, "outcome_verified": True},
    )
    assert bad_resp.status_code == 200
    bad_comp = bad_resp.json()["compiled"]
    assert bad_comp["accepted"] is False
    assert "forbidden literal" in bad_comp["reason"].lower()

    # 2) Clean custom M1 hint + M2 demonstration MUST preserve user's custom wording & demo trace
    custom_hint = "先原地停顿等杯口液面彻底回稳，再小步平端向右推进"
    assert client.post("/v1/human/takeover", json={"level": "M2"}).status_code == 200
    assert client.post("/v1/human/hint", json={"hint_text": custom_hint, "compile_now": False}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "set_step_scale", "scale": "fine"}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "set_speed", "speed_mode": "ultra_slow"}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "move_delta", "dy": 0.01, "keep_level": True}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "wait_observe", "duration_sec": 0.2}).status_code == 200

    rel = client.post("/v1/human/release", json={"compile_experience": True, "outcome_verified": True}).json()
    assert rel["compiled"]["accepted"] is True

    st = client.get("/v1/ai/state").json()
    FirewallSanitizer.assert_ai_payload_clean(st)
    card = st["experience"]["cards"][0]
    assert custom_hint in card["principle_summary"], f"Expected user's real M1 text, got: {card['principle_summary']}"
    assert any("人类示范动作序" in s for s in card["corrective_steps"])
    assert len(st["experience"]["recent_human_demo"]) >= 3
    assert "Scale:Fine" in st["experience"]["recent_human_demo"]

    # 3) session_events.jsonl MUST be persisted to disk with AI/human/compiler entries
    log_file = exp_dir / "session_events.jsonl"
    assert log_file.exists()
    lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    kinds = {ln["kind"] for ln in lines}
    assert "M2_takeover" in kinds
    assert "M1_hint" in kinds
    assert "M2_release_compile" in kinds


def test_m2_card_ranking_same_vs_cross_task_reset_and_watchpoint_roi(tmp_path: Path) -> None:
    """Regression test for:
    1) Transient control phases (READY/HUMAN_TAKEOVER/DONE) normalizing to 'execution' so newest M2 card ranks #1.
    2) Same-task Reset preserving active M1 hint & M2 demo trace, while cross-task Reset clears them.
    3) Compiled lunchbox Watchpoint ROI keeping wide finger-to-box framing (norm_box=None, zoom=1.4).
    4) Re-compiling identical hint with new M2 demo updating corrective_steps cleanly.
    """
    exp_dir = tmp_path / "exp_regressions"
    env = MockDummyEnv("lunchbox_grasp")
    ctrl = CockpitController(env=env, exp_dir=exp_dir, env_factory=lambda t: MockDummyEnv(t), task_name="lunchbox_grasp")
    client = TestClient(create_app(ctrl))

    # 1) Compile an older M1 card while in READY phase
    assert client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dx": 0.04, "dy": 0.03}).status_code == 200
    r_old = client.post(
        "/v1/human/hint",
        json={"hint_text": "夹爪大致运动到物品正上方抓取", "compile_now": True, "outcome_verified": True},
    )
    assert r_old.status_code == 200
    old_comp = r_old.json()["compiled"]
    assert old_comp["accepted"] is True

    # 2) AI moves off-center, then human takes over (M2), moves back to center, and Release+Compile with sharper hint
    assert client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dx": 0.05, "dy": 0.04}).status_code == 200
    assert client.post("/v1/human/takeover", json={"level": "M2"}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "set_speed", "speed_mode": "slow"}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "move_delta", "dx": -0.05, "dy": -0.04}).status_code == 200
    assert client.post("/v1/human/action", json={"type": "gripper", "mode": "firm_close"}).status_code == 200

    new_hint = "夹爪不要抓物体一侧，尽量抓取中间位置"
    r_new = client.post(
        "/v1/human/release",
        json={"compile_experience": True, "hint_text": new_hint, "outcome_verified": True},
    )
    assert r_new.status_code == 200
    new_comp = r_new.json()["compiled"]
    assert new_comp["accepted"] is True
    assert new_comp["store_action"] == "split_conflict_node"

    # Verify newest M2 card ranks #1 (not beaten by older READY card), normalizes sub_phase, and keeps wide ROI
    st = client.get("/v1/ai/state").json()
    FirewallSanitizer.assert_ai_payload_clean(st)
    top_card = st["experience"]["cards"][0]
    assert top_card["card_id"] == new_comp["card_id"]
    assert top_card["sub_phase"] == "execution"
    assert new_hint in top_card["principle_summary"]
    assert top_card["watchpoint_roi"]["norm_box"] is None
    assert top_card["watchpoint_roi"]["zoom"] == pytest.approx(1.35)
    assert top_card["watchpoint_roi"]["camera"] == "wrist"
    assert top_card["watchpoint_roi"]["region_preset"] == "wrist_finger_contact"
    assert st["experience"]["active_human_hint"] == new_hint
    assert len(st["experience"]["recent_human_demo"]) >= 2

    # 2b) Setting a temporary HEAD watchpoint preset MUST NOT corrupt a newly compiled WRIST card
    assert client.post("/v1/human/watchpoint", json={"camera": "head", "region_preset": "head_work_zone", "zoom": 1.9}).status_code == 200
    r_after_head_wp = client.post(
        "/v1/human/hint",
        json={"hint_text": "腕部居中对齐饭盒中部慢速抓稳", "compile_now": True, "outcome_verified": True, "camera": "wrist"},
    )
    assert r_after_head_wp.status_code == 200
    c_after = ctrl.store.get_card(r_after_head_wp.json()["compiled"]["card_id"])
    assert c_after is not None
    assert c_after.watchpoint_roi.camera == "wrist"
    assert c_after.watchpoint_roi.region_preset == "wrist_finger_contact"
    assert client.post("/v1/human/watchpoint", json={"clear": True}).status_code == 200
    # Restore expected hint/card for reset assertions below
    assert client.post("/v1/human/hint", json={"hint_text": new_hint, "compile_now": False}).status_code == 200
    assert client.delete(f"/v1/human/experience/cards/{c_after.card_id}").status_code == 200

    # 3) Same-task Reset MUST preserve active_human_hint and recent_human_demo
    reset_same = client.post("/v1/human/reset", json={"task_name": "lunchbox_grasp", "seed": 0, "variant": "standard"})
    assert reset_same.status_code == 200
    st_same = reset_same.json()["state"]
    assert st_same["experience"]["active_human_hint"] == new_hint
    assert len(st_same["experience"]["recent_human_demo"]) >= 2
    assert st_same["experience"]["cards"][0]["card_id"] == new_comp["card_id"]

    # 4) Cross-task Reset MUST clear lunchbox hint & demo so nothing leaks into water_carry
    reset_other = client.post("/v1/human/reset", json={"task_name": "water_carry", "seed": 0, "variant": "standard"})
    assert reset_other.status_code == 200
    st_other = reset_other.json()["state"]
    assert st_other["experience"]["active_human_hint"] == ""
    assert st_other["experience"]["recent_human_demo"] == []
    assert st_other["watchpoint_roi"]["region_preset"] == "wrist_rim_top"


def test_delete_single_card_and_clear_task_cards_re_locks_macros_and_syncs_disk(tmp_path: Path) -> None:
    """Verify DELETE /v1/human/experience/cards/{card_id} and POST /v1/human/experience/clear
    cleanly purge SQLite, JSON, embeddings.npz, unreferenced vault PNGs, re-lock macros,
    preserve HIL buffer, and keep /ai firewall clean.
    """
    exp_dir = tmp_path / "exp_delete_test"
    env = MockDummyEnv("lunchbox_grasp")
    ctrl = CockpitController(env=env, exp_dir=exp_dir, env_factory=lambda t: MockDummyEnv(t), task_name="lunchbox_grasp")
    client = TestClient(create_app(ctrl))

    # Compile a lunchbox card (unlocks align_narrow_side_and_low_grasp)
    assert client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dx": 0.03}).status_code == 200
    r_lb = client.post(
        "/v1/human/hint",
        json={"hint_text": "夹爪不要抓物体一侧，尽量抓取中间位置", "compile_now": True, "outcome_verified": True},
    )
    assert r_lb.status_code == 200
    lb_card_id = r_lb.json()["compiled"]["card_id"]
    lb_card = ctrl.store.get_card(lb_card_id)
    assert lb_card is not None
    lb_png = ctrl.store.vault_dir / lb_card.visual_precursor.pair_image_path
    assert lb_png.exists()

    # Switch to water_carry and compile a water card (unlocks level_slow_carry_step)
    assert client.post("/v1/human/reset", json={"task_name": "water_carry", "seed": 0, "variant": "standard"}).status_code == 200
    assert client.post("/v1/ai/action", json={"cmd_type": "move_delta", "dy": 0.03}).status_code == 200
    r_wc = client.post(
        "/v1/human/hint",
        json={"hint_text": "端水时保持手腕水平切小步慢速推进", "compile_now": True, "outcome_verified": True},
    )
    assert r_wc.status_code == 200
    wc_card_id = r_wc.json()["compiled"]["card_id"]
    assert client.get("/v1/experience/hil_stats").json()["d_rl_size"] == 2

    # 1) Delete the single lunchbox card -> JSON, SQLite, embeddings, vault PNG removed & F3 macro re-locked
    del_resp = client.delete(f"/v1/human/experience/cards/{lb_card_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["result"]["deleted"] is True
    assert ctrl.store.get_card(lb_card_id) is None
    assert not (ctrl.store.cards_dir / f"{lb_card_id}.json").exists()
    assert not lb_png.exists()
    img_map, txt_map = ctrl.store.get_embeddings_maps()
    assert lb_card_id not in img_map and lb_card_id not in txt_map
    assert ctrl.macro_registry.get("align_narrow_side_and_low_grasp").unlocked is False
    # Water card & its macro remain intact!
    assert ctrl.store.get_card(wc_card_id) is not None
    assert ctrl.macro_registry.get("level_slow_carry_step").unlocked is True
    # Deleting non-existent card returns 404
    assert client.delete(f"/v1/human/experience/cards/{lb_card_id}").status_code == 404

    # 2) Clear water_carry cards -> removes water card, re-locks F1 macro, clears live hint, preserves HIL buffer
    clr_resp = client.post(
        "/v1/human/experience/clear",
        json={"task_name": "water_carry", "clear_hint": True, "clear_interventions": False},
    )
    assert clr_resp.status_code == 200
    assert clr_resp.json()["result"]["deleted_count"] == 1
    st = clr_resp.json()["state"]
    FirewallSanitizer.assert_ai_payload_clean(st)
    assert st["experience"]["cards"] == []
    assert st["experience"]["active_human_hint"] == ""
    assert ctrl.macro_registry.get("level_slow_carry_step").unlocked is False
    assert client.get("/v1/experience/hil_stats").json()["d_rl_size"] == 2


def test_multiview_side_camera_and_cross_task_experience_transfer(tmp_path: Path) -> None:
    """Verify:
    1) Multi-view pure-RGB SIDE camera (/v1/ai/camera/side.jpg & prompt camera_urls.side) passes firewall.
    2) ExperienceCard compiled in lunchbox_grasp automatically transfers to giftbox_grasp (same family)
       with transferred_from='lunchbox_grasp' and keeps F3 macro unlocked, while NOT leaking into water_carry.
    3) Direct giftbox_grasp card outranks transferred lunchbox_grasp card once taught.
    """
    from sim import make_env

    exp_dir = tmp_path / "exp_transfer_test"
    env = make_env("lunchbox_grasp", render_width=640, render_height=480)
    ctrl = CockpitController(
        env=env,
        exp_dir=exp_dir,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="lunchbox_grasp",
    )
    client = TestClient(create_app(ctrl))
    try:
        # 1) Multi-view camera endpoints & prompt URLs
        for cam in ("head", "side", "wrist", "roi"):
            r = client.get(f"/v1/ai/camera/{cam}.jpg")
            assert r.status_code == 200 and len(r.content) > 1000
        pr = client.get("/v1/ai/prompt").json()
        FirewallSanitizer.assert_ai_payload_clean(pr)
        assert pr["camera_urls"]["side"].endswith("/v1/ai/camera/side.jpg")

        # 2) Teach lunchbox_grasp with real human M1 hint
        hint_lb = "细致观察夹爪和饭盒的相对位置，抓取的位置要在饭盒中部，保证平衡抓稳"
        comp = client.post(
            "/v1/human/hint",
            json={"hint_text": hint_lb, "compile_now": True, "outcome_verified": True},
        ).json()["compiled"]
        assert comp["accepted"] is True
        lb_card_id = comp["card_id"]

        # 3) Switch to NEW similar task giftbox_grasp -> MUST transfer lunchbox card & keep F3 unlocked!
        r_gb = client.post("/v1/human/reset", json={"task_name": "giftbox_grasp", "seed": 0, "variant": "standard"})
        assert r_gb.status_code == 200
        st_gb = r_gb.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st_gb)
        assert len(st_gb["experience"]["cards"]) >= 1
        top_gb = st_gb["experience"]["cards"][0]
        assert top_gb["card_id"] == lb_card_id
        assert top_gb["transferred_from"] == "lunchbox_grasp"
        assert hint_lb in top_gb["principle_summary"]
        assert any(m["macro_id"] == "align_narrow_side_and_low_grasp" and m["unlocked"] for m in st_gb["macros"])

        # Panel JPEG renders cleanly with 3-camera multi-view + transfer badge
        panel = client.get("/v1/ai/panel.jpg")
        assert panel.status_code == 200
        with Image.open(io.BytesIO(panel.content)) as im:
            assert im.size == (PANEL_W, PANEL_H)

        # 4) Switch to UNRELATED task water_carry -> MUST NOT transfer lunchbox card!
        r_wc = client.post("/v1/human/reset", json={"task_name": "water_carry", "seed": 0, "variant": "standard"})
        assert r_wc.status_code == 200
        assert r_wc.json()["state"]["experience"]["cards"] == []

        # 5) Back to giftbox_grasp and teach direct card -> direct card outranks transferred card
        assert client.post("/v1/human/reset", json={"task_name": "giftbox_grasp", "seed": 0, "variant": "standard"}).status_code == 200
        gb_comp = client.post(
            "/v1/human/hint",
            json={"hint_text": "对齐礼盒金色丝带居中，慢速下探到深蓝盒身稳夹", "compile_now": True, "outcome_verified": True},
        ).json()["compiled"]
        assert gb_comp["accepted"] is True
        st_gb2 = client.get("/v1/ai/state").json()
        assert st_gb2["experience"]["cards"][0]["card_id"] == gb_comp["card_id"]
        assert st_gb2["experience"]["cards"][0]["transferred_from"] is None
    finally:
        ctrl.env.close()


def test_asymmetric_handle_cross_task_transfer_mallet_to_saucepan(tmp_path: Path) -> None:
    """Verify non-cuboid cross-object generalization: ExperienceCard taught on mallet_grasp
    automatically transfers to saucepan_grasp (same asymmetric_handle_grasp family), unlocks F3,
    and renders cleanly on 3-camera panel.jpg without leaking into water_carry.
    """
    from sim import make_env

    exp_dir = tmp_path / "exp_asymmetric_transfer"
    env = make_env("mallet_grasp", render_width=640, render_height=480)
    ctrl = CockpitController(
        env=env,
        exp_dir=exp_dir,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="mallet_grasp",
    )
    client = TestClient(create_app(ctrl))
    try:
        hint_mallet = "不要硬夹重头也不要抓木柄尾部，旋转手腕垂直夹住靠近重头连接处的木柄颈部，慢速保持平衡搬运"
        comp = client.post(
            "/v1/human/hint",
            json={"hint_text": hint_mallet, "compile_now": True, "outcome_verified": True},
        ).json()["compiled"]
        assert comp["accepted"] is True
        mallet_card_id = comp["card_id"]

        r_pot = client.post("/v1/human/reset", json={"task_name": "saucepan_grasp", "seed": 0, "variant": "standard"})
        assert r_pot.status_code == 200
        st_pot = r_pot.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st_pot)
        assert len(st_pot["experience"]["cards"]) >= 1
        top_pot = st_pot["experience"]["cards"][0]
        assert top_pot["card_id"] == mallet_card_id
        assert top_pot["transferred_from"] == "mallet_grasp"
        assert hint_mallet in top_pot["principle_summary"]
        assert any(m["macro_id"] == "align_narrow_side_and_low_grasp" and m["unlocked"] for m in st_pot["macros"])

        panel = client.get("/v1/ai/panel.jpg")
        assert panel.status_code == 200
        with Image.open(io.BytesIO(panel.content)) as im:
            assert im.size == (PANEL_W, PANEL_H)

        r_wc = client.post("/v1/human/reset", json={"task_name": "water_carry", "seed": 0, "variant": "standard"})
        assert r_wc.status_code == 200
        assert r_wc.json()["state"]["experience"]["cards"] == []
    finally:
        ctrl.env.close()


def test_task_fail_persists_failure_avoidance_cards_and_coexists_across_reset(tmp_path: Path) -> None:
    """Verify Task Fail workflow (both AI action pad & Mentor console):
    1) AI uses firm_close on fragile_cylinder_grasp and triggers task_fail -> crush failure
       avoidance card persists to disk (cards/*.json + vault/*_precursor.png), does NOT unlock F5,
       passes FirewallSanitizer, and remains retrieved after Reset.
    2) Mentor triggers /v1/human/task_fail after a light-grip slip -> second slip avoidance card
       coexists in the DAG, persists across controller reload from disk, and renders on panel.jpg.
    """
    from sim import make_env

    exp_dir = tmp_path / "exp_task_fail_test"
    env = make_env("fragile_cylinder_grasp", render_width=640, render_height=480)
    ctrl = CockpitController(
        env=env,
        exp_dir=exp_dir,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="fragile_cylinder_grasp",
    )
    client = TestClient(create_app(ctrl))
    try:
        # 1) AI does firm_close then clicks Task Fail on /ai action pad
        assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "firm_close"}).status_code == 200
        r_fail1 = client.post("/v1/ai/action", json={"cmd_type": "task_fail", "source": "ui_click", "hotkey": "Backspace"})
        assert r_fail1.status_code == 200
        st1 = r_fail1.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st1)
        assert st1["proprioception"]["phase"] == "FAILED"
        cards1 = st1["experience"]["cards"]
        assert len(cards1) == 1
        assert cards1[0]["is_failure_avoidance"] is True
        assert cards1[0]["condition_tag"] == "failure_avoidance_crush"
        assert cards1[0]["unlocked_macro_id"] is None
        assert not any(m["macro_id"] == "controlled_force_grasp" and m["unlocked"] for m in st1["macros"])
        # Verify on-disk persistence (JSON card + vault precursor PNG)
        card1_id = cards1[0]["card_id"]
        assert (exp_dir / "cards" / f"{card1_id}.json").exists()
        assert (exp_dir / "vault" / cards1[0]["visual_precursor"]["pair_image_path"]).exists()

        # 2) Reset episode -> failure avoidance lesson STILL surfaces to prevent repeat mistake!
        r_rst = client.post("/v1/human/reset", json={"task_name": "fragile_cylinder_grasp", "seed": 0, "variant": "standard"})
        assert r_rst.status_code == 200
        st_rst = r_rst.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st_rst)
        assert len(st_rst["experience"]["cards"]) == 1
        assert st_rst["experience"]["cards"][0]["card_id"] == card1_id

        # 3) Next attempt: soft_close slips -> Mentor records Task Fail with custom qualitative note
        assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "soft_close"}).status_code == 200
        r_fail2 = client.post(
            "/v1/human/task_fail",
            json={"reason": "只用轻夹直接抬起导致圆柱滑落，必须对准中段窄带再逐格微调加力", "camera": "wrist"},
        )
        assert r_fail2.status_code == 200
        comp2 = r_fail2.json()["compiled"]
        assert comp2["accepted"] is True
        assert comp2["condition_tag"] == "failure_avoidance_slip"
        assert comp2["unlocked_macro_id"] is None

        # Both crush & slip avoidance cards now coexist and render cleanly on Mode B panel.jpg!
        st2 = r_fail2.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st2)
        tags = {c["condition_tag"] for c in st2["experience"]["cards"]}
        assert "failure_avoidance_crush" in tags and "failure_avoidance_slip" in tags
        panel = client.get("/v1/ai/panel.jpg")
        assert panel.status_code == 200
        with Image.open(io.BytesIO(panel.content)) as im:
            assert im.size == (PANEL_W, PANEL_H)
    finally:
        ctrl.env.close()

    # 4) Verify persistence across full controller reload from disk!
    ctrl2 = CockpitController(
        env=MockDummyEnv("fragile_cylinder_grasp"),
        exp_dir=exp_dir,
        task_name="fragile_cylinder_grasp",
    )
    st_reload = ctrl2.get_ai_state()
    FirewallSanitizer.assert_ai_payload_clean(st_reload)
    assert len(st_reload["experience"]["cards"]) == 2
    assert all(c["is_failure_avoidance"] for c in st_reload["experience"]["cards"])


def test_fragile_force_cross_task_generalization_cylinder_to_flask(tmp_path: Path) -> None:
    """Verify cross-object experience generalization from fragile_cylinder_grasp -> fragile_flask_grasp:
    1) Both Task Fail failure-avoidance cards AND positive M1 mentor cards persisted on
       fragile_cylinder_grasp automatically transfer to fragile_flask_grasp with
       transferred_from='fragile_cylinder_grasp' and keep F5 Force Hold macro unlocked.
    2) Zero leakage into unrelated tasks (mallet_grasp / water_carry).
    """
    from sim import make_env

    exp_dir = tmp_path / "exp_fragile_generalization"
    env = make_env("fragile_cylinder_grasp", render_width=640, render_height=480)
    ctrl = CockpitController(
        env=env,
        exp_dir=exp_dir,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="fragile_cylinder_grasp",
    )
    client = TestClient(create_app(ctrl))
    try:
        # 1) Persist a Task Fail crush lesson on fragile_cylinder_grasp
        assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "firm_close"}).status_code == 200
        r_fail = client.post("/v1/ai/action", json={"cmd_type": "task_fail"})
        assert r_fail.status_code == 200

        # 2) Also teach a positive qualitative M1 guidance card (unlocks F5 Force Hold)
        hint_cyl = "严禁强夹易碎光滑圆柱，先精准对准中段窄带轻夹再逐格微调收紧至中段绿区负载后慢提"
        comp = client.post(
            "/v1/human/hint",
            json={"hint_text": hint_cyl, "compile_now": True, "outcome_verified": True},
        ).json()["compiled"]
        assert comp["accepted"] is True
        assert comp["unlocked_macro_id"] == "controlled_force_grasp"

        # 3) Switch to NEW generalization sibling fragile_flask_grasp -> BOTH cards transfer!
        r_fl = client.post("/v1/human/reset", json={"task_name": "fragile_flask_grasp", "seed": 0, "variant": "standard"})
        assert r_fl.status_code == 200
        st_fl = r_fl.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st_fl)
        cards_fl = st_fl["experience"]["cards"]
        assert len(cards_fl) == 2
        assert all(c["transferred_from"] == "fragile_cylinder_grasp" for c in cards_fl)
        assert any(c["is_failure_avoidance"] for c in cards_fl)
        assert any(hint_cyl in c["principle_summary"] for c in cards_fl)
        assert any(m["macro_id"] == "controlled_force_grasp" and m["unlocked"] for m in st_fl["macros"])

        panel = client.get("/v1/ai/panel.jpg")
        assert panel.status_code == 200
        with Image.open(io.BytesIO(panel.content)) as im:
            assert im.size == (PANEL_W, PANEL_H)

        # 4) Unrelated tasks receive ZERO cards from fragile_force_grasp
        for unrelated in ("mallet_grasp", "water_carry"):
            r_un = client.post("/v1/human/reset", json={"task_name": unrelated, "seed": 0, "variant": "standard"})
            assert r_un.status_code == 200
            assert r_un.json()["state"]["experience"]["cards"] == []
    finally:
        ctrl.env.close()


def test_generalized_failure_distillation_encoder_collapse_crush_and_no_m1_leak(tmp_path: Path) -> None:
    """Regression test covering all 4 bugs from live Skydive runs + generalized distillation:
    1) Shattering fragile cylinder via progressive tighten x6 (where end-of-step load drops back to ~0%)
       is accurately classified as failure_avoidance_crush via real-robot encoder collapse detection.
    2) Distilled failure cards express concise, object-agnostic physical principles (zero instance trivia
       like '金线'/'薄壁瓷柱'/'上次失败前动作').
    3) Active positive M1 hint NEVER leaks into /v1/human/task_fail when fail reason is empty.
    4) Repeated Task Fail clicks on the same failure condition NEVER auto-deprecate or clone the card.
    """
    from sim import make_env
    from sim.task_fragile_cylinder import FRAGILE_CYLINDER_VARIANTS

    exp_dir = tmp_path / "exp_generalized_fail"
    env = make_env("fragile_cylinder_grasp", render_width=640, render_height=480)
    ctrl = CockpitController(
        env=env,
        exp_dir=exp_dir,
        env_factory=lambda t: make_env(t, render_width=640, render_height=480),
        task_name="fragile_cylinder_grasp",
    )
    client = TestClient(create_app(ctrl))
    try:
        sx, sy = FRAGILE_CYLINDER_VARIANTS["standard"]["start_xy_m"]

        def _ai_goto(x: float, y: float, z: float, speed: str = "normal") -> None:
            ee = client.get("/v1/ai/state").json()["proprioception"]["ee_pose"]
            if abs(ee["roll"]) > 1.5 or abs(ee["pitch"]) > 1.5:
                assert client.post("/v1/ai/action", json={"cmd_type": "keep_level_wrist", "speed_mode": "normal"}).status_code == 200
                ee = client.get("/v1/ai/state").json()["proprioception"]["ee_pose"]
            assert (
                client.post(
                    "/v1/ai/action",
                    json={
                        "cmd_type": "move_delta",
                        "dx": x - ee["x"],
                        "dy": y - ee["y"],
                        "dz": z - ee["z"],
                        "speed_mode": speed,
                        "keep_level": True,
                    },
                ).status_code
                == 200
            )

        # 1) Progressive tighten x6 shatters cylinder mid-step (end-of-step load collapses near 0%)
        _ai_goto(sx, sy, 0.16, "normal")
        _ai_goto(sx, sy, 0.061, "slow")
        assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "soft_close"}).status_code == 200
        for _ in range(6):
            assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "tighten"}).status_code == 200
        assert ctrl.env.get_eval_telemetry_HIDDEN()["task_specific"]["object_crushed"] is True

        r_crush = client.post("/v1/ai/action", json={"cmd_type": "task_fail"})
        assert r_crush.status_code == 200
        st_crush = r_crush.json()["state"]
        FirewallSanitizer.assert_ai_payload_clean(st_crush)
        crush_card = st_crush["experience"]["cards"][0]
        assert crush_card["condition_tag"] == "failure_avoidance_crush"
        assert "物体易碎" in crush_card["principle_summary"]
        assert "过大" in crush_card["principle_summary"]
        joined_crush = crush_card["principle_summary"] + " ".join(crush_card["corrective_steps"])
        for forbidden_specific in ("金线", "薄壁瓷柱", "上次失败前动作"):
            assert forbidden_specific not in joined_crush

        # 2) Reset, inject a live positive M1 hint, then slip & click Mentor Task Fail with empty reason
        assert client.post("/v1/human/reset", json={"task_name": "fragile_cylinder_grasp", "seed": 0, "variant": "standard"}).status_code == 200
        pos_hint = "夹爪对准物体中心位置"
        assert client.post("/v1/human/hint", json={"hint_text": pos_hint, "compile_now": False}).status_code == 200
        _ai_goto(sx, sy, 0.16, "normal")
        _ai_goto(sx, sy, 0.061, "slow")
        assert client.post("/v1/ai/action", json={"cmd_type": "gripper", "mode": "soft_close"}).status_code == 200
        _ai_goto(sx, sy, 0.16, "slow")

        r_slip1 = client.post("/v1/human/task_fail", json={"reason": "", "camera": "wrist"})
        assert r_slip1.status_code == 200
        comp_slip1 = r_slip1.json()["compiled"]
        assert comp_slip1["accepted"] is True
        assert comp_slip1["condition_tag"] == "failure_avoidance_slip"
        slip_card_obj = ctrl.store.get_card(comp_slip1["card_id"])
        assert slip_card_obj is not None
        assert pos_hint not in slip_card_obj.action_principle.summary
        assert pos_hint not in slip_card_obj.source_hint
        assert "光滑" in slip_card_obj.action_principle.summary
        assert "更大的夹爪力度" in slip_card_obj.action_principle.summary
        joined_slip = slip_card_obj.action_principle.summary + " ".join(slip_card_obj.action_principle.corrective_steps)
        for forbidden_specific in ("金线", "薄壁瓷柱", "上次失败前动作"):
            assert forbidden_specific not in joined_slip

        # 3) Repeated Task Fail clicks on the same slip condition MUST NOT auto-deprecate or clone!
        for _ in range(2):
            r_rep = client.post("/v1/human/task_fail", json={"reason": "", "camera": "wrist"})
            assert r_rep.status_code == 200
            comp_rep = r_rep.json()["compiled"]
            assert comp_rep["accepted"] is True
            assert comp_rep["card_id"] == comp_slip1["card_id"]
            assert comp_rep["store_action"] == "updated_same"

        all_cards = ctrl.store.list_cards(task_name="fragile_cylinder_grasp", include_inactive=True)
        assert len(all_cards) == 2
        assert all(c.status == "active" for c in all_cards)

        # 4) Downward-press brittle collapse at ~19.6% load (far_right T09 blind-eval bug):
        #    moving down (dz=-0.016) while pinching collapses jaws 55.8 -> 46.9mm with load=0 -> crush!
        ctrl._episode_last_gripper_mode = "tighten"
        ctrl._episode_prev_grip_width_mm = 55.77
        ctrl._episode_prev_grip_load = 0.196
        ctrl._episode_prev_grip_contact = True
        ctrl._episode_crush_detected = False
        ctrl._record_episode_proprio_step(
            {"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": -0.016},
            {"gripper": {"width_mm": 46.96, "load_ratio": 0.0, "contact_detected": False}},
        )
        assert ctrl._episode_crush_detected is True

        # Conversely, losing contact on an UPWARD lift (dz=+0.08) MUST NOT falsely flag crush!
        ctrl._episode_last_gripper_mode = "tighten"
        ctrl._episode_prev_grip_width_mm = 55.77
        ctrl._episode_prev_grip_load = 0.196
        ctrl._episode_prev_grip_contact = True
        ctrl._episode_crush_detected = False
        ctrl._record_episode_proprio_step(
            {"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.08},
            {"gripper": {"width_mm": 46.0, "load_ratio": 0.0, "contact_detected": False}},
        )
        assert ctrl._episode_crush_detected is False
    finally:
        ctrl.env.close()







