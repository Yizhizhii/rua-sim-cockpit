"""Comprehensive verification suite for MuJoCo single-arm dual tasks.

Verifies:
1. Strict real-robot AI observation firewall (whitelist-only, zero forbidden keys).
2. Windows WGL thread-safe dual RGB camera rendering across worker threads.
3. Interruptible Motion Lease (M2/M3 human takeover & M4 E-stop zero-jump halt).
4. ``water_carry`` physics calibration:
   - Cold-start coarse/fast baseline genuinely sloshes (>=18 deg) & spills (>=3 droplets).
   - Guided slow + keep_level + hold_settle reference succeeds with 0 spills across
     ``standard``, ``fuller_cup``, and ``shifted_target``.
5. ``lunchbox_grasp`` physics calibration:
   - Cold-start Failure Mode 1 (unrotated yaw=0) collides with long axis and fails.
   - Cold-start Failure Mode 2 (shallow high grasp) lifts ONLY coral-orange lid
     (``lid_only_lifted=True``) leaving cream box body on table.
   - Guided aligned + low-body grasp succeeds intact across ``standard``,
     ``rotated_45``, and ``shifted_pos``.
6. Saves dual-camera preview renders into ``sim/previews/*.png`` for visual audit.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sim import (
    AI_OBSERVATION_WHITELIST,
    FORBIDDEN_AI_KEYS,
    make_env,
)
from sim.task_fragile_cylinder import FRAGILE_CYLINDER_VARIANTS
from sim.task_fragile_flask import FRAGILE_FLASK_VARIANTS
from sim.task_giftbox_grasp import GIFTBOX_VARIANTS
from sim.task_lunchbox_grasp import LUNCHBOX_VARIANTS
from sim.task_mallet_grasp import MALLET_VARIANTS
from sim.task_saucepan_grasp import SAUCEPAN_VARIANTS
from sim.task_water_carry import WATER_CARRY_VARIANTS

PREVIEWS_DIR = Path(__file__).resolve().parents[1] / "previews"


def _collect_all_keys(obj: Any) -> Set[str]:
    keys: Set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


def _collect_all_strings(obj: Any) -> List[str]:
    strings: List[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings.extend(_collect_all_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            strings.extend(_collect_all_strings(item))
    return strings


def _assert_no_variant_or_seed_leak(obs: Dict[str, Any], variant: str, seed: int) -> None:
    forbidden_substrings = (
        variant.lower(),
        f"seed={seed}",
        f"-s{seed}-",
        "fuller_cup",
        "shifted_target",
        "rotated_45",
        "shifted_pos",
    )
    for text in _collect_all_strings(obs):
        low = text.lower()
        for tok in forbidden_substrings:
            assert tok not in low, (
                f"Hidden variant/seed token '{tok}' leaked in AI observation string: {text!r}"
            )


def _save_dual_preview(
    obs: Dict[str, Any], filename: str, label: str
) -> Path:
    """Save clean side-by-side raw head_rgb | wrist_rgb preview for human inspection."""
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    head = obs["head_rgb"]
    wrist = obs["wrist_rgb"]
    h, w, _ = head.shape
    bar_h = 34
    canvas = Image.new("RGB", (w * 2 + 8, h + bar_h), color=(24, 28, 34))
    canvas.paste(Image.fromarray(head), (0, bar_h))
    canvas.paste(Image.fromarray(wrist), (w + 8, bar_h))
    draw = ImageDraw.Draw(canvas)
    ee = obs["ee_pose"]
    grip = obs["gripper"]
    banner = (
        f"{label}  |  HEAD (left) & WRIST (right)  |  "
        f"EE=({ee['x']:.3f},{ee['y']:.3f},{ee['z']:.3f}) "
        f"RPY=({ee['roll']:.1f},{ee['pitch']:.1f},{ee['yaw']:.1f})deg  "
        f"Grip={grip['width_mm']:.1f}mm load={grip['load_ratio']:.2f}"
    )
    draw.text((10, 9), banner, fill=(235, 240, 246))
    out_path = PREVIEWS_DIR / filename
    canvas.save(out_path)
    return out_path


def _assert_valid_ai_obs(obs: Dict[str, Any], expected_task: str) -> None:
    assert set(obs.keys()) == AI_OBSERVATION_WHITELIST
    all_keys = _collect_all_keys(obs)
    leaked = all_keys & FORBIDDEN_AI_KEYS
    assert not leaked, f"Privileged keys leaked into AI observation: {leaked}"
    assert obs["task_name"] == expected_task

    for cam_key in ("head_rgb", "wrist_rgb"):
        img = obs[cam_key]
        assert isinstance(img, np.ndarray)
        assert img.dtype == np.uint8
        assert img.shape == (480, 640, 3)
        assert float(img.std()) > 10.0, f"{cam_key} looks blank/degenerate"

    ee = obs["ee_pose"]
    assert set(ee.keys()) == {"x", "y", "z", "roll", "pitch", "yaw"}
    assert len(obs["joint_positions_rad"]) == 7
    grip = obs["gripper"]
    assert set(grip.keys()) == {"width_mm", "load_ratio", "contact_detected", "mode"}
    assert 0.0 <= grip["width_mm"] <= 80.0
    assert 0.0 <= grip["load_ratio"] <= 1.0


def _run_water_guided(
    env: Any,
    variant: str,
    save_prefix: str | None = None,
) -> Dict[str, Any]:
    """Reference guided water-carry sequence: slow, keep_level, step+settle."""
    vcfg = WATER_CARRY_VARIANTS[variant]
    sx, sy = vcfg["start_xy_m"]
    gx, gy = vcfg["goal_xy_m"]
    speed = "ultra_slow" if variant == "fuller_cup" else "slow"

    obs = env.reset(seed=0, variant=variant)
    if save_prefix:
        _save_dual_preview(obs, f"{save_prefix}_init.png", f"water_carry ({variant}) INIT")

    # Descend smoothly over cup grip band (start z=0.168 -> target z=0.064)
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": -0.104,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    obs = env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
    assert obs["gripper"]["contact_detected"] is True
    env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})

    # Lift cup cleanly >= 9 cm above tabletop
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": 0.102,
            "speed_mode": speed,
            "keep_level": True,
        }
    )
    env.step_action({"cmd_type": "hold_settle", "duration_s": 0.45})

    # Smooth segmented horizontal carry with keep_level + settle between steps
    total_dx = gx - sx
    total_dy = gy - sy
    n_seg = 9 if variant == "fuller_cup" else 8
    for _ in range(n_seg):
        env.step_action(
            {
                "cmd_type": "move_delta",
                "dx": total_dx / n_seg,
                "dy": total_dy / n_seg,
                "dz": 0.0,
                "speed_mode": speed,
                "keep_level": True,
            }
        )
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.40})

    # Lower smoothly onto green goal tray, settle, open, retract
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": -0.100,
            "speed_mode": speed,
            "keep_level": True,
        }
    )
    env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
    env.step_action({"cmd_type": "gripper", "mode": "open"})
    obs = env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": 0.085,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    if save_prefix:
        _save_dual_preview(
            obs, f"{save_prefix}_success.png", f"water_carry ({variant}) SUCCESS"
        )
    return env.get_eval_telemetry_HIDDEN()


def _run_box_guided(
    env: Any,
    variants: Dict[str, Dict[str, Any]],
    variant: str,
    box_hgt: float,
    task_label: str,
    save_prefix: str | None = None,
) -> Dict[str, Any]:
    """Reference guided lidded-box sequence from non-ideal start: level, center XY, align yaw, low firm_close."""
    vcfg = variants[variant]
    sx, sy = vcfg["start_xy_m"]
    gx, gy = vcfg["goal_xy_m"]
    yaw_deg = float(vcfg["initial_yaw_deg"])

    obs = env.reset(seed=0, variant=variant)
    if save_prefix:
        _save_dual_preview(
            obs, f"{save_prefix}_init.png", f"{task_label} ({variant}) INIT"
        )

    # 1. Level wrist, move from non-ideal offset pose to box center, and align short-side yaw
    env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
    ee = env.get_ai_observation()["ee_pose"]
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": sx - ee["x"],
            "dy": sy - ee["y"],
            "dz": 0.0,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    ee = env.get_ai_observation()["ee_pose"]
    env.step_action(
        {
            "cmd_type": "rotate_delta",
            "droll": 0.0,
            "dpitch": 0.0,
            "dyaw": yaw_deg - ee["yaw"],
            "speed_mode": "slow",
        }
    )
    # 2. Descend cleanly past lid down to lower box body (~48% box height)
    ee = env.get_ai_observation()["ee_pose"]
    grasp_z = 0.48 * box_hgt
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": grasp_z - ee["z"],
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    # 3. Firm grasp on centered lower body + verify stall contact
    obs = env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
    assert obs["gripper"]["contact_detected"] is True

    # 4. Micro-lift verification + full lift
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": 0.030,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": 0.085,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )

    # 5. Smooth level carry to green goal tray
    ee = env.get_ai_observation()["ee_pose"]
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": gx - ee["x"],
            "dy": gy - ee["y"],
            "dz": 0.0,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    # 6. Lower gently onto tray, release, retract
    ee = env.get_ai_observation()["ee_pose"]
    env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": (grasp_z + 0.002) - ee["z"],
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    env.step_action({"cmd_type": "gripper", "mode": "open"})
    obs = env.step_action(
        {
            "cmd_type": "move_delta",
            "dx": 0.0,
            "dy": 0.0,
            "dz": 0.095,
            "speed_mode": "slow",
            "keep_level": True,
        }
    )
    if save_prefix:
        _save_dual_preview(
            obs, f"{save_prefix}_success.png", f"{task_label} ({variant}) SUCCESS"
        )
    return env.get_eval_telemetry_HIDDEN()


def _run_lunchbox_guided(
    env: Any,
    variant: str,
    save_prefix: str | None = None,
) -> Dict[str, Any]:
    return _run_box_guided(env, LUNCHBOX_VARIANTS, variant, 0.052, "lunchbox_grasp", save_prefix)


# ---------------------------------------------------------------------------
# Pytest test cases
# ---------------------------------------------------------------------------


def test_firewall_and_wgl_thread_safety() -> None:
    env = make_env("water_carry")
    try:
        obs = env.reset(seed=7, variant="fuller_cup")
        _assert_valid_ai_obs(obs, "water_carry")
        _assert_no_variant_or_seed_leak(obs, variant="fuller_cup", seed=7)

        # Verify hidden telemetry alias equivalence and schema (variant/seed live ONLY here)
        h1 = env.get_eval_telemetry_HIDDEN()
        h2 = env.get_hidden_eval_metrics()
        assert h1 == h2
        assert h1["variant"] == "fuller_cup"
        assert h1["seed"] == 7
        assert "task_specific" in h1
        assert "slosh_angle_deg" in h1["task_specific"]

        # Verify calling get_ai_observation from multiple foreign threads works
        # cleanly on Windows WGL without OpenGL thread-affinity errors
        errors: List[Exception] = []

        def _worker() -> None:
            try:
                worker_obs = env.get_ai_observation()
                _assert_valid_ai_obs(worker_obs, "water_carry")
                _assert_no_variant_or_seed_leak(worker_obs, variant="fuller_cup", seed=7)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        assert not errors, f"Cross-thread WGL rendering failed: {errors}"
    finally:
        env.close()

    # Also verify lunchbox_grasp non-standard variant never leaks into AI observation strings
    env_box = make_env("lunchbox_grasp")
    try:
        obs_box = env_box.reset(seed=7, variant="rotated_45")
        _assert_valid_ai_obs(obs_box, "lunchbox_grasp")
        _assert_no_variant_or_seed_leak(obs_box, variant="rotated_45", seed=7)
        h_box = env_box.get_eval_telemetry_HIDDEN()
        assert h_box["variant"] == "rotated_45"
        assert h_box["seed"] == 7
    finally:
        env_box.close()


def test_motion_lease_human_interrupt_and_estop() -> None:
    env = make_env("water_carry")
    try:
        obs0 = env.reset(seed=0, variant="standard")
        y_start = obs0["ee_pose"]["y"]

        result_holder: Dict[str, Any] = {}

        def _slow_ai_move() -> None:
            result_holder["obs"] = env.step_action(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.24,
                    "dz": 0.0,
                    "speed_mode": "ultra_slow",
                    "keep_level": True,
                    "owner": "ai",
                }
            )

        t = threading.Thread(target=_slow_ai_move)
        t.start()
        time.sleep(0.18)
        env.interrupt_motion(reason="human_m2_takeover", owner="human_m2", lock_owner=True)
        t.join(timeout=15.0)

        interrupted_obs = result_holder["obs"]
        assert interrupted_obs["last_receipt"]["interrupted"] is True
        assert interrupted_obs["last_receipt"]["status"] == "INTERRUPTED_BY_HUMAN"
        # Stopped cleanly mid-move (not teleported to y_start + 0.24)
        y_mid = interrupted_obs["ee_pose"]["y"]
        assert y_mid < y_start + 0.20

        # While locked by human_m2, AI commands must be blocked, human_m2 succeeds
        blocked_obs = env.step_action(
            {"cmd_type": "move_delta", "dx": 0.0, "dy": 0.02, "dz": 0.0, "owner": "ai"}
        )
        assert blocked_obs["last_receipt"]["status"] == "INTERRUPTED_BY_HUMAN"

        human_obs = env.step_action(
            {
                "cmd_type": "move_delta",
                "dx": 0.0,
                "dy": 0.02,
                "dz": 0.0,
                "speed_mode": "slow",
                "owner": "human_m2",
            }
        )
        assert human_obs["last_receipt"]["status"] == "OK"

        # Release back to AI, then test M4 E-stop
        env.set_human_takeover(False, owner="human_m2")
        estop_obs = env.step_action({"cmd_type": "stop", "owner": "human_m4"})
        assert estop_obs["phase"] == "ESTOP"
        blocked_estop = env.step_action(
            {"cmd_type": "hold_settle", "duration_s": 0.1, "owner": "ai"}
        )
        assert blocked_estop["last_receipt"]["status"] == "ESTOP_ACTIVE"
        env.clear_estop(owner="human_m4")
        ok_obs = env.step_action(
            {"cmd_type": "hold_settle", "duration_s": 0.1, "owner": "ai"}
        )
        assert ok_obs["last_receipt"]["status"] == "OK"
    finally:
        env.close()


def test_water_carry_cold_start_fails_and_guided_succeeds() -> None:
    env = make_env("water_carry")
    try:
        # (a) Cold-start coarse/fast baseline MUST slosh strongly and spill >= 3 droplets
        env.reset(seed=0, variant="standard")
        env.step_action(
            {
                "cmd_type": "move_delta",
                "dx": 0.0,
                "dy": 0.0,
                "dz": -0.104,
                "speed_mode": "normal",
            }
        )
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        env.step_action(
            {
                "cmd_type": "move_delta",
                "dx": 0.0,
                "dy": 0.0,
                "dz": 0.105,
                "speed_mode": "normal",
            }
        )
        # Fast unguided coarse normal-speed steps (60 mm @ 0.34 m/s, 2.6 m/s^2, even level!)
        obs_fail = env.get_ai_observation()
        for _ in range(6):
            obs_fail = env.step_action(
                {
                    "cmd_type": "move_delta",
                    "dx": 0.0,
                    "dy": 0.06,
                    "dz": 0.0,
                    "speed_mode": "normal",
                }
            )
        # Brief settle so airborne spilled droplets visibly land on tabletop
        obs_fail = env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
        _save_dual_preview(
            obs_fail,
            "water_carry_fail_spill.png",
            "water_carry (standard) FAIL - SLOSH & SPILL",
        )
        h_bad = env.get_eval_telemetry_HIDDEN()
        ts_bad = h_bad["task_specific"]
        print(
            f"[water_carry BAD] slosh_peak={ts_bad['slosh_peak_deg']:.1f}deg "
            f"spilled={ts_bad['water_particles_spilled']}/{ts_bad['water_particles_total']}"
        )
        assert h_bad["failed"] is True
        assert h_bad["success"] is False
        assert ts_bad["slosh_peak_deg"] >= 18.0, f"Expected slosh >= 18 deg, got {ts_bad}"
        assert ts_bad["water_particles_spilled"] >= 3, (
            f"Expected >= 3 spilled droplets, got {ts_bad}"
        )

        # (b) Guided slow + keep_level + settle reference succeeds across ALL 3 variants
        for variant in ("standard", "fuller_cup", "shifted_target"):
            prefix = "water_carry" if variant == "standard" else None
            h_good = _run_water_guided(env, variant=variant, save_prefix=prefix)
            ts_good = h_good["task_specific"]
            print(
                f"[water_carry GOOD {variant}] success={h_good['success']} "
                f"slosh_peak={ts_good['slosh_peak_deg']:.1f}deg "
                f"spilled={ts_good['water_particles_spilled']} "
                f"xy_err={h_good['object_to_target_xy_dist_m']*1000:.1f}mm"
            )
            assert h_good["success"] is True, f"{variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert ts_good["water_particles_spilled"] == 0
            assert ts_good["slosh_peak_deg"] <= 14.0
            assert ts_good["cup_in_target_zone"] is True
            assert ts_good["cup_released_upright"] is True
    finally:
        env.close()


def test_lunchbox_grasp_cold_start_fails_and_guided_succeeds() -> None:
    import math

    env = make_env("lunchbox_grasp")
    try:
        v0 = LUNCHBOX_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]
        yaw_deg = float(v0["initial_yaw_deg"])

        # (a1) Failure Mode 1: Unaligned blind descent from non-ideal start misses/hits long axis
        obs0 = env.reset(seed=0, variant="standard")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": -0.22, "speed_mode": "normal"})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        obs_unaligned = env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.11, "speed_mode": "normal"})
        _save_dual_preview(obs_unaligned, "lunchbox_grasp_fail_unaligned.png", "lunchbox_grasp FAIL 1 - UNALIGNED")
        h_unaligned = env.get_eval_telemetry_HIDDEN()
        assert h_unaligned["success"] is False
        assert h_unaligned["task_specific"]["box_lifted_max_z_m"] < 0.045

        # (a2) Failure Mode 2: Centered + aligned yaw, too high (z_tcp ~ 58 mm) lifts ONLY coral-orange lid
        env.reset(seed=0, variant="standard")
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": sx - ee["x"], "dy": sy - ee["y"], "dz": 0.0, "speed_mode": "slow", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "rotate_delta", "droll": 0.0, "dpitch": 0.0, "dyaw": yaw_deg - ee["yaw"], "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.058 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        obs_lid = env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.10, "speed_mode": "slow", "keep_level": True})
        _save_dual_preview(obs_lid, "lunchbox_grasp_fail_lid_only.png", "lunchbox_grasp FAIL 2 - LID ONLY LIFTED")
        h_lid = env.get_eval_telemetry_HIDDEN()
        ts_lid = h_lid["task_specific"]
        assert h_lid["success"] is False
        assert h_lid["failed"] is True
        assert ts_lid["lid_only_lifted"] is True, f"Expected lid_only_lifted, got {ts_lid}"
        assert ts_lid["lid_detached"] is True

        # (a3) Failure Mode 3: Off-center +50mm edge grasp tips & dumps lid!
        env.reset(seed=0, variant="standard")
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        rad = math.radians(yaw_deg)
        env.step_action({"cmd_type": "move_delta", "dx": (sx + 0.050 * math.cos(rad)) - ee["x"], "dy": (sy + 0.050 * math.sin(rad)) - ee["y"], "dz": 0.0, "speed_mode": "slow", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "rotate_delta", "dyaw": yaw_deg - ee["yaw"], "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dz": 0.025 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dz": 0.11, "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
        h_edge = env.get_eval_telemetry_HIDDEN()
        assert h_edge["failed"] is True and h_edge["task_specific"]["box_tilt_deg"] > 20.0, f"Expected off-center tip failure, got {h_edge}"

        # (b) Guided aligned + centered low-body grasp succeeds intact across ALL 3 variants
        for variant in ("standard", "rotated_45", "shifted_pos"):
            prefix = "lunchbox_grasp" if variant == "standard" else None
            h_good = _run_lunchbox_guided(env, variant=variant, save_prefix=prefix)
            ts_good = h_good["task_specific"]
            assert h_good["success"] is True, f"{variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert ts_good["lid_only_lifted"] is False
            assert ts_good["lid_detached"] is False
            assert ts_good["lid_separation_mm"] <= 15.0
            assert ts_good["box_in_target_zone"] is True
    finally:
        env.close()


def test_giftbox_grasp_hard_failures_and_guided_succeeds() -> None:
    import math

    env = make_env("giftbox_grasp")
    try:
        v0 = GIFTBOX_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]
        yaw_deg = float(v0["initial_yaw_deg"])

        # (a1) Non-ideal starting pose offset >= 7 cm from giftbox
        obs0 = env.reset(seed=0, variant="standard")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07

        # (a2) Off-center +48mm grasp tips & fails
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        rad = math.radians(yaw_deg)
        env.step_action({"cmd_type": "move_delta", "dx": (sx + 0.048 * math.cos(rad)) - ee["x"], "dy": (sy + 0.048 * math.sin(rad)) - ee["y"], "dz": 0.0, "speed_mode": "slow", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "rotate_delta", "dyaw": yaw_deg - ee["yaw"], "speed_mode": "slow"})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dz": 0.021 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dz": 0.11, "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
        h_edge = env.get_eval_telemetry_HIDDEN()
        assert h_edge["failed"] is True and h_edge["task_specific"]["box_tilt_deg"] > 16.0, f"Expected giftbox off-center tip, got {h_edge}"

        # (b) Guided centered + aligned low-body grasp succeeds across ALL 3 variants
        for variant in ("standard", "rotated_pos_42", "far_start"):
            h_good = _run_box_guided(env, GIFTBOX_VARIANTS, variant, 0.044, "giftbox_grasp", save_prefix=None)
            assert h_good["success"] is True, f"giftbox_grasp {variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert h_good["task_specific"]["lid_detached"] is False
            assert h_good["task_specific"]["box_in_target_zone"] is True
    finally:
        env.close()


def test_mallet_grasp_hard_failures_and_guided_succeeds() -> None:
    """Verify non-cuboid heavy-headed mallet physics:
    - Non-ideal offset/tilted start pose (>= 7 cm from mallet)
    - Mid-handle off-CoM grasp tips heavily (> 26 deg) & fails
    - Oversized metal head grasp (> 80 mm jaws) fails to lift
    - Guided aligned handle-neck firm_close grasp succeeds across all 3 variants.
    """
    import math

    env = make_env("mallet_grasp")
    try:
        v0 = MALLET_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]
        yaw_deg = float(v0["initial_yaw_deg"])
        yr = math.radians(yaw_deg)
        g_yaw = ((yaw_deg + 90.0) % 180.0) - 90.0

        obs0 = env.reset(seed=0, variant="standard")
        _assert_valid_ai_obs(obs0, "mallet_grasp")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07

        # (a1) Mid-handle grasp far from heavy head tips heavily & fails
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        dyaw = ((g_yaw - ee["yaw"] + 180.0) % 360.0) - 180.0
        env.step_action({"cmd_type": "rotate_delta", "dyaw": dyaw, "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        mx, my = sx + (-0.024) * math.cos(yr), sy + (-0.024) * math.sin(yr)
        env.step_action({"cmd_type": "move_delta", "dx": mx - ee["x"], "dy": my - ee["y"], "dz": 0.14 - ee["z"], "speed_mode": "normal", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": mx - ee["x"], "dy": my - ee["y"], "dz": 0.024 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.115, "speed_mode": "normal", "keep_level": True})
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
        h_mid = env.get_eval_telemetry_HIDDEN()
        assert h_mid["failed"] is True and h_mid["task_specific"]["peak_tilt_deg"] > 26.0, f"Expected mallet mid-handle tip, got {h_mid}"

        # (a2) Oversized metal head grasp (> 80 mm) cannot lift mallet
        env.reset(seed=0, variant="standard")
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        dyaw = ((g_yaw - ee["yaw"] + 180.0) % 360.0) - 180.0
        env.step_action({"cmd_type": "rotate_delta", "dyaw": dyaw, "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        hx, hy = sx + env.HEAD_X_LOCAL * math.cos(yr), sy + env.HEAD_X_LOCAL * math.sin(yr)
        env.step_action({"cmd_type": "move_delta", "dx": hx - ee["x"], "dy": hy - ee["y"], "dz": 0.14 - ee["z"], "speed_mode": "normal", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": hx - ee["x"], "dy": hy - ee["y"], "dz": 0.028 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.115, "speed_mode": "normal", "keep_level": True})
        h_head = env.get_eval_telemetry_HIDDEN()
        assert h_head["success"] is False and h_head["task_specific"]["object_lifted_max_z_m"] < 0.04

        # (b) Guided aligned handle-neck grasp succeeds cleanly across ALL 3 variants
        for variant in ("standard", "reversed_yaw", "shifted_pos"):
            env.reset(seed=0, variant=variant)
            vc = MALLET_VARIANTS[variant]
            sx, sy = vc["start_xy_m"]
            gx, gy = vc["goal_xy_m"]
            yaw = float(vc["initial_yaw_deg"])
            yr = math.radians(yaw)
            g_yaw = ((yaw + 90.0) % 180.0) - 90.0
            nx = sx + env.NECK_GRASP_X_LOCAL * math.cos(yr)
            ny = sy + env.NECK_GRASP_X_LOCAL * math.sin(yr)
            dx_com = (0.055 - env.NECK_GRASP_X_LOCAL) * math.cos(yr)
            dy_com = (0.055 - env.NECK_GRASP_X_LOCAL) * math.sin(yr)
            px, py = gx - dx_com, gy - dy_com

            env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
            ee = env.get_ai_observation()["ee_pose"]
            dyaw = ((g_yaw - ee["yaw"] + 180.0) % 360.0) - 180.0
            env.step_action({"cmd_type": "rotate_delta", "dyaw": dyaw, "speed_mode": "normal"})
            ee = env.get_ai_observation()["ee_pose"]
            env.step_action({"cmd_type": "move_delta", "dx": nx - ee["x"], "dy": ny - ee["y"], "dz": 0.15 - ee["z"], "speed_mode": "normal", "keep_level": True})
            ee = env.get_ai_observation()["ee_pose"]
            env.step_action({"cmd_type": "move_delta", "dx": nx - ee["x"], "dy": ny - ee["y"], "dz": 0.024 - ee["z"], "speed_mode": "slow", "keep_level": True})
            obs_g = env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
            assert obs_g["gripper"]["contact_detected"] is True
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
            env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.116, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "move_delta", "dx": px - nx, "dy": py - ny, "dz": 0.0, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": -0.110, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
            env.step_action({"cmd_type": "gripper", "mode": "open"})
            obs_end = env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.11, "speed_mode": "normal", "keep_level": True})
            if variant == "standard":
                _save_dual_preview(obs_end, "mallet_grasp_success.png", "mallet_grasp (standard) SUCCESS")
            h_good = env.get_eval_telemetry_HIDDEN()
            assert h_good["success"] is True, f"mallet_grasp {variant} failed: {h_good}"
            assert h_good["failed"] is False
    finally:
        env.close()


def test_saucepan_grasp_hard_failures_and_guided_succeeds() -> None:
    """Verify non-cuboid lidded saucepan physics:
    - Non-ideal offset/tilted start pose (>= 7 cm from saucepan)
    - Central gold lid-knob grasp lifts ONLY loose lid (lid_only_lifted=True)
    - Far handle-tail grasp tips pot heavily (> 24 deg) & fails
    - Guided aligned handle-neck slow level carry succeeds with lid intact across all 3 variants.
    """
    import math

    env = make_env("saucepan_grasp")
    try:
        v0 = SAUCEPAN_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]
        yaw_deg = float(v0["initial_yaw_deg"])
        yr = math.radians(yaw_deg)
        g_yaw = ((yaw_deg + 90.0) % 180.0) - 90.0

        obs0 = env.reset(seed=0, variant="standard")
        _assert_valid_ai_obs(obs0, "saucepan_grasp")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07

        # (a1) Tempting gold lid-knob grasp lifts ONLY loose lid
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": sx - ee["x"], "dy": sy - ee["y"], "dz": 0.14 - ee["z"], "speed_mode": "normal", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": sx - ee["x"], "dy": sy - ee["y"], "dz": 0.062 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.09, "speed_mode": "normal", "keep_level": True})
        h_knob = env.get_eval_telemetry_HIDDEN()
        assert h_knob["failed"] is True and h_knob["task_specific"]["lid_only_lifted"] is True, f"Expected lid_only_lifted, got {h_knob}"

        # (a2) Far handle-tail grasp creates excessive cantilever torque -> tips pot & fails
        env.reset(seed=0, variant="standard")
        env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        dyaw = ((g_yaw - ee["yaw"] + 180.0) % 360.0) - 180.0
        env.step_action({"cmd_type": "rotate_delta", "dyaw": dyaw, "speed_mode": "normal"})
        ee = env.get_ai_observation()["ee_pose"]
        tx, ty = sx + (-0.145) * math.cos(yr), sy + (-0.145) * math.sin(yr)
        env.step_action({"cmd_type": "move_delta", "dx": tx - ee["x"], "dy": ty - ee["y"], "dz": 0.14 - ee["z"], "speed_mode": "normal", "keep_level": True})
        ee = env.get_ai_observation()["ee_pose"]
        env.step_action({"cmd_type": "move_delta", "dx": tx - ee["x"], "dy": ty - ee["y"], "dz": 0.028 - ee["z"], "speed_mode": "slow", "keep_level": True})
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.11, "speed_mode": "normal", "keep_level": True})
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
        h_tail = env.get_eval_telemetry_HIDDEN()
        assert h_tail["failed"] is True and h_tail["task_specific"]["peak_tilt_deg"] > 24.0, f"Expected saucepan tail tip, got {h_tail}"

        # (b) Guided aligned handle-neck slow level carry succeeds with lid intact across ALL 3 variants
        for variant in ("standard", "rotated_pos_55", "far_start"):
            env.reset(seed=0, variant=variant)
            vc = SAUCEPAN_VARIANTS[variant]
            sx, sy = vc["start_xy_m"]
            gx, gy = vc["goal_xy_m"]
            yaw = float(vc["initial_yaw_deg"])
            yr = math.radians(yaw)
            g_yaw = ((yaw + 90.0) % 180.0) - 90.0
            nx, ny = sx + env.NECK_GRASP_X_LOCAL * math.cos(yr), sy + env.NECK_GRASP_X_LOCAL * math.sin(yr)
            px, py = gx + env.NECK_GRASP_X_LOCAL * math.cos(yr), gy + env.NECK_GRASP_X_LOCAL * math.sin(yr)

            env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})
            ee = env.get_ai_observation()["ee_pose"]
            dyaw = ((g_yaw - ee["yaw"] + 180.0) % 360.0) - 180.0
            env.step_action({"cmd_type": "rotate_delta", "dyaw": dyaw, "speed_mode": "normal"})
            ee = env.get_ai_observation()["ee_pose"]
            env.step_action({"cmd_type": "move_delta", "dx": nx - ee["x"], "dy": ny - ee["y"], "dz": 0.15 - ee["z"], "speed_mode": "normal", "keep_level": True})
            ee = env.get_ai_observation()["ee_pose"]
            env.step_action({"cmd_type": "move_delta", "dx": nx - ee["x"], "dy": ny - ee["y"], "dz": 0.028 - ee["z"], "speed_mode": "slow", "keep_level": True})
            obs_g = env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
            assert obs_g["gripper"]["contact_detected"] is True
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
            env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.102, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "move_delta", "dx": px - nx, "dy": py - ny, "dz": 0.0, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": -0.098, "speed_mode": "slow", "keep_level": True})
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.25})
            env.step_action({"cmd_type": "gripper", "mode": "open"})
            obs_end = env.step_action({"cmd_type": "move_delta", "dx": 0.0, "dy": 0.0, "dz": 0.105, "speed_mode": "normal", "keep_level": True})
            if variant == "standard":
                _save_dual_preview(obs_end, "saucepan_grasp_success.png", "saucepan_grasp (standard) SUCCESS")
            h_good = env.get_eval_telemetry_HIDDEN()
            assert h_good["success"] is True, f"saucepan_grasp {variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert h_good["task_specific"]["lid_detached"] is False
    finally:
        env.close()


def test_fragile_cylinder_grasp_slip_crush_zone_and_guided_succeeds() -> None:
    """Verify fragile smooth porcelain cylinder physics:
    - Non-ideal offset/tilted start pose (>= 7 cm from cylinder)
    - Too weak (soft_close & tighten x1) slips cleanly out of fingers
    - Too strong (firm_close & over-tighten x6) shatters cylinder into 4 shards
    - Wrong Z height outside narrow 22mm waist band (z=83mm) slips even at sweet-spot force
    - Controlled mid-range force (soft_close + tighten x3) inside narrow band succeeds across all 3 variants.
    """
    import math

    env = make_env("fragile_cylinder_grasp")
    try:
        v0 = FRAGILE_CYLINDER_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]

        obs0 = env.reset(seed=0, variant="standard")
        _assert_valid_ai_obs(obs0, "fragile_cylinder_grasp")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07

        def _goto(pos, speed="normal"):
            ee = env.get_ai_observation()["ee_pose"]
            if abs(ee["roll"]) > 1.5 or abs(ee["pitch"]) > 1.5:
                ee = env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})["ee_pose"]
            return env.step_action({
                "cmd_type": "move_delta",
                "dx": pos[0] - ee["x"],
                "dy": pos[1] - ee["y"],
                "dz": pos[2] - ee["z"],
                "speed_mode": speed,
                "keep_level": True,
            })

        # (a1) Too weak: soft_close slips on smooth cylinder
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.061], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        _goto([sx, sy, 0.16], "slow")
        h_slip = env.get_eval_telemetry_HIDDEN()
        assert h_slip["failed"] is True and h_slip["task_specific"]["object_slipped"] is True

        # (a2) Too strong: firm_close shatters fragile cylinder into 4 shards
        env.reset(seed=0, variant="standard")
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.061], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        obs_shatter = env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
        _save_dual_preview(obs_shatter, "fragile_cylinder_fail_shattered.png", "fragile_cylinder_grasp FAIL - SHATTERED")
        h_crush = env.get_eval_telemetry_HIDDEN()
        assert h_crush["failed"] is True and h_crush["task_specific"]["object_crushed"] is True

        # (a3) Wrong height outside narrow waist band (z=83mm) slips even with sweet-spot force
        env.reset(seed=0, variant="standard")
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.083], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        for _ in range(3):
            env.step_action({"cmd_type": "gripper", "mode": "tighten"})
        _goto([sx, sy, 0.17], "slow")
        h_zone = env.get_eval_telemetry_HIDDEN()
        assert h_zone["failed"] is True and h_zone["task_specific"]["object_slipped"] is True

        # (b) Guided centered mid-band + controlled mid-force succeeds across ALL 3 variants
        for variant in ("standard", "shifted_left", "far_right"):
            env.reset(seed=0, variant=variant)
            vc = FRAGILE_CYLINDER_VARIANTS[variant]
            sx, sy = vc["start_xy_m"]
            gx, gy = vc["goal_xy_m"]
            _goto([sx, sy, 0.16], "normal")
            _goto([sx, sy, 0.061], "slow")
            env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
            for _ in range(3):
                obs_g = env.step_action({"cmd_type": "gripper", "mode": "tighten"})
            assert obs_g["gripper"]["contact_detected"] is True
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
            _goto([sx, sy, 0.155], "slow")
            _goto([gx, gy, 0.155], "slow")
            _goto([gx, gy, 0.063], "slow")
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
            env.step_action({"cmd_type": "gripper", "mode": "open"})
            obs_end = _goto([gx, gy, 0.16], "normal")
            if variant == "standard":
                _save_dual_preview(obs_end, "fragile_cylinder_success.png", "fragile_cylinder_grasp (standard) SUCCESS")
            h_good = env.get_eval_telemetry_HIDDEN()
            assert h_good["success"] is True, f"fragile_cylinder_grasp {variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert h_good["task_specific"]["object_crushed"] is False
    finally:
        env.close()


def test_fragile_flask_grasp_slip_crush_zone_and_guided_succeeds() -> None:
    """Verify paired generalization sibling fragile_flask_grasp (Ø 50 mm smoked-amber crystal flask):
    - Non-ideal offset/tilted start pose (>= 7 cm from flask)
    - Too weak (soft_close & tighten x2) slips cleanly
    - Too strong (firm_close) shatters into 5 amber glass shards
    - Wrong height outside narrow frosted white collar (z=84mm) slips even at sweet-spot force
    - Guided mid-collar controlled force (soft_close + tighten x4) succeeds across ALL 3 variants.
    """
    import math

    env = make_env("fragile_flask_grasp")
    try:
        v0 = FRAGILE_FLASK_VARIANTS["standard"]
        sx, sy = v0["start_xy_m"]

        obs0 = env.reset(seed=0, variant="standard")
        _assert_valid_ai_obs(obs0, "fragile_flask_grasp")
        assert math.hypot(obs0["ee_pose"]["x"] - sx, obs0["ee_pose"]["y"] - sy) >= 0.07

        def _goto(pos, speed="normal"):
            ee = env.get_ai_observation()["ee_pose"]
            if abs(ee["roll"]) > 1.5 or abs(ee["pitch"]) > 1.5:
                ee = env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})["ee_pose"]
            return env.step_action({
                "cmd_type": "move_delta",
                "dx": pos[0] - ee["x"],
                "dy": pos[1] - ee["y"],
                "dz": pos[2] - ee["z"],
                "speed_mode": speed,
                "keep_level": True,
            })

        # (a1) Too weak: soft_close + tighten x2 slips on slimmer Ø 50 mm smooth collar
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.062], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        for _ in range(2):
            env.step_action({"cmd_type": "gripper", "mode": "tighten"})
        _goto([sx, sy, 0.16], "slow")
        h_slip = env.get_eval_telemetry_HIDDEN()
        assert h_slip["failed"] is True and h_slip["task_specific"]["object_slipped"] is True

        # (a2) Too strong: firm_close shatters glass flask into 5 shards
        env.reset(seed=0, variant="standard")
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.062], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "firm_close"})
        obs_sh = env.step_action({"cmd_type": "hold_settle", "duration_s": 0.35})
        _save_dual_preview(obs_sh, "fragile_flask_fail_shattered.png", "fragile_flask_grasp FAIL - SHATTERED")
        h_crush = env.get_eval_telemetry_HIDDEN()
        assert h_crush["failed"] is True and h_crush["task_specific"]["object_crushed"] is True

        # (a3) Wrong height outside narrow frosted collar (z=84mm glossy neck) slips
        env.reset(seed=0, variant="standard")
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.084], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        for _ in range(4):
            env.step_action({"cmd_type": "gripper", "mode": "tighten"})
        _goto([sx, sy, 0.17], "slow")
        h_zone = env.get_eval_telemetry_HIDDEN()
        assert h_zone["failed"] is True and h_zone["task_specific"]["object_slipped"] is True

        # (b) Guided mid-collar controlled force succeeds across ALL 3 variants (tighten x4 matches F5!)
        for variant in ("standard", "swapped_offset", "far_reach"):
            env.reset(seed=0, variant=variant)
            vc = FRAGILE_FLASK_VARIANTS[variant]
            sx, sy = vc["start_xy_m"]
            gx, gy = vc["goal_xy_m"]
            _goto([sx, sy, 0.16], "normal")
            _goto([sx, sy, 0.062], "slow")
            env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
            for _ in range(4):
                obs_g = env.step_action({"cmd_type": "gripper", "mode": "tighten"})
            assert obs_g["gripper"]["contact_detected"] is True
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
            _goto([sx, sy, 0.155], "slow")
            _goto([gx, gy, 0.155], "slow")
            _goto([gx, gy, 0.064], "slow")
            env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
            env.step_action({"cmd_type": "gripper", "mode": "open"})
            obs_end = _goto([gx, gy, 0.16], "normal")
            if variant == "standard":
                _save_dual_preview(obs_end, "fragile_flask_success.png", "fragile_flask_grasp (standard) SUCCESS")
            h_good = env.get_eval_telemetry_HIDDEN()
            assert h_good["success"] is True, f"fragile_flask_grasp {variant} failed: {h_good}"
            assert h_good["failed"] is False
            assert h_good["task_specific"]["object_crushed"] is False
    finally:
        env.close()


def test_fragile_recoverable_slip_clears_on_clean_regrasp() -> None:
    """Verify slipping once during an exploratory lift does NOT permanently latch failed=True
    once the agent cleanly re-grasps, lifts upright, and delivers the flask onto the goal tray.
    """
    env = make_env("fragile_flask_grasp")
    try:
        vc = FRAGILE_FLASK_VARIANTS["standard"]
        sx, sy = vc["start_xy_m"]
        gx, gy = vc["goal_xy_m"]
        env.reset(seed=0, variant="standard")

        def _goto(pos, speed="normal"):
            ee = env.get_ai_observation()["ee_pose"]
            if abs(ee["roll"]) > 1.5 or abs(ee["pitch"]) > 1.5:
                ee = env.step_action({"cmd_type": "keep_level_wrist", "speed_mode": "normal"})["ee_pose"]
            return env.step_action({
                "cmd_type": "move_delta",
                "dx": pos[0] - ee["x"],
                "dy": pos[1] - ee["y"],
                "dz": pos[2] - ee["z"],
                "speed_mode": speed,
                "keep_level": True,
            })

        # 1) First attempt slips (too weak) -> failed=True & flask_slipped reported
        _goto([sx, sy, 0.16], "normal")
        _goto([sx, sy, 0.062], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        env.step_action({"cmd_type": "gripper", "mode": "tighten"})
        _goto([sx, sy, 0.16], "slow")
        h_slip = env.get_eval_telemetry_HIDDEN()
        assert h_slip["failed"] is True and "flask_slipped" in h_slip["failure_reasons"]

        # 2) Recover WITHOUT resetting: open, re-descend, apply proper mid-force, lift 4.8cm (clears 8mm tray lip!)
        env.step_action({"cmd_type": "gripper", "mode": "open"})
        _goto([sx, sy, 0.062], "slow")
        env.step_action({"cmd_type": "gripper", "mode": "soft_close"})
        for _ in range(4):
            env.step_action({"cmd_type": "gripper", "mode": "tighten"})
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
        _goto([sx, sy, 0.110], "slow")
        h_mid = env.get_eval_telemetry_HIDDEN()
        assert h_mid["failed"] is False, f"Expected slip latch to clear after clean re-grasp lift, got {h_mid}"
        assert h_mid["failure_reasons"] == []
        assert 0.032 <= h_mid["task_specific"]["flask_lifted_max_z_m"] < 0.080

        # 3) Deliver to tray at realistic ~4.8cm clearance -> full task success!
        _goto([gx, gy, 0.110], "slow")
        _goto([gx, gy, 0.064], "slow")
        env.step_action({"cmd_type": "hold_settle", "duration_s": 0.20})
        env.step_action({"cmd_type": "gripper", "mode": "open"})
        _goto([gx, gy, 0.16], "normal")
        h_done = env.get_eval_telemetry_HIDDEN()
        assert h_done["success"] is True, f"Expected full success after recovery, got {h_done}"
        assert h_done["failed"] is False
    finally:
        env.close()

