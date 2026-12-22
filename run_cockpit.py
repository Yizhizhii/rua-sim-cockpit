#!/usr/bin/env python3
"""One-command Windows launcher for the RUA AI-Friendly Robotic Cockpit Server.

Usage:
    python run_cockpit.py --task water_carry --port 8765
    python run_cockpit.py --task lunchbox_grasp --variant rotated_45 --port 8765

Views:
    http://127.0.0.1:8765/ai      -> Pure 1280x720 Skydive-ready AI Cockpit (zero privileged info)
    http://127.0.0.1:8765/mentor  -> 5-Level Human Mentor Console (M0-M4 + Experience DAG + Watchpoint ROI)
    http://127.0.0.1:8765/eval    -> Isolated Researcher-Only Evaluation Dashboard
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cockpit.server import CockpitController, MockDummyEnv, create_app


def _make_sim_env(task_name: str, use_mock: bool = False):
    if use_mock:
        return MockDummyEnv(task_name=task_name)
    from sim import make_env

    return make_env(task_name=task_name, render_width=640, render_height=480)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the RUA AI Robotic Cockpit & Experience Server.")
    parser.add_argument(
        "--task",
        choices=[
            "water_carry",
            "mallet_grasp",
            "saucepan_grasp",
            "fragile_cylinder_grasp",
            "fragile_flask_grasp",
            "lunchbox_grasp",
            "giftbox_grasp",
        ],
        default="water_carry",
    )
    parser.add_argument("--variant", default="standard", help="Task variant (e.g. standard, fuller_cup, shifted_target, rotated_45, shifted_pos)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--exp-dir", default=str(ROOT_DIR / "experience_data"), help="Directory for graph.sqlite, embeddings.npz, cards/, vault/, hil_buffer/")
    parser.add_argument("--mock", action="store_true", help="Use offline mock env instead of MuJoCo (for UI/API dry runs)")
    parser.add_argument("--open-browser", action="store_true", help="Automatically open /mentor in default browser")
    args = parser.parse_args()

    env = _make_sim_env(args.task, use_mock=args.mock)
    base_url = f"http://{args.host}:{args.port}"
    controller = CockpitController(
        env=env,
        exp_dir=args.exp_dir,
        env_factory=lambda t: _make_sim_env(t, use_mock=args.mock),
        task_name=args.task,
        seed=args.seed,
        variant=args.variant,
        base_url=base_url,
    )
    app = create_app(controller)

    print("=" * 72)
    print(f" RUA AI Robotic Cockpit running on {base_url}")
    print(f"   AI Pure 1280x720 Viewport (for Skydive): {base_url}/ai")
    print(f"   Human Mentor Console (M0-M4):            {base_url}/mentor")
    print(f"   Researcher-Only Eval Dashboard:          {base_url}/eval")
    print(f"   Mode B Panel JPEG:                       {base_url}/v1/ai/panel.jpg")
    print(f"   Mode B Prompt JSON:                      {base_url}/v1/ai/prompt")
    print("=" * 72)

    if args.open_browser:
        webbrowser.open(f"{base_url}/mentor")

    # Single-worker uvicorn preserves Windows MuJoCo WGL single-thread OpenGL context affinity.
    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")
    finally:
        try:
            controller.env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
