"""AI-friendly 1280x720 Robotic Cockpit, 5-level Human Mentor Console, and Skydive Bridge."""

from cockpit.skydive_bridge import (
    FirewallSanitizer,
    MotionLeaseManager,
    OpenAIVisionSkydiveClient,
    build_ai_prompt,
)
from cockpit.panel_renderer import render_ai_cockpit_panel

__all__ = [
    "FirewallSanitizer",
    "MotionLeaseManager",
    "OpenAIVisionSkydiveClient",
    "build_ai_prompt",
    "render_ai_cockpit_panel",
]
