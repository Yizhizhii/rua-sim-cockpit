"""Server-side 1280x720 High-Contrast Pure-AI Cockpit Panel Renderer.

Renders the exact 1280x720 Skydive-ready AI viewport:
- Left: HEAD CAMERA + WRIST CAMERA (pure RGB, optional green pixel-space ROI indicator)
- Middle-Top: WATCHPOINT ROI (pure RGB zoomed crop from active ExperienceCard or human click)
- Middle-Mid: REFERENCE ALERT ([Normal vs Precursor] 256x256 RGB comparison + <=100 char principle)
- Middle-Bot: PROPRIOCEPTION (real-robot FK + gripper width/load + last receipt ONLY)
- Right: AI ACTION PAD (oversized high-contrast buttons + hotkeys + unlocked L-C macros + Direct JSON)

STRICT ZERO-PRIVILEGED-INFO FIREWALL:
Passes sanitized state through FirewallSanitizer before rendering. Never touches simulator truth.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cockpit.skydive_bridge import FirewallSanitizer
from experience.roi_cropper import crop_watchpoint_roi, resolve_roi_norm_box
from experience.schema import ExperienceContext

PANEL_W = 1280
PANEL_H = 720

# High-contrast dark robotics HUD palette
BG_MAIN = (11, 15, 23)
BG_CARD = (19, 27, 41)
BG_HEADER = (26, 36, 54)
BORDER_SUBTLE = (46, 61, 86)
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GREEN = (34, 197, 94)
ACCENT_AMBER = (245, 158, 11)
ACCENT_RED = (239, 68, 68)
ACCENT_PURPLE = (168, 85, 247)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        # Windows
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        # macOS (CJK + Latin)
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc" if bold else "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int, max_lines: int = 4) -> List[str]:
    if not text:
        return []
    lines: List[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            if len(lines) >= max_lines:
                break
            continue
        test = cur + ch
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = ch
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines[:max_lines]


def _fit_rgb_image(rgb: Optional[np.ndarray], target_w: int, target_h: int, placeholder: str) -> Image.Image:
    if rgb is None:
        img = Image.new("RGB", (target_w, target_h), (15, 23, 42))
        d = ImageDraw.Draw(img)
        d.text((target_w // 2 - 60, target_h // 2 - 8), placeholder, fill=TEXT_MUTED, font=_load_font(14))
        return img
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return _fit_rgb_image(None, target_w, target_h, placeholder)
    pil = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")
    return pil.resize((target_w, target_h), Image.Resampling.BILINEAR)


def _draw_panel_box(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    right_tag: str = "",
    border_col: Tuple[int, int, int] = BORDER_SUBTLE,
    title_col: Tuple[int, int, int] = ACCENT_CYAN,
    font_hdr: Optional[ImageFont.ImageFont] = None,
) -> int:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=6, fill=BG_CARD, outline=border_col, width=2)
    draw.rectangle([(x0 + 2, y0 + 2), (x1 - 2, y0 + 24)], fill=BG_HEADER)
    fh = font_hdr or _load_font(12, bold=True)
    draw.text((x0 + 8, y0 + 5), title, fill=title_col, font=fh)
    if right_tag:
        tb = draw.textbbox((0, 0), right_tag, font=fh)
        draw.text((x1 - 8 - (tb[2] - tb[0]), y0 + 5), right_tag, fill=TEXT_MUTED, font=fh)
    return y0 + 26


def _draw_btn(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    label: str,
    hotkey: str = "",
    active: bool = False,
    accent: Tuple[int, int, int] = ACCENT_CYAN,
    disabled: bool = False,
    font_lbl: Optional[ImageFont.ImageFont] = None,
    font_key: Optional[ImageFont.ImageFont] = None,
) -> None:
    x0, y0, x1, y1 = box
    if disabled:
        fill = (22, 29, 43)
        outline = (45, 55, 72)
        t_col = (100, 116, 139)
    elif active:
        fill = (accent[0] // 3, accent[1] // 3, accent[2] // 3)
        outline = accent
        t_col = TEXT_PRIMARY
    else:
        fill = (30, 41, 59)
        outline = (71, 85, 105)
        t_col = TEXT_PRIMARY

    draw.rounded_rectangle(box, radius=5, fill=fill, outline=outline, width=2 if active else 1)
    fl = font_lbl or _load_font(12, bold=True)
    fk = font_key or _load_font(10, bold=False)

    lb = draw.textbbox((0, 0), label, font=fl)
    lw = lb[2] - lb[0]
    cx = (x0 + x1) // 2
    if hotkey:
        draw.text((cx - lw // 2, y0 + 2), label, fill=t_col, font=fl)
        kb = draw.textbbox((0, 0), hotkey, font=fk)
        kw = kb[2] - kb[0]
        draw.text((cx - kw // 2, y1 - 14), hotkey, fill=accent if not disabled else (90, 102, 120), font=fk)
    else:
        lh = lb[3] - lb[1]
        draw.text((cx - lw // 2, (y0 + y1 - lh) // 2 - 1), label, fill=t_col, font=fl)


def render_ai_cockpit_panel(
    sanitized_state: Dict[str, Any],
    head_rgb: Optional[np.ndarray],
    wrist_rgb: Optional[np.ndarray],
    lease_snapshot: Dict[str, Any],
    experience_context: ExperienceContext,
    watchpoint_roi_spec: Optional[Dict[str, Any]] = None,
    vault_dir: Optional[Path] = None,
    side_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render the strictly real-robot-isolated 1280x720 AI Cockpit panel image (RGB uint8)."""
    FirewallSanitizer.assert_ai_payload_clean(sanitized_state, path="panel_state")

    canvas = Image.new("RGB", (PANEL_W, PANEL_H), BG_MAIN)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(15, bold=True)
    f_hdr = _load_font(12, bold=True)
    f_body = _load_font(12, bold=False)
    f_small = _load_font(11, bold=False)
    f_btn = _load_font(12, bold=True)
    f_key = _load_font(10, bold=True)

    # ---------------- TOP STATUS BAR (0..42) ----------------
    draw.rectangle([(0, 0), (PANEL_W, 42)], fill=(15, 23, 38))
    draw.line([(0, 42), (PANEL_W, 42)], fill=BORDER_SUBTLE, width=2)

    task_label = str(sanitized_state.get("task_name", "unknown")).upper()
    draw.text((14, 11), f"RUA AI COCKPIT  |  {task_label}", fill=TEXT_PRIMARY, font=f_title)

    badge = str(lease_snapshot.get("status_badge", "READY"))
    badge_col = {
        "READY": ACCENT_GREEN,
        "MOVING": ACCENT_CYAN,
        "HUMAN_TAKEOVER": ACCENT_AMBER,
        "ESTOP": ACCENT_RED,
        "E_STOP": ACCENT_RED,
    }.get(badge, ACCENT_CYAN)
    draw.rounded_rectangle([(384, 7), (534, 35)], radius=12, fill=(badge_col[0] // 4, badge_col[1] // 4, badge_col[2] // 4), outline=badge_col, width=2)
    bb = draw.textbbox((0, 0), badge, font=f_hdr)
    draw.text((459 - (bb[2] - bb[0]) // 2, 13), badge, fill=badge_col, font=f_hdr)

    step_n = int(sanitized_state.get("step_count", 0))
    scale_s = str(lease_snapshot.get("step_scale", "medium")).upper()
    speed_s = str(lease_snapshot.get("speed_mode", "normal")).upper()
    lease_id = lease_snapshot.get("lease_id", 1)
    meta_txt = f"STEP #{step_n:03d}  |  SCALE: {scale_s}  |  SPEED: {speed_s}  |  LEASE #{lease_id}"
    draw.text((550, 13), meta_txt, fill=TEXT_PRIMARY, font=f_hdr)
    draw.text((1095, 14), "PURE RGB + FK ONLY", fill=ACCENT_GREEN, font=f_small)

    # Determine Watchpoint ROI spec from override or primary active card
    primary_card = experience_context.primary_card
    if watchpoint_roi_spec is not None:
        roi_spec = dict(watchpoint_roi_spec)
    elif primary_card is not None:
        roi_spec = {
            "camera": primary_card.watchpoint_roi.camera,
            "region_preset": primary_card.watchpoint_roi.region_preset,
            "zoom": primary_card.watchpoint_roi.zoom,
            "norm_box": primary_card.watchpoint_roi.norm_box,
        }
    else:
        roi_spec = {"camera": "wrist", "region_preset": "wrist_center", "zoom": 2.5}

    roi_cam = str(roi_spec.get("camera", "wrist"))
    u0, v0, u1, v1, eff_zoom = resolve_roi_norm_box(roi_spec)

    # ---------------- LEFT COLUMN: MULTI-VIEW RGB CAMERAS (x=10..566) ----------------
    # TOP ROW (y=50..290): HEAD CAMERA (left) + SIDE ELEVATION CAMERA (right)
    if side_rgb is not None:
        hy = _draw_panel_box(draw, (10, 50, 285, 290), "HEAD CAM (3/4)", "OVERVIEW", font_hdr=f_hdr)
        head_w, head_h = 267, 210
        head_img = _fit_rgb_image(head_rgb, head_w, head_h, "HEAD OFFLINE")
        if roi_cam == "head":
            hd = ImageDraw.Draw(head_img)
            hd.rectangle([(int(u0 * head_w), int(v0 * head_h)), (int(u1 * head_w), int(v1 * head_h))], outline=ACCENT_GREEN, width=2)
        canvas.paste(head_img, (14, hy + 2))

        sy = _draw_panel_box(draw, (291, 50, 566, 290), "SIDE CAM (Z-DEPTH)", "PROFILE", font_hdr=f_hdr)
        side_w, side_h = 267, 210
        side_img = _fit_rgb_image(side_rgb, side_w, side_h, "SIDE OFFLINE")
        if roi_cam == "side":
            sd = ImageDraw.Draw(side_img)
            sd.rectangle([(int(u0 * side_w), int(v0 * side_h)), (int(u1 * side_w), int(v1 * side_h))], outline=ACCENT_GREEN, width=2)
        canvas.paste(side_img, (295, sy + 2))

        # BOTTOM ROW (y=298..710): LARGE TOP-DOWN WRIST CAMERA
        wy = _draw_panel_box(draw, (10, 298, 566, 710), "WRIST CAMERA (TOP-DOWN CENTER & YAW)", "WATCHPOINT SOURCE" if roi_cam == "wrist" else "RGB", font_hdr=f_hdr)
        wrist_w, wrist_h = 548, 382
        wrist_img = _fit_rgb_image(wrist_rgb, wrist_w, wrist_h, "WRIST CAMERA OFFLINE")
        if roi_cam == "wrist":
            wd = ImageDraw.Draw(wrist_img)
            wd.rectangle([(int(u0 * wrist_w), int(v0 * wrist_h)), (int(u1 * wrist_w), int(v1 * wrist_h))], outline=ACCENT_GREEN, width=2)
        canvas.paste(wrist_img, (14, wy + 2))
    else:
        hy = _draw_panel_box(draw, (10, 50, 566, 374), "HEAD CAMERA (RGB)", "REAL-ROBOT VIEW", font_hdr=f_hdr)
        head_w, head_h = 548, 294
        head_img = _fit_rgb_image(head_rgb, head_w, head_h, "HEAD CAMERA OFFLINE")
        if roi_cam == "head":
            hd = ImageDraw.Draw(head_img)
            hd.rectangle([(int(u0 * head_w), int(v0 * head_h)), (int(u1 * head_w), int(v1 * head_h))], outline=ACCENT_GREEN, width=2)
        canvas.paste(head_img, (14, hy + 2))

        wy = _draw_panel_box(draw, (10, 382, 566, 710), "WRIST CAMERA (EYE-IN-HAND RGB)", "WATCHPOINT SOURCE" if roi_cam == "wrist" else "RGB", font_hdr=f_hdr)
        wrist_w, wrist_h = 548, 298
        wrist_img = _fit_rgb_image(wrist_rgb, wrist_w, wrist_h, "WRIST CAMERA OFFLINE")
        if roi_cam == "wrist":
            wd = ImageDraw.Draw(wrist_img)
            wd.rectangle([(int(u0 * wrist_w), int(v0 * wrist_h)), (int(u1 * wrist_w), int(v1 * wrist_h))], outline=ACCENT_GREEN, width=2)
        canvas.paste(wrist_img, (14, wy + 2))

    # ---------------- MIDDLE COLUMN (x=576..918) ----------------
    # 1) WATCHPOINT ROI ZOOM (y=50..314)
    ry = _draw_panel_box(
        draw,
        (576, 50, 918, 314),
        "WATCHPOINT ROI (PURE RGB)",
        f"{roi_cam.upper()} {eff_zoom:.1f}x",
        border_col=ACCENT_GREEN,
        title_col=ACCENT_GREEN,
        font_hdr=f_hdr,
    )
    src_rgb = wrist_rgb if roi_cam == "wrist" else (side_rgb if (roi_cam == "side" and side_rgb is not None) else head_rgb)
    if src_rgb is not None:
        roi_arr, _ = crop_watchpoint_roi(src_rgb, roi_spec=roi_spec, output_size=(332, 232), annotate=True)
        canvas.paste(Image.fromarray(roi_arr, mode="RGB"), (581, ry + 2))
    else:
        canvas.paste(_fit_rgb_image(None, 332, 232, "NO ROI FRAME"), (581, ry + 2))

    # 2) MANDATORY MENTOR RULES (y=322..578)
    has_card = primary_card is not None
    primary_res = experience_context.retrieved[0] if experience_context.retrieved else None
    xfer_from = primary_res.transferred_from if primary_res is not None else None
    is_fail_card = bool(
        has_card
        and primary_card is not None
        and primary_card.intent_scope.condition_tag.startswith("failure_avoidance")
    )
    if has_card and is_fail_card:
        card_tag = f"AVOID · {primary_card.card_id[-8:]}"
    elif has_card and xfer_from:
        card_tag = f"XFER<-{xfer_from[:10]}"
    elif has_card and primary_card is not None:
        card_tag = primary_card.card_id[:16]
    else:
        card_tag = "COLD START (0 CARDS)"
    alert_border = (
        ACCENT_RED
        if is_fail_card
        else (
            ACCENT_AMBER
            if (has_card or experience_context.active_human_hint or experience_context.recent_human_demo)
            else BORDER_SUBTLE
        )
    )
    ay = _draw_panel_box(
        draw,
        (576, 322, 918, 578),
        "AVOID FAILURE LESSON" if is_fail_card else "MANDATORY MENTOR RULES",
        card_tag,
        border_col=alert_border,
        title_col=ACCENT_RED if is_fail_card else (ACCENT_AMBER if (has_card or experience_context.active_human_hint) else TEXT_MUTED),
        font_hdr=f_hdr,
    )
    content_y = ay + 4
    if experience_context.active_human_hint:
        draw.rounded_rectangle([(584, content_y), (910, content_y + 24)], radius=4, fill=(146, 64, 14), outline=ACCENT_AMBER, width=2)
        hint_line = _wrap_text(draw, f"M1 HINT: {experience_context.active_human_hint}", f_small, 316, max_lines=1)[0]
        draw.text((590, content_y + 5), hint_line, fill=(254, 243, 199), font=f_small)
        content_y += 28

    if has_card and primary_card is not None:
        thumb_sz = 104 if experience_context.active_human_hint else 124
        pair_file = primary_card.visual_precursor.pair_image_path
        pair_loaded: Optional[Image.Image] = None
        if pair_file and vault_dir is not None:
            p_path = Path(vault_dir) / pair_file
            if p_path.exists():
                try:
                    pair_loaded = Image.open(p_path).convert("RGB").resize((thumb_sz, thumb_sz), Image.Resampling.BILINEAR)
                except Exception:
                    pair_loaded = None
        if pair_loaded is not None:
            canvas.paste(pair_loaded, (584, content_y))
        else:
            draw.rectangle([(584, content_y), (584 + thumb_sz, content_y + thumb_sz)], fill=(20, 28, 42), outline=BORDER_SUBTLE)
            draw.text((590, content_y + thumb_sz // 2 - 6), "NORMAL|ALERT", fill=TEXT_MUTED, font=f_small)

        rx_txt = 584 + thumb_sz + 8
        rx_w = 910 - rx_txt
        draw.text((rx_txt, content_y), "NORMAL:", fill=ACCENT_GREEN, font=f_key)
        for i, ln in enumerate(_wrap_text(draw, primary_card.visual_precursor.normal_cue, f_small, rx_w, max_lines=2)):
            draw.text((rx_txt, content_y + 13 + i * 13), ln, fill=TEXT_PRIMARY, font=f_small)

        draw.text((rx_txt, content_y + 44), "PRECURSOR:", fill=ACCENT_RED, font=f_key)
        for i, ln in enumerate(_wrap_text(draw, primary_card.visual_precursor.precursor_cue, f_small, rx_w, max_lines=2)):
            draw.text((rx_txt, content_y + 57 + i * 13), ln, fill=(254, 202, 202), font=f_small)

        rec_tag = f"SPEED:{primary_card.action_principle.recommended_speed.upper()} STEP:{primary_card.action_principle.recommended_step_scale.upper()}"
        draw.text((rx_txt, content_y + thumb_sz - 14), rec_tag, fill=ACCENT_CYAN, font=f_key)

        box_y = content_y + thumb_sz + 6
        box_h = 46 if not experience_context.recent_human_demo else 38
        draw.rounded_rectangle([(584, box_y), (910, min(550, box_y + box_h))], radius=4, fill=(28, 39, 58), outline=ACCENT_AMBER, width=1)
        summary_text = primary_card.action_principle.summary
        if primary_card.source_hint and primary_card.source_hint not in summary_text:
            summary_text = f"{primary_card.source_hint}｜{summary_text}"
        for i, ln in enumerate(_wrap_text(draw, summary_text, f_small, 314, max_lines=2)):
            draw.text((590, box_y + 4 + i * 15), ln, fill=(254, 243, 199), font=f_small)
    else:
        draw.text((590, content_y + 16), "No distilled ExperienceCard retrieved yet.", fill=TEXT_MUTED, font=f_body)
        draw.text((590, content_y + 40), "Watch HEAD & WRIST RGB cameras carefully.", fill=TEXT_MUTED, font=f_small)
        draw.text((590, content_y + 60), "Human mentor M1/M2 guidance will compile here.", fill=TEXT_MUTED, font=f_small)

    if experience_context.recent_human_demo:
        demo_txt = "HUMAN DEMO: " + " -> ".join(experience_context.recent_human_demo[-5:])
        draw.rounded_rectangle([(584, 552), (910, 574)], radius=4, fill=(14, 48, 72), outline=ACCENT_CYAN, width=1)
        dline = _wrap_text(draw, demo_txt, f_small, 316, max_lines=1)[0]
        draw.text((590, 556), dline, fill=(224, 242, 254), font=f_small)

    # 3) PROPRIOCEPTION STATUS BAR (y=586..710) — STRICTLY REAL-ROBOT ACCESSIBLE ONLY
    py = _draw_panel_box(draw, (576, 586, 918, 710), "PROPRIOCEPTION (FK / GRIPPER)", "NO SIM TRUTH", font_hdr=f_hdr)
    ee_raw = sanitized_state.get("ee_pose", {})
    if isinstance(ee_raw, dict):
        x, y, z = float(ee_raw.get("x", 0.0)), float(ee_raw.get("y", 0.0)), float(ee_raw.get("z", 0.0))
        r_deg, p_deg, yaw_deg = float(ee_raw.get("roll", 0.0)), float(ee_raw.get("pitch", 0.0)), float(ee_raw.get("yaw", 0.0))
    else:
        ee = list(ee_raw) + [0.0] * 6
        x, y, z = float(ee[0]), float(ee[1]), float(ee[2])
        r_deg, p_deg, yaw_deg = float(ee[3]), float(ee[4]), float(ee[5])

    grip_raw = sanitized_state.get("gripper", {})
    if isinstance(grip_raw, dict):
        gw = float(grip_raw.get("width_mm", 0.0))
        gload = float(np.clip(grip_raw.get("load_ratio", 0.0), 0.0, 1.0))
    else:
        gw = float(sanitized_state.get("gripper_width_mm", 0.0))
        gload = float(np.clip(sanitized_state.get("gripper_load", 0.0), 0.0, 1.0))

    rec_raw = sanitized_state.get("last_receipt", "READY")
    if isinstance(rec_raw, dict):
        receipt = f"{rec_raw.get('status', 'OK')} {rec_raw.get('cmd_type', '')} {rec_raw.get('message', '')}".strip()
    else:
        receipt = str(rec_raw)

    draw.text((586, py + 2), f"EE XYZ (m):  X {x:+.3f}   Y {y:+.3f}   Z {z:+.3f}", fill=TEXT_PRIMARY, font=f_body)
    draw.text((586, py + 20), f"EE RPY (°):  R {r_deg:+5.1f}   P {p_deg:+5.1f}   Y {yaw_deg:+5.1f}", fill=TEXT_PRIMARY, font=f_body)
    draw.text((586, py + 39), f"GRIPPER: {gw:5.1f} mm   LOAD:", fill=TEXT_PRIMARY, font=f_body)

    # Load bar
    bar_x0, bar_y0, bar_x1, bar_y1 = 768, py + 42, 875, py + 54
    draw.rectangle([(bar_x0, bar_y0), (bar_x1, bar_y1)], fill=(30, 41, 59), outline=BORDER_SUBTLE)
    fill_w = int((bar_x1 - bar_x0 - 2) * gload)
    bar_col = ACCENT_GREEN if gload < 0.6 else (ACCENT_AMBER if gload < 0.85 else ACCENT_RED)
    if fill_w > 0:
        draw.rectangle([(bar_x0 + 1, bar_y0 + 1), (bar_x0 + 1 + fill_w, bar_y1 - 1)], fill=bar_col)
    draw.text((882, py + 39), f"{int(gload * 100):2d}%", fill=bar_col, font=f_small)

    rec_lines = _wrap_text(draw, f"RECEIPT: {receipt}", f_small, 322, max_lines=2)
    for i, ln in enumerate(rec_lines):
        draw.text((586, py + 59 + i * 14), ln, fill=ACCENT_CYAN, font=f_small)

    # ---------------- RIGHT COLUMN: AI ACTION PAD (x=928..1270) ----------------
    ky = _draw_panel_box(draw, (928, 50, 1270, 710), "AI ACTION PAD", "CLICK / KEY / JSON", font_hdr=f_hdr)

    # 1) Translation 3x2 grid
    draw.text((940, ky + 4), "TRANSLATE (BASE FRAME)", fill=TEXT_MUTED, font=f_key)
    t_btns = [
        ("+X Fwd", "W", 940, ky + 20, 1044, ky + 56),
        ("-X Back", "S", 1050, ky + 20, 1154, ky + 56),
        ("+Z Up", "Q", 1160, ky + 20, 1258, ky + 56),
        ("+Y Left", "A", 940, ky + 62, 1044, ky + 98),
        ("-Y Right", "D", 1050, ky + 62, 1154, ky + 98),
        ("-Z Down", "E", 1160, ky + 62, 1258, ky + 98),
    ]
    for lbl, hk, bx0, by0, bx1, by1 in t_btns:
        _draw_btn(draw, (bx0, by0, bx1, by1), lbl, hk, font_lbl=f_btn, font_key=f_key)

    # 2) Wrist Rotation
    ry0 = ky + 108
    draw.text((940, ry0), "WRIST ROTATE (HOLD SHIFT)", fill=TEXT_MUTED, font=f_key)
    r_btns = [
        ("Pitch +/-", "Shift+W/S", 940, ry0 + 16, 1044, ry0 + 50),
        ("Roll +/-", "Shift+A/D", 1050, ry0 + 16, 1154, ry0 + 50),
        ("Yaw +/-", "Shift+Q/E", 1160, ry0 + 16, 1258, ry0 + 50),
    ]
    for lbl, hk, bx0, by0, bx1, by1 in r_btns:
        _draw_btn(draw, (bx0, by0, bx1, by1), lbl, hk, accent=ACCENT_PURPLE, font_lbl=f_small, font_key=f_key)

    # 3) Step Scale
    sy0 = ry0 + 60
    draw.text((940, sy0), "STEP SCALE", fill=TEXT_MUTED, font=f_key)
    cur_scale = str(lease_snapshot.get("step_scale", "medium"))
    for idx, (sc_id, lbl, hk) in enumerate([("coarse", "Coarse", "1"), ("medium", "Medium", "2"), ("fine", "Fine", "3")]):
        bx0 = 940 + idx * 108
        _draw_btn(draw, (bx0, sy0 + 16, bx0 + 102, sy0 + 48), lbl, hk, active=(cur_scale == sc_id), font_lbl=f_btn, font_key=f_key)

    # 4) Speed Mode
    spy0 = sy0 + 58
    draw.text((940, spy0), "SPEED MODE", fill=TEXT_MUTED, font=f_key)
    cur_spd = str(lease_snapshot.get("speed_mode", "normal"))
    for idx, (sp_id, lbl) in enumerate([("normal", "Normal"), ("slow", "Slow"), ("ultra_slow", "Ultra-Slow")]):
        bx0 = 940 + idx * 108
        _draw_btn(draw, (bx0, spy0 + 16, bx0 + 102, spy0 + 44), lbl, active=(cur_spd == sp_id), accent=ACCENT_GREEN, font_lbl=f_small)

    # 5) Gripper Controls (Presets + Fine Loosen/Tighten)
    gy0 = spy0 + 50
    draw.text((940, gy0), "GRIPPER", fill=TEXT_MUTED, font=f_key)
    for idx, (lbl, hk, acc) in enumerate([("Open", "O", ACCENT_CYAN), ("Soft-Close", "G", ACCENT_AMBER), ("Firm-Close", "F", ACCENT_GREEN)]):
        bx0 = 940 + idx * 108
        _draw_btn(draw, (bx0, gy0 + 14, bx0 + 102, gy0 + 44), lbl, hk, accent=acc, font_lbl=f_small, font_key=f_key)
    _draw_btn(draw, (940, gy0 + 48, 1096, gy0 + 72), "Loosen -  [", None, accent=ACCENT_CYAN, font_lbl=f_small, font_key=f_key)
    _draw_btn(draw, (1102, gy0 + 48, 1258, gy0 + 72), "Tighten +  ]", None, accent=ACCENT_AMBER, font_lbl=f_small, font_key=f_key)

    # 6) Flow Controls (includes Task Fail to persist failure lesson!)
    fy0 = gy0 + 78
    draw.text((940, fy0), "EXECUTION FLOW", fill=TEXT_MUTED, font=f_key)
    _draw_btn(draw, (940, fy0 + 14, 1016, fy0 + 46), "Wait", "Space", accent=ACCENT_CYAN, font_lbl=f_small, font_key=f_key)
    _draw_btn(draw, (1021, fy0 + 14, 1097, fy0 + 46), "Done", "Enter", accent=ACCENT_GREEN, font_lbl=f_small, font_key=f_key)
    _draw_btn(draw, (1102, fy0 + 14, 1179, fy0 + 46), "Fail", "Bksp", accent=ACCENT_RED, font_lbl=f_small, font_key=f_key)
    _draw_btn(draw, (1184, fy0 + 14, 1258, fy0 + 46), "Stop", "Esc", accent=ACCENT_RED, font_lbl=f_small, font_key=f_key)

    # 7) Dynamic L-C Closed-Loop Macros (4 task-prioritized slots)
    my0 = fy0 + 52
    unlocked_map = {m["macro_id"]: m for m in experience_context.unlocked_macros}
    draw.text((940, my0), f"L-C CLOSED-LOOP MACROS ({len(unlocked_map)} UNLOCKED)", fill=ACCENT_GREEN if unlocked_map else TEXT_MUTED, font=f_key)

    slot3 = (
        ("controlled_force_grasp", "Force Hold", "F5")
        if any(tok in task_label.lower() for tok in ("fragile", "cylinder", "flask", "glass"))
        else ("align_narrow_side_and_low_grasp", "Align & Firm Grasp", "F3")
    )
    macro_slots = [
        ("level_slow_carry_step", "Level Slow Carry", "F1"),
        ("calm_stabilize_pause", "Calm Stabilize", "F2"),
        slot3,
        ("gentle_set_down_and_release", "Gentle Release", "F4"),
    ]
    for i, (mid, short_lbl, hk) in enumerate(macro_slots):
        row = i // 2
        col = i % 2
        bx0 = 940 + col * 162
        by0 = my0 + 16 + row * 40
        is_on = mid in unlocked_map
        _draw_btn(
            draw,
            (bx0, by0, bx0 + 156, by0 + 35),
            short_lbl if is_on else f"[LOCK] {short_lbl[:11]}",
            hk if is_on else "LOCKED",
            active=is_on,
            accent=ACCENT_GREEN,
            disabled=not is_on,
            font_lbl=f_small,
            font_key=f_key,
        )

    # 8) Direct JSON Command Box indicator
    jy0 = my0 + 98
    draw.rounded_rectangle([(940, jy0), (1258, 702)], radius=5, fill=(13, 19, 31), outline=BORDER_SUBTLE, width=1)
    draw.text((948, jy0 + 5), "DIRECT JSON API: POST /v1/ai/action", fill=ACCENT_CYAN, font=f_key)
    draw.text((948, jy0 + 20), '{"cmd_type":"gripper","mode":"tighten"} / {"cmd_type":"task_fail"}', fill=TEXT_MUTED, font=f_key)

    return np.asarray(canvas, dtype=np.uint8)


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)[:, :, :3], mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
