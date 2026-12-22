"""Pure-RGB Watchpoint ROI Zoom & Automatic [Normal vs Precursor] Pair Extractor.

STRICT FIREWALL RULE:
This module ONLY consumes pure RGB image arrays (head_rgb, wrist_rgb) and pixel-space
ROI presets or normalized [u0, v0, u1, v1] boxes (from ExperienceCard or human click/drag).
It NEVER accepts or computes world coordinates, object poses, or simulator ground truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_crop_font(size: int) -> ImageFont.ImageFont:
    for fp in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()

# Semantic pure-pixel ROI presets: (u_center, v_center, default_zoom)
SEMANTIC_ROI_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "wrist_center": (0.50, 0.50, 1.5),
    "wrist_rim_top": (0.50, 0.50, 1.6),
    "wrist_finger_contact": (0.50, 0.50, 1.35),
    "wrist_lower_center": (0.50, 0.56, 1.5),
    "head_center": (0.50, 0.56, 2.0),
    "head_work_zone": (0.48, 0.58, 1.9),
    "head_left_pad": (0.34, 0.62, 2.2),
    "head_right_pad": (0.64, 0.56, 2.2),
    "side_work_zone": (0.46, 0.56, 1.8),
    "side_grasp_profile": (0.36, 0.58, 2.0),
}


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def resolve_roi_norm_box(roi_spec: Optional[Dict[str, Any]]) -> Tuple[float, float, float, float, float]:
    """Resolve a pure pixel-space ROI specification into (u0, v0, u1, v1, effective_zoom)."""
    spec = roi_spec or {}
    norm_box = spec.get("norm_box")
    if norm_box is not None and len(norm_box) == 4:
        u0, v0, u1, v1 = [float(x) for x in norm_box]
        u0 = max(0.0, min(0.92, u0))
        v0 = max(0.0, min(0.92, v0))
        u1 = max(u0 + 0.08, min(1.0, u1))
        v1 = max(v0 + 0.08, min(1.0, v1))
        zoom = 1.0 / max(u1 - u0, v1 - v0, 0.1)
        return u0, v0, u1, v1, round(zoom, 2)

    preset = str(spec.get("region_preset") or "wrist_center")
    uc, vc, default_zoom = SEMANTIC_ROI_PRESETS.get(preset, (0.50, 0.52, 2.5))
    zoom = float(spec.get("zoom") or default_zoom)
    zoom = max(1.2, min(5.0, zoom))
    half = 0.5 / zoom
    u0 = max(0.0, min(1.0 - 2 * half, uc - half))
    v0 = max(0.0, min(1.0 - 2 * half, vc - half))
    u1 = min(1.0, u0 + 2 * half)
    v1 = min(1.0, v0 + 2 * half)
    return u0, v0, u1, v1, round(zoom, 2)


def crop_watchpoint_roi(
    rgb: np.ndarray,
    roi_spec: Optional[Dict[str, Any]] = None,
    output_size: Tuple[int, int] = (320, 240),
    annotate: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Crop and zoom pure RGB pixels from HEAD or WRIST camera for the Watchpoint ROI view."""
    arr = _ensure_rgb_uint8(rgb)
    h, w, _ = arr.shape
    u0, v0, u1, v1, zoom = resolve_roi_norm_box(roi_spec)

    x0 = max(0, min(w - 2, int(round(u0 * w))))
    y0 = max(0, min(h - 2, int(round(v0 * h))))
    x1 = max(x0 + 2, min(w, int(round(u1 * w))))
    y1 = max(y0 + 2, min(h, int(round(v1 * h))))

    crop = arr[y0:y1, x0:x1]
    pil_crop = Image.fromarray(crop, mode="RGB").resize(output_size, Image.Resampling.BILINEAR)

    if annotate:
        draw = ImageDraw.Draw(pil_crop)
        ow, oh = output_size
        cx, cy = ow // 2, oh // 2
        # Subtle pure-HUD viewport reticle (pixel center of the ROI window, not world truth)
        draw.line([(cx - 14, cy), (cx - 4, cy)], fill=(56, 189, 248), width=1)
        draw.line([(cx + 4, cy), (cx + 14, cy)], fill=(56, 189, 248), width=1)
        draw.line([(cx, cy - 14), (cx, cy - 4)], fill=(56, 189, 248), width=1)
        draw.line([(cx, cy + 4), (cx, cy + 14)], fill=(56, 189, 248), width=1)
        # Corner brackets
        b = 14
        col = (34, 197, 94)
        for (px, py, dx, dy) in [
            (4, 4, b, b),
            (ow - 5, 4, -b, b),
            (4, oh - 5, b, -b),
            (ow - 5, oh - 5, -b, -b),
        ]:
            draw.line([(px, py), (px + dx, py)], fill=col, width=2)
            draw.line([(px, py), (px, py + dy)], fill=col, width=2)

    meta = {
        "camera": (roi_spec or {}).get("camera", "wrist"),
        "region_preset": (roi_spec or {}).get("region_preset", "wrist_center"),
        "norm_box": [round(u0, 4), round(v0, 4), round(u1, 4), round(v1, 4)],
        "zoom": zoom,
    }
    return np.asarray(pil_crop, dtype=np.uint8), meta


def _compute_rgb_change_salience(normal_rgb: np.ndarray, precursor_rgb: np.ndarray) -> np.ndarray:
    """Pure-RGB pixel difference + spatial gradient change salience map (zero privileged data)."""
    a = normal_rgb.astype(np.float32)
    b = precursor_rgb.astype(np.float32)
    if a.shape != b.shape:
        b = np.asarray(
            Image.fromarray(precursor_rgb, mode="RGB").resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    # Color magnitude difference
    rgb_diff = np.mean(np.abs(b - a), axis=2)

    # Edge-change magnitude (highlights moving liquid meniscus or gripper-box contact seam)
    gray_a = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    gray_b = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    gx_a = np.abs(np.diff(gray_a, axis=1, prepend=gray_a[:, :1]))
    gy_a = np.abs(np.diff(gray_a, axis=0, prepend=gray_a[:1, :]))
    gx_b = np.abs(np.diff(gray_b, axis=1, prepend=gray_b[:, :1]))
    gy_b = np.abs(np.diff(gray_b, axis=0, prepend=gray_b[:1, :]))
    edge_diff = np.abs((gx_b + gy_b) - (gx_a + gy_a))

    salience = 0.65 * rgb_diff + 0.35 * edge_diff
    # Smooth salience via a lightweight separable box filter (pure numpy)
    k = 7
    pad = k // 2
    padded = np.pad(salience, ((pad, pad), (pad, pad)), mode="edge")
    cs = np.cumsum(padded, axis=0)
    vert = (cs[k:, :] - cs[:-k, :]) / k
    vert = np.pad(vert, ((0, 1), (0, 0)), mode="edge")[: salience.shape[0], :]
    cs2 = np.cumsum(vert, axis=1)
    smooth = (cs2[:, k:] - cs2[:, :-k]) / k
    smooth = np.pad(smooth, ((0, 0), (0, 1)), mode="edge")[:, : salience.shape[1]]
    return smooth


def compute_rgb_motion_score(prev_rgb: Optional[np.ndarray], curr_rgb: np.ndarray, roi_box: Optional[list] = None) -> float:
    """Pure-RGB pixel-change score in [0, 1] used to check visual stillness (zero ground truth)."""
    if prev_rgb is None:
        return 0.0
    a = _ensure_rgb_uint8(prev_rgb)
    b = _ensure_rgb_uint8(curr_rgb)
    if a.shape != b.shape:
        return 0.0
    h, w, _ = a.shape
    if roi_box and len(roi_box) == 4:
        x0, y0 = int(roi_box[0] * w), int(roi_box[1] * h)
        x1, y1 = max(x0 + 2, int(roi_box[2] * w)), max(y0 + 2, int(roi_box[3] * h))
        a = a[y0:y1, x0:x1]
        b = b[y0:y1, x0:x1]
    diff = np.abs(b.astype(np.float32) - a.astype(np.float32))
    return float(np.clip(np.mean(diff) / 40.0, 0.0, 1.0))


def _salience_to_heatmap(salience_patch: np.ndarray, out_w: int, out_h: int) -> Image.Image:
    s = salience_patch.astype(np.float32)
    denom = float(np.percentile(s, 98)) if s.size > 0 else 0.0
    if denom < 1.5:
        # Static / zero-diff frame pair: return a clean dark-slate bar instead of blinding flat blue
        img = Image.new("RGB", (out_w, out_h), (19, 27, 41))
        d = ImageDraw.Draw(img)
        d.text((12, max(4, out_h // 2 - 6)), "STATIC FRAME (NO MOTION DIFF)", fill=(148, 163, 184), font=_load_crop_font(11))
        return img
    norm = np.clip(s / max(denom, 6.0), 0.0, 1.0)
    # Dark blue -> cyan -> amber -> bright red colormap (pure numpy)
    r = np.clip(norm * 2.2 - 0.5, 0.0, 1.0)
    g = np.clip(1.4 - np.abs(norm - 0.55) * 2.4, 0.0, 1.0) * (norm > 0.08)
    b = np.clip(0.9 - norm * 1.4, 0.08, 0.9)
    heat = np.stack([r * 255.0, g * 255.0, b * 255.0], axis=-1).astype(np.uint8)
    return Image.fromarray(heat, mode="RGB").resize((out_w, out_h), Image.Resampling.BILINEAR)


def extract_precursor_pair(
    normal_rgb: np.ndarray,
    precursor_rgb: np.ndarray,
    camera: str = "wrist",
    focus_hint: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Auto-extract a 256x256 [NORMAL | PRECURSOR] pure-RGB comparison card from frame diff."""
    norm_arr = _ensure_rgb_uint8(normal_rgb)
    prec_arr = _ensure_rgb_uint8(precursor_rgb)
    h, w, _ = norm_arr.shape
    if prec_arr.shape[:2] != (h, w):
        prec_arr = np.asarray(
            Image.fromarray(prec_arr, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    salience = _compute_rgb_change_salience(norm_arr, prec_arr)
    mean_diff = float(np.mean(np.abs(prec_arr.astype(np.float32) - norm_arr.astype(np.float32))))

    if focus_hint and focus_hint.get("norm_box"):
        u0, v0, u1, v1, _ = resolve_roi_norm_box(focus_hint)
        x0, y0 = int(round(u0 * w)), int(round(v0 * h))
        x1, y1 = int(round(u1 * w)), int(round(v1 * h))
    else:
        # Locate strongest change region purely from pixel salience
        thresh = max(float(np.percentile(salience, 90)), 5.0)
        ys, xs = np.where(salience >= thresh)
        if xs.size >= 16:
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            span = max(float(np.percentile(xs, 92) - np.percentile(xs, 8)), float(np.percentile(ys, 92) - np.percentile(ys, 8)))
            side = int(np.clip(span * 1.45, min(h, w) * 0.34, min(h, w) * 0.72))
        else:
            cx, cy = w * 0.5, h * 0.52
            side = int(min(h, w) * 0.52)

        half = side // 2
        x0 = max(0, min(w - side, int(round(cx - half))))
        y0 = max(0, min(h - side, int(round(cy - half))))
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)

    # Ensure square-ish non-empty crop
    x1 = max(x0 + 8, min(w, x1))
    y1 = max(y0 + 8, min(h, y1))

    norm_crop = Image.fromarray(norm_arr[y0:y1, x0:x1], mode="RGB").resize((124, 124), Image.Resampling.BILINEAR)
    prec_crop = Image.fromarray(prec_arr[y0:y1, x0:x1], mode="RGB").resize((124, 124), Image.Resampling.BILINEAR)
    heat_strip = _salience_to_heatmap(salience[y0:y1, x0:x1], 244, 62)

    # Compose crisp 256x256 visual alert card
    canvas = Image.new("RGB", (256, 256), (13, 18, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_crop_font(13)
    f_sub = _load_crop_font(11)

    # Top header bars
    draw.rectangle([(2, 2), (127, 25)], fill=(20, 83, 45))
    draw.rectangle([(129, 2), (254, 25)], fill=(127, 29, 29))
    draw.text((34, 5), "NORMAL", fill=(187, 247, 208), font=f_hdr)
    draw.text((150, 5), "PRECURSOR", fill=(254, 202, 202), font=f_hdr)

    # Undistorted 124x124 side-by-side pure RGB crops
    draw.rectangle([(2, 27), (127, 152)], outline=(34, 197, 94), width=2)
    draw.rectangle([(129, 27), (254, 152)], outline=(239, 68, 68), width=2)
    canvas.paste(norm_crop, (3, 28))
    canvas.paste(prec_crop, (130, 28))

    # Bottom pure-RGB frame-diff salience visualization
    draw.text((8, 156), f"RGB DIFF SALIENCE ({camera.upper()})", fill=(148, 163, 184), font=f_sub)
    draw.rectangle([(5, 173), (251, 237)], outline=(51, 65, 85), width=1)
    canvas.paste(heat_strip, (6, 174))
    draw.text((10, 239), "PURE RGB ROI  |  ZERO SIM TRUTH", fill=(100, 116, 139), font=f_sub)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(save_path, format="PNG")

    meta = {
        "camera": camera,
        "norm_box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
        "mean_rgb_diff": round(mean_diff, 3),
        "output_size": [256, 256],
        "saved_path": str(save_path) if save_path is not None else "",
    }
    return np.asarray(canvas, dtype=np.uint8), meta
