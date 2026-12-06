"""Synthetic Clever-Hans Visual Object Detection dataset & Canary counterfactual renderer.

Generates 32x32 RGB scenes with 3 distinct geometric object classes:
  - Class 0 ("Vehicle"): horizontal filled rectangle with bright twin headlight bars
  - Class 1 ("Defect"): high-contrast diagonal X-crack / cross pattern
  - Class 2 ("Beacon"): bright diamond / ring marker

Each class can be spuriously correlated with a background color/texture tint controlled
by `bg_shortcut_strength` in [0, 1]. This reproduces real-world YOLO shortcut learning
(e.g., models memorizing green grass or lighting glare instead of object geometry),
letting NeuroDiff's Counterfactual Faithfulness probe catch shortcut traps live.
"""

from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

CLASS_NAMES = ["Vehicle", "Defect", "Beacon"]
CLASS_NAMES_ZH = ["车辆 (Vehicle)", "缺陷 (Defect)", "信标 (Beacon)"]

# Spurious background RGB signatures per class
BG_PALETTE = np.array(
    [
        [0.22, 0.36, 0.56],  # Class 0 correlated bg: cool asphalt blue
        [0.58, 0.38, 0.24],  # Class 1 correlated bg: warm rust/metal
        [0.24, 0.52, 0.30],  # Class 2 correlated bg: foliage green
    ],
    dtype=np.float32,
)

FG_COLORS = np.array(
    [
        [0.92, 0.94, 0.98],  # crisp light steel
        [0.98, 0.22, 0.28],  # bright crimson crack
        [0.98, 0.86, 0.20],  # high-vis yellow beacon
    ],
    dtype=np.float32,
)


def _draw_background(
    size: int, bg_class: int, rng: np.random.Generator, noise_std: float = 0.06
) -> np.ndarray:
    base = BG_PALETTE[bg_class]
    img = np.broadcast_to(base[None, None, :], (size, size, 3)).copy()
    # Add directional gradient + subtle spatial texture
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    if bg_class == 0:
        # subtle road lane bands
        img += 0.05 * np.sin(yy * np.pi * 6.0)[:, :, None]
    elif bg_class == 1:
        # horizontal brushed metal grain
        img += 0.05 * np.cos(xx * np.pi * 8.0)[:, :, None]
    else:
        # diagonal grid texture
        img += 0.05 * np.sin((xx + yy) * np.pi * 5.0)[:, :, None]
    img += rng.normal(0.0, noise_std, size=(size, size, 3)).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _stamp_object(
    img: np.ndarray,
    cls_id: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
) -> np.ndarray:
    out = img.copy()
    h, w, _ = out.shape
    x1 = max(0, int(round((cx - bw / 2.0) * w)))
    y1 = max(0, int(round((cy - bh / 2.0) * h)))
    x2 = min(w, max(x1 + 2, int(round((cx + bw / 2.0) * w))))
    y2 = min(h, max(y1 + 2, int(round((cy + bh / 2.0) * h))))
    fg = FG_COLORS[cls_id]

    if cls_id == 0:
        # Vehicle: solid rectangular body + darker roof stripe + twin bright edges
        out[y1:y2, x1:x2] = fg * 0.85
        mid_y = y1 + (y2 - y1) // 3
        out[y1:mid_y, x1 + 1 : max(x1 + 2, x2 - 1)] = np.array([0.16, 0.22, 0.30], dtype=np.float32)
        out[max(y1, y2 - 2) : y2, x1:x2] = np.array([0.98, 0.96, 0.72], dtype=np.float32)
    elif cls_id == 1:
        # Defect: high-contrast X cross inside bounding box
        box_h = max(y2 - y1, 1)
        box_w = max(x2 - x1, 1)
        for dy in range(box_h):
            dx1 = int(round(dy * (box_w - 1) / max(box_h - 1, 1)))
            dx2 = (box_w - 1) - dx1
            for dx in (dx1, dx2):
                px = min(w - 1, x1 + dx)
                py = min(h - 1, y1 + dy)
                out[py, max(x1, px - 1) : min(x2, px + 2)] = fg
    else:
        # Beacon: diamond shape with dark core ring
        yy, xx = np.mgrid[y1:y2, x1:x2]
        rcx = (x1 + x2 - 1) / 2.0
        rcy = (y1 + y2 - 1) / 2.0
        rx = max((x2 - x1) / 2.0, 1.0)
        ry = max((y2 - y1) / 2.0, 1.0)
        dist = np.abs(xx - rcx) / rx + np.abs(yy - rcy) / ry
        mask = dist <= 1.0
        inner = dist <= 0.42
        patch = out[y1:y2, x1:x2]
        patch[mask] = fg
        patch[inner] = np.array([0.12, 0.14, 0.18], dtype=np.float32)
        out[y1:y2, x1:x2] = patch

    return np.clip(out, 0.0, 1.0)


def extract_spatial_features(images: np.ndarray) -> np.ndarray:
    """Convert (N, 32, 32, 3) RGB images into a structured 102-dim visual feature tensor.

    Features combine:
      - 4x4 spatial cell RGB averages (48 dims)
      - 4x4 spatial cell Sobel edge/contrast magnitudes (16 dims)
      - 4x4 spatial cell max-luminance peaks (16 dims)
      - 4x4 spatial cell chromatic variance (16 dims)
      - Global background border RGB + global RGB average (6 dims — exposes Clever-Hans cues)
    """
    N, H, W, C = images.shape
    gh, gw = 4, 4
    ch, cw = H // gh, W // gw

    # Grayscale + Sobel-like edge magnitude
    gray = 0.299 * images[:, :, :, 0] + 0.587 * images[:, :, :, 1] + 0.114 * images[:, :, :, 2]
    gx = np.abs(np.diff(gray, axis=2, append=gray[:, :, -1:]))
    gy = np.abs(np.diff(gray, axis=1, append=gray[:, -1:, :]))
    edge = np.sqrt(gx * gx + gy * gy + 1e-8)

    cells_rgb = images.reshape(N, gh, ch, gw, cw, C).mean(axis=(2, 4)).reshape(N, gh * gw * C)
    cells_edge = edge.reshape(N, gh, ch, gw, cw).mean(axis=(2, 4)).reshape(N, gh * gw)
    cells_peak = gray.reshape(N, gh, ch, gw, cw).max(axis=(2, 4)).reshape(N, gh * gw)
    cells_std = images.reshape(N, gh, ch, gw, cw, C).std(axis=(2, 4, 5)).reshape(N, gh * gw)

    # Border background signature (2-pixel frame around image)
    border = np.concatenate(
        [
            images[:, :2, :, :].reshape(N, -1, 3),
            images[:, -2:, :, :].reshape(N, -1, 3),
            images[:, :, :2, :].reshape(N, -1, 3),
            images[:, :, -2:, :].reshape(N, -1, 3),
        ],
        axis=1,
    ).mean(axis=1)
    global_rgb = images.mean(axis=(1, 2))

    return np.concatenate([cells_rgb, cells_edge, cells_peak, cells_std, border, global_rgb], axis=1).astype(
        np.float32
    )


def apply_mosaic_mix(
    images: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    mosaic_prob: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLO-style background-breaking Mosaic / CutMix patch mixing.

    When enabled, pastes background quadrants from other random images around the
    object bounding box, breaking spurious class-background correlations.
    """
    if mosaic_prob <= 0.0:
        return images, boxes, labels

    N, H, W, _ = images.shape
    out = images.copy()
    mask_apply = rng.random(N) < mosaic_prob
    for i in np.where(mask_apply)[0]:
        cx, cy, bw, bh = boxes[i]
        x1 = max(0, int(round((cx - bw / 2.0) * W)))
        y1 = max(0, int(round((cy - bh / 2.0) * H)))
        x2 = min(W, int(round((cx + bw / 2.0) * W)))
        y2 = min(H, int(round((cy + bh / 2.0) * H)))

        # Build 4-quadrant mosaic background from 4 random partner images
        donors = rng.integers(0, N, size=4)
        mh, mw = H // 2, W // 2
        mosaic_bg = np.empty_like(out[i])
        mosaic_bg[:mh, :mw] = images[donors[0], :mh, :mw]
        mosaic_bg[:mh, mw:] = images[donors[1], :mh, mw:]
        mosaic_bg[mh:, :mw] = images[donors[2], mh:, :mw]
        mosaic_bg[mh:, mw:] = images[donors[3], mh:, mw:]

        # Keep foreground object intact while replacing surrounding context
        mosaic_bg[y1:y2, x1:x2] = out[i, y1:y2, x1:x2]
        out[i] = mosaic_bg
    return out, boxes, labels


def generate_detection_split(
    n_samples: int,
    bg_shortcut_strength: float,
    rng: np.random.Generator,
    image_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Create a synthetic object detection dataset with controllable Clever-Hans shortcut bias."""
    images = np.zeros((n_samples, image_size, image_size, 3), dtype=np.float32)
    boxes = np.zeros((n_samples, 4), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    bg_classes = np.zeros((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        cls_id = int(i % 3)
        if rng.random() < bg_shortcut_strength:
            bg_id = cls_id
        else:
            bg_id = int(rng.integers(0, 3))

        bw = float(rng.uniform(0.24, 0.36))
        bh = float(rng.uniform(0.22, 0.34))
        cx = float(rng.uniform(bw / 2.0 + 0.08, 1.0 - bw / 2.0 - 0.08))
        cy = float(rng.uniform(bh / 2.0 + 0.08, 1.0 - bh / 2.0 - 0.08))

        bg_img = _draw_background(image_size, bg_id, rng)
        img = _stamp_object(bg_img, cls_id, cx, cy, bw, bh)

        images[i] = img
        boxes[i] = np.array([cx, cy, bw, bh], dtype=np.float32)
        labels[i] = cls_id
        bg_classes[i] = bg_id

    perm = rng.permutation(n_samples)
    return {
        "images": images[perm],
        "boxes": boxes[perm],
        "labels": labels[perm],
        "bg_classes": bg_classes[perm],
    }


def make_canary_interventions(
    canary_split: Dict[str, np.ndarray], rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Generate paired counterfactual versions of the Canary Probe Set:
      - orig: original correlated scenes
      - mask_obj: foreground object erased (filled with local background)
      - swap_bg: foreground object preserved identically, background swapped to another class
    """
    orig = canary_split["images"]
    boxes = canary_split["boxes"]
    labels = canary_split["labels"]
    bg_classes = canary_split["bg_classes"]

    N, H, W, _ = orig.shape
    mask_obj = np.zeros_like(orig)
    swap_bg = np.zeros_like(orig)

    for i in range(N):
        cx, cy, bw, bh = boxes[i]
        cls_id = int(labels[i])
        orig_bg_id = int(bg_classes[i])
        alt_bg_id = (orig_bg_id + 1 + int(rng.integers(0, 2))) % 3

        # 1. Object-masked scene: same background, NO foreground object
        mask_obj[i] = _draw_background(H, orig_bg_id, rng)

        # 2. Background-swapped scene: DIFFERENT background, EXACT same foreground object
        swapped_base = _draw_background(H, alt_bg_id, rng)
        swap_bg[i] = _stamp_object(swapped_base, cls_id, cx, cy, bw, bh)

    return {
        "orig": orig,
        "mask_obj": mask_obj,
        "swap_bg": swap_bg,
        "boxes": boxes,
        "labels": labels,
    }


def render_detection_png_b64(
    image: np.ndarray,
    gt_box: Optional[np.ndarray] = None,
    pred_box: Optional[np.ndarray] = None,
    pred_color: Tuple[int, int, int] = (27, 94, 158),
    scale: int = 4,
) -> str:
    """Render a crisp upscaled PNG with GT (dashed emerald) and Predicted bounding boxes."""
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    H, W, _ = arr.shape
    pil_img = Image.fromarray(arr, mode="RGB").resize((W * scale, H * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(pil_img)
    SW, SH = W * scale, H * scale

    if gt_box is not None:
        cx, cy, bw, bh = gt_box
        x1 = int(round((cx - bw / 2.0) * SW))
        y1 = int(round((cy - bh / 2.0) * SH))
        x2 = int(round((cx + bw / 2.0) * SW))
        y2 = int(round((cy + bh / 2.0) * SH))
        draw.rectangle([x1, y1, x2, y2], outline=(15, 118, 110), width=2)

    if pred_box is not None:
        cx, cy, bw, bh = pred_box
        x1 = max(1, min(SW - 2, int(round((cx - bw / 2.0) * SW))))
        y1 = max(1, min(SH - 2, int(round((cy - bh / 2.0) * SH))))
        x2 = max(x1 + 2, min(SW - 1, int(round((cx + bw / 2.0) * SW))))
        y2 = max(y1 + 2, min(SH - 1, int(round((cy + bh / 2.0) * SH))))
        draw.rectangle([x1, y1, x2, y2], outline=pred_color, width=2)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
