"""
Deterministic scientific image loading and publishing degradation harness (T0 - T4).

Anti-leakage guarantees:
  1. Canonical center-crop per track (e.g., 960x960 for JUMP-CP, 1024x1024 for VISION/MIDOG++)
     so slight native sensor dimension differences (970 vs 996 vs 1000 vs 1080 px) never leak instrument ID.
  2. Per-image robust dynamic-range normalization (0.1th - 99.9th percentile -> [0, 1]) on 16-bit
     microscopy so 12-bit-in-16-bit vs true-16-bit bit-depth scaling never leaks instrument ID.
  3. Deterministic per-image PRNG seeded by SHA256(image_id) so random ROI crops (T1) and
     gamma/contrast jitter (T4) are unaligned across images yet 100% reproducible across runs.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile
from PIL import Image

DegradationLevel = Literal["T0", "T0b", "T1", "T2", "T3", "T4"]
ALL_LEVELS: tuple[DegradationLevel, ...] = ("T0", "T0b", "T1", "T2", "T3", "T4")


def _seed_from_id(image_id: str, salt: str = "") -> np.random.Generator:
    digest = hashlib.sha256(f"{image_id}::{salt}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed)


def center_crop(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = arr.shape[:2]
    ch = min(h, target_h)
    cw = min(w, target_w)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return arr[y0 : y0 + ch, x0 : x0 + cw]


def load_canonical_float32(path: str | Path, canvas_size: int | None = None) -> np.ndarray:
    """
    Load an image (16-bit TIFF or 8-bit RGB/grayscale) as float32 RGB (H, W, 3) in [0, 1].
    For 16-bit microscopy, applies per-image robust percentile scaling (0.1% - 99.9%)
    to prevent bit-depth/exposure cheating while keeping full floating-point sensor precision.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".tif", ".tiff"):
        arr = tifffile.imread(str(p))
        # Squeeze singleton dimensions if present
        arr = np.squeeze(arr)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype == np.uint16 or arr.dtype == np.int32 or arr.dtype == np.float32:
            f = arr.astype(np.float32)
            lo = float(np.percentile(f, 0.1))
            hi = float(np.percentile(f, 99.9))
            if hi <= lo + 1e-6:
                hi = float(f.max())
                lo = float(f.min())
            if hi > lo + 1e-6:
                f = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
            else:
                f = np.zeros_like(f, dtype=np.float32)
        else:
            f = arr.astype(np.float32) / 255.0
    else:
        with Image.open(p) as im:
            im = im.convert("RGB")
            f = np.asarray(im, dtype=np.float32) / 255.0

    if f.ndim == 2:
        f = np.repeat(f[:, :, None], 3, axis=2)
    elif f.ndim == 3 and f.shape[2] == 1:
        f = np.repeat(f, 3, axis=2)

    if canvas_size is not None:
        f = center_crop(f, canvas_size, canvas_size)

    return np.ascontiguousarray(f, dtype=np.float32)


def _jpeg_roundtrip(rgb_u8: np.ndarray, quality: int) -> np.ndarray:
    im = Image.fromarray(rgb_u8, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    buf.seek(0)
    with Image.open(buf) as out:
        return np.asarray(out.convert("RGB"), dtype=np.uint8)


def _resize_bicubic(rgb_f32: np.ndarray, scale: float) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    nh = max(64, int(round(h * scale)))
    nw = max(64, int(round(w * scale)))
    out = cv2.resize(rgb_f32, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0.0, 1.0)


def apply_degradation(
    rgb_f32: np.ndarray,
    level: DegradationLevel,
    image_id: str,
) -> np.ndarray:
    """
    Apply deterministic publishing degradation level T0..T4 and return float32 RGB in [0, 1].
    """
    if level == "T0":
        return np.ascontiguousarray(rgb_f32, dtype=np.float32)

    u8 = np.clip(np.round(rgb_f32 * 255.0), 0, 255).astype(np.uint8)
    if level == "T0b":
        return u8.astype(np.float32) / 255.0

    if level == "T1":
        # Random unaligned 512x512 ROI crop, lossless uint8
        h, w = u8.shape[:2]
        crop_s = min(512, h, w)
        rng = _seed_from_id(image_id, "T1_crop")
        y0 = int(rng.integers(0, max(1, h - crop_s + 1)))
        x0 = int(rng.integers(0, max(1, w - crop_s + 1)))
        return u8[y0 : y0 + crop_s, x0 : x0 + crop_s].astype(np.float32) / 255.0

    if level == "T2":
        # 0.5x bicubic downsample + JPEG Q=85
        ds = _resize_bicubic(u8.astype(np.float32) / 255.0, 0.5)
        ds_u8 = np.clip(np.round(ds * 255.0), 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(ds_u8, quality=85).astype(np.float32) / 255.0

    if level == "T3":
        # 0.5x bicubic downsample + JPEG Q=75 (typical PMC journal figure)
        ds = _resize_bicubic(u8.astype(np.float32) / 255.0, 0.5)
        ds_u8 = np.clip(np.round(ds * 255.0), 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(ds_u8, quality=75).astype(np.float32) / 255.0

    if level == "T4":
        # Heavy PDF / PowerPoint plate simulation: 0.25x downsample + gamma/contrast jitter + JPEG Q=60
        rng = _seed_from_id(image_id, "T4_pdf")
        gamma = float(rng.uniform(0.92, 1.08))
        gain = float(rng.uniform(0.95, 1.05))
        bias = float(rng.uniform(-0.02, 0.02))
        ds = _resize_bicubic(u8.astype(np.float32) / 255.0, 0.25)
        ds = np.clip(np.power(np.clip(ds, 1e-6, 1.0), gamma) * gain + bias, 0.0, 1.0)
        ds_u8 = np.clip(np.round(ds * 255.0), 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(ds_u8, quality=60).astype(np.float32) / 255.0

    raise ValueError(f"Unknown degradation level: {level}")
