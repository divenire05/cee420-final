"""Read the AF1 thermal-camera screen recordings and turn them into temperature maps.

The camera app burns its UI into every frame: a colour bar with the frame's max/min
temperature written above/below it, a centre crosshair, and min/max markers. The colours
are auto-scaled per frame (AGC), so the same colour means different temperatures in
different frames. We undo that:

1. Map every pixel's colour to its position on the colour bar (0 = coldest, 1 = hottest).
2. Read the max/min labels with a tiny template OCR (src/ocr_digits.py).
3. temperature = min + position * (max - min)  ->  a per-pixel map in degrees C.

That is the same kind of data a cheap radiometric sensor such as the MLX90640 (32x24
pixels, degrees C per pixel) produces, which is why the models train on degrees C.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_THERMAL = ROOT / "data" / "raw" / "thermal"

# The app used two screen layouts. Rows are in the 402x536 (w x h) recording.
LAYOUTS = {
    "A": dict(bar=(110, 368), top_label=(86, 106), bot_label=(375, 396), lock=(400, 422)),
    "B": dict(bar=(96, 382), top_label=(73, 94), bot_label=(388, 409), lock=(413, 435)),
}
BAR_X = (357, 366)          # columns of the colour bar used to build the palette
LABEL_X = (328, 400)        # columns of the max/min text
OVERLAY_X0 = 326            # everything right of this, inside the bar's rows, is UI


@dataclass(frozen=True)
class Area:
    key: str
    video: str
    photo: str
    layout: str
    zone: str          # which of the three proposal zones it belongs to
    description: str


# Pairs matched by timestamp (each photo taken within ~40 s of its thermal clip, 1 Dec 2026).
AREAS = [
    Area("bikes", "AF1_20261201_210443_952.MP4", "IMG_5575.jpg", "A", "Fitness Center",
         "Peloton bike row"),
    Area("rowers", "AF1_20261201_210657_023.MP4", "IMG_5576.jpg", "B", "Stephens Annex",
         "Concept2 rowing machines next to the turf"),
    Area("turf", "AF1_20261201_210850_960.MP4", "IMG_5577.jpg", "A", "Stephens Annex",
         "Turf / functional training area"),
    Area("pavilion", "AF1_20261201_211257_999.MP4", "IMG_5578.jpg", "B", "Wellness Pavilion",
         "Selectorized machines and treadmills under the wood ceiling"),
    Area("squat_racks", "AF1_20261201_213203_363.MP4", "IMG_5580.jpg", "A", "Fitness Center",
         "Hammer Strength racks"),
    Area("dumbbells", "AF1_20261201_213411_152.mov", "IMG_5581.jpg", "A", "Fitness Center",
         "Dumbbell racks and benches"),
]
AREA_BY_KEY = {a.key: a for a in AREAS}


def read_frames(video: str | Path) -> np.ndarray:
    """All frames of a clip as a (T, 536, 402, 3) uint8 BGR array."""
    cap = cv2.VideoCapture(str(RAW_THERMAL / video if not Path(video).is_absolute() else video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise FileNotFoundError(video)
    return np.stack(frames)


# ---------------------------------------------------------------- palette -> position
_PALETTE_CACHE = ROOT / "data" / "palette.npy"


def palette() -> np.ndarray:
    """(N, 3) BGR colours of the bar, index 0 = hottest (top) ... N-1 = coldest (bottom).

    Taken as the temporal median of the bar in the bikes clip (layout A).
    """
    if _PALETTE_CACHE.exists():
        return np.load(_PALETTE_CACHE)
    frames = read_frames(AREAS[0].video)
    y0, y1 = LAYOUTS["A"]["bar"]
    strip = np.median(frames[:, y0 + 3:y1 - 3, BAR_X[0]:BAR_X[1]].astype(np.float32), axis=0)
    pal = strip.mean(axis=1)  # (N, 3)
    _PALETTE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(_PALETTE_CACHE, pal)
    return pal


_LUT = None


def _lut():
    """32x32x32 lookup: quantised BGR -> (position 0..1 where 1 = hottest, distance to palette)."""
    global _LUT
    if _LUT is None:
        pal = palette()
        n = len(pal)
        q = (np.arange(32) * 8 + 4).astype(np.float32)
        grid = np.stack(np.meshgrid(q, q, q, indexing="ij"), -1).reshape(-1, 3)
        d = ((grid[:, None, :] - pal[None]) ** 2).sum(-1)
        idx = d.argmin(1)
        pos = 1.0 - idx / (n - 1)
        dist = np.sqrt(d.min(1))
        _LUT = (pos.reshape(32, 32, 32).astype(np.float32), dist.reshape(32, 32, 32).astype(np.float32))
    return _LUT


def colour_to_position(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel position on the colour bar (0 coldest .. 1 hottest) and distance to palette."""
    pos, dist = _lut()
    q = (frame >> 3).astype(np.intp)
    return pos[q[..., 0], q[..., 1], q[..., 2]], dist[q[..., 0], q[..., 1], q[..., 2]]


def overlay_mask(layout: str, shape=(536, 402)) -> np.ndarray:
    """True where the camera app draws fixed UI (bar, labels, lock icon, centre crosshair)."""
    L = LAYOUTS[layout]
    m = np.zeros(shape, bool)
    m[L["top_label"][0] - 2:L["lock"][1] + 2, OVERLAY_X0:] = True
    cy, cx = shape[0] // 2, shape[1] // 2
    m[cy - 14:cy + 14, cx - 16:cx + 70] = True   # crosshair + its temperature readout
    return m


def to_celsius(frame: np.ndarray, layout: str, t_max: float, t_min: float) -> np.ndarray:
    """Degrees C per pixel; UI pixels and off-palette pixels (min/max markers) become NaN."""
    pos, dist = colour_to_position(frame)
    temp = t_min + pos * (t_max - t_min)
    temp[overlay_mask(layout, frame.shape[:2])] = np.nan
    temp[dist > 60] = np.nan        # cyan min-marker etc. are far from the palette
    return temp
