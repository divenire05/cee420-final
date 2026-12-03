"""Warm-blob proposals and per-blob / per-frame features from a thermal frame."""
from __future__ import annotations

import cv2
import numpy as np

import thermal

HEAT_THRESHOLD = 0.55   # palette position above which a pixel counts as "warm"
MIN_AREA = 30           # px at 402x536; smaller specks are noise / reflections


def heat_map(frame: np.ndarray, layout: str) -> np.ndarray:
    """Palette position per pixel (0 coldest .. 1 hottest in this frame); UI pixels -> 0."""
    pos, dist = thermal.colour_to_position(frame)
    pos = pos.copy()
    pos[thermal.overlay_mask(layout, frame.shape[:2])] = 0.0
    pos[dist > 60] = 0.0
    return pos


def propose(heat: np.ndarray, thr: float = HEAT_THRESHOLD, min_area: int = MIN_AREA):
    """Connected warm regions. Returns (label image, list of stats dicts)."""
    warm = (heat > thr).astype(np.uint8)
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(warm, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        blobs.append(dict(id=len(blobs) + 1, label=i, x=int(x), y=int(y), w=int(w), h=int(h),
                          area=int(a), cx=float(cen[i][0]), cy=float(cen[i][1])))
    return lab, blobs
