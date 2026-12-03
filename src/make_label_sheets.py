"""Render one labeling sheet per keyframe: raw thermal frame (with a coordinate grid) next to
the same frame with numbered warm-blob proposals. Labels go in data/labels/thermal_labels.csv.

    uv run python src/make_label_sheets.py
"""
from pathlib import Path

import cv2
import numpy as np

import blobs
import thermal

OUT = thermal.ROOT / "data" / "labels" / "sheets"
KEYFRAMES_PER_SECOND = 1.0


def keyframes(n_frames: int, fps: float = 25.0) -> list[int]:
    n = max(3, int(round(n_frames / fps * KEYFRAMES_PER_SECOND)))
    return np.linspace(0, n_frames - 1, n).round().astype(int).tolist()


def outlined(img, text, org, scale=0.45):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(frame, layout, title):
    """title may contain {n} for the number of blobs."""
    heat = blobs.heat_map(frame, layout)
    _, bl = blobs.propose(heat)
    raw = frame.copy()
    for x in range(0, raw.shape[1], 50):
        cv2.line(raw, (x, 0), (x, 6), (255, 255, 255), 1)
        outlined(raw, str(x), (x + 1, 16), 0.3)
    for y in range(50, raw.shape[0], 50):
        cv2.line(raw, (0, y), (6, y), (255, 255, 255), 1)
        outlined(raw, str(y), (8, y + 4), 0.3)
    ann = frame.copy()
    for b in bl:
        cv2.rectangle(ann, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (0, 255, 0), 1)
    for b in bl:
        outlined(ann, str(b["id"]), (b["x"] + 1, b["y"] + 11))
    sheet = np.hstack([raw, np.full((raw.shape[0], 6, 3), 255, np.uint8), ann])
    sheet = cv2.resize(sheet, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
    bar = np.zeros((34, sheet.shape[1], 3), np.uint8)
    outlined(bar, title.format(n=len(bl)), (8, 24), 0.7)
    return np.vstack([bar, sheet]), bl


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for a in thermal.AREAS:
        frames = thermal.read_frames(a.video)
        for i in keyframes(len(frames)):
            img, bl = render(frames[i], a.layout, f"{a.key}  frame {i}  ({{n}} blobs)")
            cv2.imwrite(str(OUT / f"{a.key}_{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("sheets in", OUT)


if __name__ == "__main__":
    main()
