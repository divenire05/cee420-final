"""Run the trained thermal counter (Model 1) on a thermal-camera recording.

    uv run python src/count_people.py data/raw/thermal/AF1_20261201_213411_152.mov
    uv run python src/count_people.py <clip> --every 0.5 --annotate results/example.png --frame 120

Prints people-in-view and busy / not busy over time. --annotate saves a picture of one frame
with each warm blob labelled by how many people the model thinks it contains.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import counter
import thermal


def detect_layout(frame: np.ndarray) -> str:
    """Layout B draws the colour bar from y~96, so (361, 100) is already the bar's pale-yellow top."""
    b, g, r = frame[98:103, 358:365].reshape(-1, 3).mean(0)
    return "B" if g > 200 and r > 200 else "A"


def annotate(frame: np.ndarray, res: dict) -> np.ndarray:
    out = frame.copy()
    for b, n in zip(res["blobs"], res["per_blob"]):
        if n < 0.3:
            continue
        colour = (0, 255, 0) if n < 1.5 else (0, 200, 255)
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), colour, 1)
        txt = f"{n:.1f}"
        cv2.putText(out, txt, (b["x"], b["y"] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
        cv2.putText(out, txt, (b["x"], b["y"] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    head = f"{res['people']:.1f} people in view - {'BUSY' if res['busy'] else 'not busy'}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, head, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("--every", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--annotate", type=Path, help="save an annotated frame here")
    ap.add_argument("--frame", type=int, default=None, help="which frame to annotate (default: middle)")
    a = ap.parse_args()

    frames = thermal.read_frames(a.clip.resolve())
    layout = detect_layout(frames[0])
    model = counter.ThermalCounter()
    fps = 25.0
    step = max(1, int(round(a.every * fps)))
    print(f"{a.clip.name}: {len(frames)} frames, screen layout {layout}")
    print(f"{'time_s':>6} {'people':>6}  busy")
    counts = []
    for i in range(0, len(frames), step):
        r = model.count(frames[i], layout)
        counts.append(r["people"])
        print(f"{i / fps:6.1f} {r['people']:6.1f}  {'yes' if r['busy'] else 'no'}")
    print(f"median over clip: {np.median(counts):.1f} people in view")
    if a.annotate:
        fi = a.frame if a.frame is not None else len(frames) // 2
        r = model.count(frames[fi], layout)
        a.annotate.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.annotate), annotate(frames[fi], r))
        print("annotated frame ->", a.annotate)


if __name__ == "__main__":
    main()
