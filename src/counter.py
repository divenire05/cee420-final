"""Model 1: thermal people counter.

Pipeline for one thermal frame:
  colours -> heat map (0..1)  ->  warm-blob proposals  ->  per-blob features
  -> XGBoost (Poisson) predicts how many people each blob holds  ->  sum = people in view.

A blob can hold 0 people (screen, light, a person's detached arm), 1, or several (people
standing together merge into one warm region). Learning that from shape + heat is the
"AI" part; the no-learning baseline counts every big-enough blob as one person.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import xgboost as xgb

import blobs
import thermal

MODELS = thermal.ROOT / "models"
BUSY_AT = 4   # people in the sensor's view at/above which we call the area "busy"

BLOB_FEATURES = [
    "log_area", "w", "h", "aspect", "extent", "solidity", "compactness",
    "major_axis", "minor_axis", "elongation",
    "heat_mean", "heat_max", "heat_std", "heat_p90", "hot_frac_75", "hot_frac_90",
    "ring_heat", "contrast", "edge_touch",
]
# Frame-wide context features (warm fraction, median heat, blob count) were tried and dropped:
# they let the model memorise which clip it is looking at and raised leave-one-area-out error.

FRAME_FEATURES = (
    [f"warm_frac_{t}" for t in (45, 55, 65, 75, 85)]
    + [f"n_blobs_ge_{a}" for a in (30, 100, 300, 1000)]
    + ["blob_area_sum", "blob_area_max", "blob_area_mean", "heat_mean", "heat_std"]
    + [f"hist_{i}" for i in range(8)]
)


# ----------------------------------------------------------------- blob features
def _blob_feature_row(heat: np.ndarray, mask: np.ndarray, b: dict) -> list[float]:
    ys, xs = np.nonzero(mask)
    area = float(len(xs))
    vals = heat[ys, xs]
    x0, y0, w, h = b["x"], b["y"], b["w"], b["h"]
    sub = mask[y0:y0 + h, x0:x0 + w].astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    perim = cv2.arcLength(cnt, True) + 1e-6
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
    cov = np.cov(np.stack([xs, ys])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1].clip(min=1e-6)
    major, minor = 4 * np.sqrt(ev[0]), 4 * np.sqrt(ev[1])
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~mask
    ring_heat = float(heat[ring].mean()) if ring.any() else 0.0
    H, W = heat.shape
    edge = float(x0 <= 1 or y0 <= 1 or x0 + w >= W - 1 or y0 + h >= H - 1)
    return [
        np.log(area), w, h, max(w, h) / max(1, min(w, h)), area / (w * h), area / hull_area,
        4 * np.pi * area / perim ** 2, major, minor, major / minor,
        vals.mean(), vals.max(), vals.std(), np.percentile(vals, 90),
        (vals > 0.75).mean(), (vals > 0.90).mean(),
        ring_heat, vals.mean() - ring_heat, edge,
    ]


def frame_blobs(frame: np.ndarray, layout: str):
    """Heat map, blob label image, blob list and the (n_blobs, n_features) matrix."""
    heat = blobs.heat_map(frame, layout)
    lab, bl = blobs.propose(heat)
    X = np.array([_blob_feature_row(heat, lab == b["label"], b) for b in bl],
                 dtype=np.float32).reshape(len(bl), len(BLOB_FEATURES))
    return heat, lab, bl, X


def people_per_blob(lab: np.ndarray, bl: list[dict], points: np.ndarray) -> tuple[np.ndarray, int]:
    """How many labelled person points fall in each blob, and how many fall in none."""
    y = np.zeros(len(bl), np.float32)
    label_to_idx = {b["label"]: i for i, b in enumerate(bl)}
    missed = 0
    grown = cv2.dilate(lab.astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
    for px, py in points:
        l = lab[py, px] or grown[py, px]
        if l in label_to_idx:
            y[label_to_idx[l]] += 1
        else:
            missed += 1
    return y, missed


# ----------------------------------------------------------------- frame features
def frame_features(heat: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Global features of a (possibly cropped) heat map, for the frame-level models."""
    if valid is None:
        valid = np.ones_like(heat, bool)
    v = heat[valid]
    feats = [(v > t / 100).mean() for t in (45, 55, 65, 75, 85)]
    h = heat * valid
    _, bl = blobs.propose(h)
    areas = np.array([b["area"] for b in bl]) if bl else np.zeros(1)
    feats += [int((areas >= a).sum()) for a in (30, 100, 300, 1000)]
    feats += [areas.sum() / valid.sum() * 1000, areas.max(), areas.mean(), v.mean(), v.std()]
    feats += list(np.histogram(v, bins=8, range=(0, 1))[0] / len(v))
    return np.array(feats, np.float32)


# ----------------------------------------------------------------- model wrapper
def new_blob_model(seed: int = 0) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        # small and shallow on purpose: ~600 blobs from 5 clips; deeper/longer overfit in LOCO
        objective="count:poisson", n_estimators=150, max_depth=2, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
        random_state=seed, n_jobs=4,
    )


class ThermalCounter:
    """Loads the trained blob model and counts people in a thermal frame."""

    def __init__(self, path: Path = MODELS / "thermal_counter.json"):
        self.model = xgb.XGBRegressor()
        self.model.load_model(str(path))
        meta = json.loads((MODELS / "thermal_counter_meta.json").read_text())
        self.busy_at = meta["busy_at"]

    def count(self, frame: np.ndarray, layout: str = "A") -> dict:
        heat, lab, bl, X = frame_blobs(frame, layout)
        per_blob = self.model.predict(X) if len(bl) else np.zeros(0)
        n = float(per_blob.sum())
        return dict(people=n, people_rounded=int(round(n)), busy=bool(round(n) >= self.busy_at),
                    blobs=bl, per_blob=per_blob, heat=heat)
