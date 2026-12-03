"""Turn the hand labels (blob anchors on the labeling sheets) into person points.

thermal_labels.csv refers to blob ids as drawn on data/labels/sheets/*.jpg, which were made
with blobs.HEAT_THRESHOLD / blobs.MIN_AREA at labeling time (0.55 / 30). Each anchor becomes a
point inside that blob (repeated `count` times for merged people), so the labels no longer
depend on blob ids and survive changes to the proposal settings.

    uv run python src/labels.py   ->  data/labels/person_points.csv
"""
import cv2
import numpy as np
import pandas as pd

import blobs
import thermal

LABELS = thermal.ROOT / "data" / "labels" / "thermal_labels.csv"
POINTS = thermal.ROOT / "data" / "labels" / "person_points.csv"
LABELING_THRESHOLD, LABELING_MIN_AREA = 0.55, 30


def inside_point(mask: np.ndarray) -> tuple[int, int]:
    """Point of the blob that is deepest inside it (max distance to the edge)."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return int(x), int(y)


def labelled_frames() -> pd.DataFrame:
    df = pd.read_csv(LABELS, dtype={"anchors": str, "extra_points": str})
    return df[df["n_people"].notna()].reset_index(drop=True)


def build_points() -> pd.DataFrame:
    df = labelled_frames()
    rows = []
    cache = {}
    for r in df.itertuples():
        a = thermal.AREA_BY_KEY[r.area]
        if r.area not in cache:
            cache[r.area] = thermal.read_frames(a.video)
        frame = cache[r.area][int(r.frame)]
        heat = blobs.heat_map(frame, a.layout)
        lab, bl = blobs.propose(heat, LABELING_THRESHOLD, LABELING_MIN_AREA)
        by_id = {b["id"]: b for b in bl}
        n = 0
        for tok in str(r.anchors if isinstance(r.anchors, str) else "").split():
            bid, cnt = (int(v) for v in tok.split(":"))
            x, y = inside_point(lab == by_id[bid]["label"])
            for k in range(cnt):
                rows.append(dict(area=r.area, frame=int(r.frame), x=x, y=y, source=f"blob{bid}"))
            n += cnt
        for tok in str(r.extra_points if isinstance(r.extra_points, str) else "").split(";"):
            if tok.strip():
                x, y = (int(v) for v in tok.split(","))
                rows.append(dict(area=r.area, frame=int(r.frame), x=x, y=y, source="manual"))
                n += 1
        assert n == int(r.n_people), (r.area, r.frame, n, r.n_people)
    pts = pd.DataFrame(rows)
    pts.to_csv(POINTS, index=False)
    return pts


if __name__ == "__main__":
    pts = build_points()
    print(len(pts), "person points in", pts.groupby(["area", "frame"]).ngroups, "frames ->", POINTS)
    print(pts.groupby("area").size())
