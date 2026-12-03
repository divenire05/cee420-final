"""Poster-ready figures (300 dpi PNGs) for the Dillon Pulse poster.

    uv run python poster/make_figures.py      -> poster/figures/*.png (+ figure_data.json)

Thermal frames are cropped to the image (no camera UI), the crosshair and min/max markers are
painted out, and the frame is rotated so people stand upright (the clips were filmed sideways).
The "counted" frame is annotated by a model trained WITHOUT the dumbbell area, so the count shown
is an honest out-of-sample prediction.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import blobs  # noqa: E402
import counter  # noqa: E402
import forecaster as fc  # noqa: E402
import thermal  # noqa: E402

OUT = ROOT / "poster" / "figures"
ORANGE, INK, INK2, GRAY, GRID = "#E77500", "#191919", "#555555", "#9A9A9A", "#E6E6E6"
AREA_COLOURS = {"dumbbells": "#257DE0", "pavilion": "#00B894", "bikes": "#6A4CE2"}
AREA_NAMES = {"dumbbells": "Dumbbells", "pavilion": "Pavilion machines", "bikes": "Bikes"}
HERO = ("dumbbells", 118, 7)          # area, frame, hand count
CROP_X = 326                          # image columns left of the camera's colour bar
UPSCALE = 3

plt.rcParams.update({"font.family": "Arial", "font.size": 22, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ thermal images
def clean_frame(frame: np.ndarray, layout: str) -> np.ndarray:
    """Paint out the crosshair and min/max markers, crop off the colour bar, rotate upright."""
    _, dist = thermal.colour_to_position(frame)
    mask = (dist > 60).astype(np.uint8)
    cy, cx = frame.shape[0] // 2, frame.shape[1] // 2
    mask[cy - 16:cy + 16, cx - 18:cx + 74] = 1
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    img = cv2.inpaint(frame, mask * 255, 6, cv2.INPAINT_TELEA)[:, :CROP_X]
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rot_box(b: dict) -> tuple[float, float, float, float]:
    """Blob box (x, y, w, h) in the original frame -> box in the rotated, cropped image."""
    return b["y"], CROP_X - (b["x"] + b["w"]), b["h"], b["w"]


def save_image(rgb: np.ndarray, path: Path, boxes=()):
    h, w = rgb.shape[:2]
    big = cv2.resize(rgb, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_CUBIC)
    fig = plt.figure(figsize=(w * UPSCALE / 300, h * UPSCALE / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    for (x, y, bw, bh), n in boxes:
        x, y, bw, bh = (v * UPSCALE for v in (x, y, bw, bh))
        ax.add_patch(Rectangle((x, y), bw, bh, fill=False, ec="white", lw=2.2))
        inside = y < 60                      # tag would be cut off at the top edge
        ax.text(x + 4, y + 6 if inside else y - 6, n, color="white", fontsize=13, fontweight="bold",
                va="top" if inside else "bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc=ORANGE, ec="none"))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def thermal_figures() -> dict:
    area, fi, hand = HERO
    a = thermal.AREA_BY_KEY[area]
    frame = thermal.read_frames(a.video)[fi]
    raw = clean_frame(frame, a.layout)
    save_image(raw, OUT / "thermal_raw.png")

    # warm shapes, white on dark
    heat = blobs.heat_map(frame, a.layout)
    lab, bl = blobs.propose(heat)
    shapes = np.full(frame.shape, (40, 20, 30), np.uint8)
    for b in bl:
        shapes[lab == b["label"]] = (255, 255, 255)
    shapes = cv2.rotate(shapes[:, :CROP_X], cv2.ROTATE_90_COUNTERCLOCKWISE)
    save_image(shapes, OUT / "thermal_shapes.png")

    # people per shape from a model that never saw this area
    bd = pd.read_csv(ROOT / "data" / "processed" / "blob_dataset.csv")
    m = counter.new_blob_model()
    train = bd[bd.area != area]
    m.fit(train[counter.BLOB_FEATURES], train.people)
    _, _, bl2, X = counter.frame_blobs(frame, a.layout)
    per = m.predict(X)
    # label every shape the model gives at least a quarter of a person, so the tags add up to the total
    boxes = [(rot_box(b), f"{p:.1f}") for b, p in zip(bl2, per) if p >= 0.25]
    save_image(raw, OUT / "thermal_counted.png", boxes)
    return dict(area=area, frame=fi, hand_count=hand, model_count=round(float(per.sum()), 1),
                shapes_found=len(bl2), shapes_counted=len(boxes))


# ------------------------------------------------------------------ charts
def chart_counter_error(size=(9.0, 4.2), name="chart_counter_error") -> dict:
    m = pd.read_csv(ROOT / "results" / "counter_metrics.csv").set_index("method")
    rows = [("Count warm shapes\n(no learning)", "baseline_blob_count"),
            ("Warm area\n(straight-line fit)", "baseline_warm_area"),
            ("XGBoost on\nthe whole frame", "xgb_frame"),
            ("XGBoost per shape\n(our model)", "xgb_blob")]
    vals = [float(m.loc[k, "MAE"]) for _, k in rows]
    fig, ax = plt.subplots(figsize=size, dpi=300)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, height=0.55, color=[GRAY, GRAY, GRAY, ORANGE])
    for yi, v, (lbl, _) in zip(y, vals, rows):
        ax.text(v + 0.04, yi, f"{v:.2f}", va="center", fontsize=22, color=INK,
                fontweight="bold" if "our" in lbl else "normal")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=19)
    ax.set_xlim(0, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Average error, people per frame (lower is better)", fontsize=19)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    return {lbl.replace("\n", " "): round(v, 2) for (lbl, _), v in zip(rows, vals)}


def chart_forecast_day(size=(9.0, 5.2), name="chart_forecast_day") -> dict:
    f = fc.Forecaster()
    day = date(2026, 12, 3)
    curve = f.day_curve(day, list(AREA_COLOURS))
    fig, ax = plt.subplots(figsize=size, dpi=300)
    ax.axhspan(60, 140, color="#F4F4F4", zorder=0)
    ax.text(6.2, 132, "busy or packed", fontsize=18, color=INK2, va="top")
    ends = {}
    for area, colour in AREA_COLOURS.items():
        g = curve[curve.area == area]
        ax.plot(g.hour, g.pct_capacity, color=colour, lw=3.2, solid_capstyle="round")
        ends[area] = float(g.pct_capacity.iloc[-1])
    # direct labels at the right end, nudged apart
    order = sorted(ends, key=ends.get)
    ys, last = {}, -99
    for a in order:
        ys[a] = max(ends[a], last + 9)
        last = ys[a]
    for a in order:
        ax.text(24.15, ys[a], AREA_NAMES[a], color=INK, fontsize=18, va="center")
        ax.plot([23.6, 24.05], [ends[a], ys[a]], color=AREA_COLOURS[a], lw=1.2)
    ax.set_xlim(6, 28.6)
    ax.set_ylim(-4, 140)
    ax.tick_params(axis="x", pad=10)
    ax.set_xticks([6, 9, 12, 15, 18, 21, 24], ["6 AM", "9 AM", "noon", "3 PM", "6 PM", "9 PM", "12 AM"])
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_ylabel("% of comfortable capacity", fontsize=19)
    ax.spines["bottom"].set_bounds(6, 24)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    peak = curve.loc[curve.groupby("area").expected_people.idxmax(), ["area", "hour", "pct_capacity"]]
    return dict(day=str(day), peaks=peak.round(1).to_dict("records"))


def chart_thanksgiving(size=(9.0, 4.8), name="chart_thanksgiving") -> dict:
    t = pd.read_csv(ROOT / "results" / "forecaster_test_predictions.csv", parse_dates=["timestamp"])
    t = t[(t.timestamp >= "2026-11-16") & (t.timestamp < "2026-12-02")]
    slot = t.groupby(["date", "hour"])[["people", "pred", "typical_week"]].sum()
    daily = slot.groupby("date").mean()
    d = pd.to_datetime(daily.index)
    fig, ax = plt.subplots(figsize=size, dpi=300)
    ax.axvspan(pd.Timestamp("2026-11-24 12:00"), pd.Timestamp("2026-11-29 12:00"), color="#F4F4F4", zorder=0)
    ax.text(pd.Timestamp("2026-11-27"), 44, "Thanksgiving\nrecess", ha="center", va="top",
            fontsize=17, color=INK2)
    ax.plot(d, daily.typical_week, color=GRAY, lw=3, ls=(0, (4, 3)), label="Weekly average")
    ax.plot(d, daily.pred, color=ORANGE, lw=3.4, label="Our forecast")
    ax.plot(d, daily.people, color=INK, lw=0, marker="o", ms=8, label="Simulated actual")
    ax.set_ylim(-2, 45)
    ax.set_yticks([0, 20, 40])
    ax.tick_params(axis="x", pad=10)
    ax.set_ylabel("Average people in\nthe six areas", fontsize=19)
    ax.set_xticks(pd.to_datetime(["2026-11-16", "2026-11-23", "2026-11-30"]), ["Nov 16", "Nov 23", "Nov 30"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, fontsize=17,
              handlelength=1.6, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    return daily.round(2).reset_index().to_dict("records")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = dict(thermal=thermal_figures(), counter_error=chart_counter_error(),
                forecast_day=chart_forecast_day(), thanksgiving=chart_thanksgiving())
    # wider, shorter versions for the three-column poster (v2)
    chart_counter_error((9.0, 3.5), "v2_chart_counter_error")
    chart_forecast_day((9.0, 4.3), "v2_chart_forecast_day")
    chart_thanksgiving((9.0, 4.1), "v2_chart_thanksgiving")
    (OUT / "figure_data.json").write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps(data["thermal"]), "\n", data["counter_error"])
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
