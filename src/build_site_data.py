"""Data and images for the results website (docs/index.html, served by GitHub Pages).

    uv run python src/build_site_data.py

Writes docs/forecast.json (Model 2 forecasts for Dec 3-23, 2026, every half hour, all areas),
docs/results.json (headline numbers and chart data) and web-sized JPEGs of the thermal figures.
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

import forecaster as fc  # noqa: E402

SITE = ROOT / "docs"
FIG = ROOT / "poster" / "figures"


def forecasts():
    f = fc.Forecaster()
    cfg = fc.area_config()
    days = {}
    d = date(2026, 12, 3)
    while d <= date(2026, 12, 23):
        c = f.day_curve(d)
        days[str(d)] = {
            "phase": c.phase.iloc[0],
            "areas": {a: [[round(h, 1), round(e, 1), round(lo, 1), round(hi, 1)]
                          for h, e, lo, hi in zip(g.hour, g.expected_people, g.low_10, g.high_90)]
                      for a, g in c.groupby("area", sort=False)},
        }
        d += timedelta(days=1)
    areas = {a: dict(name=r.description, zone=r.zone, capacity=int(r.comfortable_capacity),
                     machines=None if pd.isna(r.machines) else int(r.machines))
             for a, r in cfg.iterrows()}
    return dict(areas=areas, days=days, levels={"quiet": 0.30, "moderate": 0.60, "busy": 0.90})


def results():
    cm = pd.read_csv(ROOT / "results" / "counter_metrics.csv").set_index("method")
    fm = pd.read_csv(ROOT / "results" / "forecaster_metrics.csv")
    ph = pd.read_csv(ROOT / "results" / "forecaster_mae_by_phase.csv")
    ar = pd.read_csv(ROOT / "results" / "forecaster_mae_by_area.csv")
    per_area_counter = pd.read_csv(ROOT / "results" / "counter_loco_predictions.csv") \
        .assign(err=lambda d: (d.xgb_blob - d.true).abs(), base=lambda d: (d.baseline_blob_count - d.true).abs()) \
        .groupby("area")[["true", "xgb_blob", "err", "base"]].mean().round(2).reset_index()
    figdata = json.loads((FIG / "figure_data.json").read_text())
    return dict(
        counter=[dict(method=k, mae=round(float(cm.loc[k, "MAE"]), 2) if cm.loc[k, "MAE"] == cm.loc[k, "MAE"] else None,
                      within1=None if pd.isna(cm.loc[k, "within_1"]) else round(float(cm.loc[k, "within_1"]), 3),
                      busy=round(float(cm.loc[k, "busy_accuracy"]), 3)) for k in cm.index],
        counter_by_area=per_area_counter.to_dict("records"),
        forecaster=fm.round(3).to_dict("records"),
        forecaster_by_phase=ph.round(2).to_dict("records"),
        forecaster_by_area=ar.round(2).to_dict("records"),
        thanksgiving=figdata["thanksgiving"],
        hero=figdata["thermal"],
    )


def images():
    (SITE / "img").mkdir(parents=True, exist_ok=True)
    for name in ["thermal_raw", "thermal_shapes", "thermal_counted"]:
        img = cv2.imread(str(FIG / f"{name}.png"))
        img = cv2.resize(img, (1200, int(1200 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(SITE / "img" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])


def main():
    SITE.mkdir(exist_ok=True)
    (SITE / "forecast.json").write_text(json.dumps(forecasts(), separators=(",", ":")))
    (SITE / "results.json").write_text(json.dumps(results(), separators=(",", ":"), default=str))
    images()
    for p in sorted(SITE.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size / 1024:7.0f} KB  {p.relative_to(SITE)}")


if __name__ == "__main__":
    main()
