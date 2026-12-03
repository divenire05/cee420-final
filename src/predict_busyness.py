"""Ask Model 2 how busy Dillon will be.

    uv run python src/predict_busyness.py "2026-12-03 18:00"
    uv run python src/predict_busyness.py "2026-12-03 18:00" --rain --temp 4
    uv run python src/predict_busyness.py --best-time 2026-12-03 --area squat_racks

Weather defaults to the seasonal average with no rain; pass the forecast if you have it.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime

import forecaster as fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("when", nargs="?", help='e.g. "2026-12-03 18:00"')
    ap.add_argument("--best-time", type=date.fromisoformat, help="date to find the quietest times on")
    ap.add_argument("--area", choices=fc.AREAS, default=None)
    ap.add_argument("--temp", type=float, default=None, help="forecast daily mean temperature, C")
    ap.add_argument("--rain", action="store_true")
    a = ap.parse_args()
    f = fc.Forecaster()
    weather = dict(temp_c=a.temp, rain=int(a.rain), precip_mm=5.0 if a.rain else 0.0)

    if a.best_time:
        for area in [a.area] if a.area else fc.AREAS:
            best = f.best_times(a.best_time, area, **weather)
            times = ", ".join(f"{int(h):02d}:{int(h % 1 * 60):02d} (~{p:.0f} people, {lv})"
                              for h, p, lv in zip(best.hour, best.expected_people, best.level))
            print(f"{area:12s} quietest on {a.best_time:%a %d %b}: {times}")
        return

    if not a.when:
        ap.error("give a time or --best-time DATE")
    when = datetime.fromisoformat(a.when)
    out = f.predict(when, **weather)
    if a.area:
        out = out[out.area == a.area]
    print(f"Dillon forecast for {when:%a %d %b %Y, %H:%M}  (calendar phase: {out.phase.iloc[0]})")
    print(f"{'area':12s} {'people':>6s} {'80% range':>10s} {'capacity':>9s}  level     machines")
    for r in out.itertuples():
        rng = f"{r.low_10:.0f}-{r.high_90:.0f}"
        print(f"{r.area:12s} {r.expected_people:6.1f} {rng:>10s} {r.pct_capacity:8.0f}%  {r.level:9s} {r.machines_in_use}")


if __name__ == "__main__":
    main()
