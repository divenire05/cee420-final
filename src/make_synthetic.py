"""Generate the synthetic occupancy history that trains Model 2 (time -> busyness per area).

    uv run python src/make_synthetic.py

We only observed Dillon once (Tue 1 Dec 2026, ~9 PM), so the history is simulated. Every
assumption is a named constant below so the team can change it and regenerate. The simulator
is grounded in three real sources:

1. Daily shape of arrivals: Daily Princetonian, 28 Apr 2023, from Campus Rec TigerCard swipes
   (Fall 2022): ~1,275 visitors/day, small 8:30 AM spike, "dead hours" 10 AM-2 PM, peak of
   ~90 swipes per half hour right after classes (~4:30 PM), slow evening decline; Mon/Tue
   nights busiest; start of term most crowded. Opening hours from the same article.
2. Academic calendar: Fall 2026 dates from the Daily Princetonian (fall break 17-25 Oct,
   Thanksgiving recess 25-29 Nov, reading period 8-15 Dec). 2025-26 dates are approximate.
3. Level per area: our own headcounts from the photos at ~9 PM on Tue 1 Dec 2026
   (data/area_config.csv). Each area is scaled so the simulator's expected count at that
   moment equals what we saw.

Mechanism: swipes (arrivals per half hour) -> people in the building (arrivals x how long
people stay, log-normal, median 65 min) -> split across areas by time-of-day shares -> noise.

Outputs (data/synthetic/):
  occupancy_30min.csv   one row per (half-hour slot, area): people + calendar + weather
  swipes_30min.csv      simulated building entries per half hour (like TigerCard data)
  calendar.csv, weather_daily.csv
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

import thermal

OUT = thermal.ROOT / "data" / "synthetic"
SEED = 420
START, END = date(2025, 9, 1), date(2026, 12, 1)
ANCHOR = pd.Timestamp("2026-12-01 21:00")

# ------------------------------------------------------------------ opening hours (2023 article)
OPEN_HOURS = {0: (6, 24), 1: (6, 24), 2: (6, 24), 3: (6, 24), 4: (6, 22), 5: (8, 22), 6: (8, 24)}
CLOSED = {date(2025, 11, 27), date(2025, 12, 24), date(2025, 12, 25), date(2025, 12, 31),
          date(2026, 1, 1), date(2026, 7, 4), date(2026, 11, 26)}

# ------------------------------------------------------------------ swipes per half hour
# Weekday shape read off the Prince's Fall 2022 swipe graph (sums to ~1,350/day).
WEEKDAY_ARRIVALS = {
    6.0: 10, 6.5: 18, 7.0: 30, 7.5: 38, 8.0: 45, 8.5: 52, 9.0: 40, 9.5: 30,
    10.0: 24, 10.5: 22, 11.0: 21, 11.5: 22, 12.0: 24, 12.5: 24, 13.0: 23, 13.5: 24,
    14.0: 28, 14.5: 33, 15.0: 40, 15.5: 52, 16.0: 68, 16.5: 90, 17.0: 85, 17.5: 70,
    18.0: 55, 18.5: 50, 19.0: 48, 19.5: 46, 20.0: 45, 20.5: 43, 21.0: 40, 21.5: 36,
    22.0: 30, 22.5: 22, 23.0: 14, 23.5: 7,
}
# No published weekend data: assume a later, flatter day peaking early afternoon.
WEEKEND_ARRIVALS = {
    8.0: 12, 8.5: 18, 9.0: 25, 9.5: 30, 10.0: 35, 10.5: 40, 11.0: 45, 11.5: 48,
    12.0: 50, 12.5: 52, 13.0: 55, 13.5: 58, 14.0: 60, 14.5: 60, 15.0: 58, 15.5: 55,
    16.0: 52, 16.5: 50, 17.0: 46, 17.5: 42, 18.0: 38, 18.5: 34, 19.0: 32, 19.5: 30,
    20.0: 28, 20.5: 26, 21.0: 24, 21.5: 22, 22.0: 20, 22.5: 15, 23.0: 10, 23.5: 5,
}
DOW_MULT = {0: 1.08, 1: 1.08, 2: 1.00, 3: 0.95, 4: 0.85, 5: 0.85, 6: 0.95}   # Mon/Tue nights busiest
EVENING_MULT = {4: 0.75, 5: 0.75, 6: 1.25}   # Fri/Sat evenings quieter, Sunday evening busier (after 6 PM)

DWELL_MEDIAN_MIN, DWELL_SIGMA = 65, 0.45      # how long a visit lasts (log-normal)

# ------------------------------------------------------------------ academic calendar
# (start, end inclusive, phase). Fall 2026 from the Prince; 2025-26 approximate.
CALENDAR = [
    ("2025-09-01", "2025-09-01", "pre_term"),
    ("2025-09-02", "2025-10-03", "term"),
    ("2025-10-04", "2025-10-10", "midterms"),
    ("2025-10-11", "2025-10-19", "break"),
    ("2025-10-20", "2025-11-25", "term"),
    ("2025-11-26", "2025-11-30", "thanksgiving"),
    ("2025-12-01", "2025-12-05", "term"),
    ("2025-12-06", "2025-12-13", "reading_period"),
    ("2025-12-14", "2025-12-20", "finals"),
    ("2025-12-21", "2026-01-11", "winter_break"),
    ("2026-01-12", "2026-01-25", "wintersession"),
    ("2026-01-26", "2026-02-27", "term"),
    ("2026-02-28", "2026-03-06", "midterms"),
    ("2026-03-07", "2026-03-15", "break"),
    ("2026-03-16", "2026-04-24", "term"),
    ("2026-04-25", "2026-05-05", "reading_period"),
    ("2026-05-06", "2026-05-15", "finals"),
    ("2026-05-16", "2026-05-26", "reunions_commencement"),
    ("2026-05-27", "2026-08-31", "summer"),
    ("2026-09-01", "2026-09-07", "pre_term"),
    ("2026-09-08", "2026-10-09", "term"),
    ("2026-10-10", "2026-10-16", "midterms"),
    ("2026-10-17", "2026-10-25", "break"),
    ("2026-10-26", "2026-11-24", "term"),
    ("2026-11-25", "2026-11-29", "thanksgiving"),
    ("2026-11-30", "2026-12-07", "term"),
]
# Known dates after our observation day, used only when the app predicts the future.
FUTURE_CALENDAR = [
    ("2026-12-08", "2026-12-15", "reading_period"),
    ("2026-12-16", "2026-12-22", "finals"),
    ("2026-12-23", "2027-01-17", "winter_break"),     # approximate
]
TERM_STARTS = [date(2025, 9, 2), date(2026, 1, 26), date(2026, 9, 8)]


def phase_for(d: date) -> str:
    """Calendar phase of any date we have dates for; 'term' otherwise."""
    for s, e, ph in CALENDAR + FUTURE_CALENDAR:
        if date.fromisoformat(s) <= d <= date.fromisoformat(e):
            return ph
    return "term"


def climatology_temp(d: date) -> float:
    return round(12.5 - 13.0 * np.cos(2 * np.pi * (d.timetuple().tm_yday - 20) / 365), 1)
PHASE_MULT = {"pre_term": 0.60, "term": 1.00, "midterms": 0.85, "break": 0.35, "thanksgiving": 0.25,
              "reading_period": 0.80, "finals": 0.65, "winter_break": 0.15, "wintersession": 0.40,
              "reunions_commencement": 0.40, "summer": 0.25}


def term_week(d: date) -> int:
    starts = [s for s in TERM_STARTS if s <= d]
    return ((d - starts[-1]).days // 7 + 1) if starts else 0


def term_mult(d: date, phase: str) -> float:
    """Start-of-term rush that fades: 1.0 in week 1 -> ~0.82 by mid-term (+ New Year bump in spring)."""
    if phase not in ("term", "midterms"):
        return 1.0
    w = term_week(d)
    m = 0.82 + 0.18 * np.exp(-(w - 1) / 3)
    if d.month in (1, 2) and w <= 3:
        m += 0.08
    return m


# ------------------------------------------------------------------ weather (Princeton climatology)
def simulate_weather(days: list[date], rng) -> pd.DataFrame:
    doy = np.array([d.timetuple().tm_yday for d in days])
    clim = 12.5 - 13.0 * np.cos(2 * np.pi * (doy - 20) / 365)
    noise = np.zeros(len(days))
    for i in range(1, len(days)):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 2.8)
    rain = rng.random(len(days)) < 0.32
    precip = np.where(rain, rng.exponential(8, len(days)), 0.0)
    return pd.DataFrame(dict(date=days, temp_mean_c=(clim + noise).round(1), rain=rain.astype(int),
                             precip_mm=precip.round(1)))


def weather_mult(temp_c: float, rain: int) -> float:
    if rain:
        return 1.08              # rainy day: more people inside
    if temp_c >= 22:
        return 0.92              # warm dry day: some people exercise outside
    if temp_c <= -2:
        return 1.05
    return 1.0


# ------------------------------------------------------------------ area shares of the building
def area_share(area: str, hour: float, weekend: bool) -> float:
    """Relative weight of each area at a time of day (scaled to the 9 PM anchor later)."""
    if area in ("bikes", "rowers"):                 # cardio: relatively more popular in the morning
        return 1.35 if hour < 9.5 else 1.0 if hour < 16 else 0.9 if hour < 21.5 else 0.8
    if area == "pavilion":                          # machines: steadier, mid-day crowd (staff, grad students)
        return 1.0 if hour < 10 else 1.25 if hour < 14.5 else 1.0 if hour < 21 else 0.85
    if area in ("squat_racks", "dumbbells"):        # free weights: evening crowd
        return 0.7 if hour < 9.5 else 0.9 if hour < 15.5 else 1.15 if hour < 22 else 1.05
    if area == "turf":                              # group training around class times on weekdays
        bump = 0.0 if weekend else 0.6 * np.exp(-((hour - 7.25) ** 2) / 0.3) + 0.5 * np.exp(-((hour - 17.75) ** 2) / 0.4)
        return 1.0 + bump
    raise KeyError(area)


def dwell_kernel(n: int = 10) -> np.ndarray:
    """S[k] = share of people who arrived k half-hours ago and are still inside at mid-slot."""
    from scipy.stats import lognorm
    d = lognorm(s=DWELL_SIGMA, scale=DWELL_MEDIAN_MIN)
    s = np.array([0.5] + [d.sf(30 * k) for k in range(1, n)])
    return s


def calendar_table() -> pd.DataFrame:
    rows = []
    for s, e, ph in CALENDAR:
        d = date.fromisoformat(s)
        while d <= date.fromisoformat(e):
            rows.append((d, ph))
            d += timedelta(days=1)
    cal = pd.DataFrame(rows, columns=["date", "phase"])
    cal = cal[(cal.date >= START) & (cal.date <= END)]
    cal["closed"] = cal.date.isin(CLOSED).astype(int)
    cal["term_week"] = [term_week(d) if p in ("term", "midterms") else 0 for d, p in zip(cal.date, cal.phase)]
    return cal.reset_index(drop=True)


def expected_building(d: date, phase: str, temp_c: float, rain: int) -> tuple[np.ndarray, np.ndarray]:
    """Slot start hours and expected arrivals per slot for one day (no noise)."""
    dow = d.weekday()
    o, c = OPEN_HOURS[dow]
    hours = np.arange(o, c, 0.5)
    prof = WEEKEND_ARRIVALS if dow >= 5 else WEEKDAY_ARRIVALS
    lam = np.array([prof.get(h, 0.0) for h in hours], float)
    lam *= DOW_MULT[dow] * PHASE_MULT[phase] * term_mult(d, phase) * weather_mult(temp_c, rain)
    if dow in EVENING_MULT:
        lam[hours >= 18] *= EVENING_MULT[dow]
    return hours, lam


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    areas = pd.read_csv(thermal.ROOT / "data" / "area_config.csv")
    cal = calendar_table()
    weather = simulate_weather(list(cal.date), rng)
    cal = cal.merge(weather, on="date")
    S = dwell_kernel()

    # ---- calibrate each area's scale so E[people at the anchor] == our 9 PM headcount
    arow = cal[cal.date == ANCHOR.date()].iloc[0]
    h, lam = expected_building(arow.date, arow.phase, arow.temp_mean_c, arow.rain)
    occ = np.convolve(lam, S)[:len(lam)]
    occ_anchor = occ[np.searchsorted(h, ANCHOR.hour + ANCHOR.minute / 60)]
    scale = {r.area: r.observed_people_tue_2026_12_01_9pm / (occ_anchor * area_share(r.area, 21.0, False))
             for r in areas.itertuples()}

    occ_rows, swipe_rows = [], []
    day_effect = rng.lognormal(0, 0.10, len(cal))                      # some days are just busier
    area_effect = rng.lognormal(0, 0.06, (len(cal), len(areas)))
    for i, r in cal.iterrows():
        if r.closed:
            continue
        hours, lam = expected_building(r.date, r.phase, r.temp_mean_c, r.rain)
        arrivals = rng.poisson(lam * day_effect[i])
        building = np.convolve(arrivals, S)[:len(arrivals)]
        for hh, a, b in zip(hours, arrivals, building):
            swipe_rows.append((r.date, hh, int(a), round(float(b), 1)))
        weekend = r.date.weekday() >= 5
        for j, ar in enumerate(areas.itertuples()):
            share = np.array([area_share(ar.area, hh, weekend) for hh in hours])
            mu = building * share * scale[ar.area] * area_effect[i, j]
            people = np.minimum(rng.poisson(mu), ar.physical_max)
            for hh, p, m in zip(hours, people, mu):
                occ_rows.append((r.date, hh, ar.area, int(p), round(float(m), 2)))

    occ_df = pd.DataFrame(occ_rows, columns=["date", "hour", "area", "people", "expected_people"])
    occ_df = occ_df.merge(cal.drop(columns="closed"), on="date")
    occ_df.insert(0, "timestamp", pd.to_datetime(occ_df.date) + pd.to_timedelta(occ_df.hour, unit="h"))
    occ_df.to_csv(OUT / "occupancy_30min.csv", index=False)
    pd.DataFrame(swipe_rows, columns=["date", "hour", "swipes", "people_in_building"]).to_csv(
        OUT / "swipes_30min.csv", index=False)
    cal.to_csv(OUT / "calendar.csv", index=False)
    weather.to_csv(OUT / "weather_daily.csv", index=False)

    at = occ_df[occ_df.timestamp == ANCHOR].set_index("area")
    print(f"{len(occ_df):,} rows, {occ_df.date.nunique()} open days -> {OUT}")
    print("anchor check (Tue 1 Dec 2026, 9 PM): expected vs observed")
    print(at[["expected_people", "people"]].join(areas.set_index("area").observed_people_tue_2026_12_01_9pm).to_string())
    sw = pd.read_csv(OUT / "swipes_30min.csv")
    print(f"mean swipes/day: {sw.groupby('date').swipes.sum().mean():.0f} (Prince, Fall 2022: ~1,275)")


if __name__ == "__main__":
    main()
