"""Model 2: busyness forecaster (date + time -> expected people in each area).

Inputs the app knows ahead of time: area, time of day, day of week, academic-calendar phase,
week of term, and the weather forecast. Output: expected people per area, an 80% range,
% of comfortable capacity, and a busyness level. Machine areas also get machines in use.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import xgboost as xgb

import make_synthetic as sim
import thermal

MODELS = thermal.ROOT / "models"
AREAS = ["bikes", "rowers", "turf", "pavilion", "squat_racks", "dumbbells"]
PHASES = list(sim.PHASE_MULT)
NUMERIC = ["hour", "dow", "is_weekend", "term_week", "temp_mean_c", "rain", "precip_mm"]
FEATURES = NUMERIC + [f"area_{a}" for a in AREAS] + [f"phase_{p}" for p in PHASES]
QUANTILES = [0.1, 0.5, 0.9]
LEVELS = [(0.30, "quiet"), (0.60, "moderate"), (0.90, "busy"), (np.inf, "packed")]


def area_config() -> pd.DataFrame:
    return pd.read_csv(thermal.ROOT / "data" / "area_config.csv").set_index("area")


def features(df: pd.DataFrame) -> pd.DataFrame:
    """df needs: area, hour, date, phase, term_week, temp_mean_c, rain, precip_mm."""
    d = pd.to_datetime(df["date"])
    X = pd.DataFrame(index=df.index)
    X["hour"] = df["hour"].astype(float)
    X["dow"] = d.dt.day_of_week
    X["is_weekend"] = (X["dow"] >= 5).astype(int)
    for c in ["term_week", "temp_mean_c", "rain", "precip_mm"]:
        X[c] = df[c].astype(float)
    for a in AREAS:
        X[f"area_{a}"] = (df["area"] == a).astype(int)
    for p in PHASES:
        X[f"phase_{p}"] = (df["phase"] == p).astype(int)
    return X[FEATURES]


def level(people: float, capacity: float) -> str:
    frac = people / capacity
    return next(name for cut, name in LEVELS if frac < cut)


def new_mean_model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(objective="count:poisson", n_estimators=600, max_depth=6, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=0, n_jobs=4)


def new_quantile_model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, random_state=0, n_jobs=4)


class Forecaster:
    def __init__(self):
        self.mean = xgb.XGBRegressor()
        self.mean.load_model(str(MODELS / "forecaster_mean.json"))
        self.q = xgb.XGBRegressor()
        self.q.load_model(str(MODELS / "forecaster_quantiles.json"))
        self.cfg = area_config()

    @staticmethod
    def rows_for(when: datetime, temp_c: float | None = None, rain: int = 0, precip_mm: float = 0.0,
                 areas: list[str] = AREAS) -> pd.DataFrame:
        d = when.date()
        ph = sim.phase_for(d)
        return pd.DataFrame(dict(
            area=areas, date=str(d), hour=when.hour + (when.minute // 30) * 0.5, phase=ph,
            term_week=sim.term_week(d) if ph in ("term", "midterms") else 0,
            temp_mean_c=sim.climatology_temp(d) if temp_c is None else temp_c,
            rain=rain, precip_mm=precip_mm if rain else 0.0))

    def predict_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = features(rows)
        out = rows[["area", "date", "hour", "phase"]].copy()
        out["expected_people"] = self.mean.predict(X)
        q = self.q.predict(X)
        out["low_10"], out["high_90"] = np.maximum(q[:, 0], 0), np.maximum(q[:, 2], 0)
        cap = self.cfg.loc[out.area, "comfortable_capacity"].to_numpy()
        out["pct_capacity"] = 100 * out.expected_people / cap
        out["level"] = [level(p, c) for p, c in zip(out.expected_people, cap)]
        machines = self.cfg.loc[out.area, "machines"].to_numpy()
        out["machines_in_use"] = [f"{min(round(p), int(m))}/{int(m)}" if m == m and a in ("bikes", "rowers") else ""
                                  for p, m, a in zip(out.expected_people, machines, out.area)]
        return out

    def predict(self, when: datetime, **weather) -> pd.DataFrame:
        if not self.is_open(when):
            raise ValueError(f"Dillon is closed at {when:%a %d %b %H:%M} (assumed hours)")
        return self.predict_rows(self.rows_for(when, **weather))

    @staticmethod
    def is_open(when: datetime) -> bool:
        o, c = sim.OPEN_HOURS[when.weekday()]
        return when.date() not in sim.CLOSED and o <= when.hour + when.minute / 60 < c

    def day_curve(self, d: date, areas: list[str] = AREAS, **weather) -> pd.DataFrame:
        o, c = sim.OPEN_HOURS[d.weekday()]
        rows = pd.concat([self.rows_for(datetime(d.year, d.month, d.day) + pd.Timedelta(hours=h), areas=areas, **weather)
                          for h in np.arange(o, c, 0.5)], ignore_index=True)
        return self.predict_rows(rows)

    def best_times(self, d: date, area: str, earliest: float = 7.0, latest: float = 22.0, k: int = 3, **weather):
        curve = self.day_curve(d, [area], **weather)
        curve = curve[(curve.hour >= earliest) & (curve.hour <= latest)]
        return curve.nsmallest(k, "expected_people")


def save_meta(**extra):
    meta = dict(features=FEATURES, areas=AREAS, phases=PHASES, quantiles=QUANTILES,
                levels={name: cut for cut, name in LEVELS}, **extra)
    (MODELS / "forecaster_meta.json").write_text(json.dumps(meta, indent=2, default=str))
