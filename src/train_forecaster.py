"""Train and evaluate Model 2 (busyness forecaster) on the synthetic history.

    uv run python src/train_forecaster.py

Split by time, like a real deployment: train on 1 Sep 2025 - 31 Aug 2026, test on
1 Sep - 1 Dec 2026 (a semester the model has never seen, incl. fall break and Thanksgiving).
After evaluation the final models are refit on all data and saved to models/.
"""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

import forecaster as fc
import thermal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = thermal.ROOT / "data" / "synthetic" / "occupancy_30min.csv"
RESULTS = thermal.ROOT / "results"
SPLIT = "2026-09-01"


def baselines(train: pd.DataFrame, test: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    test = test.copy()
    dow = lambda df: pd.to_datetime(df.date).dt.day_of_week  # noqa: E731
    typical = train.assign(dow=dow(train)).groupby(["area", "dow", "hour"]).people.mean()
    test["dow"] = dow(test)
    test["typical_week"] = typical.reindex(pd.MultiIndex.from_frame(test[["area", "dow", "hour"]])).to_numpy()
    last = full.set_index(["area", "timestamp"]).people
    key = pd.MultiIndex.from_arrays([test.area, test.timestamp - pd.Timedelta(days=7)])
    test["last_week"] = last.reindex(key).to_numpy()
    test["last_week"] = test.last_week.fillna(test.typical_week)
    return test


def best_time_regret(df: pd.DataFrame, col: str) -> float:
    """Avg extra people you meet by going at the slot `col` says is quietest (7 AM-10 PM)."""
    d = df[(df.hour >= 7) & (df.hour <= 22)]
    regrets = []
    for _, g in d.groupby(["date", "area"]):
        pick = g.loc[g[col].idxmin()]
        regrets.append(pick.people - g.people.min())
    return float(np.mean(regrets))


def evaluate(test: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    cap = cfg.loc[test.area, "comfortable_capacity"].to_numpy()
    true_level = [fc.level(p, c) for p, c in zip(test.people, cap)]
    rows = []
    for col, name in [("typical_week", "Typical week (avg by weekday x time)"),
                      ("last_week", "Same time last week"),
                      ("pred", "XGBoost forecaster")]:
        lv = [fc.level(p, c) for p, c in zip(test[col], cap)]
        rows.append(dict(method=name, MAE=np.abs(test[col] - test.people).mean(),
                         RMSE=np.sqrt(((test[col] - test.people) ** 2).mean()),
                         level_accuracy=np.mean([a == b for a, b in zip(lv, true_level)]),
                         best_time_regret=best_time_regret(test, col)))
    rows.append(dict(method="(floor) simulator's hidden expected value",
                     MAE=np.abs(test.expected_people - test.people).mean(),
                     RMSE=np.sqrt(((test.expected_people - test.people) ** 2).mean()),
                     level_accuracy=np.mean([fc.level(p, c) == t for p, c, t in zip(test.expected_people, cap, true_level)]),
                     best_time_regret=best_time_regret(test, "expected_people")))
    return pd.DataFrame(rows)


def plots(test: pd.DataFrame, m: pd.DataFrame):
    RESULTS.mkdir(exist_ok=True)
    # 1) error by method
    fig, ax = plt.subplots(figsize=(7, 3.6))
    mm = m.iloc[:3]
    ax.barh(range(3), mm.MAE, color=["#9aa0a6", "#9aa0a6", "#e8710a"])
    ax.set_yticks(range(3), mm.method, fontsize=8)
    ax.axvline(m.iloc[3].MAE, color="k", ls=":", lw=1)
    ax.text(m.iloc[3].MAE, 2.45, " noise floor", fontsize=7, va="center")
    for i, v in enumerate(mm.MAE):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Mean absolute error, people per area per half hour (Fall 2026 test)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(RESULTS / "forecaster_error.png", dpi=160)

    # 2) two weeks around Thanksgiving, two areas
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    win = test[(test.timestamp >= "2026-11-16") & (test.timestamp < "2026-12-02")]
    for ax, area in zip(axes, ["squat_racks", "pavilion"]):
        g = win[win.area == area].sort_values("timestamp")
        ax.fill_between(g.timestamp, g.low_10, g.high_90, color="#e8710a", alpha=0.2, lw=0, label="80% range")
        ax.plot(g.timestamp, g.pred, color="#e8710a", lw=1.2, label="forecast")
        ax.plot(g.timestamp, g.typical_week, color="#5f6368", lw=0.8, ls="--", label="typical-week baseline")
        ax.scatter(g.timestamp, g.people, s=3, color="k", label="simulated actual")
        ax.set_ylabel(f"{area}\npeople")
        ax.axvspan(pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-30"), color="#4285f4", alpha=0.07)
    axes[0].text(pd.Timestamp("2026-11-25 06:00"), axes[0].get_ylim()[1] * 0.9, "Thanksgiving recess", fontsize=8)
    axes[0].legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "forecaster_thanksgiving.png", dpi=160)


def profile_plot():
    f = fc.Forecaster()
    fig, ax = plt.subplots(figsize=(8, 4))
    from datetime import date
    curve = f.day_curve(date(2026, 12, 3))   # a Thursday in term
    for area, g in curve.groupby("area"):
        ax.plot(g.hour, g.pct_capacity, label=area)
    ax.axhline(60, color="k", lw=0.6, ls=":")
    ax.text(6.1, 61, "busy", fontsize=7)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("% of comfortable capacity")
    ax.set_title("Forecast for Thursday 3 Dec 2026 (synthetic-trained)", fontsize=10)
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS / "forecast_example_day.png", dpi=160)


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    cfg = fc.area_config()
    train, test = df[df.date < SPLIT], df[df.date >= SPLIT]
    print(f"train {len(train):,} rows ({train.date.min()} .. {train.date.max()}), "
          f"test {len(test):,} rows ({test.date.min()} .. {test.date.max()})")

    mean_m, q_m = fc.new_mean_model(), fc.new_quantile_model()
    mean_m.fit(fc.features(train), train.people)
    q_m.fit(fc.features(train), train.people)
    test = baselines(train, test, df)
    test["pred"] = mean_m.predict(fc.features(test))
    q = q_m.predict(fc.features(test))
    test["low_10"], test["high_90"] = q[:, 0], q[:, 2]

    m = evaluate(test, cfg)
    RESULTS.mkdir(exist_ok=True)
    m.to_csv(RESULTS / "forecaster_metrics.csv", index=False)
    print(m.round(3).to_string(index=False))
    cover = ((test.people >= test.low_10.round()) & (test.people <= test.high_90.round())).mean()
    print(f"80% range covers {cover:.0%} of test half-hours")

    by = test.assign(e_model=(test.pred - test.people).abs(), e_typ=(test.typical_week - test.people).abs())
    per_area = by.groupby("area")[["people", "e_model", "e_typ"]].mean().round(2)
    per_phase = by.groupby("phase")[["people", "e_model", "e_typ"]].mean().round(2)
    per_area.to_csv(RESULTS / "forecaster_mae_by_area.csv")
    per_phase.to_csv(RESULTS / "forecaster_mae_by_phase.csv")
    print("\nMAE by area (model vs typical-week):\n", per_area.to_string())
    print("\nMAE by calendar phase:\n", per_phase.to_string())
    test.to_csv(RESULTS / "forecaster_test_predictions.csv", index=False)
    plots(test, m)

    # refit on everything for the app
    fc.MODELS.mkdir(exist_ok=True)
    mean_m, q_m = fc.new_mean_model(), fc.new_quantile_model()
    mean_m.fit(fc.features(df), df.people)
    q_m.fit(fc.features(df), df.people)
    mean_m.save_model(str(fc.MODELS / "forecaster_mean.json"))
    q_m.save_model(str(fc.MODELS / "forecaster_quantiles.json"))
    fc.save_meta(trained_on=f"{df.date.min()} .. {df.date.max()} (synthetic)", test_cover_80=round(float(cover), 3))
    profile_plot()
    imp = pd.Series(mean_m.feature_importances_, fc.FEATURES).sort_values(ascending=False)
    imp.to_csv(RESULTS / "forecaster_feature_importance.csv", header=["importance"])
    print("\ntop features:", imp.head(6).round(3).to_dict())


if __name__ == "__main__":
    main()
