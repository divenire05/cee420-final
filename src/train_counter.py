"""Train and evaluate Model 1 (thermal people counter) + the busy/not-busy SVM.

    uv run python src/train_counter.py

Evaluation is leave-one-clip-out: train on four areas, test on the fifth, repeat. Frames
within one clip are near-duplicates, so a random split would leak and flatter the model.

Writes
  data/processed/blob_dataset.csv     one row per warm blob: features + people inside
  data/processed/frame_dataset.csv    one row per labelled frame / crop: frame features + count
  results/counter_loco_predictions.csv, results/counter_metrics.csv, results/counter_loco.png
  models/thermal_counter.json (+ _meta.json)
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import counter
import labels
import thermal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RNG = np.random.default_rng(420)
PROCESSED = thermal.ROOT / "data" / "processed"
RESULTS = thermal.ROOT / "results"
CROPS_PER_FRAME = 30


def build_datasets():
    frames_df = labels.labelled_frames()
    points = labels.build_points()
    blob_rows, frame_rows, crop_rows = [], [], []
    for area_key, g in frames_df.groupby("area", sort=False):
        a = thermal.AREA_BY_KEY[area_key]
        video = thermal.read_frames(a.video)
        valid_full = ~thermal.overlay_mask(a.layout)
        for r in g.itertuples():
            fi = int(r.frame)
            pts = points[(points.area == area_key) & (points.frame == fi)][["x", "y"]].to_numpy()
            heat, lab, bl, X = counter.frame_blobs(video[fi], a.layout)
            y, missed = counter.people_per_blob(lab, bl, pts)
            for b, xrow, yi in zip(bl, X, y):
                blob_rows.append(dict(area=area_key, frame=fi, blob=b["id"], people=yi,
                                      **dict(zip(counter.BLOB_FEATURES, xrow))))
            ff = counter.frame_features(heat, valid_full)
            frame_rows.append(dict(area=area_key, frame=fi, crop=0, people=len(pts), missed=missed,
                                   **dict(zip(counter.FRAME_FEATURES, ff))))
            # random crops: same frame, fewer people -> more varied counts for frame-level models
            H, W = heat.shape
            for c in range(1, CROPS_PER_FRAME + 1):
                cw, ch = int(W * RNG.uniform(0.4, 1.0)), int(H * RNG.uniform(0.4, 1.0))
                x0, y0 = RNG.integers(0, W - cw + 1), RNG.integers(0, H - ch + 1)
                inside = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + cw) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + ch)
                          ).sum() if len(pts) else 0
                ff = counter.frame_features(heat[y0:y0 + ch, x0:x0 + cw], valid_full[y0:y0 + ch, x0:x0 + cw])
                crop_rows.append(dict(area=area_key, frame=fi, crop=c, people=int(inside), missed=np.nan,
                                      **dict(zip(counter.FRAME_FEATURES, ff))))
    blob_df = pd.DataFrame(blob_rows)
    frame_df = pd.DataFrame(frame_rows + crop_rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    blob_df.to_csv(PROCESSED / "blob_dataset.csv", index=False)
    frame_df.to_csv(PROCESSED / "frame_dataset.csv", index=False)
    return blob_df, frame_df


def busy_svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced"))


def loco(blob_df: pd.DataFrame, frame_df: pd.DataFrame) -> pd.DataFrame:
    full = frame_df[frame_df.crop == 0]
    rows = []
    for held in full.area.unique():
        btr = blob_df[blob_df.area != held]
        ftr_full = full[full.area != held]
        ftr_all = frame_df[frame_df.area != held]
        test = full[full.area == held]

        # learned blob model
        m = counter.new_blob_model()
        m.fit(btr[counter.BLOB_FEATURES], btr.people)
        bte = blob_df[blob_df.area == held].copy()
        bte["pred"] = m.predict(bte[counter.BLOB_FEATURES])
        blob_pred = bte.groupby("frame").pred.sum()

        # baseline 0: every blob >= A px is one person (A tuned on the training clips)
        def n_big(df, a):
            return df.assign(big=np.exp(df.log_area) >= a).groupby(["area", "frame"]).big.sum()
        grid = [30, 60, 100, 150, 200, 300, 500, 800]
        truth_tr = ftr_full.set_index(["area", "frame"]).people
        best_a = min(grid, key=lambda a: (n_big(btr, a).reindex(truth_tr.index, fill_value=0) - truth_tr).abs().mean())
        base_pred = n_big(blob_df[blob_df.area == held], best_a).droplevel(0)

        # baseline 1: people proportional to warm area (slope fitted on training frames)
        xw = ftr_full.blob_area_sum.to_numpy()
        k = float((xw * ftr_full.people).sum() / (xw ** 2).sum())
        area_pred = k * test.set_index("frame").blob_area_sum

        # frame-level XGBoost on global features (trained on crops + full frames)
        fm = counter.xgb.XGBRegressor(objective="count:poisson", n_estimators=300, max_depth=3,
                                      learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0)
        fm.fit(ftr_all[counter.FRAME_FEATURES], ftr_all.people)
        frame_pred = pd.Series(fm.predict(test[counter.FRAME_FEATURES]), index=test.frame.to_numpy())

        # busy / not busy SVM (trained on crops + full frames)
        svm = busy_svm().fit(ftr_all[counter.FRAME_FEATURES], (ftr_all.people >= counter.BUSY_AT).astype(int))
        svm_busy = pd.Series(svm.predict(test[counter.FRAME_FEATURES]), index=test.frame.to_numpy())

        for r in test.itertuples():
            rows.append(dict(area=held, frame=r.frame, true=r.people, missed_by_proposals=r.missed,
                             xgb_blob=float(blob_pred.get(r.frame, 0.0)),
                             baseline_blob_count=float(base_pred.get(r.frame, 0)),
                             baseline_warm_area=float(area_pred.get(r.frame, 0.0)),
                             xgb_frame=float(frame_pred.get(r.frame)),
                             svm_busy=int(svm_busy.get(r.frame)), baseline_min_area=best_a))
    return pd.DataFrame(rows)


def metrics(pred: pd.DataFrame) -> pd.DataFrame:
    out = []
    true = pred.true.to_numpy()
    true_busy = true >= counter.BUSY_AT
    for name in ["baseline_blob_count", "baseline_warm_area", "xgb_frame", "xgb_blob"]:
        p = pred[name].to_numpy()
        pr = np.round(p)
        out.append(dict(method=name, MAE=np.abs(p - true).mean(), MAE_rounded=np.abs(pr - true).mean(),
                        exact=(pr == true).mean(), within_1=(np.abs(pr - true) <= 1).mean(),
                        busy_accuracy=((pr >= counter.BUSY_AT) == true_busy).mean()))
    out.append(dict(method="svm_busy", busy_accuracy=(pred.svm_busy.astype(bool) == true_busy).mean()))
    # per-clip MAE of the main model, for the report
    m = pd.DataFrame(out)
    return m


def plot(pred: pd.DataFrame, m: pd.DataFrame):
    RESULTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = {"baseline_blob_count": "Count blobs\n(no learning)", "baseline_warm_area": "Warm area\n(linear)",
             "xgb_frame": "XGBoost on\nwhole frame", "xgb_blob": "XGBoost per blob\n(final)"}
    mm = m.set_index("method").loc[list(names)]
    ax[0].bar(range(4), mm.MAE, color=["#9aa0a6", "#9aa0a6", "#9aa0a6", "#e8710a"])
    ax[0].set_xticks(range(4), names.values(), fontsize=8)
    ax[0].set_ylabel("Mean absolute error (people per frame)")
    ax[0].set_title("Leave-one-area-out error")
    for i, v in enumerate(mm.MAE):
        ax[0].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
    for area, g in pred.groupby("area"):
        ax[1].scatter(g.true + RNG.uniform(-0.12, 0.12, len(g)), g.xgb_blob, label=area, s=22, alpha=0.8)
    lim = max(pred.true.max(), pred.xgb_blob.max()) + 1
    ax[1].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[1].set_xlabel("Hand-counted people in view")
    ax[1].set_ylabel("Predicted (held-out area)")
    ax[1].set_title("XGBoost per blob, each area predicted by a model\nthat never saw it", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "counter_loco.png", dpi=160)


def fit_final(blob_df, frame_df):
    counter.MODELS.mkdir(exist_ok=True)
    m = counter.new_blob_model()
    m.fit(blob_df[counter.BLOB_FEATURES], blob_df.people)
    m.save_model(str(counter.MODELS / "thermal_counter.json"))
    # The busy/not-busy SVM is evaluated in loco() but not shipped: its whole-frame features
    # did not transfer between rooms. "Busy" comes from the count model instead.
    meta = dict(busy_at=counter.BUSY_AT, blob_features=counter.BLOB_FEATURES,
                frame_features=counter.FRAME_FEATURES,
                heat_threshold=counter.blobs.HEAT_THRESHOLD, min_area=counter.blobs.MIN_AREA,
                n_blobs=len(blob_df), n_frames=int((frame_df.crop == 0).sum()),
                trained_on=sorted(blob_df.area.unique()))
    (counter.MODELS / "thermal_counter_meta.json").write_text(json.dumps(meta, indent=2))
    imp = pd.Series(m.feature_importances_, counter.BLOB_FEATURES).sort_values(ascending=False)
    imp.to_csv(RESULTS / "counter_feature_importance.csv", header=["importance"])
    return imp


def main():
    blob_df, frame_df = build_datasets()
    print(f"{len(blob_df)} blobs, {int((frame_df.crop == 0).sum())} labelled frames, "
          f"{int((frame_df.crop > 0).sum())} crops")
    print("blob targets:", blob_df.people.value_counts().sort_index().to_dict())
    pred = loco(blob_df, frame_df)
    RESULTS.mkdir(exist_ok=True)
    pred.to_csv(RESULTS / "counter_loco_predictions.csv", index=False)
    m = metrics(pred)
    m.to_csv(RESULTS / "counter_metrics.csv", index=False)
    print(m.round(3).to_string(index=False))
    print("\nper-area MAE (xgb_blob vs blob-count baseline):")
    print(pred.assign(e=(pred.xgb_blob - pred.true).abs(), b=(pred.baseline_blob_count - pred.true).abs())
          .groupby("area")[["true", "xgb_blob", "e", "b"]].mean().round(2).to_string())
    plot(pred, m)
    imp = fit_final(blob_df, frame_df)
    print("\ntop blob features:", imp.head(6).round(3).to_dict())


if __name__ == "__main__":
    main()
