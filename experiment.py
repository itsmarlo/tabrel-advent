"""Run four chronological forecasts and save every held-out probability."""

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
os.environ.setdefault("SKB_DATA_DIRECTORY", str(Path(".cache/skrub").resolve()))
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from tabpfn_rel import (
    PredictiveContext,
    PredictiveQuery,
    PredictiveQuerySpec,
    TabPFNRel,
)

from prepare import DATA, REV, ROOT

OUT = ROOT / "results"
KEY = ["anchor", "file_id"]
DATES = pd.date_range("2026-06-29", periods=4, freq="30D")


def features(events, labels):
    frames = []
    for anchor, rows in labels.groupby("anchor"):
        history = events[events["at"] <= anchor].copy()
        history["age"] = (anchor - history["at"]).dt.total_seconds() / 86400
        grouped = history.groupby("file_id")
        frame = grouped.agg(
            age=("age", "min"),
            lifetime=("age", "max"),
            touches=("age", "size"),
            median_gap=("gap_days", "median"),
            breadth=("changed_paths", "mean"),
        )
        for days in (7, 30, 90, 365):
            recent = history[history.age < days].groupby("file_id")
            frame[f"count_{days}"] = recent.size().reindex(frame.index, fill_value=0)
            frame[f"lines_{days}"] = recent.churn.sum().reindex(
                frame.index, fill_value=0
            )
        frame["is_test"] = frame.index.str.startswith("tests/")
        frames.append(rows.merge(frame, on="file_id", validate="many_to_one"))
    result = pd.concat(frames, ignore_index=True)
    assert len(result) == len(labels)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    events = pd.read_parquet(DATA / "ordered_touches.parquet").merge(
        pd.read_parquet(DATA / "commits.parquet")[["commit_id", "changed_paths"]],
        on="commit_id",
        validate="many_to_one",
    )
    events["churn"] = events.added + events.deleted
    all_rows = []
    for date in DATES:
        for variant in ["stock", "sequence"]:
            print(date, variant, flush=True)
            spec = PredictiveQuerySpec.from_yaml(
                DATA / f"{variant}.yaml", data_dir=DATA
            )
            spec = replace(
                spec,
                task=replace(
                    spec.task,
                    test_timestamp=date,
                    val_timestamp=date - pd.Timedelta(days=60),
                ),
            )
            ctx = PredictiveContext(spec, data_version=REV)
            labels = ctx.compute_test_labels()
            if variant == "stock":
                ids = ctx.task.dataset.pkey_maps["files"]
                train = pd.concat(
                    [ctx.task.get_table(s).df for s in ["train", "val"]]
                ).copy()
                train.file_id = train.file_id.map(dict(zip(ids.values, ids.index)))
                assert train.anchor.max() + pd.Timedelta(days=30) <= date
                train, result = features(events, train), features(events, labels)
                cols = train.columns.difference(KEY + ["y"])
                booster = HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=15,
                    early_stopping=False,
                    random_state=0,
                )
                booster.fit(train[cols], train.y)
                result["gbdt"] = booster.predict_proba(result[cols])[:, 1]
                result["frequency"] = result["count_90"] / (1 + result["count_90"])
                result = result[KEY + ["y", "gbdt", "frequency"]]
            model = TabPFNRel(model="local-2026-08-15").fit(ctx, n_trials=0, seed=0)
            scores = model.predict(
                PredictiveQuery(entities=labels.file_id.tolist(), at_timestamp=date)
            )
            result = result.merge(
                scores.rename(columns={"y_pred": variant}),
                on=KEY,
                validate="one_to_one",
            )
            assert len(result) == len(labels) and result[variant].between(0, 1).all()
        all_rows.append(result)
    predictions = pd.concat(all_rows)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    metrics = []
    for date, rows in predictions.groupby("anchor"):
        for name in ["frequency", "gbdt", "stock", "sequence"]:
            metrics.append(
                dict(
                    anchor=date,
                    model=name,
                    files=len(rows),
                    changed=int(rows.y.sum()),
                    AP=average_precision_score(rows.y, rows[name]),
                    brier=brier_score_loss(rows.y, rows[name])
                    if name != "frequency"
                    else np.nan,
                )
            )
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    run()
