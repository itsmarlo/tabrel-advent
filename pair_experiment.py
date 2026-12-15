"""Chronological Click co-edit forecasts and a counterfactual DFS probe."""

from itertools import combinations

import numpy as np
import pandas as pd
from experiment import DATA, DATES, OUT
from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relarena_core.featurization import build_dfs_features
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from tabpfn_rel import TabPFNRelLocalModel, TABPFN_REL_LOCAL_SPACE

MONTH = pd.Timedelta(days=30)
YEAR = pd.Timedelta(days=365)
SMALL = 5  # total changed paths, including documentation and non-Python paths
MODELS = ["activity", "shared_count", "gbdt", "stock", "shared"]
FEATURES = [
    "activity",
    "shared_count",
    "min_count",
    "max_count",
    "last_shared_days",
    "jaccard",
    "small_shared",
    "weighted_shared",
    "same_role",
]


class PairTask(EntityTask):
    entity_table = "pairs"
    entity_col = "pair_id"
    target_col = "y"
    time_col = "anchor"
    task_type = TaskType.BINARY_CLASSIFICATION
    timedelta = MONTH


def task_at(date):
    dataset = Dataset()
    dataset.val_timestamp, dataset.test_timestamp = date - 2 * MONTH, date
    return PairTask(dataset)


def label_table(rows, training=False):
    cols = ["anchor", "pair_id"] + (["y"] if training else [])
    return Table(
        rows[cols].reset_index(drop=True), {"pair_id": "pairs"}, time_col="anchor"
    )


def pair_id(a, b):
    lo, hi = sorted((a, b))
    return hi * (hi - 1) // 2 + lo


class History:
    def __init__(self, events):
        self.events = events.copy()
        file_dates = (
            events.groupby("file")["at"].min().sort_index().sort_values(kind="stable")
        )
        self.names = file_dates.index.tolist()
        self.events["file_id"] = self.events.file.map(
            {s: i for i, s in enumerate(self.names)}
        )
        self.files = pd.DataFrame(
            {
                "file_id": range(len(file_dates)),
                "first_seen": file_dates.to_numpy(),
                "role": [
                    "test" if s.startswith("tests/") else "source" for s in self.names
                ],
            }
        )
        self.pairs = pd.DataFrame(
            [
                (pair_id(a, b), a, b, file_dates.iloc[b])
                for b in range(len(file_dates))
                for a in range(b)
            ],
            columns=["pair_id", "left_id", "right_id", "first_seen"],
        )
        witnesses = []
        for commit, rows in self.events.groupby("commit_id"):
            row = rows.iloc[0]
            for a, b in combinations(sorted(set(rows.file_id)), 2):
                witnesses.append((pair_id(a, b), commit, row["at"], row.changed_paths))
        self.witness = pd.DataFrame(
            witnesses, columns=["pair_id", "commit_id", "at", "breadth"]
        )
        self.witness["weight"] = 1 / (self.witness.breadth - 1)

    def database(self, date, enriched):
        e = self.events[self.events["at"] <= date]
        c = e[["commit_id", "at", "changed_paths"]].drop_duplicates()
        t = e[["file_id", "commit_id", "at", "added", "deleted"]].reset_index(drop=True)
        tables = {
            "files": Table(
                self.files[self.files.first_seen <= date].copy(),
                {},
                "file_id",
                "first_seen",
            ),
            "pairs": Table(
                self.pairs[self.pairs.first_seen <= date].copy(),
                {"left_id": "files", "right_id": "files"},
                "pair_id",
                "first_seen",
            ),
            "commits": Table(c.copy(), {}, "commit_id", "at"),
            "touches": Table(
                t.assign(touch_id=t.index),
                {"file_id": "files", "commit_id": "commits"},
                "touch_id",
                "at",
            ),
        }
        if enriched:
            w = self.witness[self.witness["at"] <= date].reset_index(drop=True)
            tables["shared_edits"] = Table(
                w.assign(edge_id=w.index),
                {"pair_id": "pairs", "commit_id": "commits"},
                "edge_id",
                "at",
            )
        return Database(tables)

    def cohort(self, date):
        active = self.events[
            self.events["at"].between(date - YEAR, date, inclusive="right")
        ].file_id.value_counts()
        history = self.witness[
            self.witness["at"].between(date - YEAR, date, inclusive="right")
        ]
        future = self.witness[
            self.witness["at"].between(date, date + MONTH, inclusive="right")
        ]
        pairs = self.pairs[
            self.pairs.left_id.isin(active.index)
            & self.pairs.right_id.isin(active.index)
        ].copy()
        pairs["anchor"] = date
        counts = history.groupby("pair_id")
        left, right = pairs.left_id.map(active), pairs.right_id.map(active)
        pairs["activity"] = left * right
        pairs["shared_count"] = pairs.pair_id.map(counts.size()).fillna(0)
        pairs["min_count"], pairs["max_count"] = (
            np.minimum(left, right),
            np.maximum(left, right),
        )
        pairs["jaccard"] = pairs.shared_count / (left + right - pairs.shared_count)
        pairs["last_shared_days"] = (
            date - pairs.pair_id.map(counts["at"].max())
        ).dt.total_seconds() / 86400
        pairs["small_shared"] = pairs.pair_id.map(
            history[history.breadth <= SMALL].pair_id.value_counts()
        ).fillna(0)
        pairs["weighted_shared"] = pairs.pair_id.map(counts.weight.sum()).fillna(0)
        pairs["file_a"], pairs["file_b"] = (
            pairs.left_id.map(dict(enumerate(self.names))),
            pairs.right_id.map(dict(enumerate(self.names))),
        )
        pairs["same_role"] = pairs.file_a.str.startswith(
            "tests/"
        ) == pairs.file_b.str.startswith("tests/")
        for name, subset in [
            ("y", future),
            ("small", future[future.breadth <= SMALL]),
            ("broad", future[future.breadth > SMALL]),
        ]:
            pairs[name] = pairs.pair_id.isin(subset.pair_id).astype(int)
        return pairs


def probe():
    # Both commits happen at one timestamp. Only the membership links change.
    date = pd.Timestamp("2025-01-02")
    row = pd.DataFrame({"pair_id": [0], "anchor": [date]})  # files A and B
    frames = {False: [], True: []}
    for groups in [("AB", "CD"), ("AC", "BD")]:
        e = pd.DataFrame(
            [
                (f, c, date - MONTH, 2, 1, 1)
                for c, files in enumerate(groups)
                for f in files
            ],
            columns=["file", "commit_id", "at", "changed_paths", "added", "deleted"],
        )
        history = History(e)
        for enriched in frames:
            frame, _ = build_dfs_features(
                task_at(date),
                history.database(date, enriched),
                label_table(row),
                depth=2,
                max_depth=TabPFNRelLocalModel.MAX_DEPTH,
                keep_anchor_columns=True,
            )
            frames[enriched].append(frame)
    reports = []
    for enriched, (a, b) in frames.items():
        assert list(a.columns) == list(b.columns)
        different = [str(c) for c in a if not a[c].equals(b[c])]
        reports.append(
            {
                "schema": "shared" if enriched else "stock",
                "columns": len(a.columns),
                "changed_columns": len(different),
                "differences": " | ".join(different),
            }
        )
    return pd.DataFrame(reports)


def assess(predictions):
    metrics = []
    for date, rows in predictions.groupby("anchor"):
        for target in ["y", "small", "broad"]:
            directed = pd.concat(
                [
                    rows.rename(columns={"file_a": "query", "file_b": "partner"}),
                    rows.rename(columns={"file_b": "query", "file_a": "partner"}),
                ]
            )
            relevant = directed.groupby("query")[target].sum()
            for model in MODELS:
                # A path-name tiebreaker is fixed across all methods.
                ranked = directed.sort_values(
                    [model, "partner"], ascending=[False, True]
                )
                k = ranked.groupby("query").head(3).groupby("query")[target].sum()
                metrics.append(
                    dict(
                        anchor=date,
                        target=target,
                        model=model,
                        candidates=len(rows),
                        positives=rows[target].sum(),
                        queries=(relevant > 0).sum(),
                        AP=average_precision_score(rows[target], rows[model])
                        if relevant.sum()
                        else np.nan,
                        hit_at_3=(k[relevant > 0] > 0).mean(),
                    )
                )
    return pd.DataFrame(metrics)


def run():
    OUT.mkdir(exist_ok=True)
    tested = probe()
    tested.to_csv(OUT / "pair_probe.csv", index=False)
    print(tested.to_string(index=False), flush=True)
    events = pd.read_parquet(DATA / "touches.parquet").merge(
        pd.read_parquet(DATA / "commits.parquet")[["commit_id", "changed_paths"]],
        on="commit_id",
        validate="many_to_one",
    )
    history = History(events.rename(columns={"file_id": "file"}))
    results = []
    for date in DATES:
        prior = []
        for n in range(12, 0, -1):
            month = history.cohort(date - n * MONTH)
            prior.append(
                month.sample(
                    min(128, len(month)),
                    random_state=int((date - n * MONTH).strftime("%Y%m%d")),
                )
            )
        train = pd.concat(prior, ignore_index=True)
        test = history.cohort(date).reset_index(drop=True)
        print(
            date,
            "train/test",
            len(train),
            len(test),
            "training positives",
            train.y.sum(),
            flush=True,
        )
        assert (
            train.anchor.max() + MONTH <= date and not test.pair_id.duplicated().any()
        )
        gbdt = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=0
        )
        test["gbdt"] = gbdt.fit(train[FEATURES], train.y).predict_proba(test[FEATURES])[
            :, 1
        ]
        for enriched in [False, True]:
            arm = "shared" if enriched else "stock"
            db, task = history.database(date, enriched), task_at(date)
            model = TabPFNRelLocalModel(TABPFN_REL_LOCAL_SPACE.default_overrides)
            model.fit(task, db, label_table(train, True), None, seed=0)
            test[arm] = model.predict(task, db, label_table(test))
            assert test[arm].between(0, 1).all()
            print(arm, average_precision_score(test.y, test[arm]), flush=True)
        results.append(
            test[["anchor", "file_a", "file_b", "y", "small", "broad"] + MODELS]
        )
    predictions = pd.concat(results, ignore_index=True)
    predictions.to_csv(OUT / "pair_predictions.csv", index=False)
    assess(predictions).to_csv(OUT / "pair_metrics.csv", index=False)


if __name__ == "__main__":
    run()
