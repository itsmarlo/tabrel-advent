"""Measure whether a released TabPFN-Rel recipe distinguishes reversed ledger events."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from event_lists import event_table
from experiment import PredictiveContext, PredictiveQuery, TabPFNRel, ROOT
from tabpfn_rel import model as upstream

SEED = 421
TEST = pd.Timestamp("2025-01-15")


def make_tables():
    rng = np.random.default_rng(SEED)
    batches, moves, audits, pairs = [], [], [], []
    for day in pd.date_range("2025-01-01", TEST + pd.Timedelta(days=1), freq="D"):
        for pair in range(32):
            quantity = int(rng.integers(1, 21))
            pair_id = f"{day.date()}/{pair}"
            for sign in rng.permutation([-1, 1]):
                bid = len(batches)
                start = day - pd.Timedelta(hours=2)
                batches.append((bid, start, quantity))
                path = [0, sign * quantity, -sign * quantity, 0]
                for step, units in enumerate(path):
                    moves.append(
                        (len(moves), bid, start + pd.Timedelta(minutes=step), units)
                    )
                flag = int(np.min(np.cumsum(path)) < 0)
                audits.append((len(audits), bid, day + pd.Timedelta(hours=12), flag))
                pairs.append((bid, pair_id, flag))
    return (
        pd.DataFrame(batches, columns=["batch_id", "start", "lot_size"]),
        pd.DataFrame(moves, columns=["move_id", "batch_id", "at", "units"]),
        pd.DataFrame(audits, columns=["audit_id", "batch_id", "at", "flag"]),
        pd.DataFrame(pairs, columns=["batch_id", "pair", "expected"]),
    )


def evaluate(directory):
    batches, moves, audits, pairs = make_tables()
    schema = {
        "batches": {"pkey": "batch_id", "time_col": "start"},
        "moves": {
            "pkey": "move_id",
            "time_col": "at",
            "fkeys": {"batch_id": "batches"},
        },
        "audits": {
            "pkey": "audit_id",
            "time_col": "at",
            "fkeys": {"batch_id": "batches"},
        },
    }
    (directory / "db.yaml").write_text(yaml.safe_dump(schema))
    task = dict(
        database="db.yaml",
        entity_table="batches",
        entity_col="batch_id",
        time_col="anchor",
        target_col="y",
        task_type="binary_classification",
        timedelta="1 day",
        val_timestamp="2025-01-12",
        test_timestamp=str(TEST.date()),
        query="""SELECT t.timestamp AS anchor, a.batch_id, a.flag AS y
                         FROM timestamp_df t JOIN audits a ON a.at > t.timestamp
                         AND a.at <= t.timestamp + INTERVAL '1 day'""",
    )
    (directory / "task.yaml").write_text(yaml.safe_dump(task))
    batches.to_parquet(directory / "batches.parquet", index=False)
    audits.to_parquet(directory / "audits.parquet", index=False)
    result = pairs[
        pairs.batch_id.isin(
            batches.loc[
                batches.start.dt.date == (TEST - pd.Timedelta(days=1)).date(),
                "batch_id",
            ]
        )
    ].copy()
    parents = pd.DataFrame(
        [
            {
                "batch_id": key,
                "events": group.drop(columns="batch_id").to_dict("records"),
            }
            for key, group in moves.groupby("batch_id")
        ]
    )
    encoded = event_table(
        parents,
        entity="batch_id",
        records="events",
        event_id="move_id",
        timestamp="at",
        fields=["units"],
        running_total_of="units",
    )
    pd.testing.assert_frame_equal(encoded[moves.columns], moves)
    for arm, extras in [
        ("stock", []),
        ("gap_only", ["gap_days"]),
        ("running_balance", ["gap_days", "running_total"]),
    ]:
        table = encoded[[*moves.columns, *extras]]
        table.to_parquet(directory / "moves.parquet", index=False)
        ctx = PredictiveContext.from_yaml(
            directory / "task.yaml", data_dir=directory, data_version=f"ledger-{arm}"
        )
        labels = ctx.compute_test_labels()
        assert set(labels.batch_id) == set(result.batch_id)
        checked = result.merge(labels, on="batch_id", validate="one_to_one")
        assert checked.expected.eq(checked.y).all()
        fit = TabPFNRel(model="local-2026-08-15").fit(ctx, n_trials=0, seed=0)
        captured = []
        predict = upstream.predict_tfm

        def observe(estimator, frame):
            captured.append(frame.reindex(columns=estimator.feature_cols).copy())
            return predict(estimator, frame)

        with patch.object(upstream, "predict_tfm", observe):
            scores = fit.predict(
                PredictiveQuery(entities=result.batch_id.tolist(), at_timestamp=TEST)
            )
        assert (
            len(captured) == 1 and scores.batch_id.tolist() == result.batch_id.tolist()
        )
        frame = captured[0].reset_index(drop=True)
        # Score the intact frame above. Ignore only the arbitrary entity identifier
        # when testing whether the observed histories have distinct features.
        observed = frame.drop(columns=["batch_id"])
        identical = {}
        for pair, indices in (
            result.reset_index(drop=True).groupby("pair").groups.items()
        ):
            first, second = indices
            identical[pair] = observed.iloc[first].equals(observed.iloc[second])
        result[f"{arm}_same_non_id_features"] = result.pair.map(identical)
        result[arm] = scores.y_pred.to_numpy()
        print(
            arm,
            "feature columns",
            frame.shape[1],
            "pairs identical",
            sum(identical.values()),
            "AUROC",
            roc_auc_score(result.expected, result[arm]),
            flush=True,
        )
    assert result.groupby("pair").expected.sum().eq(1).all()
    return result


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        result = evaluate(Path(work))
    result.to_csv(ROOT / "results/order_probe.csv", index=False)
