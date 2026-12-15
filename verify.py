"""Audit the published forecasts against the original tables."""

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.metrics import average_precision_score

from prepare import DATA, ROOT, read_edit_lists


def main():
    raw = pd.read_parquet(DATA / "touches.parquet")
    ordered = pd.read_parquet(DATA / "ordered_touches.parquet")
    files = pd.read_parquet(DATA / "files.parquet")
    commits = pd.read_parquet(DATA / "commits.parquet")
    predictions = pd.read_csv(ROOT / "results/predictions.csv", parse_dates=["anchor"])
    metrics = pd.read_csv(ROOT / "results/metrics.csv", parse_dates=["anchor"])
    assert (
        files.file_id.is_unique
        and commits.commit_id.is_unique
        and raw.touch_id.is_unique
    )
    assert (
        raw.file_id.isin(files.file_id).all()
        and raw.commit_id.isin(commits.commit_id).all()
    )
    assert_frame_equal(raw, ordered[raw.columns])
    assert_frame_equal(ordered, read_edit_lists(DATA / "file_edits.jsonl"))
    assert not predictions.duplicated(["anchor", "file_id"]).any()
    assert len(predictions.anchor.unique()) == 4
    for anchor, scores in predictions.groupby("anchor"):
        history = raw.loc[raw["at"] <= anchor]
        eligible = history.loc[
            history["at"] > anchor - pd.Timedelta(days=365), "file_id"
        ]
        future = raw.loc[
            (raw["at"] > anchor) & (raw["at"] <= anchor + pd.Timedelta(days=30))
        ]
        assert set(scores.file_id) == set(eligible)
        assert scores.y.eq(scores.file_id.isin(future.file_id).astype(int)).all()
        chronological = history.sort_values(["file_id", "at", "touch_id"])
        gaps = chronological.groupby("file_id")["at"].diff().dt.total_seconds() / 86400
        expected = gaps.reindex(history.index)
        pd.testing.assert_series_equal(
            expected, ordered.loc[history.index, "gap_days"], check_names=False
        )
        for row in metrics.loc[metrics.anchor == anchor].itertuples():
            assert (
                abs(average_precision_score(scores.y, scores[row.model]) - row.AP)
                < 1e-10
            )
    print(
        f"Verified keys, eligibility, labels, causal edit gaps and AP on {len(predictions)} forecasts."
    )


if __name__ == "__main__":
    main()
