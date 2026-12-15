"""Recompute the Click pair cohorts, labels and two baselines with SQL joins."""

import duckdb
import pandas as pd
from pandas.testing import assert_frame_equal

from pair_experiment import DATA, DATES, OUT, SMALL, assess


def main():
    con = duckdb.connect()
    con.register("touch", pd.read_parquet(DATA / "touches.parquet"))
    con.register("commits", pd.read_parquet(DATA / "commits.parquet"))
    saved = pd.read_csv(OUT / "pair_predictions.csv", parse_dates=["anchor"])
    for date in DATES:
        gold = con.execute(
            """
          WITH bounds AS (SELECT CAST(? AS TIMESTAMP) AS t),
          activity AS (
            SELECT file_id, count(*) AS n FROM touch, bounds
            WHERE touch.at > t - INTERVAL '365 days' AND touch.at <= t GROUP BY file_id
          ), joint AS (
            SELECT l.file_id AS a, r.file_id AS b, l.at AS edit_at, c.changed_paths
            FROM touch l JOIN touch r ON l.commit_id=r.commit_id AND l.file_id<r.file_id
            JOIN commits c ON c.commit_id=l.commit_id
          )
          SELECT a.file_id AS a,b.file_id AS b,a.n*b.n AS activity,
            count(j.edit_at) FILTER(WHERE j.edit_at<=t) AS shared_count,
            max(CASE WHEN j.edit_at>t THEN 1 ELSE 0 END) AS y,
            max(CASE WHEN j.edit_at>t AND j.changed_paths<=? THEN 1 ELSE 0 END) AS small,
            max(CASE WHEN j.edit_at>t AND j.changed_paths>? THEN 1 ELSE 0 END) AS broad
          FROM activity a JOIN activity b ON a.file_id<b.file_id CROSS JOIN bounds
          LEFT JOIN joint j ON a.file_id=j.a AND b.file_id=j.b
            AND j.edit_at>t-INTERVAL '365 days' AND j.edit_at<=t+INTERVAL '30 days'
          GROUP BY ALL ORDER BY a,b
          """,
            [date, SMALL, SMALL],
        ).df()
        rows = saved[saved.anchor == date].copy()
        ordered = rows[["file_a", "file_b"]].apply(
            lambda pair: sorted(pair), axis=1, result_type="expand"
        )
        rows[["a", "b"]] = ordered.to_numpy()
        observed = rows.sort_values(["a", "b"])[gold.columns].reset_index(drop=True)
        assert_frame_equal(observed, gold, check_dtype=False)
    assert_frame_equal(
        assess(saved),
        pd.read_csv(OUT / "pair_metrics.csv", parse_dates=["anchor"]),
        check_dtype=False,
    )
    print(
        f"Verified {len(saved):,} candidate pairs, future labels, baselines and saved metrics."
    )


if __name__ == "__main__":
    main()
