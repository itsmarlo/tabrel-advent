"""Rebuild the linked tables from Click's pinned first-parent history."""

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import yaml

REV = "656c391b60c93f2cb052967f7e9c66a8d678900d"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def add_sequence_features(events, *, entity, timestamp, event_id):
    """Add elapsed days between adjacent events; use a stable key to order ties."""
    if (
        events[event_id].duplicated().any()
        or events[[entity, timestamp, event_id]].isna().any().any()
    ):
        raise ValueError("Events require unique IDs and complete keys and timestamps")
    ordered = events.sort_values([entity, timestamp, event_id])
    ordered["gap_days"] = (
        ordered.groupby(entity)[timestamp].diff().dt.total_seconds() / 86400
    )
    return (
        ordered.set_index(event_id)
        .loc[events[event_id]]
        .reset_index()[[*events.columns, "gap_days"]]
    )


def main(repo):
    log = subprocess.check_output(
        [
            "git",
            "-C",
            repo,
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--no-renames",
            "--numstat",
            "--format=%x1e%H %ct",
            REV,
        ],
        text=True,
    )
    commits, touches = [], []
    for block in log.split("\x1e")[1:]:
        header, *lines = block.splitlines()
        sha, stamp = header.split()
        at = pd.Timestamp(int(stamp), unit="s")
        if at < pd.Timestamp("2022-01-01"):
            continue
        paths = [line.split("\t") for line in lines if line.count("\t") == 2]
        edits = [
            (int(a), int(d), p)
            for a, d, p in paths
            if a.isdigit()
            and p.startswith(("src/click/", "tests/"))
            and p.endswith(".py")
        ]
        if edits:
            commits.append((sha, at, len(paths)))
        for added, deleted, path in edits:
            touches.append((len(touches), path, sha, at, added, deleted))
    DATA.mkdir(exist_ok=True)
    events = pd.DataFrame(
        touches, columns=["touch_id", "file_id", "commit_id", "at", "added", "deleted"]
    )
    files = events.groupby("file_id")["at"].min().rename("first_seen").reset_index()
    files["role"] = files.file_id.str.startswith("tests/").map(
        {True: "test", False: "library"}
    )
    commits = pd.DataFrame(commits, columns=["commit_id", "at", "changed_paths"])
    for name, table in [
        ("commits", commits),
        ("files", files),
        ("touches", events),
        (
            "ordered_touches",
            add_sequence_features(
                events, entity="file_id", timestamp="at", event_id="touch_id"
            ),
        ),
    ]:
        table.to_parquet(DATA / f"{name}.parquet", index=False)
    for ordered in [False, True]:
        name = "ordered_touches" if ordered else "touches"
        schema = {
            "files": {"pkey": "file_id", "time_col": "first_seen"},
            "commits": {"pkey": "commit_id", "time_col": "at"},
            name: {
                "pkey": "touch_id",
                "time_col": "at",
                "fkeys": {"file_id": "files", "commit_id": "commits"},
            },
        }
        variant = "sequence" if ordered else "stock"
        (DATA / f"{variant}_db.yaml").write_text(yaml.safe_dump(schema))
        query = f"""SELECT t.timestamp AS anchor, e.file_id,
          MAX(CASE WHEN e.at > t.timestamp THEN 1 ELSE 0 END) AS y
          FROM timestamp_df t JOIN {name} e
          ON e.at > t.timestamp - INTERVAL '365 days'
          AND e.at <= t.timestamp + INTERVAL '30 days'
          GROUP BY t.timestamp, e.file_id
          HAVING MIN(e.at) <= t.timestamp"""
        task = dict(
            database=f"{variant}_db.yaml",
            entity_table="files",
            entity_col="file_id",
            time_col="anchor",
            target_col="y",
            task_type="binary_classification",
            timedelta="30 days",
            val_timestamp="2026-04-30",
            test_timestamp="2026-06-29",
            query=query,
        )
        sql = task.pop("query")
        (DATA / f"{variant}.yaml").write_text(
            yaml.safe_dump(task, sort_keys=False)
            + "query: |\n"
            + "\n".join("  " + line.strip() for line in sql.splitlines())
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("click_checkout")
    main(parser.parse_args().click_checkout)
