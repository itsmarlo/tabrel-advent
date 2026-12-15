"""Look up a three-file review shortlist from the saved Click backtest."""

import argparse
from pathlib import Path

import pandas as pd

SCORES = Path(__file__).resolve().parent / "results/pair_predictions.csv"


def shortlist(file, date):
    data = pd.read_csv(SCORES)
    matches = data[
        (data.anchor == date) & ((data.file_a == file) | (data.file_b == file))
    ].copy()
    if matches.empty:
        raise ValueError(
            f"No forecast for {file!r} on {date}. Available dates: {', '.join(data.anchor.unique())}"
        )
    matches["partner"] = matches.file_b.where(matches.file_a == file, matches.file_a)
    matches["later_coedit"] = matches.y.map({1: "yes", 0: "no"})
    return matches.sort_values(["shared", "partner"], ascending=[False, True]).head(3)[
        ["partner", "shared", "later_coedit"]
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="src/click/core.py")
    parser.add_argument("--date", default="2026-06-29")
    args = parser.parse_args()
    try:
        print(shortlist(args.file, args.date).to_string(index=False))
    except ValueError as exc:
        parser.error(str(exc))
