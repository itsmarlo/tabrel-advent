# Changeforecast

**Apply it — Which file should I review next?** Given a Click source or test file, recommend three other files likely to share a commit with it in the next 30 days. Across 4,820 pair forecasts, linking pairs to their shared commits raised mean average precision from 0.121 to 0.150. The GBDT scored 0.131 and the strongest baseline, historical co-edit count, scored 0.175. [File-pair results and replay](FILE_PAIRS.md)

**Improve it — Which distinctions survive aggregation?** The sequence experiments below test edit intervals and ordered inventory movements. [Controlled test](#a-controlled-test-of-what-gets-lost) · [Upstream pull request](https://github.com/PriorLabs/tabpfn-rel/pull/26)

## File activity forecast


Which Python files in Click will change in the next 30 days? A maintainer planning a review might start with files that are about to see more work. This experiment replays four dates in Click’s history and gives each model the same list of eligible files to rank.

[Inspect every forecast](results/predictions.csv) · [See the task SQL](data/stock.yaml)

**Result.** Across 194 held-out file forecasts, adding edit gaps moved mean average precision from 0.619 to 0.625. Ranking by recent touch count scored 0.567 and the hand-built GBDT scored 0.546. Which approach worked best depended on the month.

## Why a relational model?

A commit can touch several files. One file can appear in many commits. An edit to a file in a 30-path refactor has a different context from an isolated edit. A flat file inventory loses that distinction. Duplicating commit rows to join everything by hand also makes it easy to count the same commit several times.

| Table | Rows | What one row records |
| --- | ---: | --- |
| Files | 80 | A source or test path, its role and its first observed touch |
| Commits | 204 | A first-parent commit, its UTC commit time and how many paths it changed across the whole repository |
| Touches | 716 | A file–commit pair with the number of lines added and deleted |

The dataset contains numeric Git diff statistics for Python paths under `src/click/` and `tests/` from January 2022 through the pinned revision. For a merge we take the diff against the first parent. A path is eligible if it appeared in the preceding 365 days. Its label is 1 if it appears in the next 30 days. Moves are recorded as deletion and addition, so a recently deleted path can stay on the candidate list until it ages out. Paths created after the cutoff cannot enter that forecast. [Click source snapshot](https://github.com/pallets/click/tree/656c391b60c93f2cb052967f7e9c66a8d678900d) · [Data attribution](data/CLICK-LICENSE.txt)

## Improve it — timestamped lists of records

On May 16, 2026, two commits touched `src/click/core.py` about six minutes apart. On July 10, its previous edit was about nine days earlier. Both observations add one to a touch count. The time between edits distinguishes a burst from a return to a file.

A JSON export can put a file’s entire edit history in one cell. With that layout the database schema has no child rows to join to commits, and a single timestamp on the parent cannot tell the harness which edits were available on a forecast date. We built a reusable input adapter for lists of timestamped records. Each child inherits the parent key, retains its own timestamp and commit link, and gains the elapsed time since the preceding event for that parent. The harness can then filter individual events at the cutoff and aggregate their numeric fields.

The included JSONL is a nested **re-encoding of the same Git history**. Each of its 80 records contains a file path and an edit list. The code below converts those lists into all 716 linked events. Each dictionary needs a globally unique event ID and a timestamp. The adapter accepts selected scalar payload fields, sorts by time, breaks ties by ID, and leaves the first gap missing. An empty list produces zero child rows. [Nested data](data/file_edits.jsonl) · [Reusable adapter](event_lists.py)

```python
import json
from pathlib import Path

import pandas as pd
from event_lists import event_table

lines = Path("data/file_edits.jsonl").read_text().splitlines()
files = pd.DataFrame(json.loads(line) for line in lines)
touches = event_table(files, entity="file_id", records="edits",
                      event_id="touch_id", timestamp="at",
                      fields=["commit_id", "added", "deleted"])
```

**What the comparison measures.** Both arms give TabPFN-Rel the same linked events, local v3 recipe and fixed seed. The sequence arm adds only `gap_days`. The nesting itself is lossless, so the AP difference below measures the effect of exposing edit intervals. We verified that the JSONL adapter reproduces every row, value and dtype used in the measured sequence arm. The adapter runs during data preparation and works with the released harness. [Rebuild the tables](prepare.py) · [Verify the conversion and forecasts](verify.py)

The experiment uses the published `tabpfn-rel[local]==0.0.7` package. Prior Labs maintains the upstream repository, and the project author has a fork. [Prior Labs upstream](https://github.com/PriorLabs/tabpfn-rel) · [Project author’s fork](https://github.com/itsmarlo/tabpfn-rel)

## A controlled test of what gets lost

Two warehouse batches start at zero. One receives five units before shipping five. The other ships five before receiving five. Both finish at zero, with the same four movements at the same timestamps: `[0, +5, −5, 0]` and `[0, −5, +5, 0]`. Only the second batch goes below zero. Can the model anticipate which batch the next inventory audit flags?

We generated matched pairs with varying lot sizes, randomized which batch ID gets which sequence, and held out a later cohort of **32 pairs (64 batches)**. All movements finish before the forecast. Each batch’s audit is recorded 12 hours afterward. We fit the same local TabPFN-Rel recipe three times and inspected the actual feature columns passed to the predictor. For the pair comparison we excluded only the batch ID. The model itself received its usual inputs.

| Inputs | Pairs with identical non-ID features | Held-out AUROC |
| --- | ---: | ---: |
| Stock movements and timestamps | 32 / 32 | 0.500 |
| Add elapsed time between events | 32 / 32 | 0.500 |
| Add elapsed time and running units | 0 / 32 | 1.000 |

The stock representation discarded **which signed movement came first** in every held-out pair. Elapsed time alone cannot distinguish the paths because the events have identical spacing. Passing `running_total_of="units"` to the adapter stores the cumulative units after each movement. An ordinary minimum over that column now captures an overdraft. Every value is calculated from movements observed through that event.

This is a deterministic synthetic diagnostic. A hand-written rule checking whether the minimum balance falls below zero also solves it exactly. The result isolates a representation gap in the tested depth-2 `local-2026-08-15` recipe. Its 1.000 AUROC applies to this constructed task; the separate Click experiment measures performance on real data.

Run `.venv/bin/python order_probe.py` to regenerate the tables, fit all three variants and export the per-batch scores. [Experiment](order_probe.py) · [Paired predictions and feature checks](results/order_probe.csv)

## Click evaluation

We refit at four dates spaced 30 days apart. Each run uses RelBench’s chronological train and validation rows for fitting, with completed label windows and zero tuning trials. TabPFN-Rel builds features as of each prediction time. The baseline uses the same training rows, candidate files and outcome horizon.

- **Touch count** ranks files by edits in the preceding 90 days. The saved score is a monotonic transform for ranking.
- **Hand-built GBDT** uses scikit-learn histogram gradient boosting with 100 iterations and at most 15 leaves per tree. Inputs include file role, recency, age, lifetime touch count, median edit gap, average commit breadth and touch counts and line churn over 7, 30, 90 and 365 days.
- **Stock and sequence TabPFN-Rel** use the dated `local-2026-08-15` recipe with default depth 2. File paths and commit hashes serve as keys. The SQL computes labels separately from the input features.

Average precision rewards ranking the files that actually change near the top. Each date gets equal weight, even though eligibility and the fraction of files that change vary. The metrics CSV also includes the Brier score for each probabilistic model.

## Results by forecast date

| Forecast date (2026) | Changed / eligible | 90-day count | GBDT | Stock TabPFN-Rel | With edit gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| June 29 | 21 / 33 | 0.860 | 0.888 | 0.883 | **0.891** |
| July 29 | 7 / 49 | **0.511** | 0.444 | 0.426 | 0.451 |
| August 28 | 15 / 50 | 0.414 | **0.659** | 0.528 | 0.513 |
| September 27 | 4 / 62 | 0.483 | 0.193 | 0.638 | **0.644** |
| **Mean AP** | | **0.567** | **0.546** | **0.619** | **0.625** |

On September 27, only four eligible files went on to change. The sequence model put two of them first and second, `src/click/core.py` and `tests/test_options.py`. That sparse window accounts for much of its overall lead over the GBDT. Removing September puts the GBDT ahead of the sequence model on mean AP across the other three dates.

August shows the opposite failure mode. The GBDT placed six changing files in its first six positions. It ranked `tests/test_basic.py` sixth while the sequence model put it seventeenth. In July, a maintainer would have done best with just the recent edit count. [Per-file predictions](results/predictions.csv)

The gap feature helped on three dates and hurt in August. Mean Brier scores were 0.1507 with gaps, 0.1510 for stock and 0.2107 for the GBDT (lower is better). The adapter’s average gain over stock is small. One library, four dates and many repeated file paths give little evidence about how it would perform elsewhere. The outcome measures repository activity. Whether prioritizing these files actually saves maintainer time remains an open question. [Full metrics](results/metrics.csv)

## Reproduce

The compact Parquet tables are included. From the project root, with Python 3.12 and uv installed, run the following. Local inference needs the TabPFN v3 classifier checkpoint. On a fresh machine, follow the package’s model-access flow on first use. The reported run used a cached checkpoint on CPU.

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python experiment.py
.venv/bin/python verify.py
```

To reconstruct the tables from the original history, run these two commands before the experiment. The extractor reads the pinned commit directly.

```sh
git clone https://github.com/pallets/click.git /tmp/click-history
.venv/bin/python prepare.py /tmp/click-history
```
