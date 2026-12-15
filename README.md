# Changeforecast

[Watch the 40-second walkthrough](challenge_demo.mp4) — silent, with on-screen explanations of the data, recommendations and event-order experiment.

Changeforecast uses the Git history of Click, a Python library for building command-line tools, to answer a code review question. **Given one file, which three others are most likely to change alongside it?** We count two files as changing together when they appear in the same commit within 30 days of a forecast. [Click repository](https://github.com/pallets/click)

The project addresses two tracks of the Prior Labs TabPFN-Rel challenge. In **Apply it**, we evaluate file recommendations at four historical forecast dates. In **Improve it**, we examine how summarizing records can hide the order of events and test a helper that preserves the time between events and the running total after each one. [Challenge](https://platform.priorlabs.ai/advent/day/15) · [TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel) · [Upstream contribution](https://github.com/PriorLabs/tabpfn-rel/pull/26)

## What this repository tests

The experiments ask three related questions. Each has a different prediction target, so their scores should be read separately.

| Experiment | Question | Main finding |
| --- | --- | --- |
| File-pair recommendations | Which other files will share a commit with this file in the next 30 days? | Adding shared-commit history improves TabPFN-Rel, but counting past shared commits performs best overall. |
| Individual-file activity | Will this file change in the next 30 days? | Adding time between edits gives a small improvement over stock TabPFN-Rel. |
| Inventory order diagnostic | Did a sequence of movements ever take a balance below zero? | A running balance preserves an order-dependent signal that the tested aggregate features lose. |

**Start with the saved review example below.** You can inspect the recommendations and CSV results without downloading a model. Reproducing model training requires the environment and checkpoint described in [Reproduce the experiments](#reproduce-the-experiments).

[Recommendations](#apply-it--recommending-related-files) · [Event order](#improve-it--preserving-event-order) · [Data files](#where-the-data-and-results-live) · [Run the experiments](#reproduce-the-experiments)

## Apply it — recommending related files

In a replay of **June 29, 2026**, we asked the model to rank related files for `src/click/core.py` using the history available that day. Each of its three recommendations later appeared in a commit with `core.py`.

| Rank | Recommended file | Co-edited with `core.py` within 30 days? |
| ---: | --- | --- |
| 1 | `src/click/decorators.py` | Yes |
| 2 | `src/click/types.py` | Yes |
| 3 | `src/click/shell_completion.py` | Yes |

To reproduce this shortlist, run the following command from the repository root with Python and pandas installed. It reads the saved predictions and requires no model download.

```sh
python pair_review.py src/click/core.py --date 2026-06-29
```

The output includes `partner` (the suggested file), `shared` (the shared-history model’s score), and `later_coedit` (the outcome observed afterward). The last column lets you check this historical replay; it would be unknown when making a new forecast. The score ranks candidate partners and does not measure review effort or defect risk.

### How a forecast is built

1. **Choose a date.** The evaluation uses June 29, July 29, August 28 and September 27, 2026.
2. **Build the candidate list.** Include Python files edited in the preceding 365 days and form every distinct, unordered pair. A+B and B+A are one example.
3. **Use the available history.** Build model inputs from commits at or before the forecast date. Fit on earlier examples whose 30-day outcomes are already complete.
4. **Score and recommend.** Estimate which pairs will share a future commit, then show the three highest-scoring partners for a requested file.
5. **Check the next 30 days.** A pair receives label `y=1` if at least one commit touches both files. Edits to the two files in separate commits give `y=0`.

For example, a commit touching both `core.py` and `types.py` within 30 days after June 29 makes that pair positive. The later commit supplies the evaluation label; its edits are excluded from the June 29 inputs. [Full evaluation protocol](FILE_PAIRS.md#protocol)

### Why a relational model?

Two files can each have ten edits whether they changed together in ten commits or separately in twenty. Individual edit counts give the reviewer the same evidence in both cases. Linking each edit to a commit reveals how often the files changed together.

| Table | What a row represents | What it tells the model |
| --- | --- | --- |
| `files` | One of 80 Python source or test paths | When the path first appeared in our history and its role |
| `commits` | One of 204 commits touching those paths | When it happened and how many repository paths changed |
| `touches` | One of 716 links between a file and a commit | Which file changed in which commit, with lines added and deleted |
| `pairs` | Two distinct files we could recommend together | The entity the model scores |
| `shared_edits` | One past commit touching both files in a pair | Direct evidence that the two paths previously changed together |

TabPFN-Rel follows links between tables and summarizes the related records into features that TabPFN uses to score each pair. The **stock model** uses the first four tables. The **shared-history model** also uses `shared_edits`, which we derive from the same Git records. To test what that table contributes, we reassigned four files between two commits while keeping their individual edit counts fixed. All 13 stock features for the target pair stayed the same. With the extra table, 10 features changed. [Feature comparison](results/pair_probe.csv)

The dataset covers Click’s first-parent Git history from January 2022 through a fixed revision. At each forecast date, a Python file under `src/click/` or `tests/` is eligible if it changed in the previous 365 days. We score every pair of eligible files, including those with no shared history. Git renames count as a deletion and an addition in this dataset, so an old path can remain eligible for up to a year after its last change. [Source snapshot](https://github.com/pallets/click/tree/656c391b60c93f2cb052967f7e9c66a8d678900d) · [Data attribution](data/CLICK-LICENSE.txt)

### Recommendation quality

Across four forecast dates, we scored **4,820 file pairs**. In 129 cases, the two files shared a commit in the following 30 days. We report two measures, giving each date equal weight.

- **Average precision (AP)** measures how well a method ranks all candidate pairs. It rewards placing pairs that later changed together near the top.
- **Hit@3** measures the usefulness of the three-file shortlist. Among files that later changed with at least one other eligible file, it is the fraction whose shortlist contained a correct suggestion.

| Method | Mean AP | Mean Hit@3 |
| --- | ---: | ---: |
| Count earlier shared commits | **0.175** | **81.8%** |
| TabPFN-Rel with shared edits | 0.150 | 76.4% |
| Multiply the two files’ individual edit counts | 0.142 | 80.5% |
| Gradient-boosted decision trees (GBDT) with hand-built features | 0.131 | 60.3% |
| Stock TabPFN-Rel | 0.121 | 51.9% |

Adding shared edits raised mean Hit@3 from **51.9% to 76.4%**. Counting past shared commits performed best overall at **81.8%**. In 81 of the 129 cases where files changed together, they had also done so in the preceding year.

A single commit can affect several outcomes. In September, one commit touched four eligible Python files and accounted for all six pairs that changed together. These results describe historical co-editing in Click. Measuring time saved during code review would require a study with maintainers. [Results by date, commit size and baseline](FILE_PAIRS.md) · [Pair predictions](results/pair_predictions.csv)

## Improve it — preserving event order

Two warehouse batches each start with zero units, receive five units and ship five units. The movements occur at the same two timestamps in opposite order. Both batches finish at zero. An audit flags any batch whose balance fell below zero along the way.

| Batch | First movement | Second movement | Lowest balance | Audit |
| --- | --- | --- | ---: | --- |
| A | Receive 5 | Ship 5 | 0 | Clear |
| B | Ship 5 | Receive 5 | −5 | Flagged |

We tested **32 matched pairs** of batches. For each pair, the stock model received identical features apart from the batch ID. Adding elapsed time between movements preserved the ambiguity because the timestamps already matched. Recording the balance after each movement distinguished all 32 pairs.

We measured how often the model ranked a flagged batch above a clear one using the area under the receiver operating characteristic curve (AUROC). The score rose from **0.500** (chance) to **1.000** (perfect ranking). A rule that checks the lowest balance also solves this synthetic task exactly. The experiment shows where the tested depth-2 configuration loses information about event order. [Experiment](order_probe.py) · [Paired predictions](results/order_probe.csv)

### Converting nested records into events

In the Click JSON export, each file has a list of edits. The `event_table` helper creates one row per edit and keeps the identifiers that link it to its file and commit. The `gap_days` column records the time since the file’s previous edit. For quantities that can increase or decrease, such as inventory, the optional `running_total_of="units"` argument also records the balance after each movement. Both calculations use only events observed up to that row.

```python
import json
from pathlib import Path

import pandas as pd
from event_lists import event_table

lines = Path("data/file_edits.jsonl").read_text().splitlines()
files = pd.DataFrame(json.loads(line) for line in lines)
touches = event_table(
    files, entity="file_id", records="edits", event_id="touch_id",
    timestamp="at", fields=["commit_id", "added", "deleted"],
)
```

This example reconstructs 716 edit rows from 80 file histories. Each event needs a timestamp and a globally unique ID. The helper sorts by timestamp and uses the ID to break ties. The gap for a file’s first observed edit is missing because the data contains no earlier edit for comparison. [Nested data](data/file_edits.jsonl) · [Helper implementation](event_lists.py) · [Prior Labs PR #26](https://github.com/PriorLabs/tabpfn-rel/pull/26)

### File activity in Click

To test edit timing on real data, we forecast whether **an individual file** would change in the next 30 days. Both TabPFN-Rel variants used the same events and model settings. The only additional input was the time between consecutive edits.

Across 194 forecasts, mean AP reached **0.625 with edit intervals**, compared with **0.619 for stock TabPFN-Rel**, **0.567 for recent edit count** and **0.546 for the GBDT**. The intervals improved AP on three of four dates. Recent edit count ranked files best in July. In August, all six of the GBDT’s highest-ranked files went on to change. Four forecast dates in one repository provide limited evidence about performance elsewhere. [Per-date metrics](results/metrics.csv) · [File predictions](results/predictions.csv) · [Task SQL](data/stock.yaml)

## Where the data and results live

All paths below are relative to the repository root. The included Click data contains file paths, commit identifiers, timestamps and edit statistics. The original source checkout is only needed if you want to rebuild that data.

| Input file | Rows | Contents |
| --- | ---: | --- |
| [data/files.parquet](data/files.parquet) | 80 | File path (`file_id`), first observed edit and source/test role |
| [data/commits.parquet](data/commits.parquet) | 204 | Commit identifier, timestamp and number of changed paths |
| [data/touches.parquet](data/touches.parquet) | 716 | One file–commit edit, including lines added and deleted |
| [data/ordered_touches.parquet](data/ordered_touches.parquet) | 716 | The same edits with `gap_days` since that file’s previous edit |
| [data/file_edits.jsonl](data/file_edits.jsonl) | 80 | The same history nested as one edit list per file; input to the event helper |

`touches.file_id` links to `files.file_id`; `touches.commit_id` links to `commits.commit_id`. The pair experiment builds its `pairs` and `shared_edits` tables in memory from these files. They are not separate Parquet files in `data/`.

Parquet stores typed tables in a binary format. Read one with pandas:

```python
import pandas as pd

edits = pd.read_parquet("data/ordered_touches.parquet")
print(edits.head())
```

The YAML files in [data/](data/) define the individual-file experiment: `stock_db.yaml` and `sequence_db.yaml` describe table keys and timestamps; `stock.yaml` and `sequence.yaml` define the prediction task and label SQL.

| Saved output | What to inspect |
| --- | --- |
| [results/pair_predictions.csv](results/pair_predictions.csv) | Each file pair, forecast date, observed label and scores from all methods |
| [results/pair_metrics.csv](results/pair_metrics.csv) | Pair-ranking metrics by date, method and outcome category |
| [results/pair_probe.csv](results/pair_probe.csv) | Feature differences in the controlled shared-commit example |
| [results/predictions.csv](results/predictions.csv) | Individual-file forecasts and observed labels |
| [results/metrics.csv](results/metrics.csv) | Individual-file model scores by date |
| [results/order_probe.csv](results/order_probe.csv) | Synthetic inventory predictions and paired feature checks |

A forecast date is called `anchor` in the output tables. A file or pair can appear at several anchors, so 4,820 pair forecasts are not 4,820 distinct pairs. For the pair experiment, `stock` and `shared` identify the two TabPFN-Rel variants; `gbdt`, `shared_count` and `activity` identify the comparison methods.

## Reproduce the experiments

The repository includes the input tables and predictions for all four evaluation dates. To refit the models, use Python 3.12, uv and the TabPFN v3 classifier checkpoint. We ran inference on CPU with a cached checkpoint, the published `tabpfn-rel[local]==0.0.7` package and its `local-2026-08-15` configuration. [Pinned dependencies](requirements.txt)

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

| To do this | Run from the repository root |
| --- | --- |
| Fit the file-pair models and baselines | `.venv/bin/python pair_experiment.py` |
| Verify the pair forecasts and metrics against Git records | `.venv/bin/python verify_pairs.py` |
| Run the inventory order diagnostic | `.venv/bin/python order_probe.py` |
| Fit and verify the individual-file experiment | `.venv/bin/python experiment.py` then `.venv/bin/python verify.py` |

To rebuild the included dataset from Git, clone Click and pass the checkout to the extractor. The script reads the pinned commit directly.

```sh
git clone https://github.com/pallets/click.git /tmp/click-history
.venv/bin/python prepare.py /tmp/click-history
```

To regenerate the silent, 40-second submission video from the saved tables and results:

```sh
.venv/bin/python render_challenge_video.py
```
