# Changeforecast

“It’s just a one-file change.” Famous last words before someone asks, “Did you update the other one?”

You know the situation: the diff looks good, you’re ready to commit, and then you remember that this codebase has opinions about which files travel together. A decorator, a related type, a test tucked away somewhere. **Which one are you forgetting?**

Changeforecast gives you a place to start looking. Given a file such as `src/click/core.py`, it uses past commits to suggest three other files worth reviewing alongside it.

Click’s commit history gives us a starting point. Files that changed together before may need to change together again. Changeforecast uses that history to recommend three files to review alongside a given file. We tested the idea by going back to four dates in [Click](https://github.com/pallets/click), the Python library for command-line tools, making predictions from the history available then, and checking the following 30 days.

Adding shared-commit relationships helped TabPFN-Rel make better recommendations. But counting earlier shared commits did even better. That result led to a second question: when the model summarizes a history, which details does it keep? We explored event order with a small inventory experiment where receiving before shipping has a different outcome from shipping before receiving.

The sections below walk through the recommendations, the results, and how the tables and event helper work. This project was built for the [Prior Labs Day 15 challenge](https://platform.priorlabs.ai/advent/day/15), using [TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel). The helper is also available for review in [PR #26](https://github.com/PriorLabs/tabpfn-rel/pull/26).

## Following the commit history

On **June 29, 2026**, using only the history available that day, the model would have suggested these three files for `src/click/core.py`. All three later appeared in a commit with `core.py` within the next 30 days.

| Rank | Recommended file | Co-edited with `core.py` within 30 days? |
| ---: | --- | --- |
| 1 | `src/click/decorators.py` | Yes |
| 2 | `src/click/types.py` | Yes |
| 3 | `src/click/shell_completion.py` | Yes |

### How well did it work?

Across four forecast dates, we made **4,820 file-pair forecasts**. In 129 cases, the two files shared a commit in the following 30 days. We report two measures, giving each date equal weight.

- **Average precision (AP)** measures how well a method ranks all candidate pairs. It rewards placing pairs that later changed together near the top.
- **Top-three hit rate (Hit@3)** is the fraction of files whose shortlist contains at least one correct suggestion. We calculate it among files that shared a future commit with at least one other eligible file.

| Method | Mean AP | Mean Hit@3 |
| --- | ---: | ---: |
| Count earlier shared commits | **0.175** | **81.8%** |
| TabPFN-Rel with shared edits | 0.150 | 76.4% |
| Multiply the two files’ individual edit counts | 0.142 | 80.5% |
| Gradient-boosted decision trees (GBDT) with hand-built features | 0.131 | 60.3% |
| Stock TabPFN-Rel | 0.121 | 51.9% |

Adding shared edits raised mean Hit@3 from **51.9% to 76.4%**. Counting past shared commits performed best overall at **81.8%**. In 81 of the 129 cases where files changed together, they had also done so in the preceding year.

A single commit can affect several outcomes. In September, one commit touched four eligible Python files and accounted for all six pairs that changed together. These results describe historical co-editing in Click. Measuring time saved during code review would require a study with maintainers. [Results by date, commit size and baseline](FILE_PAIRS.md) · [Pair predictions](results/pair_predictions.csv)

### Replay the example

To reproduce this shortlist, run the following command from the repository root with Python and pandas installed. It reads the saved predictions and requires no model download.

```sh
python pair_review.py src/click/core.py --date 2026-06-29
```

The output shows the suggested path (`partner`), its ranking score (`shared`), and whether the two files later changed together (`later_coedit`). That last column is there to check the historical prediction; it would be unknown when making a new forecast.

### From Git history to linked tables

[prepare.py](prepare.py) extracts the edit statistics from a pinned Click revision. A path becomes a file record, a commit becomes a change event, and each file changed by that commit becomes a row in `touches`. The pair experiment then creates the candidate pairs and their shared-commit links in [pair_experiment.py](pair_experiment.py).

### Why a relational model?

Suppose two files each changed ten times. They may have changed together in ten commits or independently in twenty. Both histories give each file an edit count of ten. The file–commit links reveal which history the reviewer is looking at.

| Table | What a row represents | What it tells the model |
| --- | --- | --- |
| `files` | One of 80 Python source or test paths | When the path first appeared in our history and its role |
| `commits` | One of 204 commits touching those paths | When it happened and how many repository paths changed |
| `touches` | One of 716 links between a file and a commit | Which file changed in which commit, with lines added and deleted |
| `pairs` | Two distinct files we could recommend together | The entity the model scores |
| `shared_edits` | One past commit touching both files in a pair | Direct evidence that the two paths previously changed together |

TabPFN-Rel follows links between tables and summarizes the related records into features that TabPFN uses to score each pair. The **stock model** uses the first four tables. The **shared-history model** also uses `shared_edits`, which we derive from the same Git records. To test what that table contributes, we reassigned four files between two commits while keeping their individual edit counts fixed. All 13 stock features for the target pair stayed the same. With the extra table, 10 features changed. [Feature comparison](results/pair_probe.csv)

The dataset covers Click’s first-parent Git history from January 2022 through a fixed revision. At each forecast date, a Python file under `src/click/` or `tests/` is eligible if it changed in the previous 365 days. We score every pair of eligible files, including those with no shared history. Git renames count as a deletion and an addition in this dataset, so an old path can remain eligible for up to a year after its last change. [Source snapshot](https://github.com/pallets/click/tree/656c391b60c93f2cb052967f7e9c66a8d678900d) · [Data attribution](data/CLICK-LICENSE.txt)

### Training and comparison

At each forecast date, the learned models used the same training examples from 12 earlier 30-day windows. Every training outcome was known by the forecast date. We then scored every eligible pair, including pairs that had never shared a commit. A pair counted as a hit only if a later commit touched both files.

Both TabPFN-Rel variants used the same local configuration (depth 2, seed 0). The additional shared-edit table records how many paths each commit changed, so the model can distinguish a two-file edit from a broad refactor. The full report documents the sampling procedure, the features used by the gradient-boosted trees, and how performance varied with commit size. [Detailed protocol](FILE_PAIRS.md#protocol) · [Independent SQL checks](verify_pairs.py)

## When the order changes the outcome

Shared commits tell us which files belong together. We also wanted to understand what happens when the sequence of events matters. To test that on its own, we built a small inventory example where reversing two movements changes the audit result.

Two warehouse batches each start with zero units, receive five units and ship five units. The movements occur at the same two timestamps in opposite order. Both batches finish at zero. An audit flags any batch whose balance fell below zero along the way.

| Batch | First movement | Second movement | Lowest balance | Audit |
| --- | --- | --- | ---: | --- |
| A | Receive 5 | Ship 5 | 0 | Clear |
| B | Ship 5 | Receive 5 | −5 | Flagged |

We tested **32 matched pairs** of batches. For each pair, the stock model received identical features apart from the batch ID. Adding the time between movements did not help because both sequences had the same spacing. Recording the balance after each movement distinguished all 32 pairs.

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

### Back to Click: does edit timing help?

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
