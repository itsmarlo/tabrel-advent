# Changeforecast

You’re reviewing `src/click/core.py`. If you have time to open three other files, which ones would you choose? Changeforecast uses the Git history of [Click](https://github.com/pallets/click), a Python library for building command-line tools, to recommend files likely to change in the **same commit** over the next 30 days.

This is our entry for the Prior Labs TabPFN-Rel challenge. For **Apply it**, we replay that review decision on four historical dates. For **Improve it**, we test what the model loses when it summarizes a sequence of events, and contribute a helper that preserves edit intervals and running totals. [Challenge](https://platform.priorlabs.ai/advent/day/15) · [TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel) · [Upstream contribution](https://github.com/PriorLabs/tabpfn-rel/pull/26)

## Apply it — replay a review

On **June 29, 2026**, the model recommended these partners for `src/click/core.py`. The ranking used only information available on that date.

| Rank | Recommended file | Shared a commit with core.py in the next 30 days? |
| ---: | --- | --- |
| 1 | `src/click/decorators.py` | Yes |
| 2 | `src/click/types.py` | Yes |
| 3 | `src/click/shell_completion.py` | Yes |

Try the example from the repository root with Python and pandas installed. It reads the saved scores, so you can explore the results before downloading model weights.

```sh
python pair_review.py src/click/core.py --date 2026-06-29
```

### Why a relational model?

Imagine two files that each changed ten times last year. They might have changed together in all ten commits, or in twenty separate commits. A spreadsheet with one edit count per file would look identical in both cases. The commit memberships tell the reviewer something those counts leave out.

| Table | What a row represents | What it tells the model |
| --- | --- | --- |
| `files` | One of 80 Python source or test paths | When the path first appeared in our history and its role |
| `commits` | One of 204 commits touching those paths | When it happened and how many repository paths changed |
| `touches` | One of 716 links between a file and a commit | Which file changed in which commit, with lines added and deleted |
| `pairs` | Two distinct files we could recommend together | The entity the model scores |
| `shared_edits` | One past commit touching both files in a pair | Direct evidence that the two paths previously changed together |

TabPFN-Rel follows links between tables, summarizes the related rows into features, and passes those features to TabPFN to score each pair. The **stock** experiment uses the first four tables. The **shared-history** experiment adds the fifth, derived from the same Git records. In a controlled four-file example, rearranging commit membership left all 13 stock features for the target pair identical. With shared edits represented directly, 10 features changed. [Controlled comparison](results/pair_probe.csv)

We use first-parent Git history from January 2022 through a pinned Click revision. Eligible paths are Python files under `src/click/` or `tests/` touched during the previous 365 days. Every pair of eligible files is scored, including pairs with no previous shared commit. Renames count as deletion and addition, so an old path can remain eligible until it ages out. [Source snapshot](https://github.com/pallets/click/tree/656c391b60c93f2cb052967f7e9c66a8d678900d) · [Data attribution](data/CLICK-LICENSE.txt)

### How well did the shortlist work?

Across four dates, **129 of 4,820 pair forecasts** resulted in a shared commit. We evaluated two questions. **Average precision (AP)** rewards a model for placing actual co-edits near the top of the overall pair ranking. **Hit@3** asks whether a file’s three suggestions included at least one actual partner, among files that had a partner in that window. Both columns give each date equal weight.

| Method | Mean AP | Mean Hit@3 |
| --- | ---: | ---: |
| Count earlier shared commits | **0.175** | **81.8%** |
| TabPFN-Rel with shared edits | 0.150 | 76.4% |
| Multiply the two files’ individual edit counts | 0.142 | 80.5% |
| Gradient-boosted decision trees (GBDT) with hand-built features | 0.131 | 60.3% |
| Stock TabPFN-Rel | 0.121 | 51.9% |

Adding shared edits improved both measures over stock TabPFN-Rel. The strongest baseline was also the simplest: count earlier shared commits. Of the 129 positive pair forecasts, 81 had shared a commit in the preceding year. Large commits also influence this benchmark. In September, one commit touched four eligible Python files and accounted for all six positive pairs. These outcomes measure co-editing in one library; reviewer time savings remain unmeasured. [Results by date, commit size and baseline](FILE_PAIRS.md) · [Every pair prediction](results/pair_predictions.csv)

## Improve it — make the order of events visible

Consider two warehouse batches starting with zero units. Their timestamps, quantities and final balances are identical. The next audit flags any batch whose balance fell below zero.

| Batch | First movement | Second movement | Lowest balance | Audit |
| --- | --- | --- | ---: | --- |
| A | Receive 5 | Ship 5 | 0 | Clear |
| B | Ship 5 | Receive 5 | −5 | Flagged |

We built a controlled test with **32 matched pairs** like these. Stock TabPFN-Rel gave the two members of every pair identical input features apart from the batch ID. Adding time gaps alone still left every pair indistinguishable because the spacing was the same. Adding the running balance separated all 32 pairs. Held-out AUROC, which measures how well the scores rank flagged batches above clear ones, moved from **0.500** (chance) to **1.000** (perfect ranking). A rule that checks the minimum balance also solves this constructed task exactly. The experiment identifies a specific loss of information in the tested depth-2 recipe. [Diagnostic code](order_probe.py) · [Paired predictions](results/order_probe.csv)

### How the helper works on real records

A JSON export may put a file’s entire edit history into one list. The `event_table` helper turns each dictionary into one timestamped child row, keeps the parent file and commit keys, and adds `gap_days` since the previous edit of that file. For signed quantities such as inventory movements, passing `running_total_of="units"` also records the balance after each event. Each value uses only the history through that event.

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

The example reconstructs all 716 Click edit rows from 80 nested lists. The first edit for each file has an unknown gap. Each event needs a globally unique ID and timestamp; IDs break ties between simultaneous events. [Nested data](data/file_edits.jsonl) · [Local helper](event_lists.py) · [Prior Labs PR #26](https://github.com/PriorLabs/tabpfn-rel/pull/26)

### Does timing help on Click?

We also asked a separate question about **individual files**: will this file change at all in the next 30 days? This comparison holds the linked events and model settings fixed and adds just the elapsed time between edits. Across **194 file forecasts**, mean AP was **0.625 with edit gaps**, **0.619 for stock TabPFN-Rel**, **0.567 for recent edit count**, and **0.546 for the GBDT**. The gaps helped on three of four dates. The GBDT won in August, ranking six changing files in its first six positions. In July, the recent edit count won. The four dates offer limited evidence about other repositories. [Per-date metrics](results/metrics.csv) · [File predictions](results/predictions.csv) · [Task SQL](data/stock.yaml)

## Reproduce the experiments

The input tables and held-out predictions are included. For a full rerun, use Python 3.12 and uv. Local inference needs access to the TabPFN v3 classifier checkpoint; the reported runs used a cached checkpoint on CPU. The experiments use published `tabpfn-rel[local]==0.0.7` with the dated `local-2026-08-15` recipe and the helper in this repository. [Pinned dependencies](requirements.txt)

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
