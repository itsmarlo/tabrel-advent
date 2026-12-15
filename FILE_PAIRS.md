# Apply it — which file should I review alongside this one?

A maintainer reviewing a change to Click has time to inspect three related files. We replay four dates in the project's public Git history, rank partner files using only information available at each cutoff, and check which recommendations share a commit with the query file in the next 30 days. This is a retrospective proxy for review relevance. A change to documentation, a mechanical refactor and a behavioral fix can all produce a co-edit.

The shared-history model beat stock TabPFN-Rel and the hand-built GBDT on mean average precision. The strongest overall baseline simply counted earlier shared commits.

## Try a review

From the repository root, use the saved predictions with the existing Python environment.

```sh
.venv/bin/python pair_review.py src/click/core.py --date 2026-06-29
```

The command shows the three highest-ranked partners from the shared-history model, the scores it gave them at the cutoff, and the outcome observed afterward. The outcome column is shown only during retrospective evaluation. [Per-pair scores](results/pair_predictions.csv)

## Results

Four test dates produced 4,820 pair forecasts. Of these, 129 pairs shared at least one future commit. The same file pair can appear at multiple cutoffs.

| Model | Mean AP | Mean Hit@3 |
| --- | ---: | ---: |
| Historical shared count | 0.175 | 81.8% |
| TabPFN-Rel + shared history | 0.150 | 76.4% |
| Individual edit counts | 0.142 | 80.5% |
| Hand-built GBDT | 0.131 | 60.3% |
| Stock TabPFN-Rel | 0.121 | 51.9% |

| Forecast date | Co-edited / eligible | Stock AP | Shared-history AP | GBDT AP | Shared-count AP | Activity AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-06-29 | 59 / 528 | 0.364 | 0.316 | 0.102 | 0.263 | 0.277 |
| 2026-07-29 | 9 / 1176 | 0.021 | 0.053 | 0.025 | 0.079 | 0.048 |
| 2026-08-28 | 55 / 1225 | 0.079 | 0.130 | 0.094 | 0.139 | 0.155 |
| 2026-09-27 | 6 / 1891 | 0.018 | 0.100 | 0.301 | 0.218 | 0.089 |

The June replay for `src/click/core.py` suggested `decorators.py`, `types.py` and `shell_completion.py`. All three shared a commit with the query file in the next 30 days. Across all dates, the augmented model improved AP over stock on three dates and beat the GBDT on three. Counting earlier shared commits was a hard baseline: 81 of the 129 positive pair-windows had already appeared together during the previous year, including all six September positives. That explains why the rule has a useful signal. It does not isolate a cause for any individual model error.

### How much depends on broad commits?

| Outcome | Dates with positives | Positive pair-windows | Stock AP | Shared-history AP | GBDT AP | Shared-count AP | Activity AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small commits | 2 / 4 | 16 | 0.026 | 0.041 | 0.019 | 0.092 | 0.035 |
| Broad commits | 3 / 4 | 115 | 0.153 | 0.184 | 0.164 | 0.196 | 0.173 |

Only June contains positive examples of both sizes. All nine July positives came from small commits. All 55 August positives came from broad commits. In September a single seven-path commit touched four eligible Python files and accounted for all six positive pairs. These are correlated outcomes, and size and forecast date are confounded. A result on one repository and four dates cannot establish savings in a live review workflow.

[All ranking metrics](results/pair_metrics.csv) · [Per-pair scores and labels](results/pair_predictions.csv)

## Task and inputs

Each example is an unordered pair of distinct Python paths. Both paths must have appeared under `src/click/` or `tests/` during the preceding 365 days. Every eligible pair is scored, including pairs that have never occurred together. The target is 1 if at least one future commit touches both paths in the same commit. Two edits in separate commits are a negative. Git timestamps are UTC. Moves follow the parent experiment's path-based identity rules. [Data and attribution](README.md#why-a-relational-model)

The stock schema adds a **pairs** table to the existing **files**, **commits** and **touches** tables. Each pair references its two files. The augmented schema also includes **shared_edits**. Each row says that one commit touched both members of a pair and records the number of paths in that commit and its inverse weight, 1 / (changed paths − 1). The weight discounts bulk edits. These rows come solely from observed events.

## Protocol

- Each test date gets a separate fit. Both TabPFN-Rel arms use the local v3 recipe and default DFS depth 2 with seed 0. A cutoff-specific database excludes future commits. DFS applies each training example's own cutoff. Pair creation is dated when the later of its two files is first observed.
- Training uses the preceding 12 non-overlapping 30-day windows. We sample up to 128 eligible pairs uniformly per training date with a deterministic date-based seed to keep CPU inference practical. All learned models use the same pairs. Every training outcome is complete by the test cutoff. The heuristics and GBDT features use the previous 365 days; the relational arms can aggregate the observed database back to 2022.
- The **activity** baseline multiplies the individual files' edit counts. **Shared count** ranks by how often both appeared in one commit. The **GBDT** uses counts, Jaccard overlap, recency, inverse-breadth-weighted shared edits, small-commit co-edits and whether both files are tests or both are library code. It uses 100 histogram boosting iterations, at most 15 leaves and no tuning.
- **Average precision (AP)** measures global pair ranking within a forecast date. **Hit@3** measures the fraction of query files with an actual co-edited partner for which at least one recommendation is correct. Every qualifying query file gets equal weight per date. Ties are broken by partner path. Queries without any actual partner are excluded from Hit@3 and their pairs still count in AP.
- To test sensitivity to bulk edits, score the same frozen rankings against two additional outcomes. A small commit touches at most five paths across the whole repository. A broad commit touches more than five. A pair can qualify for both outcomes. A date with zero positives has undefined AP and Hit@3 for that outcome. These are size categories; Git diff statistics alone cannot tell whether a commit was a refactor.

## Can the stock representation see that two files shared a commit?

We made two tiny histories with four files, equal-size commits, identical file activity and identical timestamps. In the first history the two commits touch A+B and C+D. In the second they touch A+C and B+D. The target pair is A+B in both worlds and retains the same key. At the same forecast time we compared the actual depth-2 DFS feature vectors, without prior target labels in either world.

All 13 stock columns matched exactly. In the augmented schema, 10 of 25 columns changed, including the shared-edit count. This demonstrates a limitation of that schema and depth on the constructed example. It does not establish a general limitation across DFS depths. [Feature differences](results/pair_probe.csv)

## Reproduce

```sh
.venv/bin/python pair_experiment.py
.venv/bin/python verify_pairs.py
```

The first command rebuilds both schemas and fits eight local TabPFN-Rel models and four gradient boosters. The second audits all candidate pairs, outcomes and heuristic scores with independent SQL joins against the released Git tables.

## Related work

Zimmermann and colleagues used version histories to recommend related changes in ROSE (ICSE 2004). Our experiment asks how a relational foundation-model harness represents shared commits and evaluates a monthly forecast of co-editing in Click. ROSE's published review metrics use a different task protocol. [Mining Version Histories to Guide Software Changes](https://ieeexplore.ieee.org/abstract/document/1317478)
