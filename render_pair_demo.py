"""Render the Apply-track explainer from the saved model outputs."""

import pandas as pd
from pair_review import shortlist
from render_demo import GREEN, GOLD, MUTED, ROOT, scene, write_video


def scenes():
    img, draw, text = scene(
        "Which file should I review next?",
        "A replay of four forecast dates in the Click CLI library.",
    )
    text(64, 265, "You open src/click/core.py.", 40, GREEN, True)
    text(64, 366, "Pick three other files from last year's active paths.", 32)
    text(64, 425, "Will any share a commit with core.py in the next 30 days?", 32)
    text(
        64,
        585,
        "Historical co-edits are a measurable proxy for review relevance.",
        25,
        MUTED,
    )
    yield img, 8

    img, draw, text = scene(
        "Commit membership matters.",
        "Both histories contain four files, two commits and one edit per file.",
    )
    for x, name, commits in [
        (64, "History one", ["Commit 1     A + B", "Commit 2     C + D"]),
        (672, "History two", ["Commit 1     A + C", "Commit 2     B + D"]),
    ]:
        draw.rounded_rectangle((x, 248, x + 530, 499), radius=15, fill="#1b3836")
        text(x + 28, 275, name, 33, GREEN, True)
        for i, line in enumerate(commits):
            text(x + 28, 349 + 59 * i, line, 29)
    text(64, 560, "The stock depth-2 features for A + B were identical.", 27)
    text(
        64,
        610,
        "Linking each pair to its shared commits changed 10 features.",
        27,
        GOLD,
    )
    yield img, 10

    img, draw, text = scene(
        "A real three-file shortlist",
        "June 29 forecast for src/click/core.py, with outcomes added afterward.",
    )
    for i, r in enumerate(shortlist("src/click/core.py", "2026-06-29").itertuples()):
        y = 265 + 94 * i
        text(64, y, f"{i + 1}.  {r.partner}", 32)
        text(
            890,
            y,
            "Co-edited" if r.later_coedit == "yes" else "No co-edit",
            28,
            GREEN if r.later_coedit == "yes" else GOLD,
        )
    text(
        64,
        598,
        "A single example illustrates the output. The next comparison uses all pairs.",
        24,
        MUTED,
    )
    yield img, 9

    data = pd.read_csv(ROOT / "results/pair_metrics.csv")
    agg = (
        data[data.target == "y"]
        .groupby("model")[["AP", "hit_at_3"]]
        .mean()
        .sort_values("AP", ascending=False)
    )
    img, draw, text = scene(
        "Four held-out dates, 4,820 pairs",
        "Each date has equal weight. Higher is better in both columns.",
    )
    titles = {
        "gbdt": "Hand-built GBDT",
        "stock": "Stock TabPFN-Rel",
        "shared": "TabPFN-Rel + shared history",
        "activity": "Individual activity",
        "shared_count": "Historical shared count",
    }
    text(743, 230, "Mean AP", 24, MUTED)
    text(974, 230, "Hit in top 3", 24, MUTED)
    for i, (name, metric) in enumerate(agg.iterrows()):
        y = 292 + i * 60
        text(64, y, titles[name], 28, GREEN if i == 0 else MUTED)
        text(746, y, f"{metric.AP:.3f}", 28)
        text(975, y, f"{metric.hit_at_3:.0%}", 28)
    text(
        64,
        615,
        "Top-3 hits are measured for files that had at least one future co-edit.",
        24,
        MUTED,
    )
    yield img, 12


if __name__ == "__main__":
    write_video(ROOT / "file_pairs.mp4", scenes())
