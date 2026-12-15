"""Render the challenge explainer from the released tables and predictions."""

from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from pair_review import shortlist

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 24
NIGHT, PAPER, INK = "#122c31", "#f7f4ed", "#172e31"
MINT, TEAL, GOLD = "#a2ead0", "#086c61", "#f7b76c"
GRAY, RULE = "#465d5b", "#c5d1c9"
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"


@lru_cache(None)
def font(size, style):
    family = {
        "body": "DejaVuSans",
        "bold": "DejaVuSans-Bold",
        "mono": "DejaVuSansMono",
        "serif": "DejaVuSerif",
    }[style]
    return ImageFont.truetype(str(FONTS / f"{family}.ttf"), size)


def label(d, x, y, value, size=34, color=INK, style="body"):
    face = font(size, style)
    bounds = d.textbbox((x, y), value, font=face)
    if bounds[2] > W - 60 or bounds[3] > H - 35:
        raise ValueError(f"Text exceeds the frame: {value}")
    d.text((x, y), value, fill=color, font=face)


def page(section, dark=False):
    im = Image.new("RGB", (W, H), NIGHT if dark else PAPER)
    d = ImageDraw.Draw(im)
    fg, accent, rule = (PAPER, MINT, "#416166") if dark else (INK, TEAL, RULE)
    label(d, 96, 55, "Changeforecast", 31, fg, "bold")
    label(d, 1450, 63, "PRIOR LABS   /   DAY 15", 25, accent, "mono")
    d.line((96, 127, 1824, 127), fill=rule, width=2)
    label(d, 96, 167, section.upper(), 25, accent, "mono")
    return im, d


def note(d, value, dark=False):
    d.line((96, 922, 1824, 922), fill="#416166" if dark else RULE, width=2)
    label(d, 96, 951, value, 29, MINT if dark else GRAY)


def scenes():
    im, d = page("Apply it   /   Code review", True)
    label(d, 90, 241, "Which files change", 99, PAPER, "serif")
    label(d, 90, 373, "together?", 112, PAPER, "serif")
    label(d, 98, 612, "Given one Click file, rank three others likely to", 40, PAPER)
    label(d, 98, 675, "appear in the same commit in the next 30 days.", 40, PAPER)
    for i, word in enumerate(["decorators.py", "types.py", "shell_completion.py"]):
        y = 330 + 104 * i
        d.line((1154, 434, 1250, 434), fill=MINT, width=5)
        d.line((1250, 330, 1250, 538), fill=MINT, width=5)
        d.line((1250, y, 1320, y), fill=MINT, width=5)
        d.ellipse((1311, y - 9, 1329, y + 9), fill=MINT)
        label(d, 1350, y - 20, word, 31, PAPER, "mono")
    label(d, 1018, 462, "core.py", 28, MINT, "mono")
    note(
        d,
        "A historical replay using TabPFN-Rel and the public Git history of Click.",
        True,
    )
    yield im, 6

    im, d = page("The data   /   Git history")
    label(d, 91, 224, "A commit connects files.", 75, INK, "serif")
    for x, name, table, unit in [
        (96, "Files", "files", "eligible source and test paths"),
        (685, "Touches", "touches", "links from a file to a commit"),
        (1274, "Commits", "commits", "changes in the Git history"),
    ]:
        n = len(pd.read_parquet(ROOT / f"data/{table}.parquet"))
        d.rounded_rectangle((x, 402, x + 548, 690), 22, fill="#e1ebe4")
        label(d, x + 28, 428, name, 32, TEAL, "bold")
        label(d, x + 24, 481, str(n), 80, INK, "serif")
        label(d, x + 28, 615, unit, 26, GRAY)
    label(
        d,
        96,
        752,
        "For each file pair, we also record which earlier commits touched both files.",
        37,
    )
    note(d, "All inputs come from the history available on the forecast date.")
    yield im, 7

    im, d = page("The forecast   /   June 29, 2026")
    label(d, 91, 225, "Three suggestions for core.py", 75, INK, "serif")
    label(d, 98, 365, "Recommended partner", 29, GRAY)
    label(d, 1250, 365, "Outcome within 30 days", 29, GRAY)
    for i, r in enumerate(shortlist("src/click/core.py", "2026-06-29").itertuples()):
        y = 442 + i * 119
        d.line((96, y - 18, 1824, y - 18), fill=RULE, width=2)
        label(d, 100, y, str(i + 1), 42, TEAL, "serif")
        label(d, 200, y, r.partner, 42, INK, "mono")
        label(
            d,
            1250,
            y,
            "Shared a commit" if r.later_coedit == "yes" else "No shared commit",
            36,
            TEAL,
            "bold",
        )
    note(
        d, "The model ranked the files on June 29. Later commits supplied the outcomes."
    )
    yield im, 7

    im, d = page("The comparison   /   Four forecast dates")
    label(d, 91, 225, "Past co-edits were the strongest signal.", 63, INK, "serif")
    df = pd.read_csv(ROOT / "results/pair_metrics.csv")
    means = df[df.target == "y"].groupby("model").AP.mean().sort_values(ascending=False)
    names = {
        "shared_count": "Past shared commits",
        "shared": "TabPFN-Rel + shared history",
        "activity": "Individual file activity",
        "gbdt": "Gradient-boosted trees",
        "stock": "Stock TabPFN-Rel",
    }
    label(
        d,
        98,
        353,
        "Mean average precision across 4,820 pair forecasts. Higher is better.",
        34,
        GRAY,
    )
    for i, (name, ap) in enumerate(means.items()):
        y = 460 + 82 * i
        label(d, 98, y, names[name], 33, INK, "bold" if name == "shared" else "body")
        d.rectangle((760, y + 8, 1580, y + 34), fill="#e2e6dd")
        d.rectangle(
            (760, y + 8, 760 + round(820 * ap / 0.2), y + 34),
            fill=TEAL if name == "shared" else "#758780",
        )
        label(d, 1630, y - 2, f"{ap:.3f}", 32, INK, "mono")
    note(
        d,
        "Adding shared history improved the model. A simple count still ranked pairs best overall.",
    )
    yield im, 9

    im, d = page("Improve it   /   Event order", True)
    label(d, 91, 222, "Same final balance. Different audit.", 71, PAPER, "serif")
    label(
        d,
        98,
        345,
        "Each batch starts at zero. An audit flags any balance below zero.",
        35,
        PAPER,
    )
    for idx, (title, balances, accent) in enumerate(
        [
            ("Receive 5, then ship 5", [0, 5, 0], MINT),
            ("Ship 5, then receive 5", [0, -5, 0], GOLD),
        ]
    ):
        x = 98 + idx * 902
        label(d, x, 465, title, 37, accent, "bold")
        points = [(x + 90 + j * 265, 680 - 22 * v) for j, v in enumerate(balances)]
        d.line((x + 44, 680, x + 680, 680), fill="#587174", width=2)
        d.line(points, fill=accent, width=6)
        for (px, py), v in zip(points, balances):
            d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=accent)
            label(d, px - 13, py + 16, str(v).replace("-", "−"), 27, PAPER, "mono")
    note(
        d,
        "The timestamps and quantities match. Only the order of the movements changes.",
        True,
    )
    yield im, 8

    im, d = page("The result   /   Controlled inventory test")
    label(d, 91, 229, "A running balance preserves the order.", 67, INK, "serif")
    df = pd.read_csv(ROOT / "results/order_probe.csv")
    for x, key, name in [
        (96, "stock", "Stock TabPFN-Rel"),
        (982, "running_balance", "With running balances"),
    ]:
        d.rounded_rectangle(
            (x, 405, x + 840, 725), 24, fill="#e1ebe4" if key == "stock" else NIGHT
        )
        fg = INK if key == "stock" else PAPER
        label(d, x + 40, 438, name, 36, fg)
        label(
            d,
            x + 35,
            502,
            f"{roc_auc_score(df.expected, df[key]):.3f}",
            101,
            fg,
            "serif",
        )
        label(
            d,
            x + 42,
            650,
            "AUROC on held-out batches",
            28,
            GRAY if key == "stock" else MINT,
        )
    label(
        d,
        98,
        789,
        "The additional feature distinguished every one of the 32 matched pairs.",
        38,
    )
    note(
        d,
        "This synthetic audit isolates an ordering effect. The Click benchmark measures real co-edits.",
    )
    yield im, 8


def render():
    target = ROOT / "challenge_demo.mp4"
    temporary = target.with_suffix(".building.mp4")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            previous = None
            for im, seconds in scenes():
                frame = im.tobytes()
                for n in range(seconds * FPS):
                    if previous is not None and n < 12:
                        # Slide the incoming page across the previous one.
                        u = (n + 1) / 12
                        edge = round(W * u * u * (3 - 2 * u))
                        transition = previous.copy()
                        transition.paste(im.crop((0, 0, edge, H)), (0, 0))
                        encoder.stdin.write(transition.tobytes())
                    else:
                        encoder.stdin.write(frame)
                previous = im
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    render()
