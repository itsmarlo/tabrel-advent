"""Render a captioned MP4 directly from the released tables and predictions."""

import subprocess

import imageio_ffmpeg
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from prepare import DATA, ROOT

WIDTH, HEIGHT = 1280, 720
INK, MUTED, GREEN, GOLD = "#edf3ef", "#a9bcb7", "#61e0b0", "#ffc278"
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"


def scene(title, subtitle):
    img = Image.new("RGB", (WIDTH, HEIGHT), "#102323")
    draw = ImageDraw.Draw(img)

    def label(x, y, text, size=28, color=INK, bold=False):
        font = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text(
            (x, y), text, font=ImageFont.truetype(str(FONT / font), size), fill=color
        )

    label(64, 42, "CHANGEFORECAST  /  CLICK", 21, GREEN, True)
    label(64, 95, title, 48, bold=True)
    label(64, 172, subtitle, 26, MUTED)
    return img, draw, label


def panels():
    events = pd.read_parquet(DATA / "touches.parquet")
    metrics = pd.read_csv(ROOT / "results/metrics.csv")
    image, draw, label = scene(
        "Which file changes next?",
        "A 30-day forecast for maintainers of the Click CLI library.",
    )
    label(64, 270, "June 29, 2026", 42, GREEN, True)
    label(64, 356, "33 recently edited Python files were eligible.", 33)
    label(64, 416, "Which ones should a maintainer revisit first?", 33)
    label(64, 570, "A change means a recorded edit, including a deletion.", 26, MUTED)
    yield image, 8

    image, draw, label = scene(
        "A commit can touch many files.",
        "The same file can appear in dozens of commits.",
    )
    for x, name, count, detail in [
        (64, "Files", events.file_id.nunique(), "source or test"),
        (462, "Touches", len(events), "lines added / deleted"),
        (860, "Commits", events.commit_id.nunique(), "changed path count"),
    ]:
        draw.rounded_rectangle((x, 270, x + 350, 484), radius=15, fill="#1b3836")
        label(x + 24, 296, name, 31, GREEN, True)
        label(x + 24, 348, str(count), 52, INK, True)
        label(x + 24, 426, detail, 23, MUTED)
    label(64, 558, "The touch table links each file to the commit that changed it.", 29)
    yield image, 9

    image, draw, label = scene(
        "From an edit list to timed events.",
        "Each JSON record becomes a child row linked to its file and commit.",
    )
    label(64, 259, "src/click/core.py", 30, GREEN, True)
    times = events.loc[events.file_id.eq("src/click/core.py"), "at"].sort_values()
    times = times[times.between("2026-07-01", "2026-07-26")]
    lo, hi = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-26")
    axis = lambda stamp: 90 + int(1070 * (stamp - lo) / (hi - lo))
    draw.line((90, 394, 1160, 394), fill=MUTED, width=3)
    for i, stamp in enumerate(times):
        x = axis(stamp)
        draw.ellipse((x - 8, 386, x + 8, 402), fill=GOLD)
        label(x - 25, 421 if i % 2 == 0 else 340, stamp.strftime("%b %d"), 23)
    label(64, 525, "Five edits. Two arrive about a day and a half apart.", 29)
    label(
        64,
        582,
        "Each row stores days since the previous edit. The first gap stays missing.",
        25,
        MUTED,
    )
    yield image, 10

    image, draw, label = scene(
        "Replay four forecast dates.",
        "At each date, train on completed windows and rank eligible files.",
    )
    for i, (date, sub) in enumerate(metrics.groupby("anchor", sort=True)):
        row = sub.iloc[0]
        x = 70 + i * 303
        label(x, 310, pd.Timestamp(date).strftime("%b %d"), 36, GREEN, True)
        label(x, 395, f"{row.changed} / {row.files}", 38)
        label(x, 460, "files changed", 22, MUTED)
    label(
        64,
        578,
        "Each outcome covers the following 30 days. The windows do not overlap.",
        25,
    )
    yield image, 9

    image, draw, label = scene(
        "What won?",
        "Mean average precision across the four dates. Higher ranks changes earlier.",
    )
    means = metrics.groupby("model").AP.mean().sort_values(ascending=False)
    names = {
        "stock": "Stock TabPFN-Rel",
        "sequence": "TabPFN-Rel + edit gaps",
        "gbdt": "Hand-built GBDT",
        "frequency": "90-day touch count",
    }
    for i, (name, ap) in enumerate(means.items()):
        y = 266 + 80 * i
        label(64, y, names[name], 26)
        draw.rounded_rectangle(
            (460, y + 6, 460 + int(620 * ap), y + 35),
            radius=6,
            fill=GREEN if i == 0 else "#557d78",
        )
        label(1100, y, f"{ap:.3f}", 27)
    label(
        64,
        615,
        "One repository and four dates limit how far this result generalizes.",
        25,
        MUTED,
    )
    yield image, 12


def write_video(path, scenes):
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
        "1280x720",
        "-r",
        "2",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for image, seconds in scenes:
            frame = np.asarray(image).tobytes()
            for _ in range(2 * seconds):
                encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    write_video(ROOT / "demo.mp4", panels())
