"""Render the silent, 40-second challenge walkthrough from saved results."""

from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))

import imageio_ffmpeg
import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

W, H, FPS = 1600, 900, 24
BG, INK, GRAY, LINE, BLUE = '#f5f4f0', '#202524', '#626a68', '#d2d6d1', '#245fc5'
FONT_DIR = Path(matplotlib.get_data_path()) / 'fonts/ttf'


def font(size, bold=False, mono=False):
    name = 'DejaVuSansMono.ttf' if mono else ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    return ImageFont.truetype(str(FONT_DIR / name), size)


def text(draw, xy, value, size=28, fill=INK, bold=False, mono=False):
    # Fail rather than silently clip a caption.
    box = draw.textbbox(xy, value, font=font(size, bold, mono))
    if box[2] > W - 65 or box[3] > H - 35:
        raise ValueError(f'Caption exceeds frame: {value}')
    draw.text(xy, value, font=font(size, bold, mono), fill=fill)


def page(number, section, title, subtitle):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (80, 48), 'CHANGEFORECAST', 22, bold=True)
    text(d, (1070, 48), 'TABPFN-REL / DAY 15', 21, GRAY)
    d.line((80, 100, 1520, 100), fill=LINE, width=2)
    text(d, (80, 136), section.upper(), 20, BLUE, True)
    text(d, (80, 188), title, 53, bold=True)
    text(d, (80, 272), subtitle, 27, GRAY)
    d.line((80, 812, 1520, 812), fill=LINE, width=2)
    text(d, (80, 837), 'Click Git history  /  Reproducible experiments', 20, GRAY)
    text(d, (1410, 837), f'{number:02d} / 06', 20, GRAY)
    return im, d


def panels():
    im, d = page(1, 'The question', 'What else should I review?',
                 'Predict which Click files will share a commit in the next 30 days.')
    text(d, (80, 402), 'src/click/core.py', 45, BLUE, mono=True)
    d.line((85, 493, 1510, 493), fill=LINE, width=2)
    text(d, (80, 535), 'One file in. Three related files out.', 39, bold=True)
    text(d, (80, 622), 'A historical replay using TabPFN-Rel.', 30, GRAY)
    text(d, (80, 715), 'Co-editing is a proxy for review relevance.', 25, GRAY)
    yield im, 5

    im, d = page(2, 'The data', 'Keep the relationships.',
                 'Public Git history, represented as linked tables.')
    for x, name, filename in [(80, 'FILES', 'files'), (580, 'EDITS', 'touches'), (1080, 'COMMITS', 'commits')]:
        n = len(pd.read_parquet(ROOT / f'data/{filename}.parquet'))
        text(d, (x, 390), name, 25, BLUE, True)
        text(d, (x, 443), str(n), 83, bold=True)
        d.line((x, 565, x + 420, 565), fill=LINE, width=2)
    text(d, (80, 598), 'A file', 28)
    text(d, (580, 598), 'A file–commit link', 28)
    text(d, (1080, 598), 'A change event', 28)
    text(d, (80, 705), 'Extra table: each file pair links to its earlier shared commits.', 30)
    yield im, 7

    from pair_review import shortlist
    im, d = page(3, 'A saved forecast', 'Three suggestions for core.py',
                 'June 29, 2026 forecast. Outcomes checked in the following 30 days.')
    text(d, (130, 365), 'RECOMMENDED FILE', 20, GRAY)
    text(d, (1160, 365), 'LATER CO-EDIT', 20, GRAY)
    for i, row in enumerate(shortlist('src/click/core.py', '2026-06-29').itertuples()):
        y = 425 + i * 95
        d.line((80, y - 15, 1520, y - 15), fill=LINE, width=1)
        text(d, (80, y), str(i + 1), 29, BLUE)
        text(d, (130, y), row.partner, 31, mono=True)
        text(d, (1200, y), row.later_coedit.upper(), 28, BLUE, True)
    text(d, (80, 740), 'Only past edits enter the inputs. Future edits supply the labels.', 26, GRAY)
    yield im, 6

    m = pd.read_csv(ROOT / 'results/pair_metrics.csv')
    means = m[m.target.eq('y')].groupby('model').AP.mean()
    im, d = page(4, 'The comparison', 'Relationships help. A simple rule wins.',
                 'Mean average precision · 4 dates · 4,820 pair forecasts · higher is better')
    labels = [('shared_count', 'Past shared-commit count'), ('shared', 'TabPFN-Rel + shared history'),
              ('gbdt', 'Hand-built gradient boosting'), ('stock', 'Stock TabPFN-Rel')]
    for i, (key, label) in enumerate(labels):
        y = 384 + i * 79
        text(d, (80, y), label, 28, bold=key == 'shared')
        d.rectangle((710, y + 7, 710 + int(3200 * means[key]), y + 34), fill=BLUE if key == 'shared' else '#8a9590')
        text(d, (1370, y), f'{means[key]:.3f}', 30, bold=key == 'shared')
    text(d, (80, 735), 'One repository. Four dates. Review-time savings remain untested.', 26, GRAY)
    yield im, 8

    order = pd.read_csv(ROOT / 'results/order_probe.csv')
    stock = roc_auc_score(order.expected, order.stock)
    running = roc_auc_score(order.expected, order.running_balance)
    im, d = page(5, 'The improvement', 'Order can disappear in a summary.',
                 'A controlled inventory test: same movements, different order.')
    for y, title, route, balance in [(385, 'A', 'Receive 5  →  Ship 5', 'Minimum balance: 0'),
                                       (480, 'B', 'Ship 5  →  Receive 5', 'Minimum balance: −5')]:
        text(d, (80, y), title, 36, BLUE, True)
        text(d, (160, y), route, 34)
        text(d, (1000, y), balance, 29)
        d.line((80, y + 72, 1520, y + 72), fill=LINE, width=1)
    text(d, (80, 610), f'Stock AUROC  {stock:.3f}     →     With running balance  {running:.3f}', 36, bold=True)
    text(d, (80, 687), '32 held-out pairs. A minimum-balance rule also solves this task.', 26, GRAY)
    text(d, (80, 739), 'Synthetic diagnostic of the tested depth-2 configuration.', 25, GRAY)
    yield im, 8

    im, d = page(6, 'The takeaway', 'Preserve the signal before predicting.',
                 'Shared events expose relationships. Running totals expose sequence effects.')
    text(d, (80, 405), 'Real data. Strong baselines. Explicit limitations.', 38, bold=True)
    text(d, (80, 505), 'Tables, predictions and verification scripts are included.', 30, GRAY)
    text(d, (80, 640), 'github.com/itsmarlo/tabrel-advent', 35, BLUE, mono=True)
    text(d, (80, 724), 'Apply it + Improve it  /  Built with Prior Labs TabPFN-Rel', 25, GRAY)
    yield im, 6


def render():
    scenes = list(panels())
    assert sum(seconds for _, seconds in scenes) == 40
    path = ROOT / 'challenge_demo.mp4'
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an',
           '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        previous = None
        for index, (im, seconds) in enumerate(scenes):
            im.save(ROOT / '.cache' / f'video-scene-{index+1}.png')
            frame = im.tobytes()
            for i in range(seconds * FPS):
                if previous is not None and i < 8:
                    encoder.stdin.write(Image.blend(previous, im, (i + 1) / 8).tobytes())
                else:
                    encoder.stdin.write(frame)
            previous = im
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')
    print(path)


if __name__ == '__main__':
    (ROOT / '.cache').mkdir(exist_ok=True)
    render()
