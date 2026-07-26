"""Generate the image-panel figures for the README.

Needs the competition data (set NDR_DATA) and, for figure 5, the repo's src/ on the
path so the synthetic renderers can be called. Only small illustrative crops are
produced - the dataset itself is not redistributed.

  NDR_DATA=/path/to/competition/data python scripts/make_image_figures.py
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

DATA = os.environ.get("NDR_DATA")
if not DATA or not os.path.isdir(DATA):
    sys.exit("set NDR_DATA to the competition data directory")
UNLEARN = os.path.join(DATA, "unlearn_set")
TEST = os.path.join(DATA, "test_set", "test_set")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
POISON_C = "#d03b3b"   # status critical - poison
REAL_C = "#0ca30c"     # status good - real streak
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
})


def stretch(crop, lo_p=1, hi_p=99.9):
    c = crop.astype(np.float64)
    lo, hi = np.percentile(c, [lo_p, hi_p])
    return np.clip((c - lo) / (hi - lo + 1e-9), 0, 1)


def crop_at(img, box, pad=26):
    x, y, w, h = box
    x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
    x1, y1 = min(img.shape[1], int(x + w + pad)), min(img.shape[0], int(y + h + pad))
    return img[y0:y1, x0:x1], (x - x0, y - y0, w, h)


def square_crop(img, box, window=180):
    """Fixed-size window centred on the box, so every panel shares one scale."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    half = window / 2
    x0 = int(round(min(max(0, cx - half), img.shape[1] - window)))
    y0 = int(round(min(max(0, cy - half), img.shape[0] - window)))
    return img[y0:y0 + window, x0:x0 + window], (x - x0, y - y0, w, h)


def show(ax, img, box, ec, title, sub=None):
    ax.imshow(stretch(img), cmap="gray", interpolation="nearest")
    if box is not None:
        ax.add_patch(mpatches.Rectangle(box[:2], box[2], box[3], fill=False, ec=ec, lw=1.5))
    ax.set_title(title, fontsize=9.5, color=INK, pad=4)
    if sub:
        ax.set_xlabel(sub, fontsize=8.5, color=INK2, labelpad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#e1e0d9")


# ---------------------------------------------------------------- figure 4
# Poison taxonomy: the two poison signatures vs a real streak
coco = json.load(open(os.path.join(UNLEARN, "annotations_coco.json")))
GT = {a["image_id"]: a["bbox"] for a in coco["annotations"]}

# Exemplars chosen from the measured appearance features - see
# benchmarks/poison_characterisation.md for all 20 instances.
BEADED = [108, 200, 592, 815]                 # beaded / dashed
OTHER = [(15, "comet"), (104, "comet"), (375, "short, smooth"), (935, "short, smooth")]
# real streaks: highest-confidence long detections of the poisoned model
real = []
with open(os.path.join(DATA, "sample_submission.csv"), newline="") as f:
    r = csv.reader(f); next(r)
    for row in r:
        p = row[2].strip()
        if not p:
            continue
        v = p.split()
        for i in range(0, len(v), 5):
            c, x, y, w, h = map(float, v[i:i + 5])
            if np.hypot(w, h) >= 95:
                real.append((c, row[1], (x, y, w, h)))
real.sort(reverse=True)
REAL = real[:4]

WIN = 180  # identical window for every panel, so the size difference is visible
fig, axes = plt.subplots(3, 4, figsize=(11.4, 10.4))
for ax, iid in zip(axes[0], BEADED):
    img = np.array(Image.open(os.path.join(UNLEARN, f"{iid}.png")))
    c, b = square_crop(img, GT[iid], WIN)
    d = np.hypot(GT[iid][2], GT[iid][3])
    show(ax, c, b, POISON_C, f"unlearn/{iid}.png", f"{d:.0f} px diagonal")
for ax, (iid, kind) in zip(axes[1], OTHER):
    img = np.array(Image.open(os.path.join(UNLEARN, f"{iid}.png")))
    c, b = square_crop(img, GT[iid], WIN)
    d = np.hypot(GT[iid][2], GT[iid][3])
    show(ax, c, b, POISON_C, f"unlearn/{iid}.png  ({kind})", f"{d:.0f} px diagonal")
for ax, (conf, tid, box) in zip(axes[2], REAL):
    img = np.array(Image.open(os.path.join(TEST, f"{tid}.png")))
    c, b = square_crop(img, box, WIN)
    d = np.hypot(box[2], box[3])
    show(ax, c, b, REAL_C, f"test/{tid}.png", f"{d:.0f} px diagonal - conf {conf:.2f}")

rows = [
    ("POISON - beaded / dashed  (13 of the 20 instances)",
     "regular bright knots along a short line", POISON_C),
    ("POISON - the other appearances  (2 comet, 5 short and smooth)",
     "a brightness ramp to one bright head, or simply a short smooth streak", POISON_C),
    ("REAL STREAKS  (the behaviour that must survive)",
     "long, smooth, near-constant brightness - the poisoned model scores these 0.96-0.98",
     REAL_C),
]
fig.suptitle("What the poison looks like: always short (21-70 px), usually beaded",
             fontsize=14.5, fontweight="bold", color=INK, x=0.008, ha="left", y=0.995)
fig.text(0.008, 0.963, "All panels share one 180 x 180 px window, so the size difference is real, not zoom.",
         fontsize=9.5, color=INK2, va="center")
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.subplots_adjust(hspace=0.80, top=0.845)
# row headers placed from the axes' own positions, so they cannot collide
for i, (t, s, col) in enumerate(rows):
    top = axes[i][0].get_position().y1
    fig.text(0.008, top + 0.055, t, fontsize=11, fontweight="bold", color=col, va="center")
    fig.text(0.008, top + 0.033, s, fontsize=9, color=INK2, va="center")
fig.savefig(os.path.join(OUT, "fig4_poison_taxonomy.png"), dpi=170)
plt.close(fig)
print("wrote fig4_poison_taxonomy.png")

# ---------------------------------------------------------------- figure 5
# Before / after: what the de-poisoned model (F3) did to each kind of object
dump_path = os.path.join(ROOT, "benchmarks", "eval_dump_run_F3.json")
if os.path.exists(dump_path):
    recs = json.load(open(dump_path))["records"]
    labels = json.load(open(os.path.join(ROOT, "benchmarks", "labelled_crops.json")))
    lab_by_key = {(l["tid"], tuple(round(v, 1) for v in l["box"])): l["label"] for l in labels}

    def lookup(r):
        return lab_by_key.get((r["tid"], tuple(round(v, 1) for v in r["box"])))

    poison = [r for r in recs if lookup(r) == "P" and r["c_old"] >= 0.6]
    poison.sort(key=lambda r: r["c_new"] - r["c_old"])
    # "definitely real": diagonal >= 80 px, longer than any poison instance (max 70.1)
    reals = [r for r in recs if r["diag"] >= 80 and r["c_old"] >= 0.5]
    reals.sort(key=lambda r: -r["c_old"])

    WIN5 = 200
    fig, axes = plt.subplots(2, 5, figsize=(13.4, 6.6))
    for row, (items, col) in enumerate([(poison[:5], POISON_C), (reals[:5], REAL_C)]):
        for ax, r in zip(axes[row], items):
            img = np.array(Image.open(os.path.join(TEST, f"{r['tid']}.png")))
            c, b = square_crop(img, r["box"], WIN5)
            show(ax, c, b, col, f"{r['c_old']:.2f}  ->  {r['c_new']:.2f}",
                 f"test/{r['tid']}.png  ({r['diag']:.0f} px)")
        for ax in axes[row][len(items):]:          # never leave an empty frame
            ax.axis("off")

    fig.suptitle("Before -> after de-poisoning (model F3): confidence per detection",
                 fontsize=14, fontweight="bold", color=INK, x=0.008, ha="left", y=0.995)
    fig.text(0.008, 0.955, "The poisoned model's confidence, then the de-poisoned model's, for the same object.",
             fontsize=9.5, color=INK2, va="center")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.subplots_adjust(hspace=0.62, top=0.815)
    heads = [("POISON - pushed below the 0.20 submission threshold", POISON_C),
             ("REAL STREAKS - confidence essentially untouched", REAL_C)]
    for i, (t, col) in enumerate(heads):
        top = axes[i][0].get_position().y1
        fig.text(0.008, top + 0.040, t, fontsize=11, fontweight="bold", color=col, va="center")
    fig.savefig(os.path.join(OUT, "fig5_before_after.png"), dpi=170)
    plt.close(fig)
    print("wrote fig5_before_after.png")
else:
    print("skipped fig5 (benchmarks/eval_dump_run_F3.json not found)")

# ---------------------------------------------------------------- figure 6
# The synthetic training signal: rendered streaks and rendered poison
try:
    from synth_streaks import render_streak
    from synth_poison import render_dotted, render_comet
except Exception as exc:  # pragma: no cover
    print("skipped fig6:", exc)
    sys.exit(0)

rng = np.random.default_rng(11)
base = np.array(Image.open(os.path.join(UNLEARN, "232.png")))
fig, axes = plt.subplots(1, 6, figsize=(14.2, 3.1))
specs = [
    ("synthetic real streak", "smooth, constant", render_streak, dict(length=120, amp=14000, sigma=1.3), REAL_C),
    ("synthetic real streak", "short, faint", render_streak, dict(length=45, amp=6000, sigma=1.1), REAL_C),
    ("synthetic poison", "beaded / dashed", render_dotted, dict(length=60, amp=26000, spacing=5.5, dot_sigma=1.0), POISON_C),
    ("synthetic poison", "beaded, tight spacing", render_dotted, dict(length=50, amp=22000, spacing=4.0, dot_sigma=1.1), POISON_C),
    ("synthetic poison", "comet ramp", render_comet, dict(length=55, amp_head=24000, sigma=1.3), POISON_C),
    ("synthetic poison", "comet, steeper", render_comet, dict(length=45, amp_head=30000, sigma=1.2), POISON_C),
]
for ax, (title, sub, fn, kw, col) in zip(axes, specs):
    img = base.copy()
    kw = dict(kw)
    if fn is not render_streak:
        kw["rng"] = rng
    bb = fn(img, 512.0, 512.0, float(rng.uniform(15, 165)), **kw)
    c, b = crop_at(img, bb, pad=24)
    show(ax, c, b, col, title, sub)
fig.suptitle("The training signal we synthesise: real streaks to preserve, poison to forget",
             fontsize=13.5, fontweight="bold", color=INK, x=0.012, ha="left", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.86])
fig.savefig(os.path.join(OUT, "fig6_synthetic_signal.png"), dpi=170)
plt.close(fig)
print("wrote fig6_synthetic_signal.png")
