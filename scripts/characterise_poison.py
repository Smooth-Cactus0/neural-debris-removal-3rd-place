"""Measure every ground-truth poison instance: size and appearance features.
Produces benchmarks/poison_characterisation.md - the factual basis for the
poison description in the README.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from poison_heuristic import poison_likeness, classify  # noqa: E402

DATA = os.environ.get("NDR_DATA")
if not DATA:
    sys.exit("set NDR_DATA")
UNLEARN = os.path.join(DATA, "unlearn_set")

coco = json.load(open(os.path.join(UNLEARN, "annotations_coco.json")))
rows = []
for a in sorted(coco["annotations"], key=lambda a: a["image_id"]):
    iid, box = a["image_id"], a["bbox"]
    img = np.array(Image.open(os.path.join(UNLEARN, f"{iid}.png")))
    gap, slope, diag = poison_likeness(img, box)
    rows.append((iid, box, gap, slope, diag, classify(gap, slope, diag)))

diags = np.array([r[4] for r in rows])
counts = {}
for r in rows:
    counts[r[5]] = counts.get(r[5], 0) + 1

lines = [
    "# Ground-truth poison characterisation",
    "",
    "Every one of the 20 annotated poison streaks in the unlearn set, measured with",
    "`src/poison_heuristic.py` (`gap` = fraction of the length that is dark, i.e. beading;",
    "`slope` = normalised brightness gradient along the streak, i.e. comet-likeness).",
    "",
    f"- diagonal: **min {diags.min():.1f} px, max {diags.max():.1f} px, "
    f"mean {diags.mean():.1f} px** - every instance is short",
    f"- appearance mix: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
    "",
    "| image | bbox (x, y, w, h) | diagonal px | gap | slope | appearance |",
    "|---|---|---|---|---|---|",
]
for iid, box, gap, slope, diag, cat in rows:
    b = ", ".join(f"{v:.1f}" for v in box)
    lines.append(f"| unlearn/{iid}.png | {b} | {diag:.1f} | {gap:.2f} | {slope:+.2f} | {cat} |")
lines += [
    "",
    "Read with care: the categories are what a hand-written feature heuristic sees, not",
    "ground truth about how the poison was generated. The one claim that holds for all 20",
    f"instances is the size: nothing longer than {diags.max():.1f} px diagonal.",
    "",
]
out = os.path.join(ROOT, "benchmarks", "poison_characterisation.md")
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print("wrote", out)
print(f"diag min {diags.min():.1f} max {diags.max():.1f} mean {diags.mean():.1f}")
print("counts:", counts)
