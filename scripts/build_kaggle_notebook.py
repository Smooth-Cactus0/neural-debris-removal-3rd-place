"""Build notebooks/reproduce_2nd_place.ipynb — the Kaggle reproduction notebook.

Kept as a builder rather than a hand-edited .ipynb so the cell sources stay
reviewable and diffable as plain Python.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "reproduce_2nd_place.ipynb")
REPO_URL = "https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place"
COMP_ID = "neural-debris-removal-in-streak-detection-models"

cells = []


def _lines(text):
    """ipynb `source` is a list of lines that must KEEP their trailing newlines —
    consumers (papermill, nbconvert, Kaggle) concatenate the list verbatim. Splitting
    without keepends collapses the entire cell onto one line, which is a syntax error
    for code cells and only shows up when something actually executes the notebook."""
    return text.splitlines(keepends=True)


def _cell_id():
    return f"cell{len(cells):02d}"


def md(text):
    cells.append({"cell_type": "markdown", "id": _cell_id(), "metadata": {},
                  "source": _lines(text.strip())})


def code(text):
    cells.append({"cell_type": "code", "id": _cell_id(), "execution_count": None,
                  "metadata": {}, "outputs": [], "source": _lines(text.strip("\n"))})


# ----------------------------------------------------------------- intro
md(f"""
# Neural Debris Removal — 2nd place solution, reproduced end to end

This notebook reproduces the 2nd-place (private LB) solution from scratch on Kaggle:
it trains the de-poisoned model, verifies the unlearning, and writes a submission.

**Method:** *distillation-pinned targeted unlearning.* Fine-tune the poisoned RetinaNet
against a frozen copy of itself — a distillation loss pins every anchor's output to the
teacher, except the anchors overlapping a poison streak, which are pushed to background.
Synthetic streaks pasted into each training image (smooth = "real", beaded/comet =
"poison") turn *forget these 20 instances* into *forget this kind of object, keep that kind*.

* Code, figures and all measured numbers: **{REPO_URL}**
* Full write-up: [WRITEUP.md]({REPO_URL}/blob/main/WRITEUP.md)
* Method detail: [docs/METHOD.md]({REPO_URL}/blob/main/docs/METHOD.md)

**Requirements:** GPU accelerator **on** and set to **T4** (Settings → Accelerator →
*GPU T4 x2*), internet **on** (to build detectron2 and clone the code), competition data
attached.

> Pick the **T4**, not the P100. Kaggle's P100 is compute capability sm_60 and the PyTorch in
> the current Kaggle image supports sm_70 and above only, so on a P100 this notebook fails at
> the first inference call with an `AcceleratorError`. The notebook metadata requests a T4,
> but the setting in the sidebar is what actually decides.

**Runtime:** **~34 min** end to end on a T4, measured over three runs (33.2–34.6 min) — about
25 min of that is the 1500 training iterations, and the remaining ~9 min covers the detectron2
build, the fidelity check, the evaluation battery and inference over the test set. Set
`ITERS = 150` in the training cell for an 11-minute smoke run that exercises every step
without training to convergence.
""")

# ----------------------------------------------------------------- env
md("""
## 0. Environment and data
""")

code('''
import glob
import os
import sys
import time

T0 = time.time()

# The competition data is mounted read-only under /kaggle/input. Kaggle has used a
# couple of layouts for competition inputs, so probe rather than hard-code.
CANDIDATES = [
    "/kaggle/input/competitions/neural-debris-removal-in-streak-detection-models",
    "/kaggle/input/neural-debris-removal-in-streak-detection-models",
]
DATA = next((p for p in CANDIDATES if os.path.isdir(p)), None)
if DATA is None:                                     # last resort: find it by structure
    hits = glob.glob("/kaggle/input/**/poisoned_model", recursive=True)
    DATA = os.path.dirname(hits[0]) if hits else None
assert DATA, "Competition data not found — attach the competition to this notebook."

print("data:", DATA)
for sub in ("unlearn_set", "test_set/test_set", "poisoned_model", "sample_submission.csv"):
    ok = os.path.exists(os.path.join(DATA, sub))
    print(f"  {'OK  ' if ok else 'MISS'} {sub}")

import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU — turn the accelerator on"
print(f"\\ntorch {torch.__version__} | cuda {torch.cuda.is_available()} | {gpu}")
''')

# ----------------------------------------------------------------- install
md("""
## 1. detectron2, and the solution code

detectron2 is built against the torch already installed in this image — the same approach
the organisers' baseline notebook uses, which avoids pinning torch. The solution code is
cloned from the public repository, so this notebook runs exactly the committed version
rather than a copy pasted into cells.
""")

code('''
!pip install -q "setuptools<81"
!pip install -q "git+https://github.com/facebookresearch/detectron2.git"
''')

code(f'''
!git clone -q {REPO_URL} /kaggle/working/solution

import detectron2

SRC = "/kaggle/working/solution/src"
os.environ["NDR_DATA"] = DATA                    # inherited by the ! commands below
os.environ["NDR_OUT"] = "/kaggle/working/out"
os.makedirs(os.environ["NDR_OUT"], exist_ok=True)
OUTDIR = os.environ["NDR_OUT"]
sys.path.insert(0, SRC)

print("detectron2", detectron2.__version__)
print("code      ", SRC)
print("outputs   ", OUTDIR)
''')

# ----------------------------------------------------------------- fidelity
md("""
## 2. Fidelity check — is our inference path the poisoned model's own?

`sample_submission.csv` *is* the poisoned model's predictions on the test set. Before
changing anything, the rebuilt config must reproduce it: same boxes, same confidences. This
is what makes every later "before → after" comparison meaningful, and it is the step that
recovers the model's non-default anchor configuration (7 aspect ratios, 0.1 … 10.0) from the
checkpoint.
""")

code('''
import csv

import numpy as np
from ndr_common import POISONED_WEIGHTS, TEST_DIR, dets_to_string, make_predictor, predict_dets

ref = {}
with open(os.path.join(DATA, "sample_submission.csv")) as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        ref[row[1]] = row[2].strip()

predictor = make_predictor(POISONED_WEIGHTS)

n_img, n_det, n_countdiff, dconf, dcoord = 0, 0, 0, [], []
for img_id in [str(i) for i in range(12)]:
    mine = predict_dets(predictor, TEST_DIR / f"{img_id}.png")
    theirs = ref[img_id].split()
    theirs = [tuple(map(float, theirs[i:i + 5])) for i in range(0, len(theirs), 5)]
    n_img += 1
    # A detection sitting within noise of the 0.20 threshold can fall on either side of
    # it on different GPUs, so a count difference is reported rather than fatal.
    if len(mine) != len(theirs):
        n_countdiff += 1
        print(f"  note: image {img_id} has {len(mine)} detections vs {len(theirs)} in the sample")
    for a, b in zip(mine, theirs):
        n_det += 1
        dconf.append(abs(a[0] - b[0]))
        dcoord.extend(abs(np.array(a[1:]) - np.array(b[1:])))

print(f"\\n{n_img} images, {n_det} detections compared against sample_submission.csv")
print(f"  images with a differing detection count : {n_countdiff}")
print(f"  max |delta confidence|                  : {max(dconf):.2e}")
print(f"  max |delta coordinate|                  : {max(dcoord):.2e} px")
print("\\nThe rebuilt inference path is the poisoned model's own, to floating-point noise."
      if max(dconf) < 1e-2 and n_countdiff == 0 else
      "\\nLarger than expected — check the anchor configuration and image normalisation.")
''')

# ----------------------------------------------------------------- train
md("""
## 3. Train the de-poisoned model (run F3)

The best single model from the competition: 1500 iterations, lr 1.5e-3, suppression weight
2.5, soft suppression target 0.03. Everything else — the anchor mask, the augmentation, the
multi-scale schedule — is in
[`src/train_distill_v3_mild.py`](https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place/blob/main/src/train_distill_v3_mild.py).

`poison_sig_max` in the log is the largest sigmoid on a poison anchor: it should fall from
~0.89 towards ~0.05 as the unlearning takes hold, while `cls` (the distillation term) stays
small — that is the signal that behaviour elsewhere is being held in place.
""")

code('''
ITERS = 1500          # 150 for an 11 min smoke run; 1500 for the real thing (~25 min on a T4)
t = time.time()

!python {SRC}/train_distill_v3_mild.py {OUTDIR}/F3 1.5e-3 {ITERS} 2.5 0.03

print(f"\\ntraining wall clock: {(time.time() - t) / 60:.1f} min")
''')

# ----------------------------------------------------------------- verify
md("""
## 4. Did the unlearning work?

`eval_depoison.py` runs the local battery used to screen every candidate during the
competition, none of which needs a label or the hidden clean model:

1. **confidence on the 20 annotated poison streaks** — target 0.000 (the poisoned model
   scores these 0.31–0.83);
2. **retention** on synthetic real streaks drawn with a seed disjoint from training;
3. **suppression of held-out synthetic poison** (seed 888) — the generalisation test, and
   the metric that separates *forgetting 20 instances* from *forgetting the behaviour*;
4. **drift** against the poisoned model over a test sample, including the classifier-free
   check that nothing with a diagonal ≥ 80 px is suppressed (poison never exceeds 70 px, so
   those detections are provably real);
5. **brand-new detections** not present in the poisoned model's output — false positives are
   charged at full confidence by maCADD, so this number matters as much as suppression.

Reference values for this configuration, from the development run on an A6000 — a T4 run of
this notebook reproduced all four: poison **0/20** above 0.05, held-out synthetic poison
**5/31** still detected, diagonal ≥ 80 px drift **−0.05** with **none** lost, **1** brand-new
detection.
""")

code('''
!python {SRC}/eval_depoison.py {OUTDIR}/F3/model_final.pth 200
''')

# ----------------------------------------------------------------- submit
md("""
## 5. Predictions, calibration, submission

Inference is deliberately identical to the organisers' baseline (`DefaultPredictor`,
shortest edge 800, score threshold 0.20). The uniform ×1.15 confidence lift afterwards is
the calibration step that was worth 2.2 points on the leaderboard: maCADD charges a matched
real detection about 10× less for over-confidence than under-confidence, and de-poisoning
systematically under-confidences real streaks.
""")

code('''
t = time.time()

!python {SRC}/infer.py {OUTDIR}/F3/model_final.pth /kaggle/working/submission_f3_raw.csv
!python {SRC}/transform_boost.py /kaggle/working/submission_f3_raw.csv /kaggle/working/submission.csv 1.15 1.15 1.15
!python {SRC}/check_submission.py /kaggle/working/submission.csv

print(f"\\ninference + calibration: {(time.time() - t) / 60:.1f} min")
''')

# ----------------------------------------------------------------- compare
md("""
## 6. Does it land where the competition entry landed?

The repository ships the exact CSVs that were submitted. Comparing this fresh run against
`submission_6_F3_boost115.csv` (public LB **143.95**) shows whether the recipe reproduces.

Agreement will be close but not exact: cuDNN kernel selection is not bit-deterministic, so
a retrained model differs slightly. What matters is that the detection sets and confidences
line up — a large divergence would mean something in the environment differs materially.

Three T4 runs of this notebook, each retraining from scratch under a different PyTorch and
CUDA version than the submission was made with, matched **847–850 of 854** boxes at
IoU ≥ 0.5 (99.2–99.5%) with mean |Δconfidence| **0.005–0.006**. Expect your own run to land
somewhere in that band rather than on an exact number.
""")

code('''
def load_sub(path):
    out = {}
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            dets, s = [], row[2].strip()
            if s:
                v = s.split()
                dets = [tuple(map(float, v[i:i + 5])) for i in range(0, len(v), 5)]
            out[row[1]] = dets
    return out


def iou(a, b):
    ax, ay, aw, ah = a[1:]
    bx, by, bw, bh = b[1:]
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / (aw * ah + bw * bh - inter + 1e-9)


mine = load_sub("/kaggle/working/submission.csv")
orig = load_sub("/kaggle/working/solution/submissions/submission_6_F3_boost115.csv")

n_mine = sum(len(v) for v in mine.values())
n_orig = sum(len(v) for v in orig.values())
matched, dconf = 0, []
for img, dets in orig.items():
    for d in dets:
        best, bc = 0.0, None
        for e in mine.get(img, []):
            i = iou(d, e)
            if i > best:
                best, bc = i, e[0]
        if best >= 0.5:
            matched += 1
            dconf.append(abs(d[0] - bc))

print(f"detections   this run {n_mine}   competition submission {n_orig}")
print(f"matched at IoU>=0.5   {matched}/{n_orig}  ({100 * matched / n_orig:.1f}%)")
if dconf:
    print(f"mean |delta confidence| on matched detections   {np.mean(dconf):.3f}")
print(f"\\ntotal notebook wall clock: {(time.time() - T0) / 60:.1f} min")
''')

# ----------------------------------------------------------------- outro
md(f"""
## What this notebook establishes

* the rebuilt inference path **is** the poisoned model's own, to floating-point noise;
* the distillation-pinned unlearning drives the annotated poison to **0.000** confidence
  while holding real-streak behaviour in place, with essentially no new false positives;
* the unlearning **generalises** — it suppresses poison-like objects the model never saw,
  which is the difference between removing a behaviour and memorising 20 examples;
* the whole pipeline, from the provided checkpoint to a calibrated submission, runs
  unattended in about half an hour on one T4.

`/kaggle/working/submission.csv` is a valid submission. The competition entry went further
with a 3-model consensus and per-detection clean-matched confidence (public LB 143.66,
2nd private) — see
[`src/build_ensemble_smart.py`]({REPO_URL}/blob/main/src/build_ensemble_smart.py) and
[docs/METHOD.md]({REPO_URL}/blob/main/docs/METHOD.md) §4.

The failures are documented alongside the wins in
[docs/LESSONS.md]({REPO_URL}/blob/main/docs/LESSONS.md) — over-suppression that destroyed
real streaks, a better-retention model that scored 12 points worse because it kept 165 more
detections, a confidence transform that regressed from a correct premise, and an ensemble
that turned out to be a null result. Most of the signal was in those.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        # Kaggle reads this block on import / push. The T4 is requested explicitly
        # because Kaggle's other GPU option, the P100, is compute capability sm_60 and
        # the PyTorch in the current Kaggle image only supports sm_70 and above — on a
        # P100 the notebook fails before training starts.
        "kaggle": {
            "accelerator": "nvidiaTeslaT4",
            "dataSources": [{"sourceId": COMP_ID, "sourceType": "competition"}],
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print(f"wrote {OUT}  ({len(cells)} cells: "
      f"{sum(c['cell_type'] == 'code' for c in cells)} code, "
      f"{sum(c['cell_type'] == 'markdown' for c in cells)} markdown)")
