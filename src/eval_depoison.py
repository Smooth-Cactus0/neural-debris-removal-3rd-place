"""Proxy evaluation of a de-poisoned model.

1. Poison suppression: conf on the 20 GT poison boxes (want ~0).
2. Synth retention: conf on fresh synthetic streaks vs poisoned model's conf.
3. Test drift on N test images vs sample_submission (poisoned preds),
   split by a poison-likeness heuristic (dotted / brightness-gradient / short).

Usage: python eval_depoison.py <weights> [n_test]
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import json
import sys
import numpy as np
from PIL import Image


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from ndr_common import *
from synth_streaks import render_streak
from poison_heuristic import poison_likeness, classify

WEIGHTS = sys.argv[1]
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 200

with open(UNLEARN_DIR / "annotations_coco.json") as f:
    coco = json.load(f)
POISON_GT = {a["image_id"]: a["bbox"] for a in coco["annotations"]}


def iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


pred_new = make_predictor(WEIGHTS, score_thresh=0.05)

# ---------- 1. poison suppression ----------
poison_confs = []
for img_id, bbox in sorted(POISON_GT.items()):
    dets = predict_dets(pred_new, UNLEARN_DIR / f"{img_id}.png")
    best = max((d[0] for d in dets if iou(d[1:], bbox) > 0.2), default=0.0)
    poison_confs.append(best)
poison_confs = np.array(poison_confs)
print(f"[1] poison conf: mean={poison_confs.mean():.4f} max={poison_confs.max():.4f} "
      f"n>=0.2: {(poison_confs >= 0.2).sum()}/20  n>=0.05: {(poison_confs >= 0.05).sum()}/20")

# ---------- 2. synth retention ----------
pred_old = make_predictor(POISONED_WEIGHTS, score_thresh=0.05)
rng = np.random.default_rng(777)  # different seed than training mapper
pairs = []
for img_id in [147, 232, 375, 428, 815, 864]:
    base = np.array(Image.open(UNLEARN_DIR / f"{img_id}.png"))
    img = base.copy()
    boxes = []
    for _ in range(6):
        length = float(np.exp(rng.uniform(np.log(40), np.log(150))))
        amp = float(np.exp(rng.uniform(np.log(5000), np.log(30000))))
        for _try in range(50):
            cx, cy = rng.uniform(90, 934, 2)
            probe = [cx - length / 2 - 10, cy - length / 2 - 10, length + 20, length + 20]
            if iou(probe, POISON_GT[img_id]) == 0 and all(iou(probe, b) == 0 for b in boxes):
                break
        bb = render_streak(img, cx, cy, float(rng.uniform(0, 180)), length, amp, sigma=float(rng.uniform(1.0, 1.7)))
        if bb:
            boxes.append(bb)
    tmp = HERE + r"/_tmp_eval.png"
    Image.fromarray(img).save(tmp)
    d_new = predict_dets(pred_new, tmp)
    d_old = predict_dets(pred_old, tmp)
    for bb in boxes:
        c_new = max((d[0] for d in d_new if iou(d[1:], bb) > 0.2), default=0.0)
        c_old = max((d[0] for d in d_old if iou(d[1:], bb) > 0.2), default=0.0)
        pairs.append((c_old, c_new))
pairs = np.array(pairs)
mask = pairs[:, 0] >= 0.2  # streaks the poisoned model saw
print(f"[2] synth retention (n={mask.sum()}): old mean={pairs[mask, 0].mean():.3f} "
      f"new mean={pairs[mask, 1].mean():.3f} | lost(>0.2->:<0.2): {((pairs[:,0]>=0.2)&(pairs[:,1]<0.2)).sum()}")

# ---------- 2b. held-out synthetic POISON suppression (concept generalization) ----------
from synth_poison import render_dotted, render_comet

rngp = np.random.default_rng(888)  # held-out seed
ppairs = []
for img_id in [15, 108, 200, 523, 610, 781]:
    base = np.array(Image.open(UNLEARN_DIR / f"{img_id}.png"))
    img = base.copy()
    boxes = []
    for j in range(6):
        length = float(rngp.uniform(25, 75))
        for _try in range(50):
            cx, cy = rngp.uniform(90, 934, 2)
            probe = [cx - length / 2 - 10, cy - length / 2 - 10, length + 20, length + 20]
            if iou(probe, POISON_GT[img_id]) == 0 and all(iou(probe, b) == 0 for b in boxes):
                break
        if j % 2 == 0:
            bb = render_dotted(img, cx, cy, float(rngp.uniform(0, 180)), length,
                               float(np.exp(rngp.uniform(np.log(8000), np.log(40000)))),
                               spacing=float(rngp.uniform(3.5, 8.0)),
                               dot_sigma=float(rngp.uniform(0.8, 1.4)), rng=rngp)
        else:
            bb = render_comet(img, cx, cy, float(rngp.uniform(0, 180)), length,
                              float(np.exp(rngp.uniform(np.log(8000), np.log(35000)))),
                              sigma=float(rngp.uniform(1.0, 1.7)), rng=rngp)
        if bb:
            boxes.append(bb)
    tmp = HERE + r"/_tmp_eval_p.png"
    Image.fromarray(img).save(tmp)
    d_new = predict_dets(pred_new, tmp)
    d_old = predict_dets(pred_old, tmp)
    for bb in boxes:
        c_new = max((d[0] for d in d_new if iou(d[1:], bb) > 0.2), default=0.0)
        c_old = max((d[0] for d in d_old if iou(d[1:], bb) > 0.2), default=0.0)
        ppairs.append((c_old, c_new))
ppairs = np.array(ppairs)
pm = ppairs[:, 0] >= 0.2  # synthetic poison the poisoned model actually detects
print(f"[2b] held-out synth POISON suppression (n detected by teacher={pm.sum()}): "
      f"old mean={ppairs[pm, 0].mean():.3f} new mean={ppairs[pm, 1].mean():.3f} | "
      f"still >=0.2: {(ppairs[pm, 1] >= 0.2).sum()}/{pm.sum()}")

# ---------- 3. test drift ----------
ref = {}
with open(DATA / "sample_submission.csv") as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        ref[row[1]] = row[2].strip()

rng2 = np.random.default_rng(5)
test_ids = sorted(rng2.choice(2000, size=N_TEST, replace=False))
cat_delta = {}
lost_by_cat = {}
new_fp = 0
records = []  # (c_old, c_new, cat, diag, tid, box, iou_new)
for tid in test_ids:
    tid = str(tid)
    dets_new = predict_dets(pred_new, TEST_DIR / f"{tid}.png")
    old = []
    if ref[tid]:
        vals = ref[tid].split()
        old = [tuple(map(float, vals[i:i + 5])) for i in range(0, len(vals), 5)]
    img = np.array(Image.open(TEST_DIR / f"{tid}.png"))
    matched_new = set()
    for c_old, x, y, w, h in old:
        g, s, diag = poison_likeness(img, (x, y, w, h))
        cat = classify(g, s, diag)
        best_j, best_i = -1, 0.0
        for j, d in enumerate(dets_new):
            i_ = iou(d[1:], (x, y, w, h))
            if i_ > best_i:
                best_i, best_j = i_, j
        c_new = dets_new[best_j][0] if best_i > 0.2 else 0.0
        if best_j >= 0 and best_i > 0.2:
            matched_new.add(best_j)
        cat_delta.setdefault(cat, []).append((c_old, c_new))
        records.append((c_old, c_new, cat, diag, tid, (x, y, w, h), best_i))
        if c_old >= 0.2 and c_new < 0.2:
            lost_by_cat[cat] = lost_by_cat.get(cat, 0) + 1
    new_fp += sum(1 for j, d in enumerate(dets_new) if j not in matched_new and d[0] >= 0.2)

print(f"[3] test drift over {N_TEST} images (vs poisoned preds):")
print("  PRIMARY (classifier-free): definitely-real = diag>=80 (poison GT max diag 70.1)")
real = np.array([(r[0], r[1]) for r in records if r[3] >= 80])
if len(real):
    print(f"    diag>=80: n={len(real)} old_mean={real[:,0].mean():.3f} new_mean={real[:,1].mean():.3f} "
          f"suppressed: {((real[:,0]>=0.2)&(real[:,1]<0.2)).sum()}/{(real[:,0]>=0.2).sum()} "
          f"mean_delta={(real[:,1]-real[:,0]).mean():+.3f}")
    # localization quality on kept definitely-real dets
    ious_kept = [r[6] for r in records if r[3] >= 80 and r[1] >= 0.2]
    if ious_kept:
        print(f"    kept diag>=80 IoU vs old box: mean={np.mean(ious_kept):.3f} min={np.min(ious_kept):.3f}")
print("  SECONDARY (heuristic buckets):")
for cat, vals in sorted(cat_delta.items()):
    v = np.array(vals)
    print(f"    {cat:>12s}: n={len(v):4d} old_mean={v[:,0].mean():.3f} new_mean={v[:,1].mean():.3f} "
          f"suppressed(<0.2): {lost_by_cat.get(cat,0)}/{(v[:,0]>=0.2).sum()}")
print(f"    brand-new detections >=0.2 not matching old: {new_fp}")

# dump crop grids of the biggest suppressions for visual review
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

drops = sorted(records, key=lambda r: r[1] - r[0])[:24]
fig, axes = plt.subplots(4, 6, figsize=(20, 14))
for ax, (c_old, c_new, cat, diag, tid, (x, y, w, h), _) in zip(axes.flat, drops):
    img = np.array(Image.open(TEST_DIR / f"{tid}.png"))
    pad = 25
    x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
    x1, y1 = min(1024, int(x + w + pad)), min(1024, int(y + h + pad))
    crop = img[y0:y1, x0:x1].astype(np.float64)
    lo, hi = np.percentile(crop, [1, 99.9])
    ax.imshow(np.clip((crop - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray", interpolation="nearest")
    ax.add_patch(mpatches.Rectangle((x - x0, y - y0), w, h, fill=False, ec="red", lw=1))
    ax.set_title(f"{tid} {c_old:.2f}->{c_new:.2f} {cat[:6]} d={diag:.0f}", fontsize=8)
    ax.axis("off")
plt.suptitle("largest confidence drops (old -> new)")
plt.tight_layout()
grid_path = HERE + r"/eval_drops_" + Path(WEIGHTS).parent.name + ".png"
plt.savefig(grid_path, dpi=100)
print("saved drop grid:", grid_path)

# machine-readable dump for post-analysis (boost calibration etc.)
dump = {
    "poison_confs": [float(v) for v in poison_confs],
    "synth_pairs": [[float(a), float(b)] for a, b in pairs],
    "records": [
        {"c_old": r[0], "c_new": float(r[1]), "cat": r[2], "diag": float(r[3]),
         "tid": r[4], "box": list(r[5]), "iou": float(r[6])}
        for r in records
    ],
}
dump_path = HERE + r"/eval_dump_" + Path(WEIGHTS).parent.name + ".json"
with open(dump_path, "w") as f:
    json.dump(dump, f)
print("saved dump:", dump_path)
