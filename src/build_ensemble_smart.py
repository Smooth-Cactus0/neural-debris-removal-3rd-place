"""Generalized consensus + smart-confidence submission (the Sub9=143.66 method,
parameterized to use an arbitrary voter fleet and gate on the fleet's own confidence).

For each poisoned detection d:
  votes = # voter models with a matching det (IoU>=0.5, conf>=0.2)
  keep if votes >= min_keep
  vconf = agg(matching voter confidences)
  conf = poisoned_conf            if vconf >= gate   (confident real -> clean-match)
       = min(vconf*1.15, pois)    else               (quiet residue)

Usage: python build_ensemble_smart.py <out.csv> <min_keep> <gate> <agg> <voter1.csv> ...
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys
import numpy as np

OUT, MIN_KEEP, GATE, AGG = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
VOTERS = sys.argv[5:]
DATA = _os.environ["NDR_DATA"]
def load(path):
    out = {}
    with open(path, newline="") as f:
        r = csv.reader(f); next(r)
        for row in r:
            dets = []
            p = row[2].strip()
            if p:
                v = p.split()
                for i in range(0, len(v), 5):
                    c, x, y, w, h = map(float, v[i:i+5]); dets.append((c, x, y, w, h))
            out[row[1]] = dets
    return out


def iou(a, b):
    _, x1, y1, w1, h1 = a; _, x2, y2, w2, h2 = b
    xa, ya = max(x1, x2), max(y1, y2); xb, yb = min(x1+w1, x2+w2), min(y1+h1, y2+h2)
    inter = max(0, xb-xa) * max(0, yb-ya)
    return inter / (w1*h1 + w2*h2 - inter + 1e-9)


def match_conf(dets, box):
    best = 0.0
    for d in dets:
        if iou(d, box) >= 0.5 and d[0] > best:
            best = d[0]
    return best


def agg(cs):
    a = np.array(cs)
    return {"median": np.median, "mean": np.mean, "max": np.max}[AGG](a)


poisoned = load(DATA + r"/sample_submission.csv")
voters = [load(p) for p in VOTERS]
rows = []
with open(DATA + r"/sample_submission.csv", newline="") as f:
    r = csv.reader(f); next(r)
    for row in r:
        rows.append((row[0], row[1]))

n_det = n_empty = 0
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "image_id", "prediction_string"])
    for rid, img in rows:
        parts = []
        for d in poisoned.get(img, []):
            vconfs = [mc for mc in (match_conf(vm.get(img, []), d) for vm in voters) if mc >= 0.2]
            if len(vconfs) < MIN_KEEP:
                continue
            vc = float(agg(vconfs))
            conf = d[0] if vc >= GATE else min(vc * 1.15, d[0])
            if conf < 0.2:
                continue
            parts.extend([f"{conf:.6f}", f"{d[1]:.2f}", f"{d[2]:.2f}", f"{d[3]:.2f}", f"{d[4]:.2f}"])
            n_det += 1
        if parts:
            w.writerow([rid, img, " ".join(parts)])
        else:
            w.writerow([rid, img, " "]); n_empty += 1
print(f"DONE {OUT}: voters={len(voters)} min_keep={MIN_KEEP} gate={GATE} agg={AGG} dets={n_det} empty={n_empty}")
