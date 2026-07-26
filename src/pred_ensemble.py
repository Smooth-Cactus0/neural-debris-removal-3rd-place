"""Prediction-ensemble of several model submission CSVs.

Cluster detections across models by IoU; keep a cluster if >= min_votes models
detect it (consensus reduces per-model FPs/poison-residue). Confidence = the
`agg` (median/mean/max) of the confidences of the models that detected it.
Optionally require a fraction of votes rather than absolute.

Usage: python pred_ensemble.py <out.csv> <min_votes> <agg> <csv1> <csv2> ...
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys
import numpy as np

OUT = sys.argv[1]
MIN_VOTES = int(sys.argv[2])
AGG = sys.argv[3]  # median|mean|max|trimmean
CSVS = sys.argv[4:]

SAMPLE = _os.path.join(_os.environ["NDR_DATA"], "sample_submission.csv")
def load(path):
    out = {}
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            dets = []
            p = row[2].strip()
            if p:
                v = p.split()
                for i in range(0, len(v), 5):
                    c, x, y, w, h = map(float, v[i:i + 5])
                    dets.append((c, x, y, w, h))
            out[row[1]] = dets
    return out


def iou(a, b):
    _, x1, y1, w1, h1 = a
    _, x2, y2, w2, h2 = b
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


models = [load(p) for p in CSVS]
N = len(models)

sample_rows = []
with open(SAMPLE, newline="") as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        sample_rows.append((row[0], row[1]))


def aggconf(cs):
    a = np.array(cs)
    if AGG == "median":
        return float(np.median(a))
    if AGG == "mean":
        return float(a.mean())
    if AGG == "max":
        return float(a.max())
    if AGG == "trimmean":
        return float(np.sort(a)[:-1].mean()) if len(a) > 2 else float(np.median(a))
    raise ValueError(AGG)


n_det = n_empty = 0
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_id", "prediction_string"])
    for rid, img in sample_rows:
        # pool all dets, greedy-cluster by IoU>=0.5, high-conf first
        pool = []
        for mi, m in enumerate(models):
            for d in m.get(img, []):
                pool.append((d[0], d, mi))
        pool.sort(reverse=True)
        clusters = []  # each: {rep, confs{mi:conf}}
        for c, d, mi in pool:
            placed = False
            for cl in clusters:
                if iou(cl["rep"], d) >= 0.5:
                    if mi not in cl["confs"]:
                        cl["confs"][mi] = c
                    placed = True
                    break
            if not placed:
                clusters.append({"rep": d, "confs": {mi: c}})
        parts = []
        for cl in clusters:
            votes = len(cl["confs"])
            if votes < MIN_VOTES:
                continue
            # missing models contribute 0? No -> only agg over detecting models,
            # but scale by vote fraction to penalize low-agreement clusters.
            conf = aggconf(list(cl["confs"].values()))
            _, x, y, wd, h = cl["rep"]
            if conf < 0.2:
                continue
            parts.extend([f"{conf:.6f}", f"{x:.2f}", f"{y:.2f}", f"{wd:.2f}", f"{h:.2f}"])
            n_det += 1
        if parts:
            w.writerow([rid, img, " ".join(parts)])
        else:
            w.writerow([rid, img, " "])
            n_empty += 1
print(f"DONE {OUT}: N={N} min_votes={MIN_VOTES} agg={AGG} dets={n_det} empty={n_empty}")
