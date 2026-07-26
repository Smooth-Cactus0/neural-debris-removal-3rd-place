"""Weighted Box Fusion across the fleet + clean-matched confidence.

For each cluster of overlapping detections across models, output ONE fused box =
confidence-weighted average of member coordinates (better localization than any
single model -> better IoU with the clean model at high thresholds, which maCADD
weights most). Keep if >= min_votes models. Confidence = clean-match (poisoned
conf) for confident-real, quiet otherwise. All model-based (no test annotation).

Usage: python wbf.py <out.csv> <min_votes> <gate> <fleet1.csv> ...
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys
import numpy as np

OUT, MIN_VOTES, GATE = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
FLEET = sys.argv[4:]
DATA = _os.environ["NDR_DATA"]
def load(path):
    out = {}
    for row in list(csv.reader(open(path)))[1:]:
        d = []
        s = row[2].strip()
        if s:
            v = s.split()
            for i in range(0, len(v), 5):
                d.append(tuple(map(float, v[i:i + 5])))
        out[row[1]] = d
    return out


def iou(a, b):
    _, x1, y1, w1, h1 = a
    _, x2, y2, w2, h2 = b
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


def match_conf(dets, box):
    best = 0.0
    for d in dets:
        if iou(d, box) >= 0.5 and d[0] > best:
            best = d[0]
    return best


poisoned = load(DATA + r"\sample_submission.csv")
fleet = [load(p) for p in FLEET]
rows = [(r[0], r[1]) for r in list(csv.reader(open(DATA + r"\sample_submission.csv")))[1:]]

n_det = n_empty = 0
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_id", "prediction_string"])
    for rid, img in rows:
        pool = []
        for m in fleet:
            for d in m.get(img, []):
                pool.append(d)
        pool.sort(reverse=True)  # high conf first seeds clusters
        clusters = []
        for d in pool:
            for cl in clusters:
                if iou(cl[0], d) >= 0.5:
                    cl.append(d)
                    break
            else:
                clusters.append([d])
        parts = []
        for cl in clusters:
            if len(cl) < MIN_VOTES:
                continue
            arr = np.array(cl)  # [k,5] conf,x,y,w,h
            wts = arr[:, 0]
            fx, fy, fw, fh = (arr[:, 1:] * wts[:, None]).sum(0) / wts.sum()
            fused_box = (0.0, fx, fy, fw, fh)
            vconf = float(np.median(arr[:, 0]))
            pc = match_conf(poisoned.get(img, []), fused_box)
            conf = pc if vconf >= GATE else min(vconf * 1.15, pc if pc > 0 else vconf * 1.15)
            if conf < 0.2:
                continue
            parts.extend([f"{conf:.6f}", f"{fx:.2f}", f"{fy:.2f}", f"{fw:.2f}", f"{fh:.2f}"])
            n_det += 1
        if parts:
            w.writerow([rid, img, " ".join(parts)])
        else:
            w.writerow([rid, img, " "]); n_empty += 1
print(f"DONE {OUT}: fleet={len(fleet)} min_votes={MIN_VOTES} gate={GATE} dets={n_det} empty={n_empty}")
