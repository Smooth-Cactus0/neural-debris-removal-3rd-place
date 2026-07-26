
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import os
import numpy as np


def load(p):
    o = {}
    for row in list(csv.reader(open(p)))[1:]:
        d = []
        s = row[2].strip()
        if s:
            v = s.split()
            for i in range(0, len(v), 5):
                d.append(tuple(map(float, v[i:i + 5])))
        o[row[1]] = d
    return o


preds = {m: load(os.path.join(HERE, f"pred_{m}.csv")) for m in ["F3", "m1", "m2", "m3", "m4", "m5", "soup5"]}
for m, s in preds.items():
    allc = [d[0] for ds in s.values() for d in ds]
    print(f"{m:6s} dets={len(allc):4d} meanconf={np.mean(allc):.3f}")


def iou(a, b):
    x1, y1, w1, h1 = a[1:]; x2, y2, w2, h2 = b[1:]
    xa, ya = max(x1, x2), max(y1, y2); xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


# pairwise detection agreement (fraction of F3 dets matched in each other model)
base = preds["F3"]
print("\nfraction of F3 detections matched (IoU>=0.5, conf>=0.2) in each model:")
for m in ["m1", "m2", "m3", "m4", "m5", "soup5"]:
    tot = matched = 0
    for img, ds in base.items():
        for d in ds:
            tot += 1
            if any(iou(d, e) >= 0.5 for e in preds[m].get(img, [])):
                matched += 1
    print(f"  {m}: {matched}/{tot} = {matched/tot:.2f}")
