"""Local maCADD proxy calibrated against known leaderboard scores.

Clean model detects ONLY real streaks. Build a clean-proxy = poisoned-model
detections (sample_submission) with poison-classified ones removed, kept at
their poisoned confidence (clean conf ~ poisoned conf for real streaks).

maCADD (per competition description), matched pairs are always real objects:
  cost(matched) = |c_clean - c_dep|/10  if c_dep >= c_clean (we're >= clean: rewarded)
                = |c_clean - c_dep|      if c_dep <  c_clean (undershoot: full)
  FN (unmatched clean)  += c_clean
  FP (unmatched dep, no clean overlap) += c_dep
  aCADD_t summed over images; maCADD = sum_t t*aCADD_t / sum_t t
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys
import numpy as np
from PIL import Image


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from poison_heuristic import poison_likeness, classify

DATA = _os.environ["NDR_DATA"]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_sub(path):
    """image_id -> list of (conf,x,y,w,h)."""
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


def iou(b1, b2):
    _, x1, y1, w1, h1 = b1
    _, x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


def build_clean_proxy(poisoned_sub):
    """Remove poison-classified dets; keep real ones at their conf."""
    proxy = {}
    for img_id, dets in poisoned_sub.items():
        img = None
        keep = []
        for d in dets:
            c, x, y, w, h = d
            diag = float(np.hypot(w, h))
            if diag >= 80:
                keep.append(d)
                continue
            if img is None:
                img = np.array(Image.open(rf"{DATA}\test_set\test_set\{img_id}.png"))
            cat = classify(*poison_likeness(img, (x, y, w, h)))
            if cat in ("short-smooth", "long-smooth", "long-real"):
                keep.append(d)
        proxy[img_id] = keep
    return proxy


def macadd_image(clean, dep, overlap_mode="iou0"):
    """Return list of aCADD_t for the 8 thresholds for one image."""
    out = []
    # precompute IoU matrix
    if clean and dep:
        M = np.array([[iou(cb, db) for db in dep] for cb in clean])
    else:
        M = np.zeros((len(clean), len(dep)))
    for t in THRESHOLDS:
        cost = 0.0
        matched_clean, matched_dep = set(), set()
        # greedy by IoU desc among pairs >= t
        pairs = []
        for i in range(len(clean)):
            for j in range(len(dep)):
                if M[i, j] >= t:
                    pairs.append((M[i, j], i, j))
        pairs.sort(reverse=True)
        for _, i, j in pairs:
            if i in matched_clean or j in matched_dep:
                continue
            matched_clean.add(i)
            matched_dep.add(j)
            cc = clean[i][0]
            cd = dep[j][0]
            d = cc - cd
            cost += abs(d) / 10 if cd >= cc else abs(d)
        # FN
        for i in range(len(clean)):
            if i not in matched_clean:
                cost += clean[i][0]
        # FP: unmatched dep not overlapping any clean
        for j in range(len(dep)):
            if j in matched_dep:
                continue
            if overlap_mode == "iou0":
                overlaps = any(M[i, j] > 0 for i in range(len(clean)))
            else:  # strict: overlap means >= t
                overlaps = any(M[i, j] >= t for i in range(len(clean)))
            if not overlaps:
                cost += dep[j][0]
        out.append(cost)
    return out


def macadd(pred, clean_proxy, overlap_mode="iou0"):
    tot = np.zeros(len(THRESHOLDS))
    for img_id in clean_proxy:
        acc = macadd_image(clean_proxy[img_id], pred.get(img_id, []), overlap_mode)
        tot += np.array(acc)
    wsum = sum(THRESHOLDS)
    return float((tot * np.array(THRESHOLDS)).sum() / wsum)


if __name__ == "__main__":
    SUBS = _os.environ.get("NDR_SUBS", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "submissions"))
    poisoned = load_sub(DATA + r"/sample_submission.csv")
    print("building clean proxy...")
    proxy = build_clean_proxy(poisoned)
    npr = sum(len(v) for v in proxy.values())
    print(f"clean proxy dets: {npr} (of {sum(len(v) for v in poisoned.values())} poisoned dets)")

    lb = {
        "submission_1_distill_unlearn_runC.csv": 169.36,
        "submission_2_distill_unlearn_runD_aggressive.csv": 155.35,
        "submission_3_concept_unlearn_F2.csv": 159.75,
        "submission_4_concept_unlearn_F3_mild.csv": 146.13,
        "submission_5_concept_retention_F4.csv": 157.99,
        "submission_6_F3_boost115.csv": 143.95,
    }
    for mode in ["iou0", "strict"]:
        print(f"\n=== overlap_mode={mode} ===")
        rows = []
        for fn, score in lb.items():
            sub = load_sub(SUBS + "\\" + fn)
            m = macadd(sub, proxy, mode)
            rows.append((fn, score, m))
            print(f"  {fn[:40]:40s} LB={score:7.2f} proxy={m:8.2f}")
        lbv = np.array([r[1] for r in rows])
        pxv = np.array([r[2] for r in rows])
        # Spearman
        rank_lb = np.argsort(np.argsort(lbv))
        rank_px = np.argsort(np.argsort(pxv))
        sp = np.corrcoef(rank_lb, rank_px)[0, 1]
        pe = np.corrcoef(lbv, pxv)[0, 1]
        print(f"  Spearman={sp:.3f}  Pearson={pe:.3f}")
