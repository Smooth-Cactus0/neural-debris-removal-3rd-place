"""Ensemble / consensus tooling + a maCADD proxy calibrated on all 8 known LB points.

Key idea for a cleaner detection set: a detection the strong de-poisoned models
(F2/F3/F4) mostly SUPPRESSED is likely poison; one they mostly KEEP is likely real.
Use that (a) to build a better clean-model proxy, and (b) to prune F3's false positives.
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import os
import sys
import numpy as np


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from macadd_proxy import load_sub, iou, THRESHOLDS

DATA = _os.environ["NDR_DATA"]
SUBS = _os.environ.get("NDR_SUBS", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "submissions"))
LB = {
    "C": ("submission_1_distill_unlearn_runC.csv", 169.36),
    "D": ("submission_2_distill_unlearn_runD_aggressive.csv", 155.35),
    "F2": ("submission_3_concept_unlearn_F2.csv", 159.75),
    "F3": ("submission_4_concept_unlearn_F3_mild.csv", 146.13),
    "F4": ("submission_5_concept_retention_F4.csv", 157.99),
    "F3x115": ("submission_6_F3_boost115.csv", 143.95),
    "F3_len_safe": ("submission_7_F3_longmax_safe.csv", 145.67),
    "F3_len_aggr": ("submission_8_F3_recover_aggressive.csv", 148.52),
}
ALL_IDS = [str(i) for i in range(2000)]


def load_all():
    subs = {k: load_sub(os.path.join(SUBS, v[0])) for k, v in LB.items()}
    poisoned = load_sub(DATA + r"/sample_submission.csv")
    return subs, poisoned


def match_conf(dets, box, thr=0.5):
    """Max conf among dets matching box at IoU>=thr, else 0."""
    best = 0.0
    for d in dets:
        if iou(d, box) >= thr and d[0] > best:
            best = d[0]
    return best


def build_clean_proxy_ensemble(poisoned, subs, strong=("F2", "F3", "F4"), min_keep=2, thr=0.5):
    """Poisoned detection kept as 'clean/real' if >= min_keep strong models also keep it
    (matching det >= 0.2). Confidence = poisoned (clean estimate for real streaks)."""
    proxy = {}
    for img in ALL_IDS:
        pd = poisoned.get(img, [])
        keep = []
        for d in pd:
            votes = sum(1 for m in strong if match_conf(subs[m].get(img, []), d, thr) >= 0.2)
            if votes >= min_keep:
                keep.append(d)
        proxy[img] = keep
    return proxy


def macadd(pred, clean_proxy, overlap_mode="iou0"):
    tot = np.zeros(len(THRESHOLDS))
    for img in clean_proxy:
        clean = clean_proxy[img]
        dep = pred.get(img, [])
        if clean and dep:
            M = np.array([[iou(cb, db) for db in dep] for cb in clean])
        else:
            M = np.zeros((len(clean), len(dep)))
        for ti, t in enumerate(THRESHOLDS):
            cost = 0.0
            mc, md = set(), set()
            pairs = [(M[i, j], i, j) for i in range(len(clean)) for j in range(len(dep)) if M[i, j] >= t]
            pairs.sort(reverse=True)
            for _, i, j in pairs:
                if i in mc or j in md:
                    continue
                mc.add(i); md.add(j)
                cc, cd = clean[i][0], dep[j][0]
                d = cc - cd
                cost += abs(d) / 10 if cd >= cc else abs(d)
            for i in range(len(clean)):
                if i not in mc:
                    cost += clean[i][0]
            for j in range(len(dep)):
                if j in md:
                    continue
                if overlap_mode == "iou0":
                    ov = any(M[i, j] > 0 for i in range(len(clean)))
                else:
                    ov = any(M[i, j] >= t for i in range(len(clean)))
                if not ov:
                    cost += dep[j][0]
            tot[ti] += cost
    return float((tot * np.array(THRESHOLDS)).sum() / sum(THRESHOLDS))


if __name__ == "__main__":
    subs, poisoned = load_all()
    print("building ensemble clean-proxy...")
    # grid over proxy config; pick the one best correlated with the 8 LB points
    best = None
    for min_keep in [1, 2, 3]:
        for mode in ["iou0", "strict"]:
            proxy = build_clean_proxy_ensemble(poisoned, subs, min_keep=min_keep)
            names, lbv, pxv = [], [], []
            for k, (fn, score) in LB.items():
                names.append(k); lbv.append(score); pxv.append(macadd(subs[k], proxy, mode))
            lbv, pxv = np.array(lbv), np.array(pxv)
            pe = np.corrcoef(lbv, pxv)[0, 1]
            rank = lambda a: np.argsort(np.argsort(a))
            sp = np.corrcoef(rank(lbv), rank(pxv))[0, 1]
            # check boost ordering reproduced: F3x115 < F3 < F3_len_safe < F3_len_aggr
            d = dict(zip(names, pxv))
            boost_ok = d["F3x115"] < d["F3"] and d["F3"] < d["F3_len_aggr"]
            npx = sum(len(v) for v in proxy.values())
            print(f"min_keep={min_keep} mode={mode} proxy_dets={npx} Pearson={pe:.3f} Spearman={sp:.3f} boost_ok={boost_ok}")
            print("   " + "  ".join(f"{k}:{d[k]:.0f}" for k in names))
            if best is None or pe > best[0]:
                best = (pe, min_keep, mode)
    print("\nbest config:", best)
