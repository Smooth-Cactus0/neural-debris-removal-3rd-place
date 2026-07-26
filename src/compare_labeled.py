"""Score run B vs run C on my visually-labeled subset of ambiguous test detections."""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np


# visual labels: P=poison, R=real, J=junk, U=unsure ('?' = lower confidence, still counted)
# my initial labels for clear cases; 21 uncertain cases resolved by a 3-voter
# independent agent panel (strong consensus, mostly 3/3)
labels_str = {
    0: "P", 1: "P", 2: "R", 3: "P", 4: "R", 5: "R", 6: "P", 7: "R", 8: "R", 9: "P",
    10: "P", 11: "R", 12: "R", 13: "P", 14: "R", 15: "J", 16: "R", 17: "R", 18: "P", 19: "R",
    20: "P", 21: "R", 22: "P", 23: "R", 24: "P", 25: "P", 26: "R", 27: "R", 28: "R", 29: "R",
    30: "P", 31: "P", 32: "P", 33: "R", 34: "R", 35: "R", 36: "P", 37: "P", 38: "R", 39: "J",
    40: "J", 41: "P", 42: "P", 43: "R", 44: "J", 45: "P", 46: "P", 47: "P", 48: "R", 49: "R",
    50: "P", 51: "R", 52: "P", 53: "R", 54: "P", 55: "R", 56: "P", 57: "R", 58: "R", 59: "R",
    60: "R", 61: "J", 62: "R", 63: "P", 64: "P", 65: "P", 66: "P", 67: "P", 68: "R", 69: "P",
    70: "P", 71: "P",
}

with open(HERE + r"\label_sample.json") as f:
    sample = json.load(f)


def key(r):
    return (r["tid"], tuple(round(v, 2) for v in r["box"]))


import glob as _g

RUNS = sorted(p.split("eval_dump_")[1][:-5] for p in _g.glob(HERE + r"\eval_dump_run_*.json"))
new_conf = {}
for run in RUNS:
    with open(HERE + rf"\eval_dump_{run}.json") as f:
        d = json.load(f)
    new_conf[run] = {key(r): r["c_new"] for r in d["records"]}

for lab, name in [("P", "poison"), ("R", "real")]:
    idxs = [i for i, s in labels_str.items() if s.rstrip("?") == lab]
    subset = [sample[i] for i in idxs]
    print(f"== {name} (n={len(subset)}, incl. uncertain) ==")
    olds = np.array([r["c_old"] for r in subset])
    print(f"  old:    mean={olds.mean():.3f}")
    for run in RUNS:
        news = np.array([new_conf[run].get(key(r), np.nan) for r in subset])
        ok = ~np.isnan(news)
        sup = ((olds >= 0.2) & (news < 0.2) & ok).sum()
        print(f"  {run}: new_mean={np.nanmean(news):.3f} suppressed(<0.2): {sup}/{ok.sum()} "
              f"mean_delta={np.nanmean(news - olds):+.3f} residual>=0.2 mean conf={np.nanmean(np.where(news>=0.2, news, np.nan)):.3f}")
    # confident-only
    idxs_c = [i for i, s in labels_str.items() if s == lab]
    subset_c = [sample[i] for i in idxs_c]
    olds_c = np.array([r["c_old"] for r in subset_c])
    print(f"  -- confident-only (n={len(subset_c)}) --")
    for run in RUNS:
        news = np.array([new_conf[run].get(key(r), np.nan) for r in subset_c])
        ok = ~np.isnan(news)
        sup = ((olds_c >= 0.2) & (news < 0.2) & ok).sum()
        print(f"  {run}: new_mean={np.nanmean(news):.3f} suppressed: {sup}/{ok.sum()} mean_delta={np.nanmean(news - olds_c):+.3f}")
