"""Calibrate a confidence boost for F3's kept detections.

Under the metric, for a kept real streak with clean conf c and ours d:
  d < c costs |c-d| (full); d >= c costs |d-c|/10 (cheap).
Proxy c ~ poisoned model conf (c_old). Simulates expected cost of
d' = min(1, k*d) over kept dets, split by labeled class, for a k grid.
Also reports the drift distribution to sanity-check the assumption.
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np


ns = {}
exec(open(HERE + r"/compare_labeled.py").read().split("for lab, name in")[0], ns)
labels_str, sample, new_conf, key = ns["labels_str"], ns["sample"], ns["new_conf"], ns["key"]

conf = new_conf["run_F3"]

# drift of KEPT dets by label
for lab in ["R", "P"]:
    pairs = []
    for i, s in labels_str.items():
        if s.rstrip("?") != lab:
            continue
        r = sample[i]
        d = conf.get(key(r))
        if d is not None and d >= 0.2:
            pairs.append((r["c_old"], d))
    pairs = np.array(pairs)
    if len(pairs):
        drift = pairs[:, 1] - pairs[:, 0]
        print(f"{lab}: kept n={len(pairs)} old_mean={pairs[:,0].mean():.3f} new_mean={pairs[:,1].mean():.3f} "
              f"kept-drift mean={drift.mean():+.3f} median={np.median(drift):+.3f} "
              f"frac_below_old={(drift<0).mean():.2f}")

# full-population kept drift (all records, not only labeled)
with open(HERE + r"/eval_dump_run_F3.json") as f:
    recs = json.load(f)["records"]
kept = [(r["c_old"], r["c_new"]) for r in recs if r["c_new"] >= 0.2]
kept = np.array(kept)
drift = kept[:, 1] - kept[:, 0]
print(f"\nALL kept dets (200-img sample): n={len(kept)} kept-drift mean={drift.mean():+.3f} "
      f"median={np.median(drift):+.3f} frac_below_old={(drift<0).mean():.2f}")

# simulate boost cost vs no-boost cost, using c_old as clean-conf proxy
# cost(d; c) = (c-d) if d<c else (d-c)/10   [matched pair, clean object]
# for poison-labeled kept dets: clean conf proxy = 0 (below 0.2) -> FP cost = d (or d/10 if
# asymmetric FN/FP rule applies; report both)
print("\nboost simulation on kept dets (labeled subset):")
print("k    real_cost  poisonFP(full)  poisonFP(/10)  total(full)")
for k in [1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5]:
    rc, pf = 0.0, 0.0
    for i, s in labels_str.items():
        lab = s.rstrip("?")
        r = sample[i]
        d = conf.get(key(r))
        if d is None or d < 0.2:
            continue
        db = min(1.0, k * d)
        c = r["c_old"]
        if lab == "R":
            rc += (c - db) if db < c else (db - c) / 10
        elif lab in ("P", "J"):
            pf += db
    print(f"{k:.2f}  {rc:9.3f}  {pf:14.3f}  {pf/10:13.3f}  {rc+pf:11.3f}")
