"""Write the two final submissions from the ensemble consensus analysis:
  Sub 9 (aggressive, sub-140 shot): consensus>=2 set, smart per-detection confidence
        (F3-confident reals -> clean/poisoned conf; F3-suppressed residue -> quiet).
  Sub 10 (safe): consensus>=2 set, F3 conf x1.15 (proven confidence on a cleaner set).
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from ensemble import load_all, match_conf, ALL_IDS

SUBS = _os.environ.get("NDR_SUBS", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "submissions"))
subs, poisoned = load_all()
F3 = subs["F3"]
STRONG = ("F2", "F3", "F4")


def votes_for(box, img, thr=0.5):
    return sum(1 for m in STRONG if match_conf(subs[m].get(img, []), box, thr) >= 0.2)


def build_smart(gate=0.35):
    out = {}
    for img in ALL_IDS:
        keep = []
        for d in poisoned.get(img, []):
            if votes_for(d, img) < 2:
                continue
            f3c = match_conf(F3.get(img, []), d, 0.5)
            c = d[0] if f3c >= gate else min(f3c * 1.15, d[0])
            keep.append((min(1.0, c), d[1], d[2], d[3], d[4]))
        out[img] = keep
    return out


def build_f3boost(boost=1.15):
    out = {}
    for img in ALL_IDS:
        keep = []
        for d in poisoned.get(img, []):
            if votes_for(d, img) < 2:
                continue
            f3c = match_conf(F3.get(img, []), d, 0.5) or d[0]
            keep.append((min(1.0, f3c * boost), d[1], d[2], d[3], d[4]))
        out[img] = keep
    return out


DATA = _os.environ["NDR_DATA"]
# exact row order (id, image_id) from the sample submission
SAMPLE_ROWS = []
with open(DATA + r"/sample_submission.csv", newline="") as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        SAMPLE_ROWS.append((row[0], row[1]))


def write_sub(path, sub, min_conf=0.2):
    n_det = n_empty = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "image_id", "prediction_string"])
        for rid, img in SAMPLE_ROWS:
            dets = sorted([d for d in sub.get(img, []) if d[0] >= min_conf], reverse=True)
            if not dets:
                w.writerow([rid, img, " "])
                n_empty += 1
                continue
            parts = []
            for c, x, y, wd, h in dets:
                parts.extend([f"{c:.6f}", f"{x:.2f}", f"{y:.2f}", f"{wd:.2f}", f"{h:.2f}"])
                n_det += 1
            w.writerow([rid, img, " ".join(parts)])
    print(f"wrote {path}: dets={n_det} empty={n_empty}")


write_sub(SUBS + r"/submission_9_consensus_smart.csv", build_smart(0.35))
write_sub(SUBS + r"/submission_10_consensus_f3boost.csv", build_f3boost(1.15))
