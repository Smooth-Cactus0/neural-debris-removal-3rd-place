"""Sanity-check a submission CSV against the sample submission format.

Usage: python check_submission.py <submission.csv>
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import csv
import sys

SAMPLE = _os.path.join(_os.environ["NDR_DATA"], "sample_submission.csv")
SUB = sys.argv[1]


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


h_ref, ref = load(SAMPLE)
h_sub, sub = load(SUB)

errors = []
if h_sub != h_ref:
    errors.append(f"header mismatch: {h_sub} vs {h_ref}")
if len(sub) != len(ref):
    errors.append(f"row count {len(sub)} != {len(ref)}")
for i, (r_ref, r_sub) in enumerate(zip(ref, sub)):
    if r_sub[0] != r_ref[0] or r_sub[1] != r_ref[1]:
        errors.append(f"row {i}: id/image_id mismatch {r_sub[:2]} vs {r_ref[:2]}")
        break

n_det, n_empty, bad = 0, 0, 0
min_conf, max_conf = 1e9, -1e9
for r in sub:
    p = r[2]
    if p.strip() == "":
        n_empty += 1
        if p != " ":
            errors.append(f"empty cell for image {r[1]} is {p!r}, expected single space")
        continue
    vals = p.split()
    if len(vals) % 5 != 0:
        errors.append(f"image {r[1]}: {len(vals)} values not divisible by 5")
        continue
    for i in range(0, len(vals), 5):
        c, x, y, w, h = map(float, vals[i:i + 5])
        n_det += 1
        min_conf, max_conf = min(min_conf, c), max(max_conf, c)
        if not (0 <= c <= 1 and 0 <= x <= 1024 and 0 <= y <= 1024 and 0 < w <= 1024 and 0 < h <= 1024
                and x + w <= 1024.01 and y + h <= 1024.01):
            bad += 1

print(f"rows={len(sub)} dets={n_det} empty={n_empty} conf_range=[{min_conf:.3f},{max_conf:.3f}] bad_boxes={bad}")
print("ERRORS:" if errors else "FORMAT OK", *errors[:10], sep="\n")
