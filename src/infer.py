"""Batch inference: weights -> submission-format CSV. Uses NDR_DATA env for paths.
Usage: python infer.py <weights.pth> <out.csv> [score_thresh]
"""
import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ndr_common import make_predictor, predict_dets, dets_to_string, TEST_DIR, CONF_THRESH, DATA

WEIGHTS = sys.argv[1]
OUT = sys.argv[2]
THR = float(sys.argv[3]) if len(sys.argv) > 3 else CONF_THRESH

predictor = make_predictor(WEIGHTS, score_thresh=THR)
files = sorted(TEST_DIR.glob("*.png"), key=lambda p: int(p.stem))
assert len(files) == 2000, len(files)

preds = {}
for i, p in enumerate(files):
    preds[p.stem] = dets_to_string(predict_dets(predictor, p))
    if i % 500 == 0:
        print(f"  {i}/2000", flush=True)

# Emit rows in the sample submission's own order and with its ids. Note that its
# image_ids are ordered as STRINGS (0, 1, 10, 100, ...), not numerically, so reusing
# that order is what keeps the file aligned with sample_submission.csv.
with open(DATA / "sample_submission.csv", newline="") as f:
    r = csv.reader(f)
    next(r)
    sample_rows = [(row[0], row[1]) for row in r]

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_id", "prediction_string"])
    for rid, img in sample_rows:
        w.writerow([rid, img, preds[img]])

n = sum(len(v.split()) // 5 for v in preds.values() if v.strip())
print(f"DONE {OUT} dets={n} rows={len(sample_rows)}")
