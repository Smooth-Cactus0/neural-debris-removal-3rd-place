"""Batch inference: weights -> submission-format CSV. Uses NDR_DATA env for paths.
Usage: python infer.py <weights.pth> <out.csv> [score_thresh]
"""
import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ndr_common import make_predictor, predict_dets, dets_to_string, TEST_DIR, CONF_THRESH

WEIGHTS = sys.argv[1]
OUT = sys.argv[2]
THR = float(sys.argv[3]) if len(sys.argv) > 3 else CONF_THRESH

predictor = make_predictor(WEIGHTS, score_thresh=THR)
files = sorted(TEST_DIR.glob("*.png"), key=lambda p: int(p.stem))
assert len(files) == 2000, len(files)

rows = []
for i, p in enumerate(files):
    dets = predict_dets(predictor, p)
    rows.append((p.stem, dets_to_string(dets)))
    if i % 500 == 0:
        print(f"  {i}/2000", flush=True)

# write in NUMERIC image order with id=row index (post-process reorders to sample order later)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_id", "prediction_string"])
    for i, (img, pred) in enumerate(rows):
        w.writerow([i, img, pred])
n = sum(len(r[1].split()) // 5 for r in rows if r[1].strip())
print(f"DONE {OUT} dets={n}")
