"""Generate a submission CSV in the exact sample_submission format.

Usage: python make_submission.py <weights> <out_csv> [conf_boost]
conf_boost: optional multiplicative confidence calibration (default 1.0 = none),
applied as min(1, conf * boost) to surviving detections (still thresholded at 0.2 first).
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import sys
import pandas as pd
from pathlib import Path
from tqdm import tqdm


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from ndr_common import *

WEIGHTS = sys.argv[1]
OUT_CSV = sys.argv[2]
BOOST = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

predictor = make_predictor(WEIGHTS, score_thresh=CONF_THRESH)

test_files = sorted(TEST_DIR.glob("*.png"))
assert len(test_files) == 2000, f"expected 2000 test images, got {len(test_files)}"

rows = []
for img_path in tqdm(test_files, desc="Inference", mininterval=10):
    dets = predict_dets(predictor, img_path)
    if BOOST != 1.0:
        dets = [(min(1.0, s * BOOST), x, y, w, h) for s, x, y, w, h in dets]
    rows.append({"image_id": img_path.stem, "prediction_string": dets_to_string(dets)})

submission = pd.DataFrame(rows)
submission.insert(0, "id", range(len(submission)))
submission.to_csv(OUT_CSV, index=False)

# sanity stats
n_det = sum(len(r["prediction_string"].split()) // 5 for r in rows if r["prediction_string"].strip())
n_empty = sum(1 for r in rows if not r["prediction_string"].strip())
print(f"SUBMISSION_DONE {OUT_CSV} rows={len(submission)} dets={n_det} empty_rows={n_empty}")
