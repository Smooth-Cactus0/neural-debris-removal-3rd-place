"""What poison does F3 still keep? Crop grid of residual >=0.2 non-long detections."""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


DATA = _os.environ["NDR_DATA"]
with open(HERE + r"/eval_dump_run_F3.json") as f:
    recs = json.load(f)["records"]

# kept, short (possible poison residue), sorted by kept conf desc
resid = [r for r in recs if r["c_new"] >= 0.2 and r["diag"] < 80]
resid.sort(key=lambda r: -r["c_new"])
print(f"kept short dets: {len(resid)} of {sum(1 for r in recs if r['diag'] < 80 and r['c_old'] >= 0.2)} short old dets")

fig, axes = plt.subplots(4, 6, figsize=(20, 14))
for ax, r in zip(axes.flat, resid[:24]):
    x, y, w, h = r["box"]
    img = np.array(Image.open(DATA + rf"\test_set\test_set\{r['tid']}.png"))
    pad = 25
    x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
    x1, y1 = min(1024, int(x + w + pad)), min(1024, int(y + h + pad))
    crop = img[y0:y1, x0:x1].astype(np.float64)
    lo, hi = np.percentile(crop, [1, 99.9])
    ax.imshow(np.clip((crop - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray", interpolation="nearest")
    ax.add_patch(mpatches.Rectangle((x - x0, y - y0), w, h, fill=False, ec="red", lw=1))
    ax.set_title(f"{r['tid']} {r['c_old']:.2f}->{r['c_new']:.2f} d={r['diag']:.0f}", fontsize=8)
    ax.axis("off")
plt.suptitle("F3: kept short detections (highest kept conf) - which are poison residue?")
plt.tight_layout()
plt.savefig(HERE + r"/f3_residual_short.png", dpi=100)
print("saved", HERE + r"/f3_residual_short.png")
