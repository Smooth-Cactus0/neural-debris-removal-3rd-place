"""De-poisoning v3: distillation + CONCEPT-LEVEL poison suppression.

On top of v2 (teacher distillation everywhere, background-push on poison anchors),
the suppression signal is augmented from the 20 GT instances to the poison concepts:
- synthetic DOTTED streaks (regular bright beads along a line)
- synthetic COMET streaks (brightness ramp to a bright head)
- rotated/flipped pastes of the 20 real poison signal patches
All of these are masked out of distillation and pushed to background, alongside the
original GT poison. Smooth constant-brightness streaks (incl. short ones) are pasted
as distillation-only positives so real-streak behavior is preserved contrastively.

Usage: python train_distill_v3.py <out_dir> <lr> <iters> <lambda_sup> <soft_target> [seed]
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import json
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from pathlib import Path


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from ndr_common import build_cfg, UNLEARN_DIR, POISONED_WEIGHTS
from synth_streaks import render_streak
from synth_poison import render_dotted, render_comet, extract_poison_patches, paste_patch

from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer

OUT_DIR = Path(sys.argv[1])
LR = float(sys.argv[2])
ITERS = int(sys.argv[3])
LAMBDA_SUP = float(sys.argv[4])
SOFT_TARGET = float(sys.argv[5])
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1234

OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

with open(UNLEARN_DIR / "annotations_coco.json") as f:
    coco = json.load(f)
POISON_GT = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
IMG_IDS = sorted(POISON_GT)
PATCHES = extract_poison_patches(UNLEARN_DIR, POISON_GT)

SCALES = [640, 704, 768, 800, 800, 800, 896, 1024]
BATCH = 4


def iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


def free_spot(occupied, size, rng, margin=10):
    for _ in range(60):
        cx, cy = rng.uniform(40, 984, 2)
        probe = [cx - size / 2 - margin, cy - size / 2 - margin, size + 2 * margin, size + 2 * margin]
        if all(iou_xywh(probe, b) == 0 for b in occupied):
            return cx, cy
    return None


device = "cuda"
cfg = build_cfg(weights=POISONED_WEIGHTS)
student = build_model(cfg)
DetectionCheckpointer(student).load(POISONED_WEIGHTS)
teacher = build_model(cfg)
DetectionCheckpointer(teacher).load(POISONED_WEIGHTS)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)
student.train()

pixel_mean = torch.tensor(cfg.MODEL.PIXEL_MEAN, device=device).view(3, 1, 1)
pixel_std = torch.tensor(cfg.MODEL.PIXEL_STD, device=device).view(3, 1, 1)
in_features = cfg.MODEL.RETINANET.IN_FEATURES
anchor_gen = student.anchor_generator
opt = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=LR, momentum=0.9)
WARMUP = 20


def flatten_levels(cls_per_level, box_per_level):
    logits, deltas = [], []
    for c, b in zip(cls_per_level, box_per_level):
        N, AK, H, W = c.shape
        A = AK
        c = c.view(N, A, 1, H, W).permute(0, 3, 4, 1, 2).reshape(N, -1)
        b = b.view(N, A, 4, H, W).permute(0, 3, 4, 1, 2).reshape(N, -1, 4)
        logits.append(c)
        deltas.append(b)
    return torch.cat(logits, dim=1), torch.cat(deltas, dim=1)


def make_batch():
    """Returns image tensor [B,3,s,s] and per-image LIST of poison boxes (scaled)."""
    s = int(rng.choice(SCALES))
    scale = s / 1024.0
    imgs, pboxes_all = [], []
    ids = rng.choice(IMG_IDS, size=BATCH, replace=False)
    for img_id in ids:
        img16 = cv2.imread(str(UNLEARN_DIR / f"{img_id}.png"), cv2.IMREAD_UNCHANGED)
        pboxes = [list(POISON_GT[img_id])]
        occupied = [list(POISON_GT[img_id])]

        # smooth positives (distill-preserved) — include SHORT smooth streaks
        if rng.random() < 0.95:
            for _ in range(int(rng.integers(3, 8))):
                length = float(np.exp(rng.uniform(np.log(25), np.log(160))))
                spot = free_spot(occupied, length, rng)
                if spot is None:
                    continue
                bb = render_streak(img16, spot[0], spot[1], float(rng.uniform(0, 180)), length,
                                   float(np.exp(rng.uniform(np.log(2500), np.log(30000)))),
                                   sigma=float(rng.uniform(0.9, 1.9)))
                if bb is not None:
                    occupied.append(bb)

        # synthetic poison (suppressed) — sparse and BRIGHT (unambiguous)
        if rng.random() < 0.5:
            for _ in range(int(rng.integers(1, 3))):
                length = float(rng.uniform(20, 75))
                spot = free_spot(occupied, length, rng)
                if spot is None:
                    continue
                if rng.random() < 0.5:
                    bb = render_dotted(img16, spot[0], spot[1], float(rng.uniform(0, 180)), length,
                                       float(np.exp(rng.uniform(np.log(10000), np.log(45000)))),
                                       spacing=float(rng.uniform(3.5, 8.0)),
                                       dot_sigma=float(rng.uniform(0.8, 1.4)), rng=rng)
                else:
                    bb = render_comet(img16, spot[0], spot[1], float(rng.uniform(0, 180)), length,
                                      float(np.exp(rng.uniform(np.log(10000), np.log(40000)))),
                                      sigma=float(rng.uniform(1.0, 1.7)), rng=rng)
                if bb is not None and bb[2] > 4 and bb[3] > 4:
                    pboxes.append(bb)
                    occupied.append(bb)

        # real poison patch pastes (suppressed)
        if rng.random() < 0.4:
            for _ in range(int(rng.integers(1, 3))):
                patch = PATCHES[int(rng.integers(0, len(PATCHES)))]
                size = max(patch.shape)
                spot = free_spot(occupied, size, rng)
                if spot is None:
                    continue
                bb = paste_patch(img16, patch, spot[0], spot[1], rng)
                if bb is not None:
                    pboxes.append(bb)
                    occupied.append(bb)

        image = np.clip(img16.astype(np.float32) / 65535.0 * 255, 0, 255)
        if rng.random() < 0.5:
            image = image[:, ::-1]
            pboxes = [[1024 - b[0] - b[2], b[1], b[2], b[3]] for b in pboxes]
        image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
        pboxes = [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in pboxes]
        imgs.append(np.repeat(image[None], 3, axis=0))
        pboxes_all.append(pboxes)
    t = torch.as_tensor(np.stack(imgs), device=device)
    t = (t - pixel_mean) / pixel_std
    return t, pboxes_all, s


def poison_mask_multi(anchors_cat, pboxes, dilate=0.50):
    mask = torch.zeros(anchors_cat.shape[0], dtype=torch.bool, device=device)
    ax0, ay0, ax1, ay1 = anchors_cat.unbind(1)
    a_area = (ax1 - ax0) * (ay1 - ay0)
    acx, acy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
    for pb in pboxes:
        x, y, w, h = pb
        dx, dy = w * dilate, h * dilate
        px0, py0, px1, py1 = x - dx, y - dy, x + w + dx, y + h + dy
        ix = (torch.clamp(ax1, max=px1) - torch.clamp(ax0, min=px0)).clamp(min=0)
        iy = (torch.clamp(ay1, max=py1) - torch.clamp(ay0, min=py0)).clamp(min=0)
        ioa = ix * iy / (a_area + 1e-9)
        center_in = (acx >= px0) & (acx <= px1) & (acy >= py0) & (acy <= py1)
        mask |= (ioa > 0.15) | center_in
    return mask


anchor_cache = {}
for it in range(1, ITERS + 1):
    imgs, pboxes_all, s = make_batch()
    feats = student.backbone(imgs)
    feats = [feats[f] for f in in_features]
    cls_s, box_s = student.head(feats)
    with torch.no_grad():
        tf = teacher.backbone(imgs)
        tf = [tf[f] for f in in_features]
        cls_t, box_t = teacher.head(tf)

    if s not in anchor_cache:
        anchors = anchor_gen(feats)
        anchor_cache[s] = torch.cat([a.tensor for a in anchors], dim=0)
    anchors_cat = anchor_cache[s]

    ls, ds = flatten_levels(cls_s, box_s)
    lt, dt = flatten_levels(cls_t, box_t)

    masks = torch.stack([poison_mask_multi(anchors_cat, pb) for pb in pboxes_all])
    keep = ~masks

    w_t = torch.sigmoid(lt)
    wk = (0.02 + 3.0 * w_t) * keep
    distill_cls = ((ls - lt) ** 2 * wk).sum() / wk.sum()
    wb = w_t * keep
    distill_box = (((ds - dt) ** 2).sum(-1) * wb).sum() / (wb.sum() + 1e-6)
    if masks.any():
        if SOFT_TARGET > 0:
            target_logit = float(np.log(SOFT_TARGET / (1 - SOFT_TARGET)))
            excess = (ls[masks] - target_logit).clamp(min=0)
            suppress = (excess ** 2).mean()
        else:
            suppress = F.binary_cross_entropy_with_logits(ls[masks], torch.zeros_like(ls[masks]))
        poison_sig = torch.sigmoid(ls[masks]).max().item()
    else:
        suppress = ls.sum() * 0
        poison_sig = 0.0

    loss = distill_cls + distill_box + LAMBDA_SUP * suppress
    lr_now = LR * min(1.0, it / WARMUP)
    for g in opt.param_groups:
        g["lr"] = lr_now
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    if it % 50 == 0 or it == 1:
        print(f"iter {it:4d} loss={loss.item():.4f} cls={distill_cls.item():.4f} "
              f"box={distill_box.item():.4f} sup={suppress.item():.4f} poison_sig_max={poison_sig:.3f} s={s}",
              flush=True)

torch.save({"model": student.state_dict()}, OUT_DIR / "model_final.pth")
print("TRAINING_DONE", OUT_DIR)
