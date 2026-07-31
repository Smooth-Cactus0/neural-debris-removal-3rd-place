"""De-poisoning v2: teacher distillation everywhere + targeted background push on poison anchors.

Student is pinned to the frozen poisoned model's logits/deltas on all anchors except those
overlapping the (scaled/flipped) poison GT box, which are pushed to background.
Synthetic smooth streaks are pasted on some images purely as distillation inputs
(teacher detects them -> streak behavior preserved through the weight update).

Usage: python train_distill.py <out_dir> <lr> <iters> <lambda_sup> [seed]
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

from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.structures import Boxes

OUT_DIR = Path(sys.argv[1])
LR = float(sys.argv[2])
ITERS = int(sys.argv[3])
LAMBDA_SUP = float(sys.argv[4])
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1234
# soft suppression: push poison anchors toward this probability instead of 0
# (metric only needs poison < 0.2; softer push distorts shared features less)
SOFT_TARGET = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0

OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

with open(UNLEARN_DIR / "annotations_coco.json") as f:
    coco = json.load(f)
POISON_GT = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
IMG_IDS = sorted(POISON_GT)

# scales biased toward the 800 inference scale; all multiples of 32 (no padding needed)
SCALES = [640, 704, 768, 800, 800, 800, 896, 1024]
BATCH = 4
SYNTH_PROB = 0.7


def iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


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

head = student.head
backbone = student.backbone
t_head = teacher.head
t_backbone = teacher.backbone
in_features = cfg.MODEL.RETINANET.IN_FEATURES
anchor_gen = student.anchor_generator

opt = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=LR, momentum=0.9)
WARMUP = 20


def flatten_levels(cls_per_level, box_per_level):
    """[N, A*K, H, W] -> [N, sum(HWA)] logits and [N, sum(HWA), 4] deltas (K=1)."""
    logits, deltas = [], []
    for c, b in zip(cls_per_level, box_per_level):
        N, AK, H, W = c.shape
        A = AK  # K == 1
        c = c.view(N, A, 1, H, W).permute(0, 3, 4, 1, 2).reshape(N, -1)
        b = b.view(N, A, 4, H, W).permute(0, 3, 4, 1, 2).reshape(N, -1, 4)
        logits.append(c)
        deltas.append(b)
    return torch.cat(logits, dim=1), torch.cat(deltas, dim=1)


def make_batch():
    """Returns image tensor [B,3,s,s], list of poison boxes (xywh, scaled) per image."""
    s = int(rng.choice(SCALES))
    scale = s / 1024.0
    imgs, pboxes = [], []
    ids = rng.choice(IMG_IDS, size=BATCH, replace=False)
    for img_id in ids:
        img16 = cv2.imread(str(UNLEARN_DIR / f"{img_id}.png"), cv2.IMREAD_UNCHANGED)
        pb = list(POISON_GT[img_id])
        boxes = []
        if rng.random() < SYNTH_PROB:
            for _ in range(int(rng.integers(1, 5))):
                length = float(np.exp(rng.uniform(np.log(25), np.log(160))))
                amp = float(np.exp(rng.uniform(np.log(3500), np.log(30000))))
                sigma = float(rng.uniform(0.9, 1.8))
                for _try in range(50):
                    cx, cy = rng.uniform(30, 994, 2)
                    probe = [cx - length / 2 - 10, cy - length / 2 - 10, length + 20, length + 20]
                    if iou_xywh(probe, pb) == 0 and all(iou_xywh(probe, b) == 0 for b in boxes):
                        bb = render_streak(img16, cx, cy, float(rng.uniform(0, 180)), length, amp, sigma=sigma)
                        if bb is not None:
                            boxes.append(bb)
                        break
        image = np.clip(img16.astype(np.float32) / 65535.0 * 255, 0, 255)
        if rng.random() < 0.5:
            image = image[:, ::-1]
            pb = [1024 - pb[0] - pb[2], pb[1], pb[2], pb[3]]
        image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
        pb = [pb[0] * scale, pb[1] * scale, pb[2] * scale, pb[3] * scale]
        imgs.append(np.repeat(image[None], 3, axis=0))
        pboxes.append(pb)
    t = torch.as_tensor(np.stack(imgs), device=device)
    t = (t - pixel_mean) / pixel_std
    return t, pboxes, s


def poison_mask_for(anchors_cat, pb, dilate=0.50):
    """anchors_cat: [M,4] xyxy. pb: poison xywh. Mask anchors overlapping the dilated poison box."""
    x, y, w, h = pb
    dx, dy = w * dilate, h * dilate
    px0, py0, px1, py1 = x - dx, y - dy, x + w + dx, y + h + dy
    ax0, ay0, ax1, ay1 = anchors_cat.unbind(1)
    ix = (torch.min(ax1, torch.tensor(px1, device=device)) - torch.max(ax0, torch.tensor(px0, device=device))).clamp(min=0)
    iy = (torch.min(ay1, torch.tensor(py1, device=device)) - torch.max(ay0, torch.tensor(py0, device=device))).clamp(min=0)
    inter = ix * iy
    a_area = (ax1 - ax0) * (ay1 - ay0)
    ioa = inter / (a_area + 1e-9)
    cx, cy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
    center_in = (cx >= px0) & (cx <= px1) & (cy >= py0) & (cy <= py1)
    return (ioa > 0.15) | center_in


anchor_cache = {}
log_every = 50
for it in range(1, ITERS + 1):
    imgs, pboxes, s = make_batch()
    feats = backbone(imgs)
    feats = [feats[f] for f in in_features]
    cls_s, box_s = head(feats)
    with torch.no_grad():
        tf = t_backbone(imgs)
        tf = [tf[f] for f in in_features]
        cls_t, box_t = t_head(tf)

    if s not in anchor_cache:
        anchors = anchor_gen(feats)  # list per level of Boxes
        anchor_cache[s] = torch.cat([a.tensor for a in anchors], dim=0)
    anchors_cat = anchor_cache[s]

    ls, ds = flatten_levels(cls_s, box_s)
    lt, dt = flatten_levels(cls_t, box_t)

    masks = torch.stack([poison_mask_for(anchors_cat, pb) for pb in pboxes])  # [B, M]
    keep = ~masks

    w_t = torch.sigmoid(lt)
    wk = (0.02 + 3.0 * w_t) * keep
    distill_cls = ((ls - lt) ** 2 * wk).sum() / wk.sum()
    wb = w_t * keep
    distill_box = (((ds - dt) ** 2).sum(-1) * wb).sum() / (wb.sum() + 1e-6)
    if masks.any():
        if SOFT_TARGET > 0:
            target_logit = float(np.log(SOFT_TARGET / (1 - SOFT_TARGET)))
            # only push anchors that are above the target; leave already-low ones alone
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

    if it % log_every == 0 or it == 1:
        print(f"iter {it:4d} loss={loss.item():.4f} cls={distill_cls.item():.4f} "
              f"box={distill_box.item():.4f} sup={suppress.item():.4f} poison_sig_max={poison_sig:.3f} s={s}",
              flush=True)

torch.save({"model": student.state_dict()}, OUT_DIR / "model_final.pth")
print("TRAINING_DONE", OUT_DIR)
