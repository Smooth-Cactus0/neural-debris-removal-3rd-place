"""De-poisoning fine-tune: empty-label unlearning + synthetic clean-streak replay.

Usage: python train_depoison.py <out_dir> <base_lr> <max_iter> <synth_prob> [freeze_backbone]
"""
import os as _os

# Paths come from the environment so the code is machine-independent:
#   NDR_DATA - the competition data directory (unlearn_set/, test_set/, poisoned_model/)
#   NDR_OUT  - where runs, checkpoints and intermediate artefacts are written
HERE = _os.environ.get("NDR_OUT", _os.path.dirname(_os.path.abspath(__file__)))
import copy
import json
import sys
import numpy as np
import cv2
import torch
from pathlib import Path


sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from ndr_common import build_cfg, UNLEARN_DIR, POISONED_WEIGHTS
from synth_streaks import render_streak

from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_train_loader
from detectron2.engine import DefaultTrainer
from detectron2.structures import Boxes, Instances

OUT_DIR = sys.argv[1]
BASE_LR = float(sys.argv[2])
MAX_ITER = int(sys.argv[3])
SYNTH_PROB = float(sys.argv[4])
FREEZE_BACKBONE = len(sys.argv) > 5 and sys.argv[5] == "freeze"

with open(UNLEARN_DIR / "annotations_coco.json") as f:
    coco = json.load(f)
POISON_GT = {a["image_id"]: a["bbox"] for a in coco["annotations"]}

SCALES = [640, 672, 704, 736, 768, 800, 900, 1024]


def iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


class DepoisonMapper:
    """Loads a 16-bit unlearn image; with prob synth_prob pastes labeled synthetic
    clean streaks (poison always stays unlabeled background); multi-scale resize."""

    def __init__(self, synth_prob):
        self.synth_prob = synth_prob
        self.rng = np.random.default_rng(1234)

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        rng = self.rng
        img16 = cv2.imread(dataset_dict["file_name"], cv2.IMREAD_UNCHANGED)
        img_id = dataset_dict["image_id"]
        boxes = []
        if rng.random() < self.synth_prob:
            n = rng.integers(1, 5)
            for _ in range(n):
                length = float(np.exp(rng.uniform(np.log(35), np.log(160))))
                amp = float(np.exp(rng.uniform(np.log(3500), np.log(30000))))
                sigma = float(rng.uniform(1.0, 1.7))
                for _try in range(50):
                    cx, cy = rng.uniform(30, 994, 2)
                    bb_probe = [cx - length / 2 - 10, cy - length / 2 - 10, length + 20, length + 20]
                    if iou(bb_probe, POISON_GT[img_id]) == 0 and all(iou(bb_probe, b) == 0 for b in boxes):
                        break
                else:
                    continue
                ang = float(rng.uniform(0, 180))
                bb = render_streak(img16, cx, cy, ang, length, amp, sigma=sigma)
                if bb is not None and bb[2] > 4 and bb[3] > 4:
                    boxes.append(bb)

        image = img16.astype(np.float32) / 65535.0
        image = np.clip(image * 255, 0, 255).astype(np.float32)

        # random horizontal flip
        if rng.random() < 0.5:
            image = image[:, ::-1]
            boxes = [[1024 - b[0] - b[2], b[1], b[2], b[3]] for b in boxes]
        # multi-scale resize
        s = int(rng.choice(SCALES))
        scale = s / 1024.0
        image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
        boxes = [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in boxes]

        image3 = np.repeat(image[:, :, None], 3, axis=2)
        dataset_dict["image"] = torch.as_tensor(image3.transpose(2, 0, 1).copy())
        dataset_dict["height"] = dataset_dict["width"] = s

        inst = Instances((s, s))
        if boxes:
            xyxy = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], dtype=np.float32)
        else:
            xyxy = np.zeros((0, 4), dtype=np.float32)
        inst.gt_boxes = Boxes(torch.as_tensor(xyxy))
        inst.gt_classes = torch.zeros(len(boxes), dtype=torch.int64)
        dataset_dict["instances"] = inst
        return dataset_dict


DATASET = "unlearn_depoison"
dicts = [
    {
        "file_name": str(UNLEARN_DIR / im["file_name"]),
        "height": im["height"],
        "width": im["width"],
        "image_id": im["id"],
        "annotations": [],
    }
    for im in coco["images"]
]
DatasetCatalog.register(DATASET, lambda: dicts)
MetadataCatalog.get(DATASET).set(thing_classes=["object"])


class DepoisonTrainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(
            cfg, mapper=DepoisonMapper(SYNTH_PROB), dataset=DatasetCatalog.get(DATASET)
        )


def main():
    cfg = build_cfg(weights=POISONED_WEIGHTS)
    cfg.DATASETS.TRAIN = (DATASET,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = BASE_LR
    cfg.SOLVER.MAX_ITER = MAX_ITER
    cfg.SOLVER.STEPS = []
    cfg.SOLVER.WARMUP_ITERS = 20
    cfg.SOLVER.WARMUP_FACTOR = 0.05
    cfg.SOLVER.CHECKPOINT_PERIOD = 10 ** 9  # only final
    if FREEZE_BACKBONE:
        cfg.MODEL.BACKBONE.FREEZE_AT = 5
    cfg.OUTPUT_DIR = OUT_DIR
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    trainer = DepoisonTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    print("TRAINING_DONE", OUT_DIR)


if __name__ == "__main__":
    main()
