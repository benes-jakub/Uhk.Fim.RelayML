"""Hyperparameter search for detection models.

For each model architecture (YOLOv12, Faster R-CNN) a predefined grid of
hyperparameter combinations is trained and evaluated on the validation split.
The best configuration (highest recall@IoU0.5) is automatically copied to the
standard model path used by the rest of the pipeline.

All results — one row per trained configuration — are saved to a timestamped
CSV in results/.

Validation split
----------------
Both models are evaluated on the same 100 images from
  dataset/train/merged_yolo/images/val/
using ground-truth VOC XML annotations from
  dataset/train/merged/labels/
This ensures a fair, architecture-independent comparison.

Usage (from src/):
    python tuning.py
    python tuning.py --model yolo12 --device cuda
"""

import argparse
import csv
import glob
import os
import shutil
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.transforms import ToTensor

from paths import (
    YOLO_BASE_MODEL, YOLO_CUSTOM_MODEL, YOLO_DATA_CONFIG,
    FASTERRCNN_MODEL, TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
    RESULTS_DIR, MODELS_DIR, BASE_DIR,
)

# Validation images shared by both models
_VAL_IMAGES_DIR = os.path.join(
    BASE_DIR, 'dataset', 'train', 'merged_yolo', 'images', 'val'
)

# Temporary directory for models produced during tuning
_TUNE_YOLO_DIR       = os.path.join(MODELS_DIR, 'tuning', 'yolo')
_TUNE_FASTERRCNN_DIR = os.path.join(MODELS_DIR, 'tuning', 'fasterrcnn')

# IoU threshold used for all detection evaluation
_IOU_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Hyperparameter grids
# ---------------------------------------------------------------------------

YOLO_PARAM_GRID = [
    {"variant": "n", "epochs": 50,  "imgsz": 640, "batch": 4},
    {"variant": "n", "epochs": 100, "imgsz": 640, "batch": 4},
    {"variant": "s", "epochs": 50,  "imgsz": 640, "batch": 4},
    {"variant": "s", "epochs": 100, "imgsz": 640, "batch": 4},
    {"variant": "m", "epochs": 50,  "imgsz": 640, "batch": 2},
    {"variant": "m", "epochs": 100, "imgsz": 640, "batch": 2},
]

FASTERRCNN_PARAM_GRID = [
    {"epochs": 10, "lr": 0.005, "batch": 2},
    {"epochs": 20, "lr": 0.005, "batch": 2},
    {"epochs": 10, "lr": 0.001, "batch": 2},
    {"epochs": 20, "lr": 0.001, "batch": 2},
    {"epochs": 10, "lr": 0.005, "batch": 4},
    {"epochs": 20, "lr": 0.005, "batch": 4},
]


# ---------------------------------------------------------------------------
# Result data class
# ---------------------------------------------------------------------------

@dataclass
class TuneResult:
    """Metrics for one trained model configuration.

    Attributes:
        model: Architecture name ('yolo12' or 'fasterrcnn').
        variant: YOLO variant letter (n/s/m) or '-' for Faster R-CNN.
        epochs: Number of training epochs.
        lr: Learning rate (Faster R-CNN only).
        batch: Batch size.
        imgsz: Input image size (YOLO only).
        recall: Recall@IoU0.5 on the val split.
        precision: Precision@IoU0.5 on the val split.
        f1: F1 score on the val split.
        map50: mAP@0.5 from YOLO's native validator (0.0 for Faster R-CNN).
        train_time_s: Wall-clock training time in seconds.
        eval_time_s: Wall-clock evaluation time in seconds.
        model_path: Path where this configuration's weights were saved.
    """

    model: str
    variant: str
    epochs: int
    lr: float
    batch: int
    imgsz: int
    recall: float
    precision: float
    f1: float
    map50: float
    train_time_s: float
    eval_time_s: float
    model_path: str


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou(box_a: list, box_b: list) -> float:
    """Compute Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _parse_gt_boxes(xml_path: str) -> list[list[int]]:
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        boxes.append([
            int(bbox.find("xmin").text), int(bbox.find("ymin").text),
            int(bbox.find("xmax").text), int(bbox.find("ymax").text),
        ])
    return boxes


def _eval_detection(
    pred_boxes_per_image: list[list],
    gt_boxes_per_image: list[list],
) -> tuple[float, float, float]:
    """Compute precision, recall, F1 @ IoU0.5 over a collection of images.

    Returns:
        Tuple (precision, recall, f1).
    """
    tp = fp = fn = 0
    for pred_boxes, gt_boxes in zip(pred_boxes_per_image, gt_boxes_per_image):
        matched_gt: set[int] = set()
        for pred in pred_boxes:
            best_iou, best_idx = 0.0, -1
            for i, gt in enumerate(gt_boxes):
                if i in matched_gt:
                    continue
                iou = _iou(pred, gt)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou >= _IOU_THRESHOLD:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return precision, recall, f1


def _collect_val_gt() -> tuple[list[str], list[list]]:
    """Return (image_paths, gt_boxes_list) for all val images that have a
    matching XML annotation."""
    img_paths = sorted(glob.glob(os.path.join(_VAL_IMAGES_DIR, "*.bmp")))
    valid_paths, gt_all = [], []
    for p in img_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        xml = os.path.join(TRAIN_LABELS_DIR, f"{stem}.xml")
        if os.path.exists(xml):
            valid_paths.append(p)
            gt_all.append(_parse_gt_boxes(xml))
    return valid_paths, gt_all


# ---------------------------------------------------------------------------
# YOLO tuning
# ---------------------------------------------------------------------------

def tune_yolo(
    param_grid: list[dict] | None = None,
    device: str | None = None,
) -> list[TuneResult]:
    """Train and evaluate every YOLO configuration in *param_grid*.

    Returns list of TuneResult sorted by recall (best first).
    Copies the best weights to YOLO_CUSTOM_MODEL.
    """
    if param_grid is None:
        param_grid = YOLO_PARAM_GRID
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from ultralytics import YOLO

    os.makedirs(_TUNE_YOLO_DIR, exist_ok=True)
    val_paths, gt_all = _collect_val_gt()
    results: list[TuneResult] = []
    best: TuneResult | None = None

    for i, params in enumerate(param_grid):
        variant = params.get("variant", "n")
        save_path = os.path.join(
            _TUNE_YOLO_DIR,
            f"run{i:02d}_v{variant}_e{params['epochs']}_imgsz{params['imgsz']}.pt",
        )
        print(
            f"\n  [YOLO {i + 1}/{len(param_grid)}] "
            f"variant={variant}  epochs={params['epochs']}  "
            f"imgsz={params['imgsz']}  batch={params['batch']}"
        )

        # --- training ---
        t0 = time.time()
        model = YOLO(f"yolo12{variant}.pt")
        model.train(
            data=YOLO_DATA_CONFIG,
            epochs=params["epochs"],
            imgsz=params["imgsz"],
            batch=params["batch"],
            device=device,
            workers=0,
            verbose=False,
        )
        train_time = time.time() - t0
        model.save(save_path)

        # --- native YOLO validation (mAP50) ---
        t1 = time.time()
        metrics = model.val(data=YOLO_DATA_CONFIG, device=device, verbose=False)
        map50 = float(metrics.box.map50)

        # --- IoU-based evaluation on val images (same metric as Faster R-CNN) ---
        pred_all = []
        for img_path in val_paths:
            preds = model.predict(img_path, conf=0.5, verbose=False, save=False)
            boxes = preds[0].boxes.xyxy.cpu().numpy().tolist() if preds else []
            pred_all.append(boxes)
        eval_time = time.time() - t1

        precision, recall, f1 = _eval_detection(pred_all, gt_all)

        r = TuneResult(
            model="yolo12",
            variant=variant,
            epochs=params["epochs"],
            lr=0.0,
            batch=params["batch"],
            imgsz=params["imgsz"],
            recall=round(recall, 4),
            precision=round(precision, 4),
            f1=round(f1, 4),
            map50=round(map50, 4),
            train_time_s=round(train_time, 1),
            eval_time_s=round(eval_time, 1),
            model_path=save_path,
        )
        results.append(r)
        print(
            f"    recall={recall:.4f}  precision={precision:.4f}  "
            f"f1={f1:.4f}  mAP50={map50:.4f}"
        )

        if best is None or recall > best.recall:
            best = r

    if best:
        os.makedirs(os.path.dirname(YOLO_CUSTOM_MODEL), exist_ok=True)
        shutil.copy2(best.model_path, YOLO_CUSTOM_MODEL)
        print(
            f"\n  Best YOLO: variant={best.variant} epochs={best.epochs} "
            f"recall={best.recall:.4f}  → {YOLO_CUSTOM_MODEL}"
        )

    return sorted(results, key=lambda r: r.recall, reverse=True)


# ---------------------------------------------------------------------------
# Faster R-CNN tuning
# ---------------------------------------------------------------------------

def tune_fasterrcnn(
    param_grid: list[dict] | None = None,
    device: str | None = None,
) -> list[TuneResult]:
    """Train and evaluate every Faster R-CNN configuration in *param_grid*.

    Returns list of TuneResult sorted by recall (best first).
    Copies the best weights to FASTERRCNN_MODEL.
    """
    if param_grid is None:
        param_grid = FASTERRCNN_PARAM_GRID
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from torch.utils.data import DataLoader
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn,
        FasterRCNN_ResNet50_FPN_Weights,
    )
    from detection.dataset import VOCDataset

    device = torch.device(device)
    os.makedirs(_TUNE_FASTERRCNN_DIR, exist_ok=True)
    val_paths, gt_all = _collect_val_gt()
    transform = ToTensor()
    results: list[TuneResult] = []
    best: TuneResult | None = None

    for i, params in enumerate(param_grid):
        save_path = os.path.join(
            _TUNE_FASTERRCNN_DIR,
            f"run{i:02d}_e{params['epochs']}_lr{params['lr']}_b{params['batch']}.pt",
        )
        print(
            f"\n  [Faster R-CNN {i + 1}/{len(param_grid)}] "
            f"epochs={params['epochs']}  lr={params['lr']}  batch={params['batch']}"
        )

        # --- training ---
        t0 = time.time()
        dataset = VOCDataset(TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, transforms=transform)
        loader = DataLoader(
            dataset,
            batch_size=params["batch"],
            shuffle=True,
            collate_fn=lambda b: tuple(zip(*b)),
        )

        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = (
            torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, 2
            )
        )
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=params["lr"],
            momentum=0.9,
            weight_decay=0.0005,
        )
        model.to(device)
        model.train()

        for epoch in range(params["epochs"]):
            epoch_loss = 0.0
            for images, targets in loader:
                images  = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                losses = sum(loss_dict.values())
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()
                epoch_loss = losses.item()
            print(f"    Epoch [{epoch + 1}/{params['epochs']}]  loss={epoch_loss:.4f}")

        torch.save(model.state_dict(), save_path)
        train_time = time.time() - t0

        # --- IoU-based evaluation on val images ---
        t1 = time.time()
        model.eval()
        pred_all = []
        for img_path in val_paths:
            image = Image.open(img_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                prediction = model(tensor)
            boxes  = prediction[0]["boxes"].cpu().numpy()
            scores = prediction[0]["scores"].cpu().numpy()
            pred_all.append(boxes[scores > 0.5].tolist())
        eval_time = time.time() - t1

        precision, recall, f1 = _eval_detection(pred_all, gt_all)

        r = TuneResult(
            model="fasterrcnn",
            variant="-",
            epochs=params["epochs"],
            lr=params["lr"],
            batch=params["batch"],
            imgsz=0,
            recall=round(recall, 4),
            precision=round(precision, 4),
            f1=round(f1, 4),
            map50=0.0,
            train_time_s=round(train_time, 1),
            eval_time_s=round(eval_time, 1),
            model_path=save_path,
        )
        results.append(r)
        print(
            f"    recall={recall:.4f}  precision={precision:.4f}  f1={f1:.4f}"
        )

        if best is None or recall > best.recall:
            best = r

    if best:
        os.makedirs(os.path.dirname(FASTERRCNN_MODEL), exist_ok=True)
        shutil.copy2(best.model_path, FASTERRCNN_MODEL)
        print(
            f"\n  Best Faster R-CNN: epochs={best.epochs} lr={best.lr} "
            f"recall={best.recall:.4f}  → {FASTERRCNN_MODEL}"
        )

    return sorted(results, key=lambda r: r.recall, reverse=True)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "model", "variant", "epochs", "lr", "batch", "imgsz",
    "recall", "precision", "f1", "map50",
    "train_time_s", "eval_time_s", "model_path",
]


def run_tuning(
    model: str = "all",
    device: str | None = None,
) -> list[TuneResult]:
    """Run hyperparameter search for one or both detection architectures.

    Args:
        model: Which architecture to tune: 'yolo12', 'fasterrcnn', or 'all'.
        device: Torch device string ('cuda' / 'cpu'). Auto-detected if None.

    Returns:
        Combined list of TuneResult for every trained configuration,
        sorted by recall (best first within each architecture).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(RESULTS_DIR, f"tuning_{timestamp}.csv")

    all_results: list[TuneResult] = []

    if model in ("yolo12", "all"):
        print("\n=== Tuning YOLOv12 ===")
        print(f"  {len(YOLO_PARAM_GRID)} configurations")
        all_results += tune_yolo(device=device)

    if model in ("fasterrcnn", "all"):
        print("\n=== Tuning Faster R-CNN ===")
        print(f"  {len(FASTERRCNN_PARAM_GRID)} configurations")
        all_results += tune_fasterrcnn(device=device)

    if all_results:
        with open(results_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            for r in all_results:
                writer.writerow({
                    "model": r.model, "variant": r.variant,
                    "epochs": r.epochs, "lr": r.lr,
                    "batch": r.batch, "imgsz": r.imgsz,
                    "recall": r.recall, "precision": r.precision,
                    "f1": r.f1, "map50": r.map50,
                    "train_time_s": r.train_time_s, "eval_time_s": r.eval_time_s,
                    "model_path": r.model_path,
                })
        print(f"\nTuning results saved → {results_path}")

    _print_summary(all_results)
    return all_results


def _print_summary(results: list[TuneResult]) -> None:
    if not results:
        return
    print("\n=== Summary (sorted by recall) ===")
    print(f"  {'Model':<12} {'Variant':<8} {'Epochs':>6} {'LR':>7} "
          f"{'Batch':>5} {'Recall':>7} {'Precision':>10} {'F1':>7} {'mAP50':>7}")
    print("  " + "-" * 70)
    for r in sorted(results, key=lambda x: x.recall, reverse=True):
        print(
            f"  {r.model:<12} {r.variant:<8} {r.epochs:>6} {r.lr:>7.4f} "
            f"{r.batch:>5} {r.recall:>7.4f} {r.precision:>10.4f} "
            f"{r.f1:>7.4f} {r.map50:>7.4f}"
        )


# ---------------------------------------------------------------------------
# Stand-alone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for relay logo detection models."
    )
    parser.add_argument(
        "--model", choices=["yolo12", "fasterrcnn", "all"], default="all",
        help="Which architecture to tune (default: all)",
    )
    parser.add_argument(
        "--device", "-d", default=None,
        help="Torch device: 'cuda' or 'cpu' (default: auto)",
    )
    args = parser.parse_args()
    run_tuning(model=args.model, device=args.device)
