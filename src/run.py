"""Main CLI entry point for the relay label OCR experiment.

Usage examples
--------------
Train models:
    python run.py train --model yolo12    --epochs 50
    python run.py train --model fasterrcnn --epochs 10 --lr 0.005

Run a single pipeline combination:
    python run.py pipeline --model yolo12 --ocr tesseract --text PE514F03
    python run.py pipeline --model fasterrcnn --ocr easyocr --text PE014012

Run all 6 combinations and save results:
    python run.py experiment
    python run.py experiment --preprocessing binary --conf 0.5
"""

import argparse
import os
import sys

# Make src/ importable regardless of the working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paths import (
    YOLO_BASE_MODEL, YOLO_CUSTOM_MODEL, YOLO_DATA_CONFIG,
    FASTERRCNN_MODEL, TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
    TEST_DATASETS, MODELS_DIR,
)
from preprocessing import PREPROCESSING_METHODS


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_train(args) -> None:
    """Train a detection model and save the weights."""
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.model == "yolo12":
        from ultralytics import YOLO

        os.makedirs(os.path.dirname(YOLO_CUSTOM_MODEL), exist_ok=True)
        print(
            f"Training YOLOv12  |  epochs={args.epochs}  "
            f"imgsz={args.imgsz}  batch={args.batch}  device={device}"
        )
        model = YOLO(YOLO_BASE_MODEL)
        model.train(
            data=YOLO_DATA_CONFIG,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=0,
        )
        model.save(YOLO_CUSTOM_MODEL)
        print(f"Model saved → {YOLO_CUSTOM_MODEL}")

    elif args.model == "fasterrcnn":
        import torchvision
        from torch.utils.data import DataLoader
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn,
            FasterRCNN_ResNet50_FPN_Weights,
        )
        from torchvision.transforms import ToTensor
        from detection.dataset import VOCDataset

        device = torch.device(device)
        print(
            f"Training Faster R-CNN  |  epochs={args.epochs}  "
            f"batch={args.batch}  lr={args.lr}  device={device}"
        )

        dataset = VOCDataset(TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, transforms=ToTensor())
        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=True,
            collate_fn=lambda b: tuple(zip(*b)),
        )

        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = (
            torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, 2)
        )

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=0.0005,
        )
        model.to(device)
        model.train()

        for epoch in range(args.epochs):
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
            print(f"  Epoch [{epoch + 1}/{args.epochs}]  loss={epoch_loss:.4f}")

        os.makedirs(os.path.dirname(FASTERRCNN_MODEL), exist_ok=True)
        torch.save(model.state_dict(), FASTERRCNN_MODEL)
        print(f"Model saved → {FASTERRCNN_MODEL}")


def cmd_pipeline(args) -> None:
    """Run a single detector + OCR combination on a dataset directory."""
    import torch

    from detection.yolo import YoloDetector
    from detection.fasterrcnn import FasterRCNNDetector
    from ocr.tesseract_ocr import TesseractOCR
    from ocr.easy_ocr import EasyOCR
    from ocr.keras_ocr import KerasOCR
    from pipeline import Pipeline

    device = args.device

    if args.model == "yolo12":
        detector = YoloDetector(conf=args.conf, device=device)
    else:
        detector = FasterRCNNDetector(conf_threshold=args.conf, device=device)

    ocr_map = {
        "tesseract": TesseractOCR,
        "easyocr":   lambda: EasyOCR(gpu=(device != "cpu")),
        "keras":     KerasOCR,
    }
    ocr = ocr_map[args.ocr]()

    # Default input: the matching per-product test directory
    input_dir = args.input
    if input_dir is None:
        input_dir = TEST_DATASETS.get(args.text, (None, None))[0]
        if input_dir is None:
            sys.exit(f"Cannot infer --input directory for text '{args.text}'. "
                     "Please provide --input explicitly.")

    pipe = Pipeline(detector, ocr, preprocessing=args.preprocessing, debug=args.debug)
    result = pipe.run(input_dir, args.text)

    if args.debug:
        from paths import DEBUG_DIR
        print(f"Debug images saved → {DEBUG_DIR}")

    print(f"\n--- Pipeline Results ---")
    print(f"Detector:           {args.model}")
    print(f"OCR:                {args.ocr}")
    print(f"Preprocessing:      {args.preprocessing}")
    print(f"Text:               {args.text}")
    print(f"Correct relays:     {result.positive_relays}/{result.total_relays}")
    print(f"Accuracy per relay: {result.accuracy_per_relay:.4f}")
    print(f"Correct images:     {result.positive_images}/{result.total_images}")
    print(f"Accuracy per image: {result.accuracy_per_image:.4f}")
    print(f"Detect time:        {result.time_detect_ms:.1f} ms")
    print(f"OCR time:           {result.time_ocr_ms:.1f} ms")


def cmd_tune(args) -> None:
    """Hyperparameter search: train multiple configurations, keep the best."""
    from tuning import run_tuning

    run_tuning(model=args.model, device=args.device)


def cmd_experiment(args) -> None:
    """Evaluate all 6 detector × OCR combinations and save a CSV report."""
    from experiment import run_all_experiments

    run_all_experiments(
        preprocessing=args.preprocessing,
        conf=args.conf,
        device=args.device,
    )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Relay label OCR — end-to-end evaluation framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subs = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p_train = subs.add_parser("train", help="Train a detection model")
    p_train.add_argument(
        "--model", choices=["yolo12", "fasterrcnn"], required=True,
        help="Detection model to train",
    )
    p_train.add_argument("--epochs", "-e", type=int, default=50,
                         help="Training epochs (default: 50)")
    p_train.add_argument("--imgsz", type=int, default=640,
                         help="YOLOv12 input image size (default: 640)")
    p_train.add_argument("--batch", "-b", type=int, default=4,
                         help="Batch size (default: 4)")
    p_train.add_argument("--lr", type=float, default=0.005,
                         help="Learning rate for Faster R-CNN (default: 0.005)")
    p_train.add_argument("--device", "-d", default=None,
                         help="Device: 'cuda' or 'cpu' (default: auto)")
    p_train.set_defaults(func=cmd_train)

    # ---- pipeline ----
    p_pipe = subs.add_parser("pipeline", help="Run one detector + OCR combination")
    p_pipe.add_argument("--model", choices=["yolo12", "fasterrcnn"], default="yolo12")
    p_pipe.add_argument("--ocr", choices=["tesseract", "easyocr", "keras"],
                        default="tesseract")
    p_pipe.add_argument("--text", "-t", required=True,
                        help="Expected product number (e.g. PE514F03)")
    p_pipe.add_argument("--input", "-i", default=None,
                        help="Directory of .bmp images (default: auto from --text)")
    p_pipe.add_argument("--preprocessing", "-p", choices=PREPROCESSING_METHODS,
                        default="none")
    p_pipe.add_argument("--conf", type=float, default=0.5)
    p_pipe.add_argument("--device", "-d", default=None)
    p_pipe.add_argument("--debug", action="store_true",
                        help="Save detection boxes and PN crops to debug/")
    p_pipe.set_defaults(func=cmd_pipeline)

    # ---- tune ----
    p_tune = subs.add_parser(
        "tune",
        help="Hyperparameter search — train multiple configurations, keep the best",
    )
    p_tune.add_argument(
        "--model", choices=["yolo12", "fasterrcnn", "all"], default="all",
        help="Which architecture to tune (default: all)",
    )
    p_tune.add_argument("--device", "-d", default=None,
                        help="Device: 'cuda' or 'cpu' (default: auto)")
    p_tune.set_defaults(func=cmd_tune)

    # ---- experiment ----
    p_exp = subs.add_parser(
        "experiment",
        help="Evaluate all 6 detector × OCR combos and save CSV results",
    )
    p_exp.add_argument("--preprocessing", "-p", choices=PREPROCESSING_METHODS,
                       default="none")
    p_exp.add_argument("--conf", type=float, default=0.5)
    p_exp.add_argument("--device", "-d", default=None)
    p_exp.set_defaults(func=cmd_experiment)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
