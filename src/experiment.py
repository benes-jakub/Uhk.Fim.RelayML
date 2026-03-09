"""Experiment runner — evaluates all detector × OCR combinations.

Usage (from src/):
    python experiment.py
    python experiment.py --preprocessing none --conf 0.5 --device cuda
"""

import argparse
import csv
import os
import time
from datetime import datetime

from detection.yolo import YoloDetector
from detection.fasterrcnn import FasterRCNNDetector
from ocr.tesseract_ocr import TesseractOCR
from ocr.easy_ocr import EasyOCR
from ocr.keras_ocr import KerasOCR
from pipeline import Pipeline
from paths import TEST_DATASETS, RESULTS_DIR
from preprocessing import PREPROCESSING_METHODS


def run_all_experiments(
    preprocessing: str = "none",
    conf: float = 0.5,
    device: str | None = None,
) -> list[dict]:
    """Evaluate all 6 detector × OCR combinations on all three test datasets.

    For each combination the pipeline is executed on every test image and
    accuracy (reliability) together with timing statistics are recorded.
    Results are written to a timestamped CSV file under results/.

    Args:
        preprocessing: Image preprocessing method applied before OCR.
        conf: Detection confidence threshold.
        device: Torch device ('cuda' / 'cpu'). Auto-detected if None.

    Returns:
        List of result dicts (one per detector × OCR × dataset combination).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(RESULTS_DIR, f"experiment_{timestamp}.csv")

    # ------------------------------------------------------------------
    # Instantiate detectors (loaded once, reused across all OCR engines)
    # ------------------------------------------------------------------
    print("Loading detection models …")
    detectors = {
        "yolo12":     YoloDetector(conf=conf, device=device),
        "fasterrcnn": FasterRCNNDetector(conf_threshold=conf, device=device),
    }

    # OCR engines are instantiated lazily inside the loop so that heavy
    # frameworks (EasyOCR, Keras-OCR) are only loaded when actually needed.
    ocr_factories = {
        "tesseract": TesseractOCR,
        "easyocr":   lambda: EasyOCR(gpu=(device != "cpu")),
        "keras":     KerasOCR,
    }

    rows = []

    for det_name, detector in detectors.items():
        for ocr_name, make_ocr in ocr_factories.items():
            print(f"\n[{det_name} + {ocr_name}]")
            ocr = make_ocr()

            for ds_name, (ds_path, text) in TEST_DATASETS.items():
                pipeline = Pipeline(detector, ocr, preprocessing=preprocessing)

                t0 = time.time()
                result = pipeline.run(ds_path, text)
                elapsed = time.time() - t0

                row = {
                    "detector":           det_name,
                    "ocr":                ocr_name,
                    "dataset":            ds_name,
                    "text":               text,
                    "preprocessing":      preprocessing,
                    "positive_relays":    result.positive_relays,
                    "total_relays":       result.total_relays,
                    "accuracy_per_relay": round(result.accuracy_per_relay, 4),
                    "positive_images":    result.positive_images,
                    "total_images":       result.total_images,
                    "accuracy_per_image": round(result.accuracy_per_image, 4),
                    "time_detect_ms":     round(result.time_detect_ms, 2),
                    "time_ocr_ms":        round(result.time_ocr_ms, 2),
                    "total_time_s":       round(elapsed, 2),
                }
                rows.append(row)
                print(
                    f"  {ds_name:10s}  "
                    f"relay={result.positive_relays}/{result.total_relays} "
                    f"({result.accuracy_per_relay:.4f})  "
                    f"image={result.positive_images}/{result.total_images} "
                    f"({result.accuracy_per_image:.4f})  "
                    f"({elapsed:.1f}s)"
                )

    # ------------------------------------------------------------------
    # Persist results
    # ------------------------------------------------------------------
    if rows:
        with open(results_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults saved → {results_path}")

    return rows


# ---------------------------------------------------------------------------
# Stand-alone entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all detector × OCR combinations and save results to CSV."
    )
    parser.add_argument(
        "--preprocessing", "-p",
        choices=PREPROCESSING_METHODS,
        default="none",
        help="Preprocessing applied to each crop before OCR (default: none)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--device", "-d", default=None,
        help="Torch device: 'cuda' or 'cpu' (default: auto)",
    )
    args = parser.parse_args()
    run_all_experiments(
        preprocessing=args.preprocessing,
        conf=args.conf,
        device=args.device,
    )
