"""Detection + OCR pipeline for relay product-number verification."""

import glob
import os
import shutil
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from detection.base import BaseDetector
from ocr.base import BaseOCR
from preprocessing import apply_preprocessing
from paths import DEBUG_DIR

# ---------------------------------------------------------------------------
# Cropping geometry (pixels relative to the detected logo bounding box)
# ---------------------------------------------------------------------------
# Product number is printed above the logo; these offsets define how far
# above the logo's top edge (y_min) the crop window extends.
_PN_ABOVE_TOP = 270  # top of the crop — this many pixels above logo y_min
_PN_BELOW_TOP = 10   # bottom of the crop — this many pixels above logo y_min
_PN_H_MARGIN  = 10   # horizontal shrink on each side of the logo box

# Debug sub-directories
_DBG_DETECTION = os.path.join(DEBUG_DIR, "detection")
_DBG_PN_CROPS  = os.path.join(DEBUG_DIR, "pn_crops")


@dataclass
class PipelineResult:
    """Aggregated OCR accuracy metrics for one (detector, OCR, dataset) run.

    Two complementary accuracy metrics are tracked:

    - Per-relay  (accuracy_per_relay):  fraction of individual relay crops
                                        where OCR returned the correct text.
    - Per-image  (accuracy_per_image):  fraction of images where at least one
                                        of the two relays was read correctly.
                                        (If one is right, the other should be
                                        too — useful for production screening.)

    Attributes:
        positive_relays: Relay crops with correct OCR result.
        total_relays: Total relay crops processed.
        positive_images: Images with at least one correct relay.
        total_images: Total images processed.
        time_detect_ms: Cumulative detection time in ms.
        time_ocr_ms: Cumulative OCR time in ms.
    """

    positive_relays: int = 0
    total_relays: int = 0
    positive_images: int = 0
    total_images: int = 0
    time_detect_ms: float = 0.0
    time_ocr_ms: float = 0.0

    @property
    def accuracy_per_relay(self) -> float:
        """Fraction of correctly read individual relay labels (0.0 – 1.0)."""
        return self.positive_relays / self.total_relays if self.total_relays > 0 else 0.0

    @property
    def accuracy_per_image(self) -> float:
        """Fraction of images with at least one correctly read relay (0.0 – 1.0)."""
        return self.positive_images / self.total_images if self.total_images > 0 else 0.0

    # Keep 'reliability' as an alias so existing code doesn't break
    @property
    def reliability(self) -> float:
        return self.accuracy_per_relay


class Pipeline:
    """End-to-end pipeline: logo detection → crop → preprocessing → OCR.

    Args:
        detector: A trained logo-detection model (BaseDetector subclass).
        ocr_engine: An OCR back-end (BaseOCR subclass).
        preprocessing: Name of the preprocessing method applied to each crop
                       before OCR (see preprocessing.PREPROCESSING_METHODS).
        debug: When True, intermediate images are saved to debug/.
    """

    def __init__(
        self,
        detector: BaseDetector,
        ocr_engine: BaseOCR,
        preprocessing: str = "none",
        debug: bool = False,
    ) -> None:
        self.detector = detector
        self.ocr_engine = ocr_engine
        self.preprocessing = preprocessing
        self.debug = debug

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, images_dir: str, text_to_find: str) -> PipelineResult:
        """Run the full pipeline on every BMP image in *images_dir*.

        For each image the pipeline:
          1. Detects logo bounding boxes.
          2. Crops the region above each logo (where the PN is printed).
          3. Rotates the crop 90° counter-clockwise (text is vertical).
          4. Applies the selected preprocessing.
          5. Runs OCR and compares the result to *text_to_find*.

        When debug=True two sets of images are saved to debug/:
          - debug/detection/<name>.png  — original image with logo boxes drawn
          - debug/pn_crops/<name>_relay_<N>.png — rotated PN crop sent to OCR

        Args:
            images_dir: Directory containing .bmp images.
            text_to_find: Expected product number (e.g. "PE514F03").

        Returns:
            PipelineResult with accuracy metrics and timing.
        """
        if self.debug:
            self._init_debug_dirs()

        image_files = sorted(glob.glob(os.path.join(images_dir, "*.bmp")))
        result = PipelineResult()

        for img_path in image_files:
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            # --- detection ---
            t0 = time.time()
            detection = self.detector.detect(img_path)
            result.time_detect_ms += (time.time() - t0) * 1000

            # Sort boxes left-to-right and take the two most confident ones.
            # (Every image contains exactly two relays.)
            boxes = sorted(detection.boxes, key=lambda b: b[0])[:2]

            stem = os.path.splitext(os.path.basename(img_path))[0]

            if self.debug:
                self._save_detection_image(img_bgr, boxes, stem)

            image_had_correct = False
            for relay_idx, box in enumerate(boxes):
                x1, y1, x2, _ = (int(v) for v in box)
                crop = self._crop_pn_region(img_gray, x1, y1, x2)
                if crop is None or crop.size == 0:
                    result.total_relays += 1
                    continue

                if self.debug:
                    self._save_pn_crop(crop, stem, relay_idx)

                crop = apply_preprocessing(crop, self.preprocessing)

                # --- OCR ---
                t1 = time.time()
                ocr_text = self.ocr_engine.read(crop, text_to_find)
                result.time_ocr_ms += (time.time() - t1) * 1000

                if ocr_text == text_to_find:
                    result.positive_relays += 1
                    image_had_correct = True
                result.total_relays += 1

            result.total_images += 1
            if image_had_correct:
                result.positive_images += 1

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _crop_pn_region(
        img_gray: np.ndarray, x1: int, y1: int, x2: int
    ) -> np.ndarray | None:
        """Extract and rotate the product-number region above the logo.

        The text is printed vertically on the relay, so the crop is rotated
        90° counter-clockwise before being passed to the OCR engine.

        Args:
            img_gray: Full grayscale image.
            x1, y1, x2: Left, top, and right coordinates of the logo box.

        Returns:
            Rotated crop as a numpy array, or None if the crop is degenerate.
        """
        h, w = img_gray.shape
        top    = max(0, y1 - _PN_ABOVE_TOP)
        bottom = max(0, y1 - _PN_BELOW_TOP)
        left   = max(0, x1 - _PN_H_MARGIN)
        right  = min(w, x2 - _PN_H_MARGIN)

        if top >= bottom or left >= right:
            return None

        crop = img_gray[top:bottom, left:right]
        return ndimage.rotate(crop, -90)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _init_debug_dirs() -> None:
        """Clear and recreate both debug sub-directories."""
        for d in (_DBG_DETECTION, _DBG_PN_CROPS):
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d)

    @staticmethod
    def _save_detection_image(
        img_bgr: np.ndarray, boxes: list, stem: str
    ) -> None:
        """Draw detected logo bounding boxes on the image and save it."""
        vis = img_bgr.copy()
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(
                vis, f"logo {i + 1}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )
        cv2.imwrite(os.path.join(_DBG_DETECTION, f"{stem}.png"), vis)

    @staticmethod
    def _save_pn_crop(crop: np.ndarray, stem: str, relay_idx: int) -> None:
        """Save the rotated PN crop that will be passed to the OCR engine."""
        filename = f"{stem}_relay_{relay_idx + 1}.png"
        cv2.imwrite(os.path.join(_DBG_PN_CROPS, filename), crop)
