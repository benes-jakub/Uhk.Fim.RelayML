"""YOLOv12 logo detector (via Ultralytics)."""

import time
import torch
from ultralytics import YOLO

from .base import BaseDetector, DetectionResult
from paths import YOLO_CUSTOM_MODEL


class YoloDetector(BaseDetector):
    """Logo detector based on YOLOv12 (Ultralytics).

    Args:
        model_path: Path to trained YOLO weights (.pt).
                    Defaults to YOLO_CUSTOM_MODEL from paths.py.
        conf: Confidence threshold for detections.
        device: Torch device string ('cuda' / 'cpu'). Auto-detected if None.
    """

    def __init__(
        self,
        model_path: str | None = None,
        conf: float = 0.5,
        device: str | None = None,
    ) -> None:
        if model_path is None:
            model_path = YOLO_CUSTOM_MODEL
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device

    def detect(self, image_path: str) -> DetectionResult:
        t0 = time.time()
        predictions = self.model.predict(
            image_path,
            conf=self.conf,
            device=self.device,
            verbose=False,
            save=False,
        )
        elapsed = (time.time() - t0) * 1000

        if not predictions:
            return DetectionResult(time_ms=elapsed)

        # Ultralytics returns boxes in original image coordinates
        boxes = predictions[0].boxes.xyxy.cpu().numpy().tolist()
        return DetectionResult(boxes=boxes, time_ms=elapsed)
