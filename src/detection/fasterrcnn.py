"""Faster R-CNN (ResNet-50 FPN) logo detector."""

import time
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import ToTensor

from .base import BaseDetector, DetectionResult
from paths import FASTERRCNN_MODEL


class FasterRCNNDetector(BaseDetector):
    """Logo detector based on Faster R-CNN with a ResNet-50 FPN backbone.

    The model is loaded from a pre-trained checkpoint.  Input images are fed
    at their original resolution so the returned bounding boxes are already in
    original pixel coordinates.

    Args:
        model_path: Path to the trained model weights (.pt state-dict).
                    Defaults to FASTERRCNN_MODEL from paths.py.
        conf_threshold: Minimum detection score to keep a box.
        device: Torch device string ('cuda' / 'cpu'). Auto-detected if None.
    """

    NUM_CLASSES = 2  # background + logo

    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float = 0.5,
        device: str | None = None,
    ) -> None:
        if model_path is None:
            model_path = FASTERRCNN_MODEL
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.conf_threshold = conf_threshold
        self._transform = ToTensor()

        self.model = self._build_model(model_path)

    def _build_model(self, model_path: str):
        model = fasterrcnn_resnet50_fpn()
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = (
            torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, self.NUM_CLASSES
            )
        )
        model.load_state_dict(
            torch.load(model_path, weights_only=True, map_location=self.device)
        )
        model.to(self.device)
        model.eval()
        return model

    def detect(self, image_path: str) -> DetectionResult:
        image = Image.open(image_path).convert("RGB")
        tensor = self._transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            prediction = self.model(tensor)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.time() - t0) * 1000

        boxes = prediction[0]["boxes"].cpu().numpy()
        scores = prediction[0]["scores"].cpu().numpy()

        mask = scores > self.conf_threshold
        filtered = boxes[mask].tolist()

        return DetectionResult(boxes=filtered, time_ms=elapsed)
