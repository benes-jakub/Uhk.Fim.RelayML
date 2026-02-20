import os
import glob
import torch
import torchvision
import numpy as np
from enum import Enum
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from .predict import fasterrcnn_predict
from paths import PATH_FASTER_RCNN_MODEL


class MLModel(Enum):
    FASTER_RCNN = 1


def load_model_fasterrcnn(model_path=None, device=None):
    """Load a trained Faster-RCNN model for inference.

    Args:
        model_path: Path to model weights. Defaults to PATH_FASTER_RCNN_MODEL.
        device: Device string or None for auto-detect.

    Returns:
        Tuple of (model, device).
    """
    if model_path is None:
        model_path = PATH_FASTER_RCNN_MODEL
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    model = fasterrcnn_resnet50_fpn()
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, 2
    )
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.to(device)
    model.eval()

    return model, device


def find_boxes_fasterrcnn(image_path, model, device):
    """Detect bounding boxes using a loaded Faster-RCNN model.

    Args:
        image_path: Path to a single image or directory of images.
        model: Loaded Faster-RCNN model.
        device: Torch device.

    Returns:
        numpy array of detected bounding boxes (rounded to int).
    """
    result = fasterrcnn_predict(image_path)
    boxes = result.detected_boxes

    if len(boxes) > 0:
        boxes = np.concatenate(boxes) if isinstance(boxes[0], np.ndarray) else np.array(boxes)
        boxes = np.round(boxes).astype(int)

    return boxes
