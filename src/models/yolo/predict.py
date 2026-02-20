import time
import torch
from ultralytics import YOLO


class DetectionResult:
    """Stores YOLO detection output and timing info."""

    def __init__(self):
        self.detected_boxes = []
        self.time_ms = 0.0


def yolo_predict(image_path, model_path, conf=0.5, device=None, save=True,
                 verbose=True):
    """Run YOLO inference on a single image or directory.

    Args:
        image_path: Path to an image file or directory of images.
        model_path: Path to the YOLO model weights.
        conf: Confidence threshold for detections.
        device: Device to run inference on ('cuda', 'cpu', or None for auto).
        save: Whether to save annotated result images.
        verbose: Whether to print prediction details.

    Returns:
        DetectionResult with detected_boxes and average time_ms.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    result = DetectionResult()

    print(f"Loading YOLO model: {model_path}")
    model = YOLO(model_path)

    start = time.time()
    predictions = model.predict(
        image_path,
        conf=conf,
        show=False,
        device=device,
        verbose=verbose,
        save=save,
    )
    end = time.time()

    result.time_ms = (end - start) * 1000

    # Collect boxes; compute average inference time (skip warmup on first image)
    inference_times = []
    for i, p in enumerate(predictions):
        result.detected_boxes = p.boxes.xyxy.tolist()
        if i > 0:
            inference_times.append(p.speed['inference'])

    if inference_times:
        result.time_ms = sum(inference_times) / len(inference_times)

    return result
