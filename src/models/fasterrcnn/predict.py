import os
import time
import glob
import torch
import torchvision
import numpy as np
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from paths import PATH_FASTER_RCNN_MODEL, PATH_FASTER_RCNN_DEBUG


class DetectionResult:
    """Stores Faster-RCNN detection output and timing info."""

    def __init__(self):
        self.detected_boxes = []
        self.time_ms = 0.0


def fasterrcnn_predict(image_path, model_path=None, imgsz=(640, 480),
                       device=None, save_debug=False):
    """Run Faster-RCNN inference on a single image or directory.

    Args:
        image_path: Path to a single image or directory of images.
        model_path: Path to model weights. Defaults to PATH_FASTER_RCNN_MODEL.
        imgsz: Tuple (width, height) to resize input images.
        device: Device string or None for auto-detect.
        save_debug: Whether to save annotated debug images.

    Returns:
        DetectionResult with detected_boxes and average time_ms.
    """
    if model_path is None:
        model_path = PATH_FASTER_RCNN_MODEL
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    # Load model
    model = fasterrcnn_resnet50_fpn()
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, 2
    )
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.to(device)
    model.eval()

    result = DetectionResult()

    # Collect image paths
    if os.path.isfile(image_path):
        image_files = [image_path]
    else:
        image_files = sorted(glob.glob(os.path.join(image_path, "*.bmp")))

    if not image_files:
        print(f"No images found at {image_path}")
        return result

    inference_times = []
    transform = ToTensor()

    for i, filepath in enumerate(image_files):
        image = Image.open(filepath).convert("RGB")
        image = image.resize(imgsz)

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.time()
            prediction = model(input_tensor)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()

        elapsed_ms = (end - start) * 1000
        boxes = prediction[0]['boxes'].cpu().numpy()
        result.detected_boxes.append(boxes)

        # Skip warmup (first image) for average timing
        if i > 0:
            inference_times.append(elapsed_ms)

        if save_debug:
            _save_debug_image(image, filepath, boxes)

    result.detected_boxes = np.array(result.detected_boxes, dtype=object)

    if inference_times:
        result.time_ms = sum(inference_times) / len(inference_times)
    elif len(image_files) == 1:
        result.time_ms = (end - start) * 1000

    return result


def _save_debug_image(image, filepath, boxes):
    """Save an annotated image with bounding boxes for debugging."""
    os.makedirs(PATH_FASTER_RCNN_DEBUG, exist_ok=True)

    fig, ax = plt.subplots(1)
    ax.imshow(image)
    for box in boxes:
        x_min, y_min, x_max, y_max = box
        width = x_max - x_min
        height = y_max - y_min
        rect = patches.Rectangle(
            (x_min, y_min), width, height,
            linewidth=2, edgecolor='r', facecolor='none',
        )
        ax.add_patch(rect)

    name = os.path.basename(filepath).replace(".bmp", ".png")
    plt.savefig(os.path.join(PATH_FASTER_RCNN_DEBUG, name), bbox_inches='tight')
    plt.close(fig)
