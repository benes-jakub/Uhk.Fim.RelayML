import torch
from ultralytics import YOLO
from paths import PATH_YOLO_DATA_CONFIG


def yolo_train_and_save_model(base_model_path, custom_model_path, epochs=10,
                              imgsz=640, batch=1, device=None, workers=0):
    """Train a YOLO model on custom dataset and save weights.

    Args:
        base_model_path: Path to the pre-trained YOLO model.
        custom_model_path: Path where the fine-tuned model will be saved.
        epochs: Number of training epochs.
        imgsz: Input image size (square).
        batch: Batch size.
        device: Device to train on ('cuda', 'cpu', or None for auto-detect).
        workers: Number of data-loader workers.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = YOLO(base_model_path)

    model.train(
        data=PATH_YOLO_DATA_CONFIG,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
    )

    model.save(custom_model_path)
    print(f"Model saved to {custom_model_path}")
