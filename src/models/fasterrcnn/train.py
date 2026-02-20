import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.transforms import ToTensor
from .dataset import VOCDataset
from paths import PATH_FASTER_RCNN_DATASET_IMAGES, PATH_FASTER_RCNN_DATASET_LABELS, PATH_FASTER_RCNN_MODEL


def _collate_fn(batch):
    return tuple(zip(*batch))


def fasterrcnn_train_and_save_model(num_classes=2, epochs=10, batch_size=1,
                                    lr=0.005, momentum=0.9, weight_decay=0.0005,
                                    device=None, model_save_path=None):
    """Train Faster-RCNN (ResNet50-FPN) on VOC-annotated dataset.

    Args:
        num_classes: Number of object classes (including background).
        epochs: Number of training epochs.
        batch_size: Training batch size.
        lr: Learning rate for SGD optimizer.
        momentum: SGD momentum.
        weight_decay: SGD weight decay.
        device: Device string ('cuda'/'cpu') or None for auto-detect.
        model_save_path: Path to save trained model. Defaults to PATH_FASTER_RCNN_MODEL.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    print(f"Device: {device}")

    if model_save_path is None:
        model_save_path = PATH_FASTER_RCNN_MODEL

    train_dataset = VOCDataset(
        PATH_FASTER_RCNN_DATASET_IMAGES,
        PATH_FASTER_RCNN_DATASET_LABELS,
        transforms=ToTensor(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_fn,
    )

    # Pre-trained Faster R-CNN with custom head
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    model.to(device)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss = losses.item()

        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}")

    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")
