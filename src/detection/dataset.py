"""PyTorch dataset for Faster R-CNN training with VOC-format XML annotations."""

import os
import xml.etree.ElementTree as ET

import torch
from PIL import Image


class VOCDataset(torch.utils.data.Dataset):
    """Dataset loader for Pascal VOC XML annotations paired with BMP images.

    Each XML file must contain one or more <object> elements with a <bndbox>
    child.  All annotated objects are treated as the logo class (label = 1).

    Args:
        images_dir: Directory that contains the image files.
        labels_dir: Directory that contains the corresponding XML files.
        transforms: Optional torchvision transform applied to each image.
    """

    IMAGE_EXTENSIONS = (".bmp", ".jpg", ".jpeg", ".png")

    def __init__(self, images_dir: str, labels_dir: str, transforms=None) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transforms = transforms

        self.images = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith(self.IMAGE_EXTENSIONS)
        )
        self.annotations = sorted(
            f for f in os.listdir(labels_dir)
            if f.lower().endswith(".xml")
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = os.path.join(self.images_dir, self.images[idx])
        xml_path = os.path.join(self.labels_dir, self.annotations[idx])

        image = Image.open(img_path).convert("RGB")
        boxes, labels = self._parse_voc_xml(xml_path)

        target = {
            "boxes":  torch.as_tensor(boxes,  dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target

    @staticmethod
    def _parse_voc_xml(xml_file: str):
        """Parse a VOC-format XML annotation file.

        Returns:
            Tuple of (boxes, labels) where
            boxes  — list of [xmin, ymin, xmax, ymax],
            labels — list of int (always 1 for logo).
        """
        root = ET.parse(xml_file).getroot()

        boxes = []
        labels = []
        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            boxes.append([
                int(bbox.find("xmin").text),
                int(bbox.find("ymin").text),
                int(bbox.find("xmax").text),
                int(bbox.find("ymax").text),
            ])
            labels.append(1)  # all objects are logos

        return boxes, labels
