import os
import xml.etree.ElementTree as ET
import torch
from PIL import Image


class VOCDataset(torch.utils.data.Dataset):
    """Dataset loader for VOC-format XML annotations with BMP images."""

    IMAGE_EXTENSIONS = ('.bmp', '.jpg', '.jpeg', '.png')

    def __init__(self, root_dir, annotation_dir, transforms=None):
        self.root_dir = root_dir
        self.annotation_dir = annotation_dir
        self.transforms = transforms

        self.images = sorted(
            f for f in os.listdir(root_dir)
            if f.lower().endswith(self.IMAGE_EXTENSIONS)
        )
        self.annotations = sorted(
            f for f in os.listdir(annotation_dir)
            if f.lower().endswith('.xml')
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        img = Image.open(img_path).convert("RGB")

        annotation_file = os.path.join(self.annotation_dir, self.annotations[idx])
        boxes, labels = self._parse_voc_xml(annotation_file)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }

        if self.transforms:
            img = self.transforms(img)

        return img, target

    @staticmethod
    def _parse_voc_xml(xml_file):
        """Parse a VOC-format XML annotation file.

        Returns:
            Tuple of (boxes, labels) where boxes is list of [xmin, ymin, xmax, ymax].
        """
        tree = ET.parse(xml_file)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall('object'):
            label = obj.find('name').text
            labels.append(1 if label == "logo" else 0)

            bbox = obj.find('bndbox')
            x_min = int(bbox.find('xmin').text)
            y_min = int(bbox.find('ymin').text)
            x_max = int(bbox.find('xmax').text)
            y_max = int(bbox.find('ymax').text)

            boxes.append([x_min, y_min, x_max, y_max])

        return boxes, labels
