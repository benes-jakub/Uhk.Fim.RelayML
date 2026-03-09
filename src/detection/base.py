"""Abstract base class for logo-detection models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class DetectionResult:
    """Output of a single-image detection pass.

    Attributes:
        boxes: Detected bounding boxes in original image pixel coordinates,
               each as [x_min, y_min, x_max, y_max].
        time_ms: Inference time in milliseconds (excluding model loading).
    """

    boxes: List[List[float]] = field(default_factory=list)
    time_ms: float = 0.0


class BaseDetector(ABC):
    """Interface that every detection back-end must implement."""

    @abstractmethod
    def detect(self, image_path: str) -> DetectionResult:
        """Detect logos in one image.

        Args:
            image_path: Absolute path to a single BMP image.

        Returns:
            DetectionResult with bounding boxes in original image coordinates.
        """
        ...
