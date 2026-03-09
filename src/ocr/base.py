"""Abstract base class for OCR engines."""

from abc import ABC, abstractmethod

import numpy as np


class BaseOCR(ABC):
    """Interface that every OCR back-end must implement."""

    @abstractmethod
    def read(self, image: np.ndarray, expected_text: str) -> str:
        """Recognize text in a preprocessed relay crop.

        Args:
            image: Grayscale numpy array — already rotated and preprocessed.
            expected_text: The product number we are looking for.
                           Engines may use this as a character whitelist hint.

        Returns:
            Recognized text string (uppercase, stripped of OCR artifacts).
        """
        ...
