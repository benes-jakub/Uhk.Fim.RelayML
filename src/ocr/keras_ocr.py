"""Keras-OCR engine wrapper."""

import cv2
import numpy as np

from .base import BaseOCR
from preprocessing import remove_unnecessary_symbols

# Characters that are commonly misread by Keras-OCR on relay labels
_CHAR_FIXES = {"s": "5", "i": "1", "a": "4", "o": "0"}


class KerasOCR(BaseOCR):
    """OCR engine backed by Keras-OCR.

    The Keras-OCR pipeline is initialised once in the constructor.
    Input images are converted to RGB as required by the library.
    Common character misreads specific to relay product numbers are corrected
    via a post-processing substitution table.
    """

    def __init__(self) -> None:
        import os
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        import keras_ocr
        self._pipeline = keras_ocr.pipeline.Pipeline()

    def read(self, image: np.ndarray, expected_text: str) -> str:
        # Keras-OCR requires an RGB image
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        predictions = self._pipeline.recognize([rgb])
        if not predictions or not predictions[0]:
            return ""

        text = predictions[0][0][0]
        for wrong, correct in _CHAR_FIXES.items():
            text = text.replace(wrong, correct)

        return remove_unnecessary_symbols(text.upper(), len(expected_text))
