"""EasyOCR engine wrapper."""

import numpy as np

from .base import BaseOCR
from preprocessing import remove_unnecessary_symbols


class EasyOCR(BaseOCR):
    """OCR engine backed by EasyOCR.

    The internal reader is initialised once in the constructor and reused for
    all subsequent calls to avoid repeated model loading.

    Args:
        gpu: Whether to use GPU inference (default True).
    """

    def __init__(self, gpu: bool = True) -> None:
        import easyocr
        self._reader = easyocr.Reader(["en"], gpu=gpu)

    def read(self, image: np.ndarray, expected_text: str) -> str:
        results = self._reader.readtext(
            image,
            detail=0,
            allowlist=expected_text,
            batch_size=200,
        )
        text = results[0].upper() if results else ""
        return remove_unnecessary_symbols(text, len(expected_text))
