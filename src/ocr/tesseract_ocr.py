"""Tesseract OCR engine wrapper."""

import numpy as np
import pytesseract

from .base import BaseOCR
from preprocessing import remove_unnecessary_symbols


class TesseractOCR(BaseOCR):
    """OCR engine backed by Tesseract v5.

    Uses sparse-text PSM (--psm 10) with a character whitelist derived from
    the expected product number to improve accuracy on short alphanumeric
    strings.
    """

    def read(self, image: np.ndarray, expected_text: str) -> str:
        config = (
            f"--oem 3 --psm 10 "
            f"-c tessedit_char_whitelist={expected_text}"
        )
        result = pytesseract.image_to_string(image, config=config).upper()
        return remove_unnecessary_symbols(result, len(expected_text))
