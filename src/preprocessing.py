"""Image preprocessing methods applied to cropped relay regions before OCR."""

import cv2
import numpy as np

PREPROCESSING_METHODS = [
    "none",
    "binary",
    "mean",
    "gaus",
    "otsu",
    "erode",
    "dilate",
    "dilate_mean",
]


def apply_preprocessing(image: np.ndarray, method: str) -> np.ndarray:
    """Apply a named preprocessing method to a grayscale image.

    Args:
        image: Grayscale image as a numpy array.
        method: One of PREPROCESSING_METHODS.

    Returns:
        Processed grayscale image.
    """
    if method == "binary":
        _, result = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)
        return result

    if method == "mean":
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 19, 10
        )

    if method == "gaus":
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10
        )

    if method == "otsu":
        _, result = cv2.threshold(
            image, 70, 100, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return result

    if method == "erode":
        kernel = np.ones((3, 3), np.uint8)
        return cv2.erode(image, kernel, iterations=1)

    if method == "dilate":
        kernel = np.ones((4, 4), np.uint8)
        return cv2.dilate(image, kernel, iterations=1)

    if method == "dilate_mean":
        kernel = np.ones((4, 4), np.uint8)
        dilated = cv2.dilate(image, kernel, iterations=1)
        return cv2.adaptiveThreshold(
            dilated, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 19, 10
        )

    # "none" — return image unchanged
    return image


def remove_unnecessary_symbols(text: str, expected_length: int) -> str:
    """Strip OCR artifacts and trim to the expected product-number length.

    Args:
        text: Raw OCR output string.
        expected_length: Number of characters in the expected product number.

    Returns:
        Cleaned string.
    """
    for ch in (" ", "|", "/", "\\", "\n", "!", ":"):
        text = text.replace(ch, "")
    if len(text) > expected_length:
        text = text[1 : expected_length + 1]
    return text
