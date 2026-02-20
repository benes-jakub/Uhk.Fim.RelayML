import cv2
import numpy as np
from enum import Enum


class OCRType(Enum):
    TESSERACT = 1
    EASY_OCR = 2
    KERAS_OCR = 3


PREPROCESSING_METHODS = [
    "none", "binary", "mean", "gaus", "otsu", "erode", "dilate", "dilate_mean"
]


def rotate_image(image, angle, center=None, scale=1.0):
    """Rotate an image by the given angle in degrees."""
    (h, w) = image.shape[:2]
    if center is None:
        center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(image, M, (w, h))


def threshold_binary(img, thresh=150, maxval=255):
    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY)
    return result


def threshold_adaptive_mean(img, maxval=255, block_size=19, c=10):
    return cv2.adaptiveThreshold(
        img, maxval, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, c
    )


def threshold_adaptive_gaussian(img, maxval=255, block_size=25, c=10):
    return cv2.adaptiveThreshold(
        img, maxval, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )


def threshold_adaptive_otsu(img, thresh=70, maxval=100):
    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def dilate(image, kernel_size=4, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(image, kernel, iterations=iterations)


def erode(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.erode(image, kernel, iterations=iterations)


def apply_preprocessing(image, method):
    """Apply a named preprocessing method to a grayscale image.

    Args:
        image: Grayscale image (numpy array).
        method: One of PREPROCESSING_METHODS.

    Returns:
        Processed image.
    """
    if method == "binary":
        return threshold_binary(image)
    elif method == "mean":
        return threshold_adaptive_mean(image)
    elif method == "gaus":
        return threshold_adaptive_gaussian(image)
    elif method == "otsu":
        return threshold_adaptive_otsu(image)
    elif method == "erode":
        return erode(image)
    elif method == "dilate":
        return dilate(image)
    elif method == "dilate_mean":
        return threshold_adaptive_mean(dilate(image))
    return image


def remove_unnecessary_symbols(result, search_text_length):
    """Remove OCR artifacts and trim to expected length."""
    for ch in (" ", "|", "/", "\\", "\n", "!", ":"):
        result = result.replace(ch, "")
    if len(result) > search_text_length:
        result = result[1:search_text_length + 1]
    return result


def get_string_from_results(result_1, result_2, image_name=""):
    """Format OCR results for display."""
    if image_name:
        return f"{image_name}: {result_1};{result_2}"
    return f"{result_1};{result_2}"
