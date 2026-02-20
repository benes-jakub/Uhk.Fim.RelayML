import os
import glob
import shutil
import cv2
import numpy as np
from scipy import ndimage
from colorama import Fore, init
import pytesseract

from .utils import (
    OCRType, apply_preprocessing, remove_unnecessary_symbols,
    get_string_from_results,
)

IMAGE_EXTENSION = ".bmp"
PATH_DEBUG_SAVE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'debug', 'ocr')


def execute_ocr(dataset_path, text_to_find, crop_regions, preprocessing="none",
                ocr_type=OCRType.TESSERACT, debug=False, disable_print=False):
    """Run OCR pipeline on detected relay regions.

    Args:
        dataset_path: Path to a single image or directory of images.
        text_to_find: Expected part number to search for (e.g. "PE514F03").
        crop_regions: Bounding boxes from detection model, shape (N, 2, 4).
        preprocessing: Image preprocessing method name.
        ocr_type: OCR engine to use (TESSERACT, EASY_OCR, or KERAS_OCR).
        debug: Save intermediate images for debugging.
        disable_print: Suppress output printing.

    Returns:
        Dict with keys: positive, total, reliability.
    """
    init(autoreset=True)

    # Load OCR engine once
    ocr_instance = None
    if ocr_type == OCRType.EASY_OCR:
        import easyocr
        ocr_instance = easyocr.Reader(['en'], gpu=True, detector=True, recognizer=True)
    elif ocr_type == OCRType.KERAS_OCR:
        import keras_ocr
        ocr_instance = keras_ocr.pipeline.Pipeline()

    if debug:
        if os.path.exists(PATH_DEBUG_SAVE):
            shutil.rmtree(PATH_DEBUG_SAVE)
        os.makedirs(PATH_DEBUG_SAVE, exist_ok=True)

    # Load images
    image_list = []
    image_names = []

    if not disable_print:
        print("Loading dataset...")

    if IMAGE_EXTENSION in dataset_path:
        image_list.append(cv2.imread(dataset_path))
        image_names.append(os.path.basename(dataset_path))
    else:
        for filename in sorted(glob.glob(os.path.join(dataset_path, f'*{IMAGE_EXTENSION}'))):
            im = cv2.imread(filename)
            image_names.append(os.path.basename(filename))
            image_list.append(im)

    if not disable_print:
        print(f"Dataset loaded: {len(image_list)} images\n")
        print("Looking for text...")

    count_positive = 0

    for ind, img in enumerate(image_list):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Two relays per image — crop around detected logo positions
        cropped_1 = img[
            crop_regions[ind][0][1] - 270:crop_regions[ind][0][1] - 10,
            crop_regions[ind][0][0] - 10:crop_regions[ind][0][2] - 10,
        ]
        cropped_2 = img[
            crop_regions[ind][1][1] - 270:crop_regions[ind][1][1] - 10,
            crop_regions[ind][1][0] - 10:crop_regions[ind][1][2] - 10,
        ]

        # Rotate 90 degrees (relay text is vertical)
        rotated_1 = ndimage.rotate(cropped_1, -90)
        rotated_2 = ndimage.rotate(cropped_2, -90)

        # Apply preprocessing
        rotated_1 = apply_preprocessing(rotated_1, preprocessing)
        rotated_2 = apply_preprocessing(rotated_2, preprocessing)

        if debug:
            cv2.imwrite(
                os.path.join(PATH_DEBUG_SAVE, f"crop1_{image_names[ind]}"),
                rotated_1,
            )
            cv2.imwrite(
                os.path.join(PATH_DEBUG_SAVE, f"crop2_{image_names[ind]}"),
                rotated_2,
            )

        # Run OCR
        result_1, result_2 = _run_ocr_engine(
            ocr_type, ocr_instance, rotated_1, rotated_2, text_to_find
        )

        # Clean results
        result_1 = remove_unnecessary_symbols(result_1, len(text_to_find))
        result_2 = remove_unnecessary_symbols(result_2, len(text_to_find))

        # Count matches
        if result_1 == text_to_find:
            count_positive += 1
        if result_2 == text_to_find:
            count_positive += 1

        both_found = (result_1 == text_to_find and result_2 == text_to_find)

        if not disable_print:
            color = Fore.GREEN if both_found else Fore.RED
            print(color + get_string_from_results(result_1, result_2, image_names[ind]))

    total_relays = len(image_names) * 2

    if not disable_print:
        print(f"\n{Fore.MAGENTA}Number of relays: {total_relays}")
        print(f"Positive found: {count_positive}")
        print(f"Not found: {total_relays - count_positive}")
        if total_relays > 0:
            print(f"Reliability: {count_positive / total_relays:.4f}")

    return {
        "positive": count_positive,
        "total": total_relays,
        "reliability": count_positive / total_relays if total_relays > 0 else 0.0,
    }


def _run_ocr_engine(ocr_type, ocr_instance, image_1, image_2, text_to_find):
    """Run the selected OCR engine on two cropped relay images.

    Returns:
        Tuple of (result_1, result_2) strings.
    """
    if ocr_type == OCRType.TESSERACT:
        config = f'--oem 3 --psm 10 -c tessedit_char_whitelist={text_to_find}'
        result_1 = pytesseract.image_to_string(image_1, config=config).upper()
        result_2 = pytesseract.image_to_string(image_2, config=config).upper()

    elif ocr_type == OCRType.EASY_OCR:
        r1 = ocr_instance.readtext(image_1, detail=0, allowlist=text_to_find, batch_size=200)
        r2 = ocr_instance.readtext(image_2, detail=0, allowlist=text_to_find, batch_size=200)
        result_1 = r1[0] if r1 else ""
        result_2 = r2[0] if r2 else ""

    elif ocr_type == OCRType.KERAS_OCR:
        keras_img_1 = cv2.cvtColor(image_1, cv2.COLOR_BGR2RGB)
        keras_img_2 = cv2.cvtColor(image_2, cv2.COLOR_BGR2RGB)
        predictions = ocr_instance.recognize([keras_img_1, keras_img_2])
        result_1 = _keras_postprocess(predictions[0])
        result_2 = _keras_postprocess(predictions[1])

    else:
        result_1, result_2 = "", ""

    return result_1, result_2


def _keras_postprocess(prediction):
    """Post-process Keras-OCR output: fix common character misreads."""
    if not prediction:
        return ""
    text = prediction[0][0]
    replacements = {"s": "5", "i": "1", "a": "4", "o": "0"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.upper()
