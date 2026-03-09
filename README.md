# Uhk.FimRelayML — Relay Label OCR Experiment

Automatic verification of relay product numbers using logo detection and OCR.
Each photograph contains 2 relays; the product number is printed vertically above the company logo.

The project evaluates **all combinations** of two detectors and three OCR engines:

| Detector     | OCR           |
| ------------ | ------------- |
| YOLOv12      | Tesseract OCR |
| Faster R-CNN | EasyOCR       |
|              | Keras-OCR     |

---

## Installation

### 1. Tesseract

`pytesseract` is only a Python wrapper.

1. Download the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) (`tesseract-ocr-w64-setup-X.X.X.exe`)
2. During installation, check **Add to PATH**
3. Verify in a new terminal:

```bash
tesseract --version
```

### 2. Python dependencies

The project requires **Python 3.12** (for compatibility with TensorFlow and keras-ocr). The `torch` and `torchvision` packages are installed separately to ensure the correct version for CUDA.

**Installation without GPU (CPU only):**

```bash
pip install torch torchvision
```

**Installation with GPU (CUDA 12.x):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

**Other dependencies:**

```bash
pip install ultralytics opencv-python "numpy<2.0" easyocr pytesseract colorama matplotlib scipy Pillow
```

**Keras-OCR** (requires Microsoft C++ Build Tools and TensorFlow):

`keras-ocr` depends on the `editdistance` package, which must be compiled from C++ source. On Windows, build tools must be installed first:

1. Download [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
2. In the installer, select **Desktop development with C++**
3. In the right column, verify that the following are selected:
   - MSVC v14x — VS 2022 C++ x64/x86 build tools
   - Windows 11 SDK (or Windows 10 SDK)
4. Install and **restart the computer**

Then install TensorFlow, tf-keras, and keras-ocr:

```bash
pip install tensorflow tf-keras keras-ocr
```

> **Note:** `keras-ocr` requires Keras 2 (`tf-keras`) and is incompatible with NumPy 2.0.
> `tf-keras` provides the legacy Keras 2 API on top of TensorFlow 2.16+.
> `numpy<2.0` is required because the `imgaug` dependency uses `np.sctypes`, which was removed in NumPy 2.0.

### 3. Verify installation

```bash
python -c "import ultralytics; import easyocr; import pytesseract; print('OK')"
```

---

## Project structure

```
Uhk.FimRelayML_new/
├── dataset/
│   ├── train/
│   │   ├── merged/            # 505 images + VOC XML annotations (logos)
│   │   └── merged_yolo/       # same data in YOLO format (train/val split)
│   └── test/
│       ├── PE514F03/          # 26 test images
│       ├── PE014012/          # 14 test images
│       └── PE514024/          # 10 test images
├── models/
│   ├── yolo/                  # best YOLOv12 weights (copied after tune/train)
│   ├── fasterrcnn/            # best Faster R-CNN weights
│   └── tuning/                # all models from hyperparameter search
│       ├── yolo/
│       └── fasterrcnn/
├── results/                   # CSV results (tuning + experiment)
├── debug/                     # debug images (generated with --debug)
│   ├── detection/             # originals with drawn logo bounding boxes
│   └── pn_crops/              # PN crops passed to the OCR engine
├── src/
│   ├── run.py                 # main CLI entry point
│   ├── tuning.py              # hyperparameter search for best model
│   ├── experiment.py          # runs all 6 combinations
│   ├── pipeline.py            # Pipeline class (detection + OCR)
│   ├── paths.py               # centralized paths
│   ├── preprocessing.py       # image preprocessing methods
│   ├── detection/
│   │   ├── base.py            # abstract BaseDetector
│   │   ├── yolo.py            # YoloDetector
│   │   ├── fasterrcnn.py      # FasterRCNNDetector
│   │   └── dataset.py         # VOCDataset (for training)
│   └── ocr/
│       ├── base.py            # abstract BaseOCR
│       ├── tesseract_ocr.py
│       ├── easy_ocr.py
│       └── keras_ocr.py
└── requirements.txt
```

---

## Workflow

All commands are run from the `src/` directory:

```bash
cd src
```

### Step 1 — Find the best models (tune)

Automatically trains multiple configurations with different hyperparameters, evaluates them on the validation set, and copies the best model of each architecture to the standard path.

```bash
# Search both architectures (6 YOLO + 6 Faster R-CNN configurations)
python run.py tune

# Single architecture only
python run.py tune --model yolo12
python run.py tune --model fasterrcnn
```

**Search grid:**

| Architecture | Hyperparameters                                               |
| ------------ | ------------------------------------------------------------- |
| YOLOv12      | variant: n/s/m × epochs: 50/100 → 6 combinations              |
| Faster R-CNN | epochs: 10/20 × lr: 0.001/0.005 × batch: 2/4 → 6 combinations |

Results are saved to `results/tuning_YYYYMMDD_HHMMSS.csv`; the best models are copied to `models/yolo/` and `models/fasterrcnn/`.

**Alternative:** Manual training of a single configuration without a search:

```bash
python run.py train --model yolo12 --epochs 50 --batch 4
python run.py train --model fasterrcnn --epochs 10 --lr 0.005
```

### Step 2 — Run all experiments

```bash
python run.py experiment
```

Runs all **6 combinations** (2 detectors × 3 OCR engines) on three test datasets and saves results to `results/experiment_YYYYMMDD_HHMMSS.csv`.

```bash
# With a specific image preprocessing method
python run.py experiment --preprocessing binary

# With a custom detection threshold
python run.py experiment --conf 0.7
```

### Step 3 — Single combination (optional)

```bash
python run.py pipeline --model yolo12 --ocr tesseract --text PE514F03
python run.py pipeline --model fasterrcnn --ocr easyocr --text PE014012
python run.py pipeline --model yolo12 --ocr keras --text PE514024
```

Optional parameters:

| Parameter         | Description                   | Default            |
| ----------------- | ----------------------------- | ------------------ |
| `--preprocessing` | Preprocessing method          | `none`             |
| `--input`         | Directory with images         | auto from `--text` |
| `--conf`          | Detection threshold           | 0.5                |
| `--device`        | `cuda` or `cpu`               | auto               |
| `--debug`         | Save debug images to `debug/` | disabled           |

Available preprocessing methods: `none`, `binary`, `mean`, `gaus`, `otsu`, `erode`, `dilate`, `dilate_mean`

### Debugging with --debug

Adding `--debug` generates two directories after each run:

```bash
python run.py pipeline --model yolo12 --ocr easyocr --text PE514F03 --debug
```

```
debug/
├── detection/
│   └── image_XYZ.png          # original with drawn logo bounding boxes
└── pn_crops/
    ├── image_XYZ_relay_1.png  # PN crop for relay 1 (rotated, passed to OCR)
    └── image_XYZ_relay_2.png  # PN crop for relay 2
```

> Each run with `--debug` clears and recreates the directories.

---

## Metrics

The project tracks two complementary OCR accuracy metrics:

| Metric                 | Description                                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------------------- |
| **Accuracy per relay** | Fraction of correctly read individual relays (`positive_relays / total_relays`)                   |
| **Accuracy per image** | Fraction of images where at least one relay was read correctly (`positive_images / total_images`) |

Rationale for the per-image metric: if one relay in a frame is read correctly, the other should be as well — in production it is sufficient to find one correct print to confirm a batch.

---

## Output CSV

### experiment_YYYYMMDD_HHMMSS.csv

One row for each detector × OCR × dataset combination:

| Column               | Description                                      |
| -------------------- | ------------------------------------------------ |
| `detector`           | `yolo12` or `fasterrcnn`                         |
| `ocr`                | `tesseract`, `easyocr`, or `keras`               |
| `dataset`            | name of the test dataset                         |
| `text`               | expected product number                          |
| `preprocessing`      | preprocessing method used                        |
| `positive_relays`    | number of correctly read relays                  |
| `total_relays`       | total number of relays                           |
| `accuracy_per_relay` | `positive_relays / total_relays`                 |
| `positive_images`    | number of images with at least one correct relay |
| `total_images`       | total number of images                           |
| `accuracy_per_image` | `positive_images / total_images`                 |
| `time_detect_ms`     | total detection time in ms                       |
| `time_ocr_ms`        | total OCR time in ms                             |
| `total_time_s`       | total runtime for the combination in seconds     |

### tuning_YYYYMMDD_HHMMSS.csv

One row for each trained configuration:

| Column         | Description                                                 |
| -------------- | ----------------------------------------------------------- |
| `model`        | `yolo12` or `fasterrcnn`                                    |
| `variant`      | YOLO variant: `n`, `s`, `m` (for Faster R-CNN: `-`)         |
| `epochs`       | number of training epochs                                   |
| `lr`           | learning rate (Faster R-CNN only)                           |
| `batch`        | batch size                                                  |
| `imgsz`        | input image size (YOLO only)                                |
| `recall`       | recall@IoU0.5 on the validation set                         |
| `precision`    | precision@IoU0.5 on the validation set                      |
| `f1`           | F1 score on the validation set                              |
| `map50`        | mAP@0.5 from the native YOLO validator (0 for Faster R-CNN) |
| `train_time_s` | training time in seconds                                    |
| `eval_time_s`  | evaluation time in seconds                                  |
| `model_path`   | path to the saved weights                                   |
