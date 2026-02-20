# Uhk.Fim.RelayML — System Functioning Overview

## 1. Project Goal

Automated quality control of relay labels using neural networks. The system detects logo positions on relay component images and uses OCR to verify that the correct part number (e.g. PE514F03, PE514024, PE014012) is printed on each label.

## 2. Pipeline Architecture

The system consists of three stages:

```
Input Image → [1. Logo Detection] → [2. Region Cropping & Preprocessing] → [3. OCR & Validation]
```

### Stage 1: Logo Detection

A trained detection model finds the bounding boxes of relay logos in each image. Each image contains two relays.

**Available models:**

| Model | Backbone | Pre-trained weights | Custom weights |
|-------|----------|-------------------|----------------|
| YOLOv11 Nano | CSPDarknet (nano) | `yolo11n.pt` | `yolo_custom_n.pt` |
| YOLOv11 Small | CSPDarknet (small) | `yolo11s.pt` | `yolo_custom_s.pt` |
| YOLOv11 Medium | CSPDarknet (medium) | `yolo11m.pt` | `yolo_custom_m.pt` |
| Faster-RCNN | ResNet50-FPN | torchvision default | `model.pt` |

### Stage 2: Region Cropping & Preprocessing

Based on the detected logo bounding box, the system crops the text region (offset relative to the logo position) and rotates it 90° (relay text is vertical).

Available preprocessing methods:

| Method | Description |
|--------|-------------|
| `none` | No preprocessing, raw grayscale |
| `binary` | Fixed threshold (150) binarization |
| `mean` | Adaptive threshold (mean, block=19, C=10) |
| `gaus` | Adaptive threshold (Gaussian, block=25, C=10) |
| `otsu` | Otsu's automatic thresholding |
| `erode` | Morphological erosion (3x3 kernel) |
| `dilate` | Morphological dilation (4x4 kernel) |
| `dilate_mean` | Dilation followed by adaptive mean threshold |

### Stage 3: OCR & Validation

The preprocessed cropped text region is passed to an OCR engine. The recognized text is cleaned and compared against the expected part number.

Available OCR engines:

| Engine | Library | GPU Support | Notes |
|--------|---------|-------------|-------|
| Tesseract | `pytesseract` | No | Uses character whitelist from expected text |
| EasyOCR | `easyocr` | Yes | Deep-learning based, character allowlist |
| Keras-OCR | `keras_ocr` | Yes | Keras-based, requires post-processing for digit substitution |

## 3. Script Reference

### Main Entry Point

```bash
# Train a model
python src/run.py train --model yolo --variant n --epochs 10

# Run prediction
python src/run.py predict --model yolo --variant m --input dataset/test/merged/

# Full pipeline (detection + OCR)
python src/run.py pipeline --model yolo --text PE514F03 --ocr tesseract
```

### Individual Scripts

| Script | Purpose |
|--------|---------|
| `run_train_yolo.py` | Train YOLO model (standalone) |
| `run_train_fasterrcnn.py` | Train Faster-RCNN model (standalone) |
| `run_predict_yolo.py` | YOLO inference on test data |
| `run_predict_fasterrcnn.py` | Faster-RCNN inference on test data |

### Utility Scripts

| Script | Purpose |
|--------|---------|
| `utils/augment_images/augment_images.py` | Data augmentation (rotation, noise, blur, brightness, contrast, crop) |
| `utils/dataset/convert_voc_to_yolo.py` | Convert VOC XML annotations to YOLO format |
| `utils/dataset/yolo_dataset_split.py` | Split dataset into train/val |

## 4. Hyperparameters Reference

### YOLO Training

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Model variant | `--variant` | `n` | `n` (nano), `s` (small), `m` (medium) |
| Epochs | `--epochs` | `10` | Number of training iterations over the dataset |
| Image size | `--imgsz` | `640` | Input image resolution (square) |
| Batch size | `--batch` | `1` | Images per training step |
| Device | `--device` | auto | `cuda` or `cpu` |
| Workers | `--workers` | `0` | DataLoader worker threads |

### Faster-RCNN Training

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Epochs | `--epochs` | `10` | Training epochs |
| Batch size | `--batch` | `1` | Images per step |
| Learning rate | `--lr` | `0.005` | SGD learning rate |
| Momentum | `--momentum` | `0.9` | SGD momentum |
| Weight decay | `--weight-decay` | `0.0005` | L2 regularization |
| Num classes | hardcoded | `2` | Background + logo |
| Image resize | hardcoded | `640x480` | Input resolution for Faster-RCNN |

### YOLO Prediction

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Confidence | `--conf` | `0.5` | Minimum detection confidence |
| Save results | `--no-save` | save on | Toggle saving annotated images |

### OCR Pipeline

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| OCR engine | `--ocr` | `tesseract` | `tesseract`, `easyocr`, or `keras` |
| Preprocessing | `--preprocessing` | `none` | Image preprocessing method |
| Expected text | `--text` | required | Part number to validate against |
| Debug images | `--debug` | off | Save intermediate cropped/processed images |

### Data Augmentation

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Num augments | `--num-augments` | random 3-5 | Augmented images per source |
| Extension | `--ext` | `.bmp` | Image file extension |

Augmentation operations (1-3 randomly selected per image):
- Rotation: ±2°
- Gaussian noise: scale 0–12.75
- Motion blur: kernel size 3
- Brightness: 0.8–1.2x
- Contrast: 0.8–1.2x
- Random crop: up to 5%

## 5. Dataset Structure

```
dataset/
├── train/
│   ├── merged/              # All training images + VOC XML annotations
│   │   └── labels/          # XML annotation files
│   ├── merged_yolo/         # YOLO-format dataset
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   ├── labels/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── data.yaml        # YOLO dataset config
│   ├── PE514F03/            # Part-specific images
│   ├── PE514024/
│   └── PE014012/
└── test/
    ├── merged/              # Combined test images
    ├── PE514F03/
    ├── PE514024/
    └── PE014012/
```

Single class: `logo` (class ID 0).

## 6. Model Architecture Details

### YOLOv11

- Single-stage detector
- Three model sizes trade off speed vs. accuracy:
  - **Nano (n)**: Fastest, lowest accuracy, ~2.6M params
  - **Small (s)**: Balanced, ~9.4M params
  - **Medium (m)**: Highest accuracy, slowest, ~20.1M params
- Trained with Ultralytics framework
- Output: bounding boxes in xyxy format with confidence scores

### Faster-RCNN (ResNet50-FPN)

- Two-stage detector (Region Proposal Network + classifier)
- ResNet50 backbone with Feature Pyramid Network
- Pre-trained on COCO, fine-tuned with custom head (2 classes)
- SGD optimizer with momentum
- Output: bounding boxes + class scores

## 7. Docker Support

The project includes Docker support for reproducible environments:

```bash
docker build -t relayml .
docker run --gpus all relayml                          # Train YOLO (default)
docker run --gpus all relayml python src/run.py predict --model yolo
```

The Dockerfile automatically fixes Windows paths in `data.yaml` for Linux compatibility.
