# Uhk.Fim.RelayML - Docker Guide

## 📋 Přehled projektu
**Název:** Improving quality control of labels using neural networks  
**Účel:** Detekce a rozpoznávání štítků (labels) pomocí neuronových sítí s následným OCR

## 🧠 Hlavní komponenty

### 1. **Detekční modely**
- **YOLO (YOLOv11)**: Rychlá detekce objektů (log na štítcích)
  - Varianty: nano (n), small (s), medium (m)
  - Trénink: `src/models/yolo/train.py`
  - Predikce: `src/models/yolo/predict.py`
  
- **Faster R-CNN**: Přesnější detekce s PyTorch
  - Model: `src/models/fasterrcnn/`
  - Datový formát: VOC XML

### 2. **OCR komponenty**
- **Tesseract OCR**: Open-source OCR engine
- **EasyOCR**: Deep learning OCR
- **Keras OCR**: Keras-based OCR
- Implementace: `src/ocr/ocr.py`

### 3. **Dataset**
- **Tréninkový**: `/app/dataset/train/`
  - Merged: Sloučený dataset pro Faster R-CNN
  - Merged_yolo: YOLO formát (images + labels)
  - Augmentované varianty jednotlivých štítků
- **Testovací**: `/app/dataset/test/`

## 🐳 Docker spuštění

### Build image:
```bash
docker build -t relayml /home/langer/.openclaw/workspace/Uhk.Fim.RelayML
```

### Spuštění tréninku (YOLO):
```bash
docker run --rm --name relayml_train relayml
```

### Spuštění s GPU podporou (vyžaduje NVIDIA Docker):
```bash
docker run --rm --gpus all --name relayml_train relayml
```

### Interaktivní shell:
```bash
docker run --rm -it --entrypoint /bin/bash relayml
```

### Spuštění vlastního skriptu:
```bash
docker run --rm relayml python src/run_predict_yolo.py
```

## 📂 Struktura projektu

```
/app/
├── dataset/
│   ├── train/           # Tréninková data
│   └── test/            # Testovací data
├── src/
│   ├── models/
│   │   ├── yolo/        # YOLO implementace
│   │   └── fasterrcnn/  # Faster R-CNN
│   ├── ocr/             # OCR moduly
│   ├── utils/           # Utility funkce
│   ├── paths.py         # Definice cest
│   └── run.py           # Hlavní spouštěcí skript
└── requirements.txt
```

## 🔧 Hlavní závislosti
- **PyTorch** (2.10.0) + torchvision
- **Ultralytics** (YOLO)
- **OpenCV** (cv2)
- **OCR engines**: pytesseract, easyocr, keras-ocr
- **Augmentace**: imgaug
- **Analýza**: numpy, scipy, matplotlib

## ⚙️ Konfigurace

### YOLO Data Config (`dataset/train/merged_yolo/data.yaml`):
```yaml
train: /app/dataset/train/merged_yolo/images/train
val: /app/dataset/train/merged_yolo/images/val
nc: 1
names: ["logo"]
```

### Parametry tréninku:
- **Epochs**: 10
- **Image size**: 640x640
- **Batch**: 1
- **Device**: CUDA (pokud dostupné)

## 🎯 Použití

### 1. Trénink YOLO modelu:
```python
from models.yolo.train import yolo_train_and_save_model
from paths import PATH_YOLO_MODEL_V11_N, PATH_YOLO_MODEL_CUSTOM_N

yolo_train_and_save_model(PATH_YOLO_MODEL_V11_N, PATH_YOLO_MODEL_CUSTOM_N)
```

### 2. Predikce:
```python
from models.yolo.predict import yolo_predict

yolo_predict("path/to/image.bmp")
```

### 3. Kompletní pipeline (detekce + OCR):
```python
from models.fasterrcnn.get_boxes import find_boxes_fasterrcnn, load_model_fasterrcnn
from ocr.ocr import execute_ocr, OCRType

# Načti model
model, device = load_model_fasterrcnn()

# Najdi boxy s logy
boxes = find_boxes_fasterrcnn(image_path, model, device)

# Aplikuj OCR na nalezené oblasti
execute_ocr(
    dataset_path=image_path,
    text_to_find="PE514F03",
    crop_regions=boxes,
    ocr_type=OCRType.TESSERACT,
    debug=True
)
```

## 📊 Výstup
- **Natrénované modely**: `src/models/yolo/*.pt`
- **Výsledky detekce**: Bounding boxy s koordináty
- **OCR text**: Rozpoznaný text z detekovaných oblastí

## ⚠️ Poznámky
- Projekt je v testovací fázi (komentovaný kód v `run.py`)
- Pro produkční použití doporučuji GPU akceleraci
- Datový formát: BMP obrázky štítků s různými part numbers (PE514F03, PE014012, atd.)
