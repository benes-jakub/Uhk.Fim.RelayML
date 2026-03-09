import os

# Root of the project (one level above src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, 'src')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
DEBUG_DIR   = os.path.join(BASE_DIR, 'debug')

# ---------------------------------------------------------------------------
# YOLOv12
# ---------------------------------------------------------------------------
# Base model name — downloaded automatically by ultralytics on first use
YOLO_BASE_MODEL = "yolo12n.pt"

# Path where the fine-tuned model is saved after training
YOLO_CUSTOM_MODEL = os.path.join(MODELS_DIR, 'yolo', 'yolo12_custom.pt')

# YOLO dataset config (train/val split in YOLO format)
YOLO_DATA_CONFIG = os.path.join(
    BASE_DIR, 'dataset', 'train', 'merged_yolo', 'data.yaml'
)

# ---------------------------------------------------------------------------
# Faster R-CNN
# ---------------------------------------------------------------------------
FASTERRCNN_MODEL = os.path.join(MODELS_DIR, 'fasterrcnn', 'model.pt')

# Training data
TRAIN_IMAGES_DIR = os.path.join(BASE_DIR, 'dataset', 'train', 'merged')
TRAIN_LABELS_DIR = os.path.join(BASE_DIR, 'dataset', 'train', 'merged', 'labels')

# ---------------------------------------------------------------------------
# Test datasets  {name: (images_dir, expected_product_number)}
# ---------------------------------------------------------------------------
TEST_PE514F03 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE514F03')
TEST_PE014012 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE014012')
TEST_PE514024 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE514024')
TEST_MERGED   = os.path.join(BASE_DIR, 'dataset', 'test', 'merged')

TEST_DATASETS: dict[str, tuple[str, str]] = {
    "PE514F03": (TEST_PE514F03, "PE514F03"),
    "PE014012": (TEST_PE014012, "PE014012"),
    "PE514024": (TEST_PE514024, "PE514024"),
}
