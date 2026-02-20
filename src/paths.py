import os

# Base directory (project root, one level above src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, 'src')

# YOLO pre-trained models
PATH_YOLO_MODEL_V11_N = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo11n.pt')
PATH_YOLO_MODEL_V11_S = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo11s.pt')
PATH_YOLO_MODEL_V11_M = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo11m.pt')

# YOLO custom-trained models
PATH_YOLO_MODEL_CUSTOM_N = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo_custom_n.pt')
PATH_YOLO_MODEL_CUSTOM_S = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo_custom_s.pt')
PATH_YOLO_MODEL_CUSTOM_M = os.path.join(SRC_DIR, 'models', 'yolo', 'yolo_custom_m.pt')

# YOLO dataset config
PATH_YOLO_DATA_CONFIG = os.path.join(BASE_DIR, 'dataset', 'train', 'merged_yolo', 'data.yaml')

# YOLO debug output
PATH_YOLO_DEBUG = os.path.join(BASE_DIR, 'debug', 'yolo')

# Faster-RCNN
PATH_FASTER_RCNN_MODEL = os.path.join(SRC_DIR, 'models', 'fasterrcnn', 'model.pt')
PATH_FASTER_RCNN_DATASET_IMAGES = os.path.join(BASE_DIR, 'dataset', 'train', 'merged')
PATH_FASTER_RCNN_DATASET_LABELS = os.path.join(BASE_DIR, 'dataset', 'train', 'merged', 'labels')
PATH_FASTER_RCNN_DEBUG = os.path.join(BASE_DIR, 'debug', 'fasterrcnn')

# Test datasets
PATH_TEST_MERGED = os.path.join(BASE_DIR, 'dataset', 'test', 'merged')
PATH_TEST_PE514F03 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE514F03')
PATH_TEST_PE514024 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE514024')
PATH_TEST_PE014012 = os.path.join(BASE_DIR, 'dataset', 'test', 'PE014012')

# Debug output
PATH_DEBUG = os.path.join(BASE_DIR, 'debug')

# Map of YOLO model variant names to paths
YOLO_BASE_MODELS = {
    'n': PATH_YOLO_MODEL_V11_N,
    's': PATH_YOLO_MODEL_V11_S,
    'm': PATH_YOLO_MODEL_V11_M,
}

YOLO_CUSTOM_MODELS = {
    'n': PATH_YOLO_MODEL_CUSTOM_N,
    's': PATH_YOLO_MODEL_CUSTOM_S,
    'm': PATH_YOLO_MODEL_CUSTOM_M,
}
