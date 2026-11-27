from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'

# Project root
BASE_DIR = Path(__file__).resolve().parent

# Directories
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ML_DIR = BASE_DIR / "ml"

# File paths
MODEL_PATH = MODEL_DIR / "quickdraw_cnn.keras"
HISTORY_PATH = RESULTS_DIR / "history.json"
ACCURACY_PATH = RESULTS_DIR / "accuracy.png"
LOSS_PATH = RESULTS_DIR / "loss.png"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
CLASSIFICATION_REPORT = RESULTS_DIR / "classification_report.txt"
CONFUSION_PATH = RESULTS_DIR / "confusion_matrix.png"
CONFUSION_NORMALIZED_PATH = RESULTS_DIR / "confusion_matrix_normalized.png"

# Create directories
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
classes = [
    'cat', 'dog', 'bird', 'fish',
    'car', 'bus', 'bicycle', 'airplane',
    'apple', 'banana', 'pizza',
    'house', 'chair', 'clock', 'umbrella',
    'sun', 'tree', 'flower', 'star', 'cloud'
]

max_items = 50000
echos = 30
batch_size=256

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=4,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-5
    )
]
