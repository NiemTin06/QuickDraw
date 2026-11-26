from pathlib import Path
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = BASE_DIR / "models" / "quickdraw_cnn.keras"

model = keras.models.load_model(MODEL_PATH)

print("QuickDraw CNN loaded successfully!")