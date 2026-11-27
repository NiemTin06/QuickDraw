from config import MODEL_PATH
import tensorflow as tf

def load_model():
    print("\n========== LOADING MODEL ==========")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {MODEL_PATH}"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    return model