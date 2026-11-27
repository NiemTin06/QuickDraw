from config import DATA_DIR, MODEL_PATH, HISTORY_PATH, classes, max_items, echos, batch_size, callbacks
import numpy as np

def load_dataset():
    X = []
    y = []
    for idx, c in enumerate(classes):
        data = np.load(f"{DATA_DIR}/{c}.npy")[:max_items]
        if len(data) < max_items:
            raise ValueError(
                f"{c}.npy chỉ có {len(data)} ảnh, "
                f"cần ít nhất {max_items} ảnh."
            )

        data = data[:max_items]
        X.append(data)
        y.append(np.full(len(data), idx))
        print(f"Loaded {c}: {len(data)} images")

    X = np.concatenate(X, axis=0).astype("float32")
    X = X.reshape(-1, 28, 28, 1)
    y = np.concatenate(y, axis=0)
    return X, y
