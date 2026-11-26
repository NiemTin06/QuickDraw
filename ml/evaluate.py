
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

classes = [
    'cat', 'dog', 'bird',
    'car', 'bus', 'bicycle',
    'apple', 'banana', 'pizza',
    'house', 'chair', 'clock',
    'sun', 'tree', 'flower'
]

max_items = 10000
batch_size = 64

MODEL_PATH = Path("../models/quickdraw_cnn.keras")
RESULTS_DIR = Path("../results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print("\n========== LOADING DATASET ==========")

X = []
y = []

for idx, c in enumerate(classes):

    file_path = Path("../data") / f"{c}.npy"

    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {file_path}")

    data = np.load(file_path)

    if len(data) < max_items:
        raise ValueError(
            f"{c}.npy chỉ có {len(data)} ảnh. "
            f"Cần ít nhất {max_items} ảnh."
        )

    data = data[:max_items]

    X.append(data)
    y.append(np.full(len(data), idx))

    print(f"Loaded {c}: {len(data)} images")

# Gộp dữ liệu
X = np.concatenate(X, axis=0).astype("float32") / 255.0
X = X.reshape(-1, 28, 28, 1)

y = np.concatenate(y, axis=0)

print("\nTotal images:", len(X))
print("Total classes:", len(classes))


print("\n========== SPLITTING DATASET ==========")

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


print("\n========== LOADING MODEL ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy model: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
model.summary()


print("\n========== PREDICTING ==========")
y_pred_prob = model.predict(
    X_test,
    batch_size=batch_size,
    verbose=1
)
y_pred = np.argmax(y_pred_prob, axis=1)


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-score  : {f1 * 100:.2f}%")

# Lưu metrics
with open(RESULTS_DIR / "metrics.txt", "w", encoding="utf-8") as f:
    f.write("========== MODEL EVALUATION ==========\n")
    f.write(f"Accuracy  : {accuracy * 100:.2f}%\n")
    f.write(f"Precision : {precision * 100:.2f}%\n")
    f.write(f"Recall    : {recall * 100:.2f}%\n")
    f.write(f"F1-score  : {f1 * 100:.2f}%\n")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(classes)),
    target_names=classes,
    digits=4,
    zero_division=0
)
print(report)

with open(RESULTS_DIR / "classification_report.txt", "w",encoding="utf-8") as f:
    f.write(report)


cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(classes))
)

plt.figure(figsize=(14, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Confusion Matrix - QuickDraw CNN")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


cm_normalized = cm.astype("float") / cm.sum(
    axis=1,
    keepdims=True
)

plt.figure(figsize=(14, 12))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    xticklabels=classes,
    yticklabels=classes,
    vmin=0,
    vmax=1
)

plt.title("Normalized Confusion Matrix - QuickDraw CNN")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix_normalized.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n========== EVALUATION COMPLETED ==========")
print(f"All results saved in: {RESULTS_DIR.resolve()}")
