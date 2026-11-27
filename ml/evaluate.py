
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ml.divide_dataset import divide_dataset
from ml.download_dataset import download_datasets
from ml.load_dataset import load_dataset
from ml.load_model import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from config import classes, DATA_DIR, METRICS_PATH, CLASSIFICATION_REPORT, CONFUSION_PATH, CONFUSION_NORMALIZED_PATH

max_items = 50000
batch_size = 64

def metric(y_test, y_pred):
    accuracy: float | int = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-score  : {f1 * 100:.2f}%")
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("========== MODEL EVALUATION ==========\n")
        f.write(f"Accuracy  : {accuracy * 100:.2f}%\n")
        f.write(f"Precisdiction : {precision * 100:.2f}%\n")
        f.write(f"Recall    : {recall * 100:.2f}%\n")
        f.write(f"F1-score  : {f1 * 100:.2f}%\n")

def get_classification_report(y_test, y_pred):
    report_data = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    sorted_indices = sorted(
        range(len(classes)),
        key=lambda i: report_data[classes[i]]["f1-score"],
        reverse=True
    )

    sorted_classes = [classes[i] for i in sorted_indices]

    report = classification_report(
        y_test,
        y_pred,
        labels=sorted_indices,
        target_names=sorted_classes,
        digits=4,
        zero_division=0
    )

    print(report)

    with open(CLASSIFICATION_REPORT, "w", encoding="utf-8") as f:
        f.write(report)

    return sorted_indices, sorted_classes

def draw_confusion_matrix(cm, title, store, labels, fmt):
    plt.figure(figsize=(14, 12))

    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(store, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

def evaluate(X, classes, X_train, X_test, y_train, y_test, X_val, y_val, model):
    print("\nTotal images:", len(X))
    print("Total classes:", len(classes))
    print("\n========== SPLITTING DATASET ==========")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))
    model.summary()
    print("\n========== PREDICTING ==========")
    y_pred_prob = model.predict(
        X_test,
        batch_size=batch_size,
        verbose=1
    )
    y_pred = np.argmax(y_pred_prob, axis=1)
    # Calculate metrics
    metric(y_test, y_pred)

    # Classification report
    sorted_indices, sorted_classes = get_classification_report(
        y_test, y_pred
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=sorted_indices
    )
    row_sums = cm.sum(axis=1, keepdims=True)

    cm_normalized = np.divide(
        cm.astype("float32"),
        row_sums,
        out=np.zeros_like(cm, dtype="float32"),
        where=row_sums != 0
    )

    draw_confusion_matrix(
        cm,
        "Confusion Matrix - QuickDraw CNN",
        CONFUSION_PATH,
        sorted_classes,
        "d"
    )

    # Draw normalized confusion matrix
    draw_confusion_matrix(
        cm_normalized,
        "Normalized Confusion Matrix - QuickDraw CNN",
        CONFUSION_NORMALIZED_PATH,
        sorted_classes,
        ".2f"
    )

if __name__ == "__main__":
    download_datasets(classes, DATA_DIR)
    X, y = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = divide_dataset(X, y)
    model = load_model()
    evaluate(X,classes, X_train, X_test, y_train, y_test, X_val, y_val, model)