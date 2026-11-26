
import json
import matplotlib.pyplot as plt
from pathlib import Path

with open("../results/history.json", "r") as f:
    history = json.load(f)

epochs = range(1, len(history["accuracy"]) + 1)

RESULTS_DIR = Path("../results")
RESULTS_DIR.mkdir(exist_ok=True)


# ==================================
# 1. Training Accuracy vs Validation Accuracy
# ==================================

plt.figure(figsize=(10, 5))

plt.plot(
    epochs,
    history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "accuracy.png", dpi=300)
plt.show()


# ==================================
# 2. Training Loss vs Validation Loss
# ==================================

plt.figure(figsize=(10, 5))

plt.plot(
    epochs,
    history["loss"],
    label="Training Loss"
)

plt.plot(
    epochs,
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "loss.png", dpi=300)
plt.show()
