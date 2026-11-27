import matplotlib.pyplot as plt
from config import ACCURACY_PATH, LOSS_PATH
from ml.handle_history import load_history

def get_history_and_epochs():
    history = load_history()
    epochs = range(1, len(history["accuracy"]) + 1)
    return history, epochs

# ==================================
# 1. Training Accuracy vs Validation Accuracy
# ==================================

def accuracy(history, epochs):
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

    plt.savefig(ACCURACY_PATH, dpi=300)
    plt.show()


# ==================================
# 2. Training Loss vs Validation Loss
# ==================================

def loss(history,epochs):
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

    plt.savefig(LOSS_PATH, dpi=300)
    plt.show()

if __name__ == "__main__":
    history, epochs = get_history_and_epochs()
    accuracy(history, epochs)
    loss(history, epochs)
