import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
import json
from pathlib import Path
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from ml.download_data import classes, download_datasets


X = []
y = []
max_items = 50000
echos = 30
batch_size=256

download_datasets()

for idx, c in enumerate(classes):
    data = np.load(f"data/{c}.npy")[:max_items]
    if len(data) < max_items:
        raise ValueError(
            f"{c}.npy chỉ có {len(data)} ảnh, "
            f"cần ít nhất {max_items} ảnh."
        )

    data = data[:max_items]
    X.append(data)
    y.append(np.full(len(data), idx))


X = np.concatenate(X, axis=0).reshape(-1, 28, 28, 1)
y = np.concatenate(y, axis=0)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

model = models.Sequential([
    layers.Input(shape=(28,28,1)),
    layers.Rescaling(1./255),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128 , activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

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

history = model.fit(X_train, y_train, epochs=echos, batch_size=batch_size, validation_data=(X_val, y_val), callbacks=callbacks)

Path("../results").mkdir(exist_ok=True)
with open("../results/history.json", "w") as f:
    json.dump(history.history, f)

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

model.save("models/quickdraw_cnn.keras")
print("Đã lưu mô hình thành công: quickdraw_cnn.keras")
