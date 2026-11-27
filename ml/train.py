import numpy as np
from tensorflow.keras import layers, models
import json

from ml.download_dataset import download_datasets
from config import DATA_DIR, MODEL_PATH, classes, echos, batch_size, callbacks
from ml.divide_dataset import divide_dataset
from ml.handle_history import save_history
from ml.load_dataset import load_dataset


def cnn_training(X_train, X_val, y_train, y_val):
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


    history = model.fit(X_train, y_train, epochs=echos, batch_size=batch_size, validation_data=(X_val, y_val), callbacks=callbacks)
    save_history(history)
    model.save(MODEL_PATH)
    print("Đã lưu mô hình thành công: quickdraw_cnn.keras")

if __name__ == "__main__":
    download_datasets(classes, DATA_DIR)
    X, y = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = divide_dataset(X, y)
    cnn_training(X_train, X_val, y_train, y_val)


