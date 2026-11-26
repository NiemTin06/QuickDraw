
import numpy as np

from PIL import Image, ImageOps, ImageFilter
from io import BytesIO

from backend.app.models.model import model


CLASSES = [
    'cat', 'dog', 'bird', 'fish',
    'car', 'bus', 'bicycle', 'airplane',
    'apple', 'banana', 'pizza',
    'house', 'chair', 'clock', 'umbrella',
    'sun', 'tree', 'flower', 'star', 'cloud'
]



def preprocess_image(image_bytes: bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGBA")

    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    image = Image.alpha_composite(background, image)

    image = image.convert("L")

    image_array = np.array(image)
    mask = image_array < 245

    if not np.any(mask):
        raise ValueError("Không tìm thấy nét vẽ!")

    ys, xs = np.where(mask)
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    image = image.crop((x_min, y_min, x_max + 1, y_max + 1))
    image = ImageOps.invert(image)

    image.thumbnail((128, 128), Image.Resampling.LANCZOS)
    image = image.filter(ImageFilter.MaxFilter(7))

    image.thumbnail((24, 24), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2
    canvas.paste(image, (x, y))

    print("\n--- ẢNH 28x28 ĐƯA VÀO MODEL ---")
    debug_arr = np.array(canvas)
    for row in debug_arr:
        print("".join("██" if px > 128 else ".." for px in row))
    print("-------------------------------\n")
    # ------------------------------------------------------


    image_array = np.array(canvas, dtype=np.float32)
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array

def predict_image(image_bytes: bytes):
    image_array = preprocess_image(image_bytes)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = [
        {
            "label": CLASSES[int(index)],
            "confidence": float(predictions[index])
        }
        for index in top_indices
    ]

    return {
        "prediction": CLASSES[predicted_index],
        "confidence": float(predictions[predicted_index]),
        "top_predictions": top_predictions
    }
