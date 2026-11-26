import urllib.request
import os

classes = [
    'cat', 'dog', 'bird', 'fish',
    'car', 'bus', 'bicycle', 'airplane',
    'apple', 'banana', 'pizza',
    'house', 'chair', 'clock', 'umbrella',
    'sun', 'tree', 'flower', 'star', 'cloud'
]

BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'

def download_datasets(classes=classes, data_dir='./data'):
    os.makedirs(data_dir, exist_ok=True)

    for c in classes:
        file_path = os.path.join(data_dir, f"{c}.npy")
        if not os.path.exists(file_path):
            print(f"Downloading {c} dataset...")
            urllib.request.urlretrieve(f"{BASE_URL}{c}.npy", file_path)
        else:
            print(f"Skipping {c} dataset...")
    print("Done!")

# Chỉ chạy khi thực thi trực tiếp file này, không chạy khi bị import
if __name__ == "__main__":
    download_datasets()