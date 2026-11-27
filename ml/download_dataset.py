import urllib.request
import os
from config import BASE_URL

def download_datasets(classes, data_dir='../data'):
    os.makedirs(data_dir, exist_ok=True)

    for c in classes:
        file_path = os.path.join(data_dir, f"{c}.npy")
        if not os.path.exists(file_path):
            print(f"Downloading {c} dataset...")
            urllib.request.urlretrieve(f"{BASE_URL}{c}.npy", file_path)
        else:
            print(f"Skipping {c} dataset...")
    print("Done!")

if __name__ == "__main__":
    download_datasets()