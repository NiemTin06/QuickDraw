import json

from config import HISTORY_PATH

def load_history():
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history_file = json.load(f)
    return history_file

def save_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history.history, f)