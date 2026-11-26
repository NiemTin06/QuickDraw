import threading
import time
import uvicorn
import webview
from backend.main import app  # <-- Import từ backend.main

def start_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

if __name__ == "__main__":
    threading.Thread(target=start_server, daemon=True).start()
    time.sleep(1.5)

    webview.create_window(
        title="QuickDraw with AI",
        url="http://127.0.0.1:8000",
        width=1200,
        height=800,
        resizable=True
    )
    webview.start()