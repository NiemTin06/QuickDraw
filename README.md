Markdown
# 🎨 Quick, Draw! AI — Nhận diện nét vẽ bằng CNN & Cử chỉ tay

Ứng dụng nhận diện hình vẽ tay thời gian thực dựa trên bộ dữ liệu **Google Quick, Draw!**, kết hợp mô hình mạng nơ-ron tích chập (**CNN**) xây dựng bằng TensorFlow/Keras và công nghệ theo dõi bàn tay **MediaPipe Hands**.

![img.png](img.png)

## ✨ Tính năng chính
* **Vẽ bằng chuột / cảm ứng:** Vẽ trực tiếp trên khung Canvas và nhận kết quả dự đoán Top-K kèm độ tin cậy (confidence) từ AI.
* **Vẽ bằng cử chỉ tay (Webcam + MediaPipe Hands):**
  * ☝️ **Giơ ngón trỏ:** Vẽ nét trên không trung.
  * 👍 **Giơ ngón cái (Thumbs-up):** Gửi hình vẽ cho AI dự đoán.
  * 🖐️ **Xòe bàn tay (Open palm):** Xóa toàn bộ bảng vẽ.
* **Xem thông tin mô hình:** Hiển thị trực tiếp kiến trúc, kích thước đầu vào (`28x28x1`) và danh sách nhãn lớp qua API `/model/info`.

---

## 🛠️ Công nghệ sử dụng
* **AI / Machine Learning:** Python, TensorFlow / Keras (CNN), NumPy, Scikit-learn, Matplotlib, Seaborn.
* **Backend:** FastAPI, Uvicorn, Pillow.
* **Frontend:** HTML5 Canvas, CSS3, JavaScript, MediaPipe Hands.
* **Desktop (Tùy chọn):** PyWebView.

---

## 📂 Cấu trúc thư mục
```text
QuickDraw/
├── backend/              # API FastAPI (/predict, /model/info) & serve static files
├── frontend/             # Giao diện web (index.html, style.css, script.js)
├── config.py
├── data/
├── models/
├── results/
│
├── ml/
│   ├── __init__.py
│   ├── download_dataset.py
│   ├── load_dataset.py
│   ├── divide_dataset.py
│   ├── train.py
│   ├── load_model.py
│   └── evaluate.py
│
├── .venv/
├── requirements.txt
└── README.md
```
🚀 Cài đặt và khởi chạy
Yêu cầu: Máy đã cài đặt Python 3.10+ và Git.

1. Tải mã nguồn và cài đặt thư viện

```
git clone [https://github.com/NiemTin06/QuickDraw.git](https://github.com/NiemTin06/QuickDraw.git)
cd QuickDraw
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Trên Windows:
.venv\Scripts\activate
# Trên Linux / macOS:
source .venv/bin/activate
```

# Cài đặt thư viện

```
pip install -r requirements.txt
```

2. Chạy ứng dụng

Cách 1: Chạy trên trình duyệt Web

```
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Sau đó mở trình duyệt và truy cập: http://127.0.0.1:8000.

Cách 2: Chạy dạng ứng dụng Desktop

```
python desktop_app.py
```

(Lưu ý cho người dùng Linux: Nếu gặp lỗi giao diện pywebview, cần cài thêm pip install PyQt6 PyQt6-WebEngine qtpy).

🧠 Huấn luyện lại mô hình (Tùy chọn)
Mô hình đã được huấn luyện sẵn trong models/quickdraw_cnn.keras. Nếu muốn tự tải dữ liệu và huấn luyện lại từ đầu:

```
Bash
# 1. Tải tập dữ liệu .npy vào thư mục data/
python -m ml.train


# 3. Đánh giá và vẽ biểu đồ
python -m ml.evaluate
python -m ml.plot_history
```