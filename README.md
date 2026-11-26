Markdown
# 🎨 Quick, Draw! AI — Nhận diện nét vẽ bằng CNN & Cử chỉ tay

Ứng dụng web nhận diện hình vẽ tay thời gian thực dựa trên bộ dữ liệu **Google Quick, Draw!**, kết hợp mô hình mạng nơ-ron tích chập (**CNN**) xây dựng bằng TensorFlow/Keras và công nghệ theo dõi bàn tay **MediaPipe Hands**.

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

---

## 📂 Cấu trúc thư mục
```text
QuickDraw/
├── backend/              # API FastAPI (/predict, /model/info) & serve static files
├── frontend/             # Giao diện web (index.html, style.css, script.js)
├── models/               # Mô hình đã huấn luyện (quickdraw_cnn.keras)
├── results/              # Biểu đồ quá trình huấn luyện & Confusion Matrix
├── download_data.py      # Script tải bộ dữ liệu .npy từ Google Quick, Draw!
├── train.py              # Script huấn luyện mô hình CNN
├── evaluate.py           # Đánh giá mô hình và xuất ma trận nhầm lẫn
├── plot_history.py       # Vẽ biểu đồ Accuracy / Loss
├── run.py                # Khởi chạy server và tự động mở trình duyệt
├── desktop_app.py        # Chạy ứng dụng dạng cửa sổ Desktop (pywebview)
├── run.bat / run.sh      # Script cài đặt và chạy nhanh 1-click
└── requirements.txt      # Danh sách thư viện Python
```

🚀 Cách cài đặt và chạy nhanh
Yêu cầu: Máy đã cài đặt Python 3.10+ và Git.

1. Tải mã nguồn về máy
Bash
git clone [https://github.com/NiemTin06/QuickDraw.git](https://github.com/NiemTin06/QuickDraw.git)
cd QuickDraw
2. Chạy ứng dụng (Tự động cài thư viện lần đầu)
Trên Windows: Nháy đúp chuột vào file run.bat.

Trên Linux / macOS: Mở terminal và chạy:

Bash
chmod +x run.sh
./run.sh
Sau khi khởi động, ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: http://127.0.0.1:8000.

3. (Tùy chọn) Chạy thủ công
Bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py
(Nếu muốn chạy dạng app Desktop bằng pywebview trên Linux, cài thêm: pip install PyQt6 PyQt6-WebEngine qtpy rồi chạy python desktop_app.py).

🧠 Huấn luyện lại mô hình (Tùy chọn)
Mô hình đã được huấn luyện sẵn trong models/quickdraw_cnn.keras. Nếu muốn tự tải dữ liệu và huấn luyện lại từ đầu:

Bash
# 1. Tải tập dữ liệu .npy vào thư mục data/
python download_data.py

# 2. Huấn luyện mô hình CNN
python train.py

# 3. Đánh giá và vẽ biểu đồ
python evaluate.py
python plot_history.py

*(Mẹo: Nếu trong thư mục `results/` bạn có ảnh biểu đồ như `confusion_matrix.png` hay `history.png`, bạn có thể chèn thêm mục `## 📊 Kết quả huấn luyện` với cú pháp `![Confusion Matrix](results/confusion_matrix.png)` để trang GitHub nhìn trực quan hơn).*