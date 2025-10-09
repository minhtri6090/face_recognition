# Hướng dẫn triển khai nhận diện khuôn mặt trên Raspberry Pi 4B (2GB)

Tài liệu này mô tả từng bước để Raspberry Pi 4B nhận luồng MJPEG từ ESP32-S3 + camera UVC (800×600 @ 15 FPS) và xử lý nhận diện khuôn mặt với tốc độ mục tiêu 5–7 FPS trong môi trường Python 3.9.2. Nội dung tập trung vào độ ổn định và độ chính xác khi đường truyền mạng không ổn định.

## 1. Chuẩn bị phần cứng

- Raspberry Pi 4B bản 2GB, nguồn tối thiểu 5V/3A, thẻ microSD tốc độ cao ≥ 32 GB.
- ESP32-S3 + camera UVC đã cấu hình sẵn luồng MJPEG ở địa chỉ `http://192.168.1.16/stream`.
- Kết nối cả Pi và ESP32-S3 vào cùng mạng nội bộ ổn định (ưu tiên Ethernet cho Pi).

## 2. Chuẩn bị hệ điều hành và cập nhật

```bash
sudo apt update && sudo apt full-upgrade -y
sudo reboot
```

Sau khi khởi động lại, cài các gói cần thiết cho việc build thư viện nhận diện khuôn mặt:

```bash
sudo apt install -y python3-pip python3-venv cmake build-essential \
    libopenblas-dev liblapack-dev libatlas-base-dev libjpeg-dev \
    libtiff5-dev libpng-dev libavcodec-dev libavformat-dev libswscale-dev \
    libgtk-3-dev libboost-all-dev
```

## 3. Tạo môi trường ảo Python 3.9.2

```bash
python3 -m venv ~/venvs/faceenv
source ~/venvs/faceenv/bin/activate
pip install --upgrade pip wheel setuptools
```

## 4. Cài đặt thư viện

1. **OpenCV** (có hỗ trợ `FaceDetectorYN` – YuNet):
   ```bash
   pip install opencv-contrib-python==4.7.0.72
   ```
2. **face_recognition** (sử dụng dlib để tạo embedding):
   ```bash
   pip install face_recognition
   ```
3. Các thư viện phụ trợ:
   ```bash
   pip install numpy imutils
   ```

> Ghi chú: `face_recognition` cần biên dịch dlib, có thể mất vài phút trên Pi. Đảm bảo đủ RAM bằng cách bật SWAP 2 GB trong `sudo raspi-config` nếu gặp lỗi `memory allocation`.

## 5. Chuẩn bị mô hình và dữ liệu

1. Tạo thư mục chứa mô hình và tải YuNet:
   ```bash
   mkdir -p models
   wget -O models/face_detection_yunet_2023mar.onnx \
       https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   ```
2. Tạo thư mục chứa ảnh chân dung chuẩn hóa 1 người/ảnh trong `data/known_faces/`. Ví dụ:
   ```bash
   mkdir -p data/known_faces/quan_ly data/known_faces/nhan_vien
   cp ~/anh/quan_ly.jpg data/known_faces/quan_ly/
   cp ~/anh/nhan_vien.png data/known_faces/nhan_vien/
   ```
   Mỗi file sẽ tạo thành một embedding với tên theo tên file (không tính phần mở rộng). Hãy dùng ảnh rõ nét, khuôn mặt chính diện.

## 6. Cấu hình hệ thống để giữ 5–7 FPS

- **Ưu tiên kết nối mạng có dây:** giúp giảm độ trễ và ngắt kết nối.
- **Tăng kích thước bộ nhớ GPU** trong `sudo raspi-config` → `Performance Options` → `GPU Memory` đặt 128 MB để hỗ trợ OpenCV hiển thị (nếu cần).
- **Tối ưu điện năng:** đảm bảo Pi được cấp nguồn ổn định; sử dụng tản nhiệt để CPU không giảm xung.
- **Giảm độ phân giải xử lý:** mã nguồn mặc định dùng hệ số `--detection-scale 0.75` (tương đương ~600×450) vẫn đủ chính xác cho khoảng cách xa khi dùng YuNet.
- **Không bật giao diện hiển thị (`--display`)** khi chạy headless để tiết kiệm CPU.

## 7. Chạy thử

```bash
python3 src/stream_face_recognition.py \
    --stream-url http://192.168.1.16/stream \
    --model-path models/face_detection_yunet_2023mar.onnx \
    --known-faces data/known_faces \
    --detection-scale 0.75 \
    --tolerance 0.45
```

Màn hình terminal sẽ hiển thị số khuôn mặt và FPS ước lượng. Nhấn `Ctrl+C` để dừng.

## 8. Xử lý mất kết nối mạng

Luồng MJPEG có thể gián đoạn, script đã bao gồm logic tự động reconnect với thời gian chờ 2 giây. Có thể điều chỉnh:

- `--reconnect-delay`: thời gian nghỉ giữa các lần kết nối lại.
- `--max-retries`: số lần thử tối đa (0 = vô hạn).

Khuyến nghị đặt `--queue-size 2` để giảm độ trễ khi kết nối lại.

## 9. Đánh giá và tinh chỉnh

- **Khoảng cách xa:** nếu cần chính xác hơn, hãy thu thập ảnh mẫu ở nhiều góc độ, thêm ánh sáng tốt, và cân nhắc tăng `--detection-scale` lên `1.0` khi Pi vẫn đạt 5 FPS.
- **Độ nhạy nhận diện:** giảm `--tolerance` (ví dụ 0.38) để tránh nhầm lẫn, hoặc tăng (0.55) nếu bỏ sót nhiều.
- **Theo dõi hiệu suất:** dùng `htop` để kiểm tra CPU/RAM. Nếu CPU quá cao, có thể giảm FPS đầu vào của ESP32-S3 xuống 12 hoặc 10.

## 10. Khởi động cùng hệ thống (tùy chọn)

Tạo service systemd:

```bash
sudo tee /etc/systemd/system/face-recognition.service <<'SERVICE'
[Unit]
Description=HTTP Stream Face Recognition
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/face_recognition
Environment=PATH=/home/pi/venvs/faceenv/bin
ExecStart=/home/pi/venvs/faceenv/bin/python3 \
    /home/pi/face_recognition/src/stream_face_recognition.py \
    --stream-url http://192.168.1.16/stream \
    --model-path /home/pi/face_recognition/models/face_detection_yunet_2023mar.onnx \
    --known-faces /home/pi/face_recognition/data/known_faces \
    --detection-scale 0.75
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable --now face-recognition.service
```

## 11. Kiểm thử và bảo trì

- Cập nhật định kỳ ảnh mẫu khi nhân sự thay đổi.
- Nếu thay camera, giữ cùng độ phân giải để tránh phải điều chỉnh lại tham số.
- Sao lưu mô hình và thư mục `data/known_faces` để khôi phục nhanh chóng.

---

**Mẹo bổ sung:**
- Có thể dùng `screen` hoặc `tmux` khi chạy thủ công để không mất tiến trình.
- Nếu cần gửi cảnh báo, tích hợp thêm MQTT hoặc webhook trong script.
- Khi FPS giảm mạnh, kiểm tra nhiệt độ CPU (`vcgencmd measure_temp`).
