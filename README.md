# Raspberry Pi HTTP Stream Face Recognition

Repo này chứa mã nguồn và hướng dẫn để Raspberry Pi 4B (2GB) nhận luồng MJPEG từ ESP32-S3 + camera UVC và thực hiện nhận diện khuôn mặt ổn định 5–7 FPS với Python 3.9.2.

## Thành phần

- `src/stream_face_recognition.py`: Script Python đọc luồng HTTP, tự động reconnect, phát hiện khuôn mặt bằng OpenCV YuNet và nhận dạng bằng `face_recognition`.
- `docs/rpi_face_recognition_setup.md`: Hướng dẫn chi tiết từng bước cài đặt và vận hành trên Raspberry Pi.
- `models/`: Thư mục chứa mô hình YuNet (`face_detection_yunet_2023mar.onnx`).
- `data/known_faces/`: Thư mục chứa ảnh mẫu để tạo embedding nhận diện.

## Chạy nhanh

1. Cài đặt phụ thuộc (chi tiết xem tài liệu trong `docs/`):
   ```bash
   pip install opencv-contrib-python==4.7.0.72 face_recognition numpy imutils
   ```
2. Tạo thư mục mô hình và tải YuNet:
   ```bash
   mkdir -p models
   wget -O models/face_detection_yunet_2023mar.onnx \
       https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   ```
3. Đặt ảnh mẫu vào `data/known_faces/`.
4. Chạy script:
   ```bash
   python3 src/stream_face_recognition.py \
       --stream-url http://192.168.1.16/stream \
       --model-path models/face_detection_yunet_2023mar.onnx \
       --known-faces data/known_faces
   ```

Thông tin chi tiết và các mẹo tối ưu vui lòng xem trong [docs/rpi_face_recognition_setup.md](docs/rpi_face_recognition_setup.md).
