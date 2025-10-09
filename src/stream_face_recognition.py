"""Stream face recognition pipeline for Raspberry Pi 4B.

This module connects to an HTTP MJPEG stream (e.g. from an ESP32-S3 running
ESP32-CAM firmware) and performs face detection + recognition while handling
network instability.  It targets Python 3.9 and OpenCV's YuNet face detector.

Typical usage on Raspberry Pi:

    python3 src/stream_face_recognition.py \
        --stream-url http://192.168.1.16/stream \
        --model-path models/face_detection_yunet_2023mar.onnx \
        --known-faces data/known_faces

The script prints live FPS statistics and optionally renders an annotated
preview window (disabled by default because a headless mode is faster).
"""

from __future__ import annotations

import argparse
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import face_recognition
import numpy as np


@dataclass
class FaceIdentity:
    name: str
    encoding: np.ndarray


class StreamReader(threading.Thread):
    """Continuously grab frames from a VideoCapture and push them into a queue."""

    def __init__(
        self,
        url: str,
        frame_queue: "queue.Queue[np.ndarray]",
        reconnect_delay: float = 2.0,
        max_retries: int = 0,
    ) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.frame_queue = frame_queue
        self.reconnect_delay = reconnect_delay
        self.max_retries = max_retries
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:  # pragma: no cover - threaded I/O logic
        retries = 0
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(self.url)
            if not cap.isOpened():
                retries += 1
                if self.max_retries and retries > self.max_retries:
                    break
                time.sleep(self.reconnect_delay)
                continue

            retries = 0
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    try:
                        self.frame_queue.put(frame, timeout=0.1)
                    except queue.Full:
                        # Drop frames when the consumer is too slow to keep up.
                        pass
            finally:
                cap.release()

            if not self._stop_event.is_set():
                time.sleep(self.reconnect_delay)


class FPSCounter:
    def __init__(self, smoothing: float = 0.9) -> None:
        self.prev_time = time.perf_counter()
        self.smoothing = smoothing
        self.fps = 0.0

    def update(self) -> float:
        now = time.perf_counter()
        delta = now - self.prev_time
        self.prev_time = now
        if delta > 0:
            instantaneous = 1.0 / delta
            if self.fps == 0.0:
                self.fps = instantaneous
            else:
                self.fps = self.smoothing * self.fps + (1 - self.smoothing) * instantaneous
        return self.fps


class FaceRecognizer:
    def __init__(
        self,
        detector: cv2.FaceDetectorYN,
        identities: Iterable[FaceIdentity],
        detection_scale: float = 1.0,
        recognition_tolerance: float = 0.45,
    ) -> None:
        self.detector = detector
        self.identities = list(identities)
        self.detection_scale = detection_scale
        self.recognition_tolerance = recognition_tolerance
        self.known_encodings = np.stack([f.encoding for f in self.identities]) if self.identities else np.empty((0, 128))

    def _resize_for_detection(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.detection_scale == 1.0:
            return frame, 1.0
        resized = cv2.resize(frame, None, fx=self.detection_scale, fy=self.detection_scale)
        return resized, 1.0 / self.detection_scale

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        scaled_frame, inv_scale = self._resize_for_detection(frame)
        h, w = scaled_frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(scaled_frame)
        boxes: List[Tuple[int, int, int, int]] = []
        if faces is None:
            return boxes
        for face in faces:
            x, y, w_box, h_box = face[:4]
            left = int(max(x * inv_scale, 0))
            top = int(max(y * inv_scale, 0))
            right = int(min((x + w_box) * inv_scale, frame.shape[1]))
            bottom = int(min((y + h_box) * inv_scale, frame.shape[0]))
            boxes.append((top, right, bottom, left))
        return boxes

    def recognize(self, frame: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> List[str]:
        if not boxes or self.known_encodings.size == 0:
            return ["unknown" for _ in boxes]
        rgb = frame[:, :, ::-1]
        encodings = face_recognition.face_encodings(rgb, boxes)
        names: List[str] = []
        for encoding in encodings:
            distances = face_recognition.face_distance(self.known_encodings, encoding)
            if len(distances) == 0:
                names.append("unknown")
                continue
            best_idx = int(np.argmin(distances))
            best_distance = float(distances[best_idx])
            if best_distance <= self.recognition_tolerance:
                names.append(self.identities[best_idx].name)
            else:
                names.append("unknown")
        return names


def load_known_faces(known_faces_dir: Path) -> List[FaceIdentity]:
    identities: List[FaceIdentity] = []
    for image_path in sorted(known_faces_dir.glob("**/*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = face_recognition.load_image_file(str(image_path))
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            print(f"[WARN] No face found in {image_path}, skipping", file=sys.stderr)
            continue
        name = image_path.stem
        identities.append(FaceIdentity(name=name, encoding=encodings[0]))
    return identities


def annotate_frame(frame: np.ndarray, boxes: List[Tuple[int, int, int, int]], names: List[str]) -> np.ndarray:
    for (top, right, bottom, left), name in zip(boxes, names):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return frame


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HTTP stream face recognition")
    parser.add_argument("--stream-url", required=True, help="HTTP MJPEG stream URL")
    parser.add_argument("--model-path", required=True, help="Path to YuNet ONNX model")
    parser.add_argument(
        "--known-faces",
        type=Path,
        default=Path("data/known_faces"),
        help="Directory with reference images (default: data/known_faces)",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=2,
        help="Frame queue size for the reader thread (default: 2)",
    )
    parser.add_argument(
        "--detection-scale",
        type=float,
        default=0.75,
        help="Scaling factor for detection (default: 0.75 for ~600x450 input)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.45,
        help="Recognition tolerance (smaller is stricter, default: 0.45)",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show an annotated window (slower, disable for headless mode)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Maximum reconnection attempts (0 = infinite)",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=2.0,
        help="Seconds to wait before reconnecting (default: 2.0)",
    )
    return parser.parse_args(argv)


def create_detector(model_path: str) -> cv2.FaceDetectorYN:
    backend_id = cv2.dnn.DNN_BACKEND_OPENCV
    target_id = cv2.dnn.DNN_TARGET_CPU
    detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000)
    detector.setBackend(backend_id)
    detector.setTarget(target_id)
    return detector


def main(argv: List[str]) -> int:  # pragma: no cover - integration logic
    args = parse_args(argv)

    known_faces_dir = args.known_faces
    if not known_faces_dir.exists():
        print(f"[INFO] Known faces directory {known_faces_dir} does not exist; continuing with empty gallery")

    identities = load_known_faces(known_faces_dir)
    print(f"[INFO] Loaded {len(identities)} known identities")

    detector = create_detector(args.model_path)
    recognizer = FaceRecognizer(
        detector=detector,
        identities=identities,
        detection_scale=args.detection_scale,
        recognition_tolerance=args.tolerance,
    )

    frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=args.queue_size)
    reader = StreamReader(
        url=args.stream_url,
        frame_queue=frame_queue,
        reconnect_delay=args.reconnect_delay,
        max_retries=args.max_retries,
    )
    reader.start()

    stop_event = threading.Event()

    def handle_sigint(signum, frame):  # pragma: no cover - signal handler
        stop_event.set()
        reader.stop()

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    fps_counter = FPSCounter()

    print("[INFO] Starting recognition loop. Press Ctrl+C to stop.")
    try:
        while not stop_event.is_set():
            try:
                frame = frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            boxes = recognizer.detect(frame)
            names = recognizer.recognize(frame, boxes)

            fps = fps_counter.update()
            print(f"[INFO] {len(boxes)} faces | FPS: {fps:.2f}", end="\r", flush=True)

            if args.display:
                annotated = annotate_frame(frame.copy(), boxes, names)
                cv2.imshow("Face Recognition", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break
    finally:
        reader.stop()
        reader.join(timeout=2.0)
        cv2.destroyAllWindows()
        print("\n[INFO] Stopped")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main(sys.argv[1:]))
