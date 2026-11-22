"""Real-time waste type recognition: YOLO + threaded capture + Flask MJPEG stream.

Why this is fast (vs. the old Faster R-CNN + Flask loop):
  * One-stage YOLO detector instead of two-stage Faster R-CNN.
  * Camera capture runs in its own thread, so inference never waits on I/O
    and always sees the newest frame (no growing lag).
  * Inference runs in its own thread, once, no matter how many browsers connect.
  * FP16 on GPU, optional ONNX/OpenVINO/TensorRT export, lean drawing + JPEG encode.

Configure with environment variables (all optional):
  MODEL=runs/detect/waste_v2/weights/best.pt   CAMERA=0   IMGSZ=640
  CONF=0.4   DEVICE=0|cpu   JPEG_QUALITY=80   PORT=5000
"""
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO

MODEL_PATH = os.getenv("MODEL", "runs/detect/waste_v2/weights/best.pt")
CAMERA = os.getenv("CAMERA", "0")
IMGSZ = int(os.getenv("IMGSZ", "640"))
CONF = float(os.getenv("CONF", "0.4"))
DEVICE = os.getenv("DEVICE") or None
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "80"))
PORT = int(os.getenv("PORT", "5000"))


class CameraThread(threading.Thread):
    """Continuously reads the camera and keeps only the latest frame."""

    def __init__(self, source):
        super().__init__(daemon=True)
        src = int(source) if str(source).isdigit() else source
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera/source: {source}")
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame

    def latest(self):
        with self.lock:
            return self.frame


class Detector(threading.Thread):
    """Runs YOLO on the newest frame and publishes annotated JPEGs."""

    def __init__(self, camera, model_path):
        super().__init__(daemon=True)
        self.camera = camera
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.colors = {
            i: tuple(int(c) for c in np.random.RandomState(i).randint(60, 255, 3))
            for i in self.names
        }
        # FP32 by default: it was faster than FP16 on a GTX 1650. Set HALF=1 to try FP16.
        self.half = os.getenv("HALF", "0") == "1" and _cuda_available()
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.fps = 0.0
        self.infer_ms = 0.0
        self.detections = []
        self.running = True

    def _warmup(self):
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(3):
            self.model.predict(dummy, imgsz=IMGSZ, verbose=False, device=DEVICE, half=self.half)

    def run(self):
        self._warmup()
        last_frame_id = None
        t_prev = time.perf_counter()
        while self.running:
            frame = self.camera.latest()
            if frame is None or id(frame) == last_frame_id:
                time.sleep(0.002)
                continue
            last_frame_id = id(frame)

            t0 = time.perf_counter()
            res = self.model.predict(
                frame, imgsz=IMGSZ, conf=CONF, verbose=False, device=DEVICE, half=self.half
            )[0]
            infer_ms = (time.perf_counter() - t0) * 1000

            dets = []
            out = frame.copy()
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = f"{self.names[cls]} {conf:.2f}"
                color = self.colors[cls]
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 1, cv2.LINE_AA)
                dets.append({"class": self.names[cls], "confidence": round(conf, 3)})

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            self.fps = inst_fps if self.fps == 0 else 0.9 * self.fps + 0.1 * inst_fps
            self.infer_ms = infer_ms if self.infer_ms == 0 else 0.9 * self.infer_ms + 0.1 * infer_ms

            cv2.putText(out, f"{self.fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            with self.cond:
                self.jpeg = buf.tobytes()
                self.detections = dets
                self.seq += 1
                self.cond.notify_all()


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


app = Flask(__name__)
camera = CameraThread(CAMERA)
camera.start()
detector = Detector(camera, MODEL_PATH)
detector.start()


def mjpeg_stream():
    last = -1
    while True:
        with detector.cond:
            detector.cond.wait_for(lambda: detector.seq != last, timeout=5)
            if detector.jpeg is None or detector.seq == last:
                continue
            last = detector.seq
            jpeg = detector.jpeg
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


@app.route("/")
def home():
    return render_template("landing.html")


@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    return jsonify(
        fps=round(detector.fps, 1),
        inference_ms=round(detector.infer_ms, 1),
        model=os.path.basename(MODEL_PATH),
        imgsz=IMGSZ,
        detections=detector.detections,
    )


if __name__ == "__main__":
    # threaded=True so the stream and /stats can be served at the same time
    app.run(host="127.0.0.1", port=PORT, threaded=True, debug=False)
