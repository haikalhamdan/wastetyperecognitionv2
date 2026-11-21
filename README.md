# Waste Type Recognition v2

Real-time waste detection rebuilt around a one-stage YOLO detector, with a
threaded capture/inference pipeline and a Flask MJPEG viewer.

## Layout

```
WasteTypeRecognitionv2/
├── app.py              # Flask app: camera thread + inference thread + MJPEG stream
├── train.py            # train YOLO on your dataset
├── export.py           # export to ONNX / OpenVINO / TensorRT for more speed
├── data.yaml           # dataset config (edit class names!)
├── requirements.txt
├── templates/index.html
└── tools/
    ├── voc_to_yolo.py  # convert your old Faster R-CNN (Pascal VOC XML) dataset
    └── benchmark.py    # measure pure model FPS
```

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
# Install PyTorch for your hardware first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## 2. Reuse your old dataset

If your Faster R-CNN data is Pascal VOC (images + `.xml`):

```bash
python tools/voc_to_yolo.py --images <old_images_dir> --xmls <old_xml_dir> --out datasets/waste
```

Open `datasets/waste/classes.txt` and copy the names into `data.yaml`.
(If your old labels are COCO JSON, tell me and I'll add a converter.)

## 3. Train

```bash
python train.py --model yolo11n.pt --epochs 100 --imgsz 640 --device 0
```

Weights land in `runs/detect/waste_v2/weights/best.pt`.
Start with `n` (nano). Move to `yolo11s.pt` only if accuracy is not enough.

## 4. Run the app

Windows (cmd):
```
set MODEL=runs\detect\waste_v2\weights\best.pt
python app.py
```
Linux/Mac: `MODEL=runs/detect/waste_v2/weights/best.pt python app.py`

Open http://127.0.0.1:5000

Settings (env vars): `CAMERA` (0, 1 or a video path), `IMGSZ`, `CONF`, `DEVICE`, `JPEG_QUALITY`, `PORT`.

## 5. Squeeze out more FPS

| Situation | What to do |
|---|---|
| NVIDIA GPU | `python export.py --weights best.pt --format engine --half`, then `MODEL=best.engine` |
| CPU only (Intel) | `python export.py --weights best.pt --format openvino`, then `MODEL=best_openvino_model` |
| Still slow | Lower `IMGSZ` to 480 or 416 (retrain/export at the same size for best accuracy) |
| Stream feels heavy | Lower `JPEG_QUALITY` to 60-70 |

Use `python tools/benchmark.py --weights <model>` to compare formats objectively.

## Notes

- Ultralytics YOLO is AGPL-3.0 licensed. Fine for a personal/academic project;
  check the license if you plan to ship it commercially.
- Always check `/stats` (or the on-screen panel) to see inference ms vs total FPS:
  if inference is fast but FPS is low, the bottleneck is the camera or JPEG streaming.
