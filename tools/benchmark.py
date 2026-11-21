"""Measure pure model speed (no camera, no Flask) so you can compare
.pt vs ONNX/OpenVINO/TensorRT and different --imgsz values.

    python tools/benchmark.py --weights best.pt --imgsz 640
"""
import argparse
import time

import numpy as np
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    model = YOLO(args.weights)
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        model.predict(img, imgsz=args.imgsz, verbose=False, device=args.device)
    t0 = time.perf_counter()
    for _ in range(args.runs):
        model.predict(img, imgsz=args.imgsz, verbose=False, device=args.device)
    dt = (time.perf_counter() - t0) / args.runs
    print(f"{args.weights} @ {args.imgsz}: {dt * 1000:.1f} ms/frame  ->  {1 / dt:.1f} FPS")


if __name__ == "__main__":
    main()
