"""Export trained weights to a faster runtime format.

    NVIDIA GPU : python export.py --weights best.pt --format engine --half
    CPU (Intel): python export.py --weights best.pt --format openvino
    Generic    : python export.py --weights best.pt --format onnx

Then run the app with:  set MODEL=<exported path>  (see README)
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (GPU only)")
    args = p.parse_args()

    out = YOLO(args.weights).export(format=args.format, imgsz=args.imgsz, half=args.half)
    print("Exported to:", out)


if __name__ == "__main__":
    main()
