"""Train a YOLO detector on the waste dataset.

Example:
    python train.py --model yolo11n.pt --epochs 100 --imgsz 640
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11n.pt", help="pretrained weights (n=fastest, s=more accurate)")
    p.add_argument("--data", default="data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1, help="-1 = auto batch size")
    p.add_argument("--device", default=None, help="0 for first GPU, 'cpu' for CPU")
    p.add_argument("--name", default="waste_v2")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        patience=30,
        cache=True,   # cache images in RAM: much faster epochs
        workers=4,
        plots=True,
    )
    metrics = model.val()
    print(f"mAP50-95: {metrics.box.map:.3f}  mAP50: {metrics.box.map50:.3f}")
    print(f"Best weights: runs/detect/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
