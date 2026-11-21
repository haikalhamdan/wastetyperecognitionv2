"""Create a validation set by moving a random fraction of train/ into valid/.

    python tools/split_val.py --root datasets/waste --frac 0.2

Expects Roboflow/YOLO layout: <root>/train/images + <root>/train/labels.
Creates <root>/valid/images + <root>/valid/labels. Safe to run once; it
refuses to run if valid/ already has images.
"""
import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="datasets/waste")
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(args.root)
    tr_img, tr_lbl = root / "train" / "images", root / "train" / "labels"
    va_img, va_lbl = root / "valid" / "images", root / "valid" / "labels"
    if not tr_img.is_dir():
        raise SystemExit(f"Not found: {tr_img}")
    if va_img.is_dir() and any(va_img.iterdir()):
        raise SystemExit(f"{va_img} already has files; nothing done.")

    images = sorted(f for f in tr_img.iterdir() if f.suffix.lower() in IMG_EXTS)
    random.Random(args.seed).shuffle(images)
    n_val = max(1, int(len(images) * args.frac))

    va_img.mkdir(parents=True, exist_ok=True)
    va_lbl.mkdir(parents=True, exist_ok=True)
    for img in images[:n_val]:
        shutil.move(str(img), va_img / img.name)
        lbl = tr_lbl / f"{img.stem}.txt"
        if lbl.exists():
            shutil.move(str(lbl), va_lbl / lbl.name)
    print(f"Moved {n_val} images to valid/. Train now has {len(images) - n_val}.")


if __name__ == "__main__":
    main()
