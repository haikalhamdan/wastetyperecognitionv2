"""Convert a Pascal VOC dataset (images + XML annotations, as typically used
with Faster R-CNN) into YOLO format with a train/val split.

    python tools/voc_to_yolo.py --images old/JPEGImages --xmls old/Annotations \
        --out datasets/waste --val-split 0.2

Writes datasets/waste/{images,labels}/{train,val} and classes.txt.
Copy the class names from classes.txt into data.yaml (`names:`).
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--xmls", required=True)
    p.add_argument("--out", default="datasets/waste")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--classes", default=None,
                   help="optional classes.txt (one per line) to fix the class order")
    args = p.parse_args()

    images = {f.stem: f for f in Path(args.images).iterdir() if f.suffix.lower() in IMG_EXTS}
    xmls = sorted(Path(args.xmls).glob("*.xml"))

    if args.classes:
        classes = [l.strip() for l in Path(args.classes).read_text().splitlines() if l.strip()]
    else:
        names = set()
        for x in xmls:
            for obj in ET.parse(x).getroot().iter("object"):
                names.add(obj.findtext("name").strip())
        classes = sorted(names)
    cid = {c: i for i, c in enumerate(classes)}

    samples = [x for x in xmls if x.stem in images]
    random.Random(args.seed).shuffle(samples)
    n_val = int(len(samples) * args.val_split)
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    out = Path(args.out)
    skipped = 0
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for x in items:
            root = ET.parse(x).getroot()
            size = root.find("size")
            w, h = float(size.findtext("width")), float(size.findtext("height"))
            if w <= 0 or h <= 0:
                skipped += 1
                continue
            lines = []
            for obj in root.iter("object"):
                name = obj.findtext("name").strip()
                if name not in cid:
                    continue
                bb = obj.find("bndbox")
                x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
                x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{cid[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            img = images[x.stem]
            shutil.copy2(img, out / "images" / split / img.name)
            (out / "labels" / split / f"{x.stem}.txt").write_text("\n".join(lines))

    (out / "classes.txt").write_text("\n".join(classes))
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train: {len(splits['train'])}  Val: {len(splits['val'])}  Skipped: {skipped}")


if __name__ == "__main__":
    main()
