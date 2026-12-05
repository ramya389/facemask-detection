"""Convert the Kaggle Face Mask Detection dataset (Pascal VOC XML) to COCO JSON.

Expected layout (as downloaded from Kaggle, andrewmvd/face-mask-detection):
    dataset/images/*.png
    dataset/annotations/*.xml

Usage:
    python voc_to_coco.py --data_dir dataset --out_dir data --val_split 0.2
"""
import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]
CLASS_TO_ID = {name: i + 1 for i, name in enumerate(CLASSES)}  # COCO ids start at 1


def parse_xml(xml_path: Path, images_dir: Path):
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename") or (xml_path.stem + ".png")
    img_path = images_dir / filename
    if not img_path.exists():
        img_path = images_dir / (xml_path.stem + ".png")
    if not img_path.exists():
        return None

    size = root.find("size")
    width = int(size.findtext("width")) if size is not None else 0
    height = int(size.findtext("height")) if size is not None else 0
    if width == 0 or height == 0:
        with Image.open(img_path) as im:
            width, height = im.size

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip()
        if name not in CLASS_TO_ID:
            continue
        bb = obj.find("bndbox")
        xmin = max(0.0, float(bb.findtext("xmin")))
        ymin = max(0.0, float(bb.findtext("ymin")))
        xmax = min(float(width), float(bb.findtext("xmax")))
        ymax = min(float(height), float(bb.findtext("ymax")))
        w, h = xmax - xmin, ymax - ymin
        if w <= 1 or h <= 1:
            continue
        objects.append((CLASS_TO_ID[name], [xmin, ymin, w, h]))
    return img_path, width, height, objects


def build_coco(samples, out_img_dir: Path):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n, "supercategory": "mask"} for n, i in CLASS_TO_ID.items()],
    }
    ann_id = 1
    for img_id, (img_path, w, h, objects) in enumerate(samples, start=1):
        shutil.copy(img_path, out_img_dir / img_path.name)
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        for cat_id, bbox in objects:
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cat_id,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })
            ann_id += 1
    return coco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--val_split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    images_dir, ann_dir = data_dir / "images", data_dir / "annotations"

    samples = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        parsed = parse_xml(xml_path, images_dir)
        if parsed is not None:
            samples.append(parsed)
    print(f"Parsed {len(samples)} annotated images")

    random.Random(args.seed).shuffle(samples)
    n_val = int(len(samples) * args.val_split)
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    for split, items in splits.items():
        coco = build_coco(items, out_dir / split / "images")
        with open(out_dir / f"{split}_coco.json", "w") as f:
            json.dump(coco, f)
        print(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")

    with open(out_dir / "label_map.pbtxt", "w") as f:
        for name, i in CLASS_TO_ID.items():
            f.write(f"item {{\n  id: {i}\n  name: '{name}'\n}}\n")
    print("Wrote COCO JSONs and label_map.pbtxt to", out_dir)


if __name__ == "__main__":
    main()
