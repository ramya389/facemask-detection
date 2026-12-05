"""Create TFRecords from a COCO JSON + image folder (for the TF Object Detection API).

Usage:
    python create_tfrecord.py --coco data/train_coco.json --images data/train/images --output data/train.record
    python create_tfrecord.py --coco data/val_coco.json   --images data/val/images   --output data/val.record
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import tensorflow as tf


def _bytes(v): return tf.train.Feature(bytes_list=tf.train.BytesList(value=v))
def _ints(v): return tf.train.Feature(int64_list=tf.train.Int64List(value=v))
def _floats(v): return tf.train.Feature(float_list=tf.train.FloatList(value=v))


def make_example(img, anns, id_to_name, images_dir: Path):
    with tf.io.gfile.GFile(str(images_dir / img["file_name"]), "rb") as f:
        encoded = f.read()
    # Decode once so we always store a valid 3-channel image (some PNGs are RGBA)
    decoded = tf.io.decode_image(encoded, channels=3)
    encoded = tf.io.encode_jpeg(decoded, quality=95).numpy()
    w, h = img["width"], img["height"]

    xmin, xmax, ymin, ymax, texts, labels, areas, crowd = [], [], [], [], [], [], [], []
    for a in anns:
        x, y, bw, bh = a["bbox"]
        xmin.append(x / w); xmax.append((x + bw) / w)
        ymin.append(y / h); ymax.append((y + bh) / h)
        texts.append(id_to_name[a["category_id"]].encode())
        labels.append(a["category_id"])
        areas.append(float(a["area"]))
        crowd.append(int(a.get("iscrowd", 0)))

    feature = {
        "image/height": _ints([h]),
        "image/width": _ints([w]),
        "image/filename": _bytes([img["file_name"].encode()]),
        "image/source_id": _bytes([str(img["id"]).encode()]),
        "image/encoded": _bytes([encoded]),
        "image/format": _bytes([b"jpeg"]),
        "image/object/bbox/xmin": _floats(xmin),
        "image/object/bbox/xmax": _floats(xmax),
        "image/object/bbox/ymin": _floats(ymin),
        "image/object/bbox/ymax": _floats(ymax),
        "image/object/class/text": _bytes(texts),
        "image/object/class/label": _ints(labels),
        "image/object/area": _floats(areas),
        "image/object/is_crowd": _ints(crowd),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.coco) as f:
        coco = json.load(f)
    id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    with tf.io.TFRecordWriter(args.output) as writer:
        for img in coco["images"]:
            ex = make_example(img, anns_by_img[img["id"]], id_to_name, Path(args.images))
            writer.write(ex.SerializeToString())
    print(f"Wrote {len(coco['images'])} examples to {args.output}")


if __name__ == "__main__":
    main()
