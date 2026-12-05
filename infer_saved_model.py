"""Run inference with the exported SavedModel on an image (or webcam with --webcam).

Usage:
    python infer_saved_model.py --model exported/saved_model --image test.jpg --output out.jpg
    python infer_saved_model.py --model exported/saved_model --webcam
"""
import argparse

import cv2
import numpy as np
import tensorflow as tf

LABELS = {1: "with_mask", 2: "without_mask", 3: "mask_weared_incorrect"}
COLORS = {1: (0, 200, 0), 2: (0, 0, 255), 3: (0, 165, 255)}  # BGR


def detect(fn, frame_bgr, thresh):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    out = fn(tf.convert_to_tensor(rgb[None], dtype=tf.uint8))
    n = int(out["num_detections"][0])
    boxes = out["detection_boxes"][0][:n].numpy()
    classes = out["detection_classes"][0][:n].numpy().astype(int)
    scores = out["detection_scores"][0][:n].numpy()
    h, w = frame_bgr.shape[:2]
    for (y1, x1, y2, x2), c, s in zip(boxes, classes, scores):
        if s < thresh:
            continue
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        color = COLORS.get(c, (255, 255, 255))
        cv2.rectangle(frame_bgr, p1, p2, color, 2)
        cv2.putText(frame_bgr, f"{LABELS.get(c, c)} {s:.2f}", (p1[0], max(p1[1] - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image")
    ap.add_argument("--output", default="output.jpg")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.6)
    args = ap.parse_args()

    fn = tf.saved_model.load(args.model).signatures["serving_default"]

    if args.webcam:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Mask detection (q to quit)", detect(fn, frame, args.thresh))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        img = cv2.imread(args.image)
        cv2.imwrite(args.output, detect(fn, img, args.thresh))
        print("Saved", args.output)


if __name__ == "__main__":
    main()
