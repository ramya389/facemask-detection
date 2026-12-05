"""Run inference with the TFLite model (converted from the exported SavedModel).

Usage:
    python infer_tflite.py --model model.tflite --image test.jpg --output out.jpg
    python infer_tflite.py --model model.tflite --webcam

Notes:
  * The model has several outputs (detections plus raw anchor outputs), so we
    read them BY NAME through the signature runner instead of by position.
  * The model accepts any image size; we resize to 512x512 (the training size)
    and the runner takes care of resizing the input tensor.
  * Class ids already match the label map (1 = with_mask, 2 = without_mask,
    3 = mask_weared_incorrect).
  * The model needs the TF Select (Flex) ops, which ship with the full
    `tensorflow` pip package (not with the tiny `tflite-runtime`).
"""
import argparse

import cv2
import numpy as np
import tensorflow as tf

LABELS = {1: "with_mask", 2: "without_mask", 3: "mask_weared_incorrect"}
COLORS = {1: (0, 200, 0), 2: (0, 0, 255), 3: (0, 165, 255)}  # BGR
SIZE = 512


def load_runner(model_path):
    interp = tf.lite.Interpreter(model_path=model_path)
    sig = interp.get_signature_list()["serving_default"]
    input_name = sig["inputs"][0]
    return interp.get_signature_runner("serving_default"), input_name


def detect(runner, input_name, frame_bgr, thresh):
    """Draws detections on frame_bgr (in place) and returns it."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)
    out = runner(**{input_name: rgb[None].astype(np.uint8)})

    n = int(out["num_detections"][0])
    boxes = out["detection_boxes"][0][:n]        # [ymin, xmin, ymax, xmax], normalised
    classes = out["detection_classes"][0][:n].astype(int)
    scores = out["detection_scores"][0][:n]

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
    ap.add_argument("--output", default="output_tflite.jpg")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.6)
    args = ap.parse_args()

    runner, input_name = load_runner(args.model)

    if args.webcam:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Mask detection TFLite (q to quit)", detect(runner, input_name, frame, args.thresh))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        img = cv2.imread(args.image)
        cv2.imwrite(args.output, detect(runner, input_name, img, args.thresh))
        print("Saved", args.output)


if __name__ == "__main__":
    main()
