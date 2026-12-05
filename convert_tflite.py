"""Convert an exported SavedModel to TFLite.

Usage:
    python convert_tflite.py --saved_model exported/saved_model --output model.tflite
    python convert_tflite.py --saved_model exported/saved_model --output model_fp16.tflite --quant fp16
"""
import argparse

import tensorflow as tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved_model", required=True)
    ap.add_argument("--output", default="model.tflite")
    ap.add_argument("--quant", choices=["none", "dynamic", "fp16"], default="none")
    args = ap.parse_args()

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model)
    # EfficientDet post-processing may need ops outside the TFLite builtin set.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    if args.quant == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif args.quant == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    with open(args.output, "wb") as f:
        f.write(tflite_model)
    print(f"Saved {args.output} ({len(tflite_model) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
