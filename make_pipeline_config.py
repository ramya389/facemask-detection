"""Patch the pretrained EfficientDet-D0 pipeline.config for the 3-class mask dataset.

Run from the repo root (needs the TF Object Detection API installed).

Usage:
    python make_pipeline_config.py \
        --base_config pretrained/efficientdet_d0_coco17_tpu-32/pipeline.config \
        --checkpoint  pretrained/efficientdet_d0_coco17_tpu-32/checkpoint/ckpt-0 \
        --output      training/pipeline.config
"""
import argparse
from pathlib import Path

import tensorflow as tf
from google.protobuf import text_format
from object_detection.protos import pipeline_pb2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", default="training/pipeline.config")
    ap.add_argument("--label_map", default="data/label_map.pbtxt")
    ap.add_argument("--train_record", default="data/train.record")
    ap.add_argument("--val_record", default="data/val.record")
    ap.add_argument("--num_classes", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()

    cfg = pipeline_pb2.TrainEvalPipelineConfig()
    with tf.io.gfile.GFile(args.base_config) as f:
        text_format.Merge(f.read(), cfg)

    cfg.model.ssd.num_classes = args.num_classes

    tc = cfg.train_config
    tc.batch_size = args.batch_size
    tc.num_steps = args.num_steps
    tc.fine_tune_checkpoint = args.checkpoint
    tc.fine_tune_checkpoint_type = "detection"
    tc.use_bfloat16 = False  # TPU-only; keep off for GPU/CPU

    lr = tc.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate
    lr.learning_rate_base = args.lr
    lr.total_steps = args.num_steps
    lr.warmup_learning_rate = args.lr / 10
    lr.warmup_steps = min(500, args.num_steps // 10)

    cfg.train_input_reader.label_map_path = args.label_map
    del cfg.train_input_reader.tf_record_input_reader.input_path[:]
    cfg.train_input_reader.tf_record_input_reader.input_path.append(args.train_record)

    ev = cfg.eval_input_reader[0]
    ev.label_map_path = args.label_map
    del ev.tf_record_input_reader.input_path[:]
    ev.tf_record_input_reader.input_path.append(args.val_record)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with tf.io.gfile.GFile(args.output, "w") as f:
        f.write(text_format.MessageToString(cfg))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
