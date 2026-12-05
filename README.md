# Face Mask Detection with EfficientDet-D0 (TensorFlow)

Object detection model that finds faces and classifies them as **with_mask**,
**without_mask** or **mask_weared_incorrect**. Built by fine-tuning EfficientDet-D0
(TensorFlow Object Detection API) on a Kaggle dataset, then exported as a
**SavedModel** and a **TFLite** model for inference.

Project done as part of the *Object Detection using TensorFlow* program at Coincent.AI (Jul-Aug 2025).

| SavedModel | TFLite |
|---|---|
| ![savedmodel](assets/result_savedmodel.jpg) | ![tflite](assets/result_tflite.jpg) |

## Highlights
- Fine-tuned **EfficientDet-D0** (COCO-pretrained) for 3 classes
- Converted **Pascal VOC annotations to COCO format**, then to TFRecords
- Exported to **SavedModel** and **TFLite** (16.9 MB) and wrote inference scripts for both

## Results (170-image validation set, 3,000 training steps)
| Metric | Value |
|---|---|
| AP @ IoU 0.50 | **0.598** |
| COCO mAP (IoU 0.50:0.95) | **0.350** |
| AP @ IoU 0.75 | 0.377 |
| AP small / medium / large | 0.223 / 0.503 / 0.670 |
| AR @ 100 detections | 0.485 |

Small (distant) faces and the rare `mask_weared_incorrect` class are the weakest areas.
Longer training, more data and augmentation would be the next steps.

## Dataset
[Face Mask Detection (Kaggle, andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection),
853 images with Pascal VOC XML annotations (CC0 license).
Split used: 683 train images (3,343 boxes) and 170 validation images (726 boxes).

## Repository layout
```
scripts/
  voc_to_coco.py          VOC XML -> COCO JSON (+ train/val split, label_map.pbtxt)
  create_tfrecord.py      COCO JSON + images -> TFRecord
  make_pipeline_config.py patch EfficientDet-D0 pipeline.config for 3 classes
  convert_tflite.py       SavedModel -> TFLite
  infer_saved_model.py    inference with SavedModel (image or webcam)
  infer_tflite.py         inference with TFLite (image or webcam)
  patch_tf_slim.py        compatibility patch for newer TensorFlow (see Troubleshooting)
notebooks/FaceMask_Demo.ipynb   Colab demo using the trained model (no training needed)
models/                   put model.tflite here
assets/                   sample results
```

## Quick demo (no training)
1. Open `notebooks/FaceMask_Demo.ipynb` in Google Colab.
2. Put `exported.zip` (the exported SavedModel) in your Google Drive folder `MyDrive/facemask`.
3. Run the cells, upload a photo and see the detections.

Or locally (Python 3.10/3.11):
```bash
pip install tensorflow==2.15.1 opencv-python "numpy<2"
python scripts/infer_saved_model.py --model exported/saved_model --image photo.jpg --output out.jpg
python scripts/infer_tflite.py --model models/model.tflite --image photo.jpg --output out_tflite.jpg
python scripts/infer_saved_model.py --model exported/saved_model --webcam   # q to quit
```

## Reproduce the training (Colab T4 GPU or any NVIDIA GPU)
Python 3.10, TensorFlow 2.15.
```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/tensorflow/models.git
cd models/research && protoc object_detection/protos/*.proto --python_out=. \
  && cp object_detection/packages/tf2/setup.py . && pip install . && cd ../..
export TF_USE_LEGACY_KERAS=1
python scripts/patch_tf_slim.py

# 1. data
kaggle datasets download -d andrewmvd/face-mask-detection -p dataset --unzip
python scripts/voc_to_coco.py --data_dir dataset --out_dir data --val_split 0.2
python scripts/create_tfrecord.py --coco data/train_coco.json --images data/train/images --output data/train.record
python scripts/create_tfrecord.py --coco data/val_coco.json   --images data/val/images   --output data/val.record

# 2. pretrained model + config
mkdir pretrained && cd pretrained
wget http://download.tensorflow.org/models/object_detection/tf2/20200711/efficientdet_d0_coco17_tpu-32.tar.gz
tar -xzf efficientdet_d0_coco17_tpu-32.tar.gz && cd ..
python scripts/make_pipeline_config.py \
  --base_config pretrained/efficientdet_d0_coco17_tpu-32/pipeline.config \
  --checkpoint pretrained/efficientdet_d0_coco17_tpu-32/checkpoint/ckpt-0 \
  --output training/pipeline.config --batch_size 8 --num_steps 3000

# 3. train, evaluate
python models/research/object_detection/model_main_tf2.py --pipeline_config_path training/pipeline.config --model_dir training --alsologtostderr
python models/research/object_detection/model_main_tf2.py --pipeline_config_path training/pipeline.config --model_dir training --checkpoint_dir training --eval_timeout 30

# 4. export
python models/research/object_detection/exporter_main_v2.py --input_type image_tensor \
  --pipeline_config_path training/pipeline.config --trained_checkpoint_dir training --output_directory exported
python scripts/convert_tflite.py --saved_model exported/saved_model --output models/model.tflite
```
Training took about 22 minutes for 3,000 steps (batch size 8) on a Colab T4.

## Troubleshooting
- `module 'tensorflow.python.ops.control_flow_ops' has no attribute 'cond'`: run `python scripts/patch_tf_slim.py`.
- `matplotlib ... backend` error on Colab: `export MPLBACKEND=Agg`.
- The TFLite model uses TF Select ops, so it needs the full `tensorflow` package (2.15 tested in Colab) rather than `tflite-runtime`.
- `infer_tflite.py` reads outputs by name, because the converted model also returns raw anchor outputs.

## Acknowledgements
TensorFlow Object Detection API, EfficientDet (Tan et al.), Kaggle dataset by andrewmvd.
