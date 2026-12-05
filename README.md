# Face Mask Detection using EfficientDet-D0

## Overview

This project implements a deep learning-based face mask detection system using **EfficientDet-D0** and the TensorFlow Object Detection API.

The model detects whether a person is wearing a face mask or not using object detection and transfer learning.

## Objectives

- Detect faces with masks and without masks.
- Train an object detection model using transfer learning.
- Export the trained model for inference.
- Convert the trained model to TensorFlow Lite for lightweight inference.

## Technologies Used

- Python
- TensorFlow 2.15.1
- TensorFlow Object Detection API
- EfficientDet-D0
- OpenCV
- Google Colab
- NVIDIA GPU (T4)

## Dataset

The project uses the [Face Mask Detection Dataset](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) from Kaggle.

The dataset contains images with Pascal VOC XML annotations.

**Detection classes:**

1. `with_mask` – Person wearing a face mask correctly.
2. `without_mask` – Person not wearing a face mask.

## Dataset Preparation

The dataset is preprocessed using custom Python scripts:

1. Convert Pascal VOC XML annotations into COCO JSON format.
2. Split the dataset into training and validation sets.
3. Generate TensorFlow TFRecord files.
4. Generate a label map for the detection classes.

**Dataset split:**

| Dataset | Images |
|---|---:|
| Training | 683 |
| Validation | 170 |
| Total | 853 |

## Model Architecture

**EfficientDet-D0** is used as the object detection model.

A COCO-pretrained checkpoint is used as the starting point, and transfer learning is performed for face mask detection.

The model is trained using the TensorFlow Object Detection API.

## Project Workflow

1. Download the face mask dataset.
2. Convert VOC annotations into COCO format.
3. Generate training and validation TFRecords.
4. Download the pretrained EfficientDet-D0 checkpoint.
5. Configure the model for two classes.
6. Train the model using TensorFlow Object Detection API.
7. Export the trained model as a TensorFlow SavedModel.
8. Convert the SavedModel to TensorFlow Lite.
9. Perform inference on test images.

## Project Structure

```text
facemask-detection/
│
├── voc_to_coco.py
├── create_tfrecord.py
├── make_pipeline_config.py
├── infer_saved_model.py
├── infer_tflite.py
├── convert_tflite.py
├── requirements.txt
├── README.md
│
└── results/
    ├── exported.zip
    └── result_tflite.jpg
```

## Model Results

The trained model is exported in TensorFlow SavedModel format.

The exported model archive contains:
- SavedModel files for inference.
- Model checkpoint files.
- Pipeline configuration.

A TensorFlow Lite model can also be generated from the exported SavedModel.

Refer to the `results/` directory for the available model outputs and detection results.

## Running the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

```bash
python voc_to_coco.py
python create_tfrecord.py
```

### 3. Configure the model

Configure EfficientDet-D0 using the pretrained pipeline configuration, checkpoint, label map, and TFRecord paths.

### 4. Train the model

Training is performed using the TensorFlow Object Detection API's `model_main_tf2.py` script.

### 5. Export the trained model

Use `exporter_main_v2.py` to export the trained checkpoint as a TensorFlow SavedModel.

### 6. Run inference

For TensorFlow SavedModel inference:

```bash
python infer_saved_model.py \
    --model path/to/saved_model \
    --image path/to/test_image.jpg \
    --output detection_result.jpg
```

For TensorFlow Lite inference:

```bash
python infer_tflite.py \
    --model path/to/model.tflite \
    --image path/to/test_image.jpg \
    --output detection_result.jpg
```

*Note: The TensorFlow Object Detection API and pretrained model files must be installed or downloaded separately. Update paths according to your setup.*

## Future Improvements

- Improve detection accuracy using a larger and more diverse dataset.
- Evaluate model performance using precision, recall, and mean Average Precision (mAP).
- Optimize the model for real-time video inference.
- Explore deployment on mobile and edge devices using TensorFlow Lite.

## References

- [Face Mask Detection Dataset – Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection)
- [EfficientDet: Scalable and Efficient Object Detection](https://arxiv.org/abs/1911.09070)

---

**Project:** Face Mask Detection using EfficientDet-D0  
**Framework:** TensorFlow 2  
**Language:** Python
