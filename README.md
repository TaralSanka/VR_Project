# Multi-Object Apparel Detection and Instance Segmentation

**Visual Recognition — Mini Project Part 1**

**Team:** Ashok (IMT2023083) · Taral (IMT2023588) · Thrilochan (IMT2023527) · Aditya KNV (IMT2023033)
**Course:** Visual Recognition · **Date:** April 2, 2026

---

## Overview

This project implements a full visual recognition pipeline for multi-object clothing detection on the **DeepFashion2** dataset. It covers three tasks:

| Task | Description |
|------|-------------|
| **Task 1** | Multi-label image-level clothing **classification** (5 classes) |
| **Task 2** | Per-instance clothing **detection** (bounding boxes) + **instance segmentation** (pixel masks) |

The top-5 most frequent categories are used across all models:

| Index | Category | Cat ID | Eval Prevalence |
|-------|----------|--------|----------------|
| 0 | short_sleeve_top | 1 | 52.0% |
| 1 | trousers | 8 | 40.1% |
| 2 | shorts | 7 | 17.3% |
| 3 | long_sleeve_top | 2 | 24.9% |
| 4 | skirt | 9 | 27.4% |

---

## Repository Structure

```
VR_Project/
├── classification_codes/
│   ├── resnet50_final.ipynb              # ResNet-50 — scratch + fine-tune
│   ├── transfer_learn_efficientnet_b2.ipynb  # EfficientNet-B2 — fine-tune
│   ├── scratch_efficientnet_b2.ipynb     # EfficientNet-B2 — from scratch
│   ├── mobilenetv3_final.ipynb           # MobileNetV3-Large — scratch + fine-tune
│   └── evaluation_classification.ipynb   # Classification metrics (all 6 models)
│
├── detection_segmentation_codes/
│   ├── maskrcnn_deepfashion2.ipynb       # Mask R-CNN — fine-tune (10 epochs)
│   ├── unet_deepfashion2.ipynb           # U-Net — scratch + fine-tune
│   ├── yolo_training.ipynb               # YOLOv8n-seg — scratch + fine-tune
│   └── final-eval-segementation.ipynb    # Unified eval — YOLO + Mask R-CNN + U-Net
│
├── predictor.py                          # Inference script (HuggingFace submission)
└── report/
    └── VR_MiniProject_Report.pdf
```

---

## Models

### Task 1 — Classification

All three architectures replace their original head with `Linear(in_features, 5)` and use **BCEWithLogitsLoss** with per-class positive weights to handle class imbalance.

| Model | Params | Modified Layer | Strategy |
|-------|--------|---------------|----------|
| ResNet-50 | 23.5M | `model.fc → Linear(2048, 5)` | Scratch + Fine-tune |
| EfficientNet-B2 | 7.7M | `model.classifier[1] → Linear(1408, 5)` | Scratch + Fine-tune |
| MobileNetV3-Large | 4.2M | `model.classifier[3] → Linear(1280, 5)` | Scratch + Fine-tune |

### Task 2 — Detection & Segmentation

| Model | Backbone | Strategy |
|-------|----------|----------|
| YOLOv8n-seg | CSPDarknet | Scratch + Fine-tune |
| Mask R-CNN | ResNet-50 + FPN | Fine-tune (COCO pretrained) |
| U-Net | ResNet-34 encoder (smp) | Scratch + Fine-tune |

---

## Results Summary

### Classification (20,716 held-out images)

| Model | Macro F1 | Micro F1 | Macro AUC |
|-------|----------|----------|-----------|
| ResNet-50 Scratch | 0.7799 | 0.7967 | 0.9347 |
| **ResNet-50 Fine-tune** | **0.8304** | **0.8425** | **0.9535** |
| EfficientNet-B2 Scratch | 0.7162 | 0.7343 | 0.8942 |
| EfficientNet-B2 Fine-tune | 0.8007 | 0.8159 | 0.9463 |
| MobileNetV3 Scratch | 0.7449 | 0.7619 | 0.9122 |
| MobileNetV3 Fine-tune | 0.7890 | 0.8046 | 0.9366 |

**Best classifier:** ResNet-50 Fine-tune (Macro F1 = 0.8304, AUC = 0.9535)

### Detection & Segmentation (held-out test set)

| Model | mAP@0.5 | mAP@[.5:.95] | Macro F1 | mIoU | Dice |
|-------|---------|--------------|----------|------|------|
| YOLO Scratch | 0.8134 | 0.6170 | 0.7674 | 0.1536 | 0.2190 |
| **YOLO Fine-tune** | **0.8151** | **0.6196** | 0.7605 | 0.7195 | 0.7911 |
| Mask R-CNN Scratch | — | 0.4078 | 0.6250 | **0.8095** | **0.8898** |
| Mask R-CNN Fine-tune | — | 0.2070 | 0.3483 | 0.7842 | 0.8730 |
| U-Net Scratch | 0.5039 | 0.2634 | 0.5535 | 0.4766 | 0.6409 |
| U-Net Fine-tune | 0.6731 | 0.3978 | **0.7655** | 0.6369 | 0.7774 |

**Best detector:** YOLO Fine-tune (mAP@[0.5:0.95] = 0.6196)
**Best segmenter:** Mask R-CNN Scratch (mIoU = 0.8095, Dice = 0.8898)

---

## Setup & Requirements

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install ultralytics
pip install pycocotools
pip install torchmetrics
pip install scikit-learn matplotlib pandas opencv-python pillow
```

**Compute:** Experiments run on Kaggle (dual NVIDIA T4, 2×16 GB VRAM). All models fit within 8 GB VRAM.

---

## Dataset

**DeepFashion2** — person-centric clothing images with per-instance annotations.

```
Dataset/
├── train/
│   ├── image/      # 191,961 training images
│   └── annos/      # JSON annotations (bounding box, segmentation polygon, category)
└── validation/
    ├── image/      # 32,153 validation images
    └── annos/
```

**Password:** `2019Deepfashion2**`

**Preprocessing:**
- Bounding boxes with area < 5,000 px² are discarded
- Top-5 categories selected by training-split frequency
- Stratified 80/20 train/test split by primary class label
- 3,000 validation images reserved for per-epoch monitoring; the remaining 20,716 form the held-out eval set

---

## Training

### Classification

```python
# ResNet-50 — Fine-tune
# Run all cells in resnet50_final.ipynb
# Checkpoints saved to /kaggle/working/
```

```python
# EfficientNet-B2 — Scratch
# Run all cells in scratch_efficientnet_b2.ipynb

# EfficientNet-B2 — Fine-tune
# Run all cells in transfer_learn_efficientnet_b2.ipynb
```

```python
# MobileNetV3 — Scratch + Fine-tune
# Run all cells in mobilenetv3_final.ipynb
```

### Detection & Segmentation

```python
# Mask R-CNN — Fine-tune (10 epochs, COCO pretrained)
# Run all cells in maskrcnn_deepfashion2.ipynb

# U-Net — Scratch + Fine-tune (15 / 10 epochs)
# Run all cells in unet_deepfashion2.ipynb

# YOLOv8n-seg — Scratch + Fine-tune (30 epochs)
# Run all cells in yolo_training.ipynb
```

**Hyperparameters:**

| Model | Optimizer | LR | Batch | Epochs | Scheduler |
|-------|-----------|-----|-------|--------|-----------|
| ResNet-50 | Adam | 1e-4 | 32 | 15 | CosineAnnealing |
| EfficientNet-B2 | Adam | 1e-4 | 32 | 15 | CosineAnnealing |
| MobileNetV3 | Adam | 1e-4 | 32 | 15 | CosineAnnealing |
| YOLOv8n-seg | Adam | 1e-2 | 16 | 30 | OneCycleLR |
| Mask R-CNN | SGD | 1e-4 | 2* | 10 | StepLR |
| U-Net | Adam | 1e-4 | 16 | 15 | CosineAnnealing |

*Effective batch 8 via 4-step gradient accumulation.

---

## Inference (HuggingFace Submission)

The `predictor.py` script implements the two required inference functions:

```python
# Classification — ResNet-50 Fine-tune
model = load_classification_model(folder, device)
results = predict_classification(model, images)
# returns: [{"labels": [0,1,0,0,1]}, ...]  # multi-hot per image

# Detection + Segmentation — U-Net Fine-tune
model = load_detection_model(folder, device)
results = predict_detection_segmentation(model, images)
# returns: [{"boxes": [...], "scores": [...], "labels": [...], "masks": [...]}, ...]
```

**Model files expected at** `model_files/`:

| File | Model |
|------|-------|
| `cls.pth` | ResNet-50 Fine-tune weights |
| `seg.pth` | U-Net Fine-tune weights |

---

## Evaluation

```python
# Classification metrics (all 6 models)
# Run evaluation_classification.ipynb

# Detection & Segmentation metrics (YOLO + Mask R-CNN + U-Net)
# Run final-eval-segementation.ipynb
```

**Metrics reported:**
- **Classification:** Per-class Precision / Recall / F1, Macro + Micro F1, ROC curves + AUC per class
- **Segmentation:** Per-class mIoU + macro avg, Dice coefficient per class + macro avg
- **Detection:** COCO-style mAP@[0.5:0.95], mAP@0.5, mAP@0.75, per-class F1, ROC + AUC

---

## Key Findings

1. **Transfer learning consistently improves performance** across all models. Average Macro F1 gain for classifiers: +0.047. U-Net fine-tuning improves mAP@0.5 by +33.6%.

2. **ResNet-50 Fine-tune is the best classifier** (Macro F1 = 0.8304, AUC = 0.9535). Its larger capacity (23.5M params) and deep residual features transfer effectively to clothing texture and shape.

3. **YOLO Fine-tune is the best detector** (mAP@[0.5:0.95] = 0.6196). Its single-pass multi-scale head localises garments most accurately and is the most practically deployable model overall.

4. **Mask R-CNN Scratch produces the best pixel masks** (mIoU = 0.8095, Dice = 0.8898). The RoI Align mechanism and dedicated mask head give structural advantages for precise garment boundary delineation.

5. **Detection accuracy and segmentation quality are decoupled.** YOLO excels at localisation; Mask R-CNN excels at mask precision; U-Net Fine-tune offers the best balance across both.

6. **Class difficulty tracks prevalence.** Trousers (40.1%) is consistently the easiest class; shorts (17.3%) and long_sleeve_top (24.9%) are the hardest across all architectures.
