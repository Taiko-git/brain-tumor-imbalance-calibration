# Systematic Evaluation of Class-Imbalance Strategies and Lightweight Deep Learning Models for Four-Class Brain Tumor MRI Classification

This repository contains the core code for the manuscript:

> **Osada T.** Systematic Evaluation of Class-Imbalance Strategies and Lightweight Deep Learning Models for Four-Class Brain Tumor MRI Classification. (manuscript in preparation)

The goal of this project is to systematically evaluate class-imbalance strategies (standard cross-entropy, class-weighted loss, focal loss, and random oversampling) and lightweight architectures (ResNet-18, EfficientNet-B0, ViT-Tiny) for four-class brain tumor MRI classification, with a particular focus on both discrimination performance and probabilistic calibration.

---

## Repository contents

This repository is intentionally kept minimal and only includes the code necessary to reproduce the main experiments and figures:

- `split_dataset.py`  
  - Creates new `train/`, `val/`, and `test/` folders from the original Kaggle `Training/` and `Testing/` directories (85:15 split for train/val).
- `train_brain_tumor.py`  
  - Main training script for ResNet-18, EfficientNet-B0, and ViT-Tiny under four imbalance settings (`ce`, `ce_weight`, `focal`, `ce_ros`).
  - Saves metrics (accuracy, macro-F1, macro-AUC, ECE, sensitivity, specificity) as CSV files.
- `export_predictions_resnet18.py`  
  - Loads the best ResNet-18 model trained with random oversampling (`ce_ros`) and exports per-sample test predictions and class probabilities to a CSV file.
- `select_gradcam_examples.py`  
  - Selects representative test images per class (correctly classified, high confidence) for Grad-CAM visualization.
- `make_gradcam_resnet18.py`  
  - Generates Grad-CAM heatmaps for the selected examples using the ResNet-18 + ROS model.

---

## Requirements

The code was developed and tested in the following environment:

- OS: **Windows 11 (64-bit)**
- GPU: **NVIDIA GeForce RTX 4070 (8 GB VRAM)**
- Python: **3.11.14**
- PyTorch: **2.5.1** (CUDA 12.1)
- torchvision: **0.20.1**
- torchaudio: **2.5.1**
- scikit-learn: **1.7.2**
- timm: **1.0.22**

The minimal Python dependencies are:

- `torch`
- `torchvision`
- `torchaudio`
- `scikit-learn`
- `imbalanced-learn`
- `pandas`
- `numpy`
- `Pillow`
- `timm`
- `pytorch-grad-cam`

These can be listed in a `requirements.txt` file, for example:

```text
torch==2.5.1
torchvision==0.20.1
torchaudio==2.5.1
scikit-learn==1.7.2
imbalanced-learn
pandas
numpy
Pillow
timm==1.0.22
pytorch-grad-cam
