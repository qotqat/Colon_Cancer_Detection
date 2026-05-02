# Colon Cancer Detection: High-Resolution Deep Learning Framework Utilizing Macenko Normalization and ConvNeXt

## Overview
This repository contains the summary and architectural overview of a high-resolution deep learning framework designed for automated colon cancer detection from histopathological images. The project addresses critical challenges in digital pathology, such as human error due to fatigue, lab-to-lab stain variance, and model overfitting, by leveraging **Macenko Stain Normalization** and the **ConvNeXt-Base** architecture.

## Key Contributions
- **Data Engineering:** Shifted from the problematic LC25000 dataset to a robust subset of the **Chaoyang Dataset**, effectively parsing it for binary classification (Benign vs. Cancer) to ensure the network learns actual pathology rather than artifacts.
- **Model Engineering:** Implemented a state-of-the-art training pipeline using the **ConvNeXt-Base** architecture, powered by Automatic Mixed Precision (AMP), AdamW optimization, and Cosine Annealing.
- **Clinical Verification:** Integrated **Grad-CAM** (Gradient-weighted Class Activation Mapping) to visually verify that the model's predictions are based on relevant biological structures (malignant cellular nuclei) rather than background noise.

## Dataset
The project utilizes a binary-mapped subset of the **Chaoyang Dataset**:
- **Total Images:** 4,060
- **Class 0 (Normal):** Mapped to Benign (1,816 images)
- **Class 2 (Adenocarcinoma):** Mapped to Cancer (2,244 images)
- **Data Split:** 80% Training, 10% Validation, 10% Testing.

## Methodology

### 1. Image Preprocessing
To extract robust features and neutralize laboratory discrepancies:
- **Macenko Stain Normalization:** Mathematically standardizes the H&E stain colors to eliminate inter-laboratory variance.
- **High-Resolution Scaling:** Images are resized from 512x512 to **384x384** using a Lanczos filter to preserve microscopic details.
- **Data Augmentation:** Random Horizontal/Vertical Flips, 90-degree Rotations, and Color Jittering.
- **Normalization:** Standard ImageNet metrics applied to RGB channels.

### 2. Architecture & Training
- **Base Model:** `ConvNeXt-Base` (initialized with ImageNet weights).
- **Architecture Details:** Utilizes 7x7 depthwise convolutions, inverted bottlenecks, Layer Normalization (replacing Batch Norm), and GELU activation (replacing ReLU) for superior histopathological texture preservation.
- **Optimization:** AdamW optimizer (learning rate = `1e-4`, weight decay = `0.05`).
- **Scheduling:** Cosine Annealing Learning Rate (`T_max=10`, `eta_min=1e-6`).
- **Loss Function:** Cross-Entropy Loss with a label smoothing factor of `0.1` to prevent overconfidence.
- **Hardware Efficiency:** PyTorch Automatic Mixed Precision (AMP) enables a batch size of 16 across 10 epochs.

## Results
The optimized ConvNeXt-Base framework achieved exceptional diagnostic performance, successfully isolating cancerous cells with minimal false negatives.

| Metric | Score |
| :--- | :--- |
| **Accuracy** | 99.01% |
| **AUC-ROC** | 0.9915 |
| **F1-Score (Benign)** | 0.98 |
| **F1-Score (Cancer)** | 1.00 |

**Confusion Matrix Summary:**
- **True Positives (Cancer):** 223
- **True Negatives (Benign):** 179
- **False Positives:** 3
- **False Negatives:** 1

## Model Explainability (Grad-CAM)
To build clinical trust, the framework incorporates Grad-CAM to generate visual heatmaps. Evaluation confirms that the model accurately focuses its attention (bright yellow/red areas) on the nuclei of adenocarcinoma cells, successfully ignoring background artifacts and empty stroma. 

## Future Work
While highly accurate, the ConvNeXt-Base model requires substantial computational resources. Future iterations will prioritize **model compression** through techniques such as:
- Knowledge Distillation
- Network Quantization

These optimizations aim to translate the diagnostic power of the framework into a lightweight architecture suitable for deployment on standard, low-end clinical workstations without compromising accuracy.

---
*Based on the paper: "Colon Cancer Detection: A High-Resolution Deep Learning Framework Utilizing Macenko Normalization and ConvNeXt"*
