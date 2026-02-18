# Prostate MRI Lesion Detection & Segmentation

End-to-end deep learning pipeline for prostate lesion analysis using T2-weighted MRI.

This project demonstrates:

- 2D UNet-based lesion segmentation
- Slice-level lesion classification (ResNet18)
- Grad-CAM interpretability
- Failure mode analysis
- Clean, reproducible CLI-driven ML engineering

---

## Problem

Automatically detect and segment suspicious lesions in prostate MRI.

Challenges:

- Severe class imbalance (few positive slices)
- Small lesion regions
- High anatomical variability
- Need for explainability in medical AI

---

## Models

### 1️. UNet (2D Segmentation)

- Implemented using MONAI
- Dice + Cross Entropy loss
- Controlled negative slice sampling (`--neg_ratio`)
- Volume caching for efficient training
- Best checkpoint automatically saved

---

### 2️. ResNet18 Slice Classifier

- Binary classification (lesion vs no lesion)
- AUC evaluation
- Grad-CAM integration for interpretability
- Automated overlay export

---

## Results

### UNet Segmentation Examples

|             Example 1               |               Example 2             |
|-------------------------------------|-------------------------------------|
| ![](docs/images/unet_overlay_1.png) | ![](docs/images/unet_overlay_2.png) |

Green = Ground Truth  
Red = Model Prediction  

---

### Grad-CAM Interpretability

|             Grad-CAM 1         |            Grad-CAM 2          |
|--------------------------------|--------------------------------|
| ![](docs/images/gradcam_1.png) | ![](docs/images/gradcam_2.png) |

Red/Yellow regions indicate strong model attention.

---

### Combined Visualization

![](docs/images/top4_gradcam.png)

---

## Failure Analysis

Understanding model limitations is critical in medical AI.

### UNet Failure Example

![](docs/images/failure_unet.png)

The model incorrectly segments surrounding tissue while missing the true lesion core, highlighting limitations of 2D context modeling.

---

### Grad-CAM Failure Example

![](docs/images/failure_gradcam.png)

Despite high confidence, the model attends to surrounding anatomical structures rather than the lesion itself, indicating texture-based reliance.

---

## How to Run

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

---

## Disclaimer

This repository is provided for research and educational purposes only.

- The dataset is not included due to size and privacy restrictions.
- All visual examples are anonymized validation samples.
- This project is not intended for clinical use or medical decision-making.
- The models have not undergone regulatory validation.

Any deployment in real-world medical settings would require rigorous clinical validation and regulatory approval.
