# README Assets

This file documents the curated visual assets used in the main README.

All images are anonymized validation examples generated from internal evaluation runs.

---

## UNet Segmentation Overlays

- `unet_overlay_1.png` – Strong lesion segmentation example with accurate boundary alignment.
- `unet_overlay_2.png` – Medium-size lesion example demonstrating stable region prediction.

**Color legend:**
- Green = Ground Truth  
- Red = Model Prediction  

---

## Grad-CAM Visualizations

- `gradcam_1.png` – Highly localized model attention within the prostate region.
- `gradcam_2.png` – Secondary strong attention example showing focused activation.

**Color legend:**
- Red / Yellow = High activation (strong model attention)
- Blue = Low activation

---

## Failure Cases

- `failure_unet.png` – Example where segmentation partially misses the lesion and incorrectly activates surrounding tissue, highlighting limitations of 2D modeling.
- `failure_gradcam.png` – High-confidence false positive where attention spreads into surrounding anatomy rather than lesion core.

These examples illustrate practical model limitations and motivate future improvements.

---

## Summary Visualization

- `top4_gradcam.png` – Composite figure combining best UNet and Grad-CAM examples for presentation purposes.

---

## README Visual Assets

This file documents curated visual examples included in the main README.

All images are anonymized validation examples.
These visualizations are included for research and demonstration purposes only.

