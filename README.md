# GeoSnap — Land-Use Classification & Explainability from Space

**SOI × Cosmosoc | EuroSAT Sentinel-2 Dataset | 10 Classes**

---

## Results

| Modality | Model | Accuracy |
|---|---|---|
| RGB (3-band) | ResNet50V2 (TF/Keras) | ~97.09% |
| Multispectral (13-band) | EfficientNet-B3 + 1×1 band projection (PyTorch) | **99.00%** |

---

## Repository Structure

```
submission/
├── rgb_train.ipynb               # Task 1A — RGB model training
├── rgb_evaluate.ipynb            # Task 1A — RGB evaluation + predictions
├── ms_train.ipynb                # Task 1B — Multispectral model training
├── ms_evaluate.ipynb             # Task 1B — Multispectral evaluation + TTA
├── xai.ipynb                     # Task 2  — Explainability (GradCAM, band importance, confusion)
├── environmental_insights.ipynb  # Task 3  — Environmental insights from Sentinel-2
├── rgb_predictions.csv           # Task 1A predictions (img_id, predicted_label)
├── ms_predictions.csv            # Task 1B predictions (img_id, predicted_label)
├── best_rgb_model97.keras        # Saved RGB model weights
└── best_ms_efficientnet.pth      # Saved MS model weights
```

---

## Setup

### Requirements

```bash
pip install torch torchvision tensorflow rasterio scikit-learn \
            matplotlib seaborn pandas numpy opencv-python tqdm
```

> Tested on Python 3.10, PyTorch 2.x, TensorFlow 2.10, CUDA 11.x (RTX 4060 8GB)

### Dataset layout expected

```
EuroSAT_Dataset/
├── EuroSAT/
│   ├── train/<class>/*.jpg
│   └── val/<class>/*.jpg
├── EuroSATallBands/
│   ├── train/<class>/*.tif
│   └── val/<class>/*.tif
├── EuroSATallBands_test_flat/*.tif
├── EuroSAT_test_flat/*.jpg
├── train.csv
└── validation.csv
```

Update the `BASE_DIR` path at the top of each notebook to point to your local dataset folder.

---

## How to Reproduce

### Task 1 — Classification

**Models are already trained. Just run the evaluation notebooks.**

```
ms_evaluate.ipynb   →  loads best_ms_efficientnet.pth  →  ms_predictions.csv
rgb_evaluate.ipynb  →  loads best_rgb_model97.keras     →  rgb_predictions.csv
```

To retrain from scratch:

```
ms_train.ipynb    # Phase 1 (30 epochs) + Phase 2 (20 epochs, LR restart) → 99.00%
rgb_train.ipynb   # Phase 1 (frozen base) + Phase 2 + Phase 3 fine-tune   → ~97.09%
```

### Task 2 — Explainability

```
xai.ipynb   # Run all cells top to bottom
```

Outputs saved automatically:
- `xai_rgb_gradcam.png` — GradCAM heatmaps for RGB model
- `xai_ms_gradcam.png` — GradCAM heatmaps for MS model
- `xai_band_importance.png` — learned band importance from 1×1 conv weights
- `xai_spectral_indices.png` — NDVI/NDWI per class
- `xai_rgb_cm.png` / `xai_ms_cm.png` — confusion matrices
- `xai_per_class_comparison.png` — RGB vs MS per-class accuracy

### Task 3 — Environmental Insights

```
environmental_insights.ipynb   # Run all cells top to bottom
```

---

## Approach

### RGB — ResNet50V2 (TensorFlow/Keras)

- Input: 224×224×3 RGB images from official train/val CSVs
- Architecture: ResNet50V2 (ImageNet pretrained) + GlobalAveragePooling + Dense(256) + Dense(10)
- Training:
  - Phase 1: frozen base, train head only (Adam, 30 epochs)
  - Phase 2: unfreeze last 30 layers, LR 1e-3 with ReduceLROnPlateau (30 epochs)
  - Phase 3: fine-tune at LR 1e-5 (15 epochs)
- Augmentation: horizontal/vertical flip, rotation ±20°, zoom, brightness jitter

### Multispectral — EfficientNet-B3 (PyTorch)

- Input: 64×64×13 Sentinel-2 TIF images, all 13 bands
- Architecture: 1×1 Conv2d(13→3) band projection + EfficientNet-B3 backbone
- The 1×1 projection learns which spectral bands are most discriminative
- Training:
  - Phase 1: Adam LR 1e-3 → 1e-6, CosineAnnealing, 30 epochs, label smoothing 0.1
  - Phase 2: fresh cosine restart LR 1e-4 → 1e-7, 20 epochs, label smoothing 0.05
- Mixed precision (AMP) throughout; per-band z-score normalisation
- Evaluation: 7-pass Test-Time Augmentation (TTA) averaging softmax probabilities
- Split: stratified 80/20 (random_state=42)

### Why multispectral outperforms RGB

The 13-band Sentinel-2 data contains NIR and red-edge reflectance that is invisible
to RGB cameras. Classes like AnnualCrop vs PermanentCrop are nearly identical in RGB
but have distinct spectral signatures in B05–B07 (vegetation red edge) and B08 (NIR).
The learned 1×1 band projection confirms this — NIR and SWIR bands receive the highest weights.

---

## Notes

- `best_rgb_model97.keras` is 206 MB. If pushing to GitHub, use Git LFS:
  ```bash
  git lfs track "*.keras"
  git add .gitattributes
  ```
- `ms_efficientnet_stats.pt` (cached band normalisation stats) must be in the same
  directory as the notebooks if re-running ms_evaluate or xai.
- All notebooks use `num_workers=0` for Windows compatibility.
