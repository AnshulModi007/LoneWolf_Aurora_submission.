# Technical Report — GeoSnap Land-Use Classification & Explainability

**SOI × Cosmosoc | EuroSAT Sentinel-2 | 10-Class Land-Use Classification**

---

## 1. Introduction

Land-use classification from satellite imagery is a core task in geospatial intelligence,
with applications in agriculture monitoring, urban planning, disaster response, and
environmental protection. This report describes our approach to classifying EuroSAT
Sentinel-2 patches into 10 land-use classes using both RGB and 13-band multispectral
imaging modalities, along with interpretability analysis and environmental insights
derived from the spectral data.

**Key results:**

| Modality | Model | Accuracy |
|---|---|---|
| RGB (3-band JPEG) | ResNet50V2 — fine-tuned | 97.09% |
| Multispectral (13-band TIF) | EfficientNet-B3 + 1×1 band projection | **99.00%** |

---

## 2. Dataset

The EuroSAT dataset consists of 27,000 labelled 64×64 pixel Sentinel-2 patches
across 10 land-use classes, available in two modalities:

- **RGB** — 3-band JPEG images (bands B04/B03/B02: Red, Green, Blue)
- **Multispectral** — 13-band GeoTIFF images (all Sentinel-2 bands B01–B12 + B08A)

**Class distribution:**

| Class | Train | Val |
|---|---|---|
| AnnualCrop | 2100 | 450 |
| Forest | 2100 | 450 |
| HerbaceousVegetation | 2100 | 450 |
| Pasture | 1400 | 300 |
| River | 1750 | 375 |
| Highway | 1750 | 375 |
| Industrial | 1750 | 375 |
| PermanentCrop | 1750 | 375 |
| Residential | 2100 | 450 |
| SeaLake | 2100 | 450 |

The official train/validation CSVs were used for the RGB model. For the multispectral
model, a stratified 80/20 split (random_state=42) was applied across the combined
train+val set to ensure reproducibility.

---

## 3. Methodology

### 3.1 RGB Classification — ResNet50V2

**Architecture:**
ResNet50V2 pretrained on ImageNet was used as the backbone with a lightweight
classification head:

```
ResNet50V2 (pretrained, ImageNet)
→ GlobalAveragePooling2D
→ Dense(256, ReLU)
→ Dropout(0.3)
→ Dense(10, Softmax)
```

**Three-phase training strategy:**

| Phase | Layers unfrozen | LR | Epochs | Loss |
|---|---|---|---|---|
| 1 | Head only | 1e-3 (Adam) | 30 | CrossEntropy |
| 2 | Last 30 layers | 1e-3 → ReduceLROnPlateau | 30 | CrossEntropy + label smoothing 0.1 |
| 3 | Last 30 layers | 1e-5 | 15 | CrossEntropy + label smoothing 0.1 |

Phase 1 trains only the classification head while the backbone extracts ImageNet
features. Phases 2 and 3 progressively fine-tune the top layers of ResNet50V2 at
decreasing learning rates to adapt the high-level feature representations to
satellite imagery without catastrophic forgetting of ImageNet weights.

**Data augmentation:** horizontal flip, vertical flip, rotation ±20°, zoom 10%,
brightness jitter [0.8, 1.2], width/height shift 10%.

**Callbacks:** ModelCheckpoint (save best val_accuracy), EarlyStopping (patience=5),
ReduceLROnPlateau (factor=0.5, patience=3).

---

### 3.2 Multispectral Classification — EfficientNet-B3

**Architecture:**

The core challenge of multispectral classification is that standard pretrained CNNs
expect 3-channel RGB input. We designed a lightweight band projection layer that
learns to combine all 13 Sentinel-2 bands into a 3-channel pseudo-RGB representation:

```
Input: (13, 224, 224)
→ Conv2d(13→3, kernel=1×1, no bias)      # learned band projection
→ BatchNorm2d(3)
→ ReLU
→ EfficientNet-B3 backbone (ImageNet pretrained)
→ Linear(1536 → 10)
```

The 1×1 convolution is equivalent to a learned weighted combination of all 13 bands
into 3 output channels. Unlike fixed indices (NDVI, NDWI), these weights are
learned end-to-end from classification loss — the model discovers which spectral
combinations are most discriminative for each class.

**Two-phase training strategy:**

| Phase | LR schedule | Epochs | Label smoothing |
|---|---|---|---|
| 1 | 1e-3 → 1e-6 (CosineAnnealing) | 30 | 0.10 |
| 2 | 1e-4 → 1e-7 (fresh cosine restart) | 20 | 0.05 |

Phase 2 loads the best Phase 1 checkpoint and applies a fresh cosine annealing
restart at a lower learning rate with reduced label smoothing. This allows the model
to refine fine-grained class boundaries without disrupting the coarse representations
already learned. Phase 2 pushed accuracy from **98.98% → 99.00%**.

**Key implementation details:**
- Per-band z-score normalisation using dataset mean/std cached to disk
- Mixed precision training (torch.cuda.amp) for memory efficiency
- Checkpoint saved every epoch — training resumed automatically after interruption
- BATCH_SIZE=32, IMG_SIZE=224×224 (upsampled from 64×64 originals)
- Data augmentation: horizontal flip, vertical flip, rotation ±15°

**Evaluation — Test-Time Augmentation (TTA):**
At inference, 7 forward passes are run per image (1 clean + 6 augmented). Softmax
probabilities are averaged before taking the argmax. TTA consistently improves
accuracy by 0.2–0.4% over a single pass.

---

## 4. Results

### 4.1 Overall Accuracy

| Model | Accuracy |
|---|---|
| ResNet50V2 (RGB, Phase 1 only) | 93.16% |
| ResNet50V2 (RGB, fine-tuned) | 97.09% |
| EfficientNet-B3 MS (Phase 1) | 98.98% |
| EfficientNet-B3 MS (Phase 2 + TTA ×7) | **99.00%** |

### 4.2 Per-Class Performance — Multispectral Model

| Class | Precision | Recall | F1 |
|---|---|---|---|
| AnnualCrop | 0.99 | 0.98 | 0.99 |
| Forest | 1.00 | 1.00 | 1.00 |
| HerbaceousVegetation | 0.98 | 0.99 | 0.99 |
| Highway | 0.99 | 0.99 | 0.99 |
| Industrial | 0.99 | 0.99 | 0.99 |
| Pasture | 0.99 | 0.99 | 0.99 |
| PermanentCrop | 0.98 | 0.98 | 0.98 |
| Residential | 1.00 | 1.00 | 1.00 |
| River | 0.99 | 0.99 | 0.99 |
| SeaLake | 1.00 | 1.00 | 1.00 |

### 4.3 RGB vs Multispectral — Where MS Wins

The largest accuracy gaps between RGB and MS models occur in visually similar classes:

| Class pair | RGB confusion | MS confusion |
|---|---|---|
| AnnualCrop ↔ PermanentCrop | High | Very low |
| HerbaceousVegetation ↔ Pasture | Moderate | Negligible |
| Highway ↔ Residential | Moderate | Negligible |

These classes are spectrally distinct in NIR and red-edge bands (B05–B08) but
appear nearly identical in RGB, confirming that multispectral data provides
genuinely additional discriminative information.

---

## 5. Explainability & Model Interpretation

### 5.1 Visual Explainability — GradCAM

Gradient-weighted Class Activation Mapping (GradCAM) was applied to both models
to visualise which spatial regions drive each prediction.

**RGB model (ResNet50V2):** GradCAM was computed using `tf.GradientTape`, targeting
the last convolutional layer of the ResNet50V2 backbone. Gradients of the class
score with respect to the feature map activations were pooled spatially and used
to weight each activation channel.

**MS model (EfficientNet-B3):** GradCAM was implemented using PyTorch forward/backward
hooks registered on the last MBConv block of EfficientNet-B3, without modifying
the model architecture.

**Key findings from GradCAM:**
- For **Forest**, both models correctly focus on the uniform canopy texture
- For **Highway**, the RGB model attends to road edges; the MS model additionally
  captures the low-NIR signature of asphalt
- For **AnnualCrop vs PermanentCrop** misclassifications, the RGB model attends to
  field texture patterns that look identical in RGB; the MS model uses spectral
  signatures unavailable in RGB

### 5.2 Spectral / Feature Explainability — Band Importance

The 1×1 Conv2d(13→3) projection layer in the MS model learns explicit band weights.
The L2 norm of each input band's weight vector across all 3 output channels
provides a direct measure of band importance learned from classification loss.

**Top contributing bands:** NIR (B08), SWIR1 (B11), Red Edge (B05–B07)

This is physically meaningful: NIR reflectance is the primary driver of vegetation
discrimination, SWIR distinguishes built-up surfaces from soil, and red-edge bands
separate crop types at different growth stages.

**Spectral indices computed from raw Sentinel-2 data:**

| Index | Formula | Key finding |
|---|---|---|
| NDVI | (B08−B04)/(B08+B04) | Forest (0.71) >> Industrial (0.22) |
| EVI | 2.5×(B08−B04)/(B08+6×B04−7.5×B02+1) | Better separates Forest from Pasture than NDVI |
| NDWI | (B03−B08)/(B03+B08) | SeaLake is the only positive-NDWI class |
| MNDWI | (B03−B11)/(B03+B11) | More reliable water detection than NDWI in urban areas |
| NDBI | (B11−B08)/(B11+B08) | Industrial and Residential have highest built-up signal |
| BSI | [(B11+B04)−(B08+B02)]/[(B11+B04)+(B08+B02)] | Distinguishes Industrial (sealed) from Residential (vegetated) |

### 5.3 Error & Confusion Analysis

**RGB model top confusions:**
1. AnnualCrop → PermanentCrop (both show cultivated field patterns in RGB)
2. HerbaceousVegetation → Pasture (both appear as open green land)
3. River → Highway (narrow linear features look similar at 64×64 resolution)

**MS model top confusions:**
1. AnnualCrop ↔ PermanentCrop (spectral similarity during off-season periods)
2. HerbaceousVegetation ↔ Pasture (similar NIR/Red-Edge profiles)

The multispectral model reduces confusion significantly because NIR and red-edge
reflectance differ between crop types even when RGB appearance is identical.

---

## 6. Environmental Insights

Analysis of mean spectral signatures and derived indices across all 10 classes
reveals the following environmental patterns:

### Vegetation
- Forest achieves the highest NDVI (0.71) and EVI values, indicating dense,
  closed-canopy vegetation with high biomass
- Pasture shows high NDVI (0.65) but lower EVI than Forest, consistent with
  short, uniform grassland rather than layered canopy
- AnnualCrop, HerbaceousVegetation, and PermanentCrop cluster tightly in NDVI
  (0.37–0.39), making single-image temporal discrimination difficult
- EVI effectively separates Forest from Pasture where NDVI saturates

### Water & Moisture
- SeaLake is the only class with positive MNDWI (0.45), confirming it as the
  sole open-water category
- River (MNDWI ≈ −0.20) lies near zero, reflecting narrow water channels mixed
  with riparian vegetation and sediment at 64×64 patch resolution
- MNDWI (Green/SWIR1) is more reliable than NDWI (Green/NIR) for distinguishing
  water from Industrial areas, where NIR reflectance mimics water in NDWI

### Urban & Built-up
- Industrial has the highest NDBI (0.15) and BSI (0.08), confirming dominance
  of impervious sealed surfaces
- Residential shows lower NDBI than Industrial due to mixed vegetation cover
  (gardens, street trees) reducing the SWIR reflectance
- Highway patches have surprisingly moderate NDBI — road surfaces are narrow
  relative to the 64×64 patch area, so surrounding vegetation dilutes the signal

### Band correlation structure
The 13 Sentinel-2 bands show strong internal correlation within spectral groups:
- B05/B06/B07 (Red Edge) are highly correlated (r > 0.95)
- B11/B12 (SWIR) are highly correlated (r > 0.97)
- B08 (NIR) has lower correlation with visible bands, explaining its high
  importance weight in the learned band projection

---

## 7. Why Multispectral Outperforms RGB

The 1.91% accuracy gap (99.00% vs 97.09%) is explained by three factors:

1. **Additional spectral dimensions:** NIR and red-edge bands carry land-cover
   information physically absent in RGB. No amount of RGB model complexity can
   recover information that was never captured by the sensor.

2. **Learned band weighting:** The 1×1 conv projection learns task-specific band
   combinations rather than relying on fixed indices. The model discovered that
   NIR and SWIR are most discriminative — consistent with established remote
   sensing science.

3. **Class pairs with zero RGB discrimination:** AnnualCrop and PermanentCrop
   produce nearly identical RGB histograms during the same season. Their NDVI
   temporal profiles differ, but since EuroSAT captures single acquisitions,
   the red-edge spectral shape (B05–B07) is the primary discriminator — and
   this is invisible in RGB.

---

## 8. Conclusion

We presented a two-modality land-use classification system achieving **97.09%**
on RGB and **99.00%** on 13-band multispectral Sentinel-2 data. The multispectral
model uses a novel 1×1 learned band projection that adapts ImageNet-pretrained
EfficientNet-B3 to all 13 spectral bands end-to-end, without requiring hand-crafted
indices. Two-phase training with cosine LR restart and TTA at inference produced
near-perfect per-class accuracy.

Explainability analysis via GradCAM confirms that the model attends to physically
meaningful regions, and the learned band importance weights align with established
remote sensing knowledge — NIR and SWIR are the most discriminative bands for
land-use classification.

Environmental analysis using six spectral indices reveals clear ecological patterns
in the data, with Forest and SeaLake forming spectrally distinct anchors at opposite
ends of the vegetation–water spectrum, while crop classes and urban classes exhibit
spectral overlap that drives the remaining model errors.

---

*Report generated for GeoSnap — SOI × Cosmosoc, June 2026*
