# ♻ EcoSort AI — TerraCycle Vision

> **An Intelligent Deep Learning System for Automated Waste Stream Classification and Urban Resource Optimization**

---

## Overview

EcoSort AI uses **EfficientNetV2B0** (transfer-learned from ImageNet) to classify waste images into 8 actionable categories in real-time. It pairs the classifier with a Streamlit dashboard that gives smart city operators live analytics on recycling compliance, contamination rates, CO₂ offset estimates, and per-zone performance.

---

## Features

| Module | Capability |
|---|---|
| **Classifier** | EfficientNetV2B0 → 8 waste categories, top-5 predictions |
| **Dashboard** | 30-day trend charts, stream mix donut, CO₂ savings |
| **Zone Intel** | Per-zone recycling rate, contamination scatter |
| **Session Log** | Per-image log with export to CSV |
| **Demo Mode** | Mock predictions (no GPU needed) for quick demos |
| **Training Script** | 2-phase fine-tune recipe ready for any labelled dataset |

---

## Waste Categories

| Category | Recyclable | CO₂ Saved/kg |
|---|---|---|
| 🔵 Plastic | ✅ | 1.5 kg |
| 📄 Paper | ✅ | 0.9 kg |
| 🟢 Glass | ✅ | 0.3 kg |
| ⚙️ Metal | ✅ | 2.1 kg |
| 🌿 Organic | ❌ (Compost) | 0.5 kg |
| 🔌 E-Waste | ✅ | 3.8 kg |
| ⚠️ Hazardous | ❌ | — |
| 🗑️ General Waste | ❌ | — |

---

## Project Structure

```
ecosort_ai/
│
├── app.py            # Streamlit UI — all 4 pages
├── classifier.py     # EfficientNetV2B0 inference pipeline
├── analytics.py      # City analytics, KPIs, Plotly charts
├── config.py         # Waste categories, mappings, app settings
├── train.py          # Fine-tuning script for custom datasets
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

> **First run downloads the EfficientNetV2B0 weights (~30 MB).** Toggle **Demo Mode** in the sidebar to skip model loading for fast demos.

---

## Training on Your Own Dataset

### Recommended Datasets

| Dataset | Images | Classes | Link |
|---|---|---|---|
| TrashNet | 2,527 | 6 | github.com/garythung/trashnet |
| TACO | 1,500+ | 60 | tacodataset.org |
| WasteNet | 12,000+ | 8 | HuggingFace |
| Garbage Classification | 15,150 | 12 | Kaggle |

### Training

Organise your data as:
```
data/waste_dataset/
├── train/
│   ├── Plastic/
│   ├── Paper/
│   └── ...
└── val/
    └── ...
```

Then run:
```bash
python train.py --data_dir ./data/waste_dataset --epochs_head 10 --epochs_fine 15
```

The 2-phase approach:
- **Phase 1** — Freeze backbone, train classification head (fast, ~10 epochs)
- **Phase 2** — Unfreeze top 30 backbone layers, fine-tune at low LR

Expected accuracy on WasteNet: **88–93%** after Phase 2.

---

## Architecture

```
Input Image (224×224×3)
        │
        ▼
EfficientNetV2B0 Backbone (ImageNet pretrained)
        │
        ▼
GlobalAveragePooling2D
        │
BatchNorm → Dropout(0.35)
        │
Dense(512, ReLU)
        │
BatchNorm → Dropout(0.25)
        │
Dense(8, Softmax)
        │
        ▼
Waste Category + Confidence
```

---

## Pages

### 🔬 Classify Waste
Upload any waste image → instant classification with:
- Predicted category + disposal guidance
- Confidence bar (colour-coded: green/amber/red)
- Top-5 ImageNet predictions with waste mapping
- CO₂ offset estimate per item

### 📊 City Dashboard
- 30-day stacked area trend (tonnes/day)
- Today's category distribution donut
- Weekly CO₂ savings per stream

### 🗺️ Zone Intelligence
- Horizontal bar — recycling compliance per city zone
- Scatter — volume vs contamination rate
- Detailed zone performance table

### 📋 Session Log
- Per-classification history table
- Session totals (items, recyclable count, CO₂)
- CSV export

---

## Tech Stack

| Layer | Technology |
|---|---|
| Model | TensorFlow 2.15 + Keras — EfficientNetV2B0 |
| UI | Streamlit 1.35 |
| Charts | Plotly 5.20 |
| Data | Pandas + NumPy |
| Fonts | Syne (display) + Space Mono (data) |

---

## License

MIT License — EcoSort AI, 2025.  
Built for smart city environmental management and academic research.
