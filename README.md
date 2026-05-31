# AI-Generated Image Detection Using Deep Learning

> Undergraduate Thesis — Faculty of Data Science, HUTECH 2026
> **Student:** Tran Dai Loc (ID: 2386400033)
> **Supervisor:** MSc. Le Nhat Tung

---

## Overview

A controlled comparative study of **5 deep learning architectures** for AI-generated image detection on the ArtiFact dataset (100,000 images, 25 generators). This work proposes **FreqAttentionNet** — a dual-branch architecture combining spatial and frequency-domain features — along with generalization evaluation and confidence calibration analysis.

### Main Results

| Model | Accuracy | AUC-ROC | FAKE Recall | Pretrained |
|-------|----------|---------|-------------|------------|
| Baseline CNN | 68.5% | 0.751 | 62.2% | — |
| EfficientNet-B4 | 70.6% | 0.819 | 46.0% | ImageNet-1k |
| **FreqAttentionNet** | **74.8%** | **0.827** | **66.0%** | — |
| ResNet-50 | 84.9% | 0.929 | 85.0% | ImageNet-1k |
| **ConvNeXt-Base** | **96.8%** | **0.992** | **96.3%** | ImageNet-22k |

**Cross-dataset evaluation:** 83.7% accuracy, generalization gap 13.1%
**Confidence calibration:** ECE = 0.79%

---

## FreqAttentionNet Architecture

```
Input Image (224x224x3)
        |
        +---------------------+-------------------------+
        |                     |                         |
   Spatial Branch        Frequency Branch               |
 4x ConvBlock + CBAM    FFT log-amplitude               |
  AvgPool -> 8192-d      3x ConvBlock                  |
                         AvgPool -> 4096-d              |
        |                     |                         |
        +-------- Concat (12288-d) --------------------+
                              |
                    FC Layers (12288->1024->256)
                         GELU + Dropout
                              |
                    Softmax Classifier (256->2)
                              |
                    REAL  /  FAKE
```

---

## Project Structure

```
ai_detection/
├── src/
│   ├── models.py          # 5 architectures including FreqAttentionNet
│   ├── train.py           # Main training script
│   ├── trainer.py         # Training engine (AMP, EMA, early stopping)
│   ├── dataset.py         # Dataset and augmentation pipeline
│   ├── checkpoint.py      # Checkpoint save/load/resume
│   ├── visualize.py       # Result plotting
│   └── __init__.py
├── scripts/
│   ├── calibration_analysis.py      # ECE + Reliability Diagram
│   ├── cross_eval.py                # Cross-dataset evaluation
│   ├── generate_report_figures.py   # Generate all report figures
│   └── organize_artifact.py         # Organize dataset structure
├── demo/
│   ├── app.py             # Gradio demo with GradCAM
│   └── __init__.py
├── configs/
│   └── config.yaml        # Hyperparameter reference
├── outputs/               # Checkpoints and results (auto-created)
│   ├── baseline_cnn/
│   ├── convnext_base/
│   ├── efficientnet_b4/
│   ├── efficientnet_b4_nomixup/
│   ├── freq_attention_net/          # Full dual-branch
│   ├── freq_attention_net_freq_only/
│   ├── freq_attention_net_spatial_only/
│   ├── freq_attention_net_ratio1_2/
│   ├── resnet50/
│   └── report_figures/              # Generated figures
├── data/                  # Dataset (download separately)
│   └── artifact/
│       ├── train/
│       │   ├── real/
│       │   └── fake/
│       ├── val/
│       │   ├── real/
│       │   └── fake/
│       └── test/
│           ├── real/
│           └── fake/
└── requirements.txt
```

---

## Installation

### Requirements
- Python 3.11+
- CUDA 12.4+ (RTX 5060 / Blackwell or equivalent)
- 16GB RAM, 8GB VRAM

### Step 1: Create environment

```bash
conda create -n ai_detect python=3.11 -y
conda activate ai_detect
```

### Step 2: Install PyTorch with CUDA 12.4

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Step 3: Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

### Option 1: Kaggle CLI (recommended)

```bash
# Configure Kaggle API key first (~/.kaggle/kaggle.json)
kaggle datasets download -d awsaf49/artifact-dataset -p data/ --unzip
```

### Option 2: Manual download
- ArtiFact (31.58GB): https://www.kaggle.com/datasets/awsaf49/artifact-dataset

### Organize dataset structure (run once after download)

```bash
python scripts/organize_artifact.py --data data/artifact
```

---

## Training

### Train individual models

```bash
# ConvNeXt-Base (best result)
python -m src.train --model convnext_base --data data/artifact --num-workers 0

# ResNet-50
python -m src.train --model resnet50 --data data/artifact --num-workers 0

# FreqAttentionNet (proposed architecture)
python -m src.train --model freq_attention_net --data data/artifact --num-workers 0

# EfficientNet-B4
python -m src.train --model efficientnet_b4 --data data/artifact --num-workers 0

# Baseline CNN
python -m src.train --model baseline_cnn --data data/artifact --num-workers 0
```

### FreqAttentionNet Ablation Study

```bash
# Spatial-only branch -> outputs/freq_attention_net_spatial_only/
python -m src.train --model freq_attention_net --freq-mode spatial_only --data data/artifact --num-workers 0

# Frequency-only branch -> outputs/freq_attention_net_freq_only/
python -m src.train --model freq_attention_net --freq-mode freq_only --data data/artifact --num-workers 0

# Ratio ablation 1:2 -> outputs/freq_attention_net_ratio1_2/
python -m src.train --model freq_attention_net --freq-mode full --freq-ratio 1:2 --data data/artifact --num-workers 0

# EfficientNet-B4 without MixUp -> outputs/efficientnet_b4_nomixup/
python -m src.train --model efficientnet_b4_nomixup --data data/artifact --num-workers 0 --no-resume
```

### Resume interrupted training

```bash
# Re-run the same command — script will ask whether to resume
python -m src.train --model convnext_base --data data/artifact --num-workers 0

# Force retrain from scratch
python -m src.train --model convnext_base --data data/artifact --num-workers 0 --no-resume
```

---

## Demo

```bash
# Run Gradio demo (auto-loads best available model)
python demo/app.py

# Specify model
python demo/app.py --model convnext_base
```

Open browser: **http://localhost:7860**

Features:
- Upload any image -> classify as REAL / FAKE / UNCERTAIN
- GradCAM heatmap visualization of model focus regions
- Three-level confidence calibration: P(AI) >= 0.65 -> FAKE, <= 0.45 -> REAL
- Multi-model comparison for the same image

---

## Reproducing Results

### Generate all report figures

```bash
python scripts/generate_report_figures.py
```

### Run cross-dataset evaluation

```bash
python scripts/cross_eval.py --model convnext_base --data data/artifact
```

### Run calibration analysis (ECE + Reliability Diagram)

```bash
python scripts/calibration_analysis.py --model convnext_base --data data/artifact
```

---

## Experimental Details

### Dataset
- **ArtiFact**: 100,000 images (50k real + 50k AI-generated from 25 generators)
- **Split**: 80% train / 10% val / 10% test (random seed = 42)
- **Generator diversity**: GAN (50%), Diffusion (33%), Other (17%)

### Augmentation (training set only)
| Technique | Probability | Rationale |
|-----------|-------------|-----------|
| RandomHorizontalFlip | 50% | AI images have no preferred orientation |
| ColorJitter | 40% | Avoid color-dependent shortcuts |
| GaussianBlur | 20% | Simulate out-of-focus images |
| JPEG Compression | 25% | Critical: social media images are JPEG-compressed |
| GaussNoise | 15% | Simulate sensor noise in real photos |

### Hardware
- GPU: NVIDIA GeForce RTX 5060 Laptop (8GB VRAM)
- CPU: Intel Core i7-14650HX
- RAM: 16GB
- OS: Windows 11, PyTorch Nightly, Python 3.11

---

## Ablation Results

### Branch Ablation
| Variant | Accuracy | AUC-ROC | REAL Recall | FAKE Recall |
|---------|----------|---------|-------------|-------------|
| Freq-only | 68.2% | 0.756 | 78.4% | 58.1% |
| Spatial-only | 72.8% | 0.809 | 78.7% | 66.8% |
| **Full (dual-branch)** | **74.8%** | **0.827** | **83.6%** | **66.0%** |

### Ratio Ablation (spatial:freq)
| Ratio | Accuracy | AUC-ROC |
|-------|----------|---------|
| 1:2 | 73.3% | 0.817 |
| 1:1 | 73.0% | 0.816 |
| **2:1 (default)** | **74.8%** | **0.827** |

---

## Limitations

- All results are **single-run** (no multi-seed evaluation or confidence intervals)
- 100k-image subset represents only 4% of full ArtiFact — results may vary on larger subsets
- Model fails on next-generation generators: SDXL (91.6% error rate), Gemini (79.6% error rate)
- FreqAttentionNet uses no pretrained backbone — significant improvement potential remains
- Shortcut learning has not been fully ruled out (GradCAM provides qualitative hints only)

---

## Citation

If you use this code or results, please cite:

```
Tran Dai Loc. "AI-Generated Image Detection in Real-World Conditions
Using Deep Learning and Generalization Evaluation."
Undergraduate Thesis, HUTECH University, Ho Chi Minh City, Vietnam, 2026.
```

---

## Contact

- **Student:** Tran Dai Loc
- **Student ID:** 2386400033 | **Class:** 23DKHA1
- **Supervisor:** MSc. Le Nhat Tung
- **University:** Ho Chi Minh City University of Technology (HUTECH)

---

*This project was completed as part of the Undergraduate Thesis course, academic year 2025-2026.*
