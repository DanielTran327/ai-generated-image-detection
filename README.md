# Phát Hiện Ảnh Do AI Tạo Ra Sử Dụng Học Sâu

> Đồ Án Cơ Sở — Khoa Khoa học Dữ liệu, HUTECH 2026  
> **Sinh viên:** Trần Đại Lộc (MSSV: 2386400033)  
> **GVHD:** ThS. Lê Nhật Tùng

---

## Tổng Quan

Nghiên cứu so sánh có kiểm soát **5 kiến trúc học sâu** cho bài toán phát hiện ảnh do AI tạo ra (AI-generated image detection) trên bộ dữ liệu ArtiFact (100.000 ảnh, 25 generator). Đề tài đề xuất kiến trúc **FreqAttentionNet** kết hợp đặc trưng không gian và miền tần số, kèm đánh giá tổng quát hóa và phân tích calibration độ tin cậy.

### Kết Quả Chính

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

## Kiến Trúc FreqAttentionNet

```
Input Image (224×224×3)
        │
        ├─────────────────────┬─────────────────────────┐
        │                     │                         │
   Spatial Branch        Frequency Branch               │
 4× ConvBlock + CBAM    FFT log-amplitude               │
  AvgPool → 8192-d      3× ConvBlock                   │
                         AvgPool → 4096-d               │
        │                     │                         │
        └──────── Concat (12288-d) ────────────────────-┘
                              │
                    FC Layers (12288→1024→256)
                         GELU + Dropout
                              │
                    Softmax Classifier (256→2)
                              │
                    REAL  /  FAKE
```

---

## Cấu Trúc Project

```
ai_detection/
├── src/
│   ├── models.py          # 5 kiến trúc + FreqAttentionNet
│   ├── train.py           # Training script chính
│   ├── trainer.py         # Training engine (AMP, EMA, early stopping)
│   ├── dataset.py         # Dataset + Augmentation pipeline
│   ├── checkpoint.py      # Lưu/tải/resume checkpoint
│   ├── visualize.py       # Tạo biểu đồ kết quả
│   └── __init__.py
├── scripts/
│   ├── calibration_analysis.py      # ECE + Reliability Diagram
│   ├── cross_eval.py                # Cross-dataset evaluation
│   ├── generate_report_figures.py   # Tạo toàn bộ hình cho báo cáo
│   └── organize_artifact.py         # Sắp xếp cấu trúc dataset
├── demo/
│   ├── app.py             # Gradio demo với GradCAM
│   └── __init__.py
├── configs/
│   └── config.yaml        # Tham chiếu hyperparameter
├── outputs/               # Checkpoint và kết quả (auto-created)
│   ├── baseline_cnn/
│   ├── convnext_base/
│   ├── efficientnet_b4/
│   ├── efficientnet_b4_nomixup/
│   ├── freq_attention_net/          # Full dual-branch
│   ├── freq_attention_net_freq_only/
│   ├── freq_attention_net_spatial_only/
│   ├── freq_attention_net_ratio1_2/
│   ├── resnet50/
│   └── report_figures/              # Hình cho báo cáo
├── data/                  # Dataset (tải về riêng)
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

## Cài Đặt

### Yêu Cầu Hệ Thống
- Python 3.11+
- CUDA 12.4+ (RTX 5060 / Blackwell hoặc tương đương)
- RAM 16GB, VRAM 8GB

### Bước 1: Tạo môi trường

```bash
conda create -n ai_detect python=3.11 -y
conda activate ai_detect
```

### Bước 2: Cài PyTorch với CUDA 12.4

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Bước 3: Cài các thư viện còn lại

```bash
pip install -r requirements.txt
```

---

## Tải Dataset

### Cách 1: Kaggle CLI (khuyến nghị)

```bash
# Cấu hình Kaggle API key trước (~/.kaggle/kaggle.json)
kaggle datasets download -d awsaf49/artifact-dataset -p data/ --unzip
```

### Cách 2: Tải thủ công
- ArtiFact (15GB): https://www.kaggle.com/datasets/awsaf49/artifact-dataset

### Cấu trúc sau khi tải:
```
data/artifact/
├── train/
│   ├── real/
│   └── fake/
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

---

## Huấn Luyện

### Train từng model

```bash
# ConvNeXt-Base (kết quả tốt nhất)
python -m src.train --model convnext_base --data data/artifact --num-workers 0

# ResNet-50
python -m src.train --model resnet50 --data data/artifact --num-workers 0

# FreqAttentionNet (kiến trúc đề xuất)
python -m src.train --model freq_attention_net --data data/artifact --num-workers 0

# EfficientNet-B4
python -m src.train --model efficientnet_b4 --data data/artifact --num-workers 0

# Baseline CNN
python -m src.train --model baseline_cnn --data data/artifact --num-workers 0
```

### Ablation Study FreqAttentionNet

```bash
# Spatial-only branch → outputs/freq_attention_net_spatial_only/
python -m src.train --model freq_attention_net --freq-mode spatial_only --data data/artifact --num-workers 0

# Frequency-only branch → outputs/freq_attention_net_freq_only/
python -m src.train --model freq_attention_net --freq-mode freq_only --data data/artifact --num-workers 0

# Ratio ablation 1:2 → outputs/freq_attention_net_ratio1_2/
python -m src.train --model freq_attention_net --freq-mode full --freq-ratio 1:2 --data data/artifact --num-workers 0

# EfficientNet-B4 không MixUp → outputs/efficientnet_b4_nomixup/
python -m src.train --model efficientnet_b4_nomixup --data data/artifact --num-workers 0 --no-resume
```

### Resume sau khi bị gián đoạn

```bash
# Chạy lại lệnh cũ — script tự hỏi có muốn resume không
python -m src.train --model convnext_base --data data/artifact --num-workers 0

# Bắt buộc train lại từ đầu
python -m src.train --model convnext_base --data data/artifact --num-workers 0 --no-resume
```

---

## Demo

```bash
# Chạy Gradio demo (tự động load model tốt nhất đã train)
python demo/app.py

# Chọn model cụ thể
python demo/app.py --model convnext_base
```

Mở trình duyệt: **http://localhost:7860**

Demo hỗ trợ:
- Upload ảnh bất kỳ → phân loại REAL / FAKE / KHÔNG XÁC ĐỊNH
- GradCAM heatmap trực quan hóa vùng model tập trung
- Confidence calibration 3 mức: P(AI) ≥ 0.65 → FAKE, ≤ 0.45 → REAL
- So sánh kết quả giữa nhiều model

---

## Tái Tạo Kết Quả

### Tạo toàn bộ biểu đồ cho báo cáo

```bash
python scripts/generate_report_figures.py
```

### Chạy cross-dataset evaluation

```bash
python scripts/cross_eval.py --model convnext_base --data data/artifact
```

### Chạy calibration analysis (ECE + Reliability Diagram)

```bash
python scripts/calibration_analysis.py --model convnext_base --data data/artifact
```

### Sắp xếp lại cấu trúc dataset (chỉ cần chạy 1 lần sau khi tải về)

```bash
python scripts/organize_artifact.py --data data/artifact
```

---

## Chi Tiết Thực Nghiệm

### Bộ Dữ Liệu
- **ArtiFact**: 100.000 ảnh (50k real + 50k fake từ 25 generator)
- **Chia dữ liệu**: 80% train / 10% val / 10% test (random seed = 42)
- **Generator diversity**: GAN (50%), Diffusion (33%), Other (17%)

### Augmentation (tập train)
| Kỹ thuật | Xác suất | Lý do |
|----------|----------|-------|
| RandomHorizontalFlip | 50% | Ảnh AI không có chiều ưu tiên |
| ColorJitter | 40% | Tránh phụ thuộc màu sắc |
| GaussianBlur | 20% | Mô phỏng ảnh thiếu focus |
| JPEG Compression | 25% | **Quan trọng:** ảnh đăng mạng đều bị nén |
| GaussNoise | 15% | Mô phỏng nhiễu cảm biến |

### Hardware
- GPU: NVIDIA GeForce RTX 5060 Laptop (8GB VRAM)
- CPU: Intel Core i7-14650HX
- RAM: 16GB
- OS: Windows 11, PyTorch Nightly, Python 3.11

---

## Kết Quả Ablation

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

## Hạn Chế

- Tất cả kết quả là **single-run** (không có multi-seed / confidence interval)
- Subset 100k ảnh = 4% ArtiFact gốc — kết quả có thể thay đổi trên subset lớn hơn
- Model thất bại với generator thế hệ mới: SDXL (91.6% sai), Gemini (79.6% sai)
- FreqAttentionNet chưa dùng pretrained backbone — tiềm năng cải thiện đáng kể
- Shortcut learning chưa được loại trừ hoàn toàn (GradCAM chỉ là gợi ý định tính)

---

## Trích Dẫn

Nếu bạn sử dụng code hoặc kết quả từ đề tài này, vui lòng trích dẫn:

```
Trần Đại Lộc. "Phát Hiện Ảnh Do AI Tạo Ra Trong Điều Kiện Thực Tế
Sử Dụng Học Sâu và Đánh Giá Khả Năng Tổng Quát Hóa."
Đồ Án Cơ Sở, Trường Đại học Công nghệ TP. HCM (HUTECH), 2026.
```

---

## Liên Hệ

- **Sinh viên:** Trần Đại Lộc
- **MSSV:** 2386400033 | **Lớp:** 23DKHA1
- **GVHD:** ThS. Lê Nhật Tùng
- **Trường:** Đại học Công nghệ TP. HCM (HUTECH)

---

*Đồ án được thực hiện trong khuôn khổ môn Đồ Án Cơ Sở, năm học 2025-2026.*
