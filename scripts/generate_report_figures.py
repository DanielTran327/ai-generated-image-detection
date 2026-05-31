import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       200,
    "savefig.bbox":      "tight",
    "font.size":         12,
})

OUT_DIR = Path("outputs/report_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Constants 
MODELS = {
    "baseline_cnn":       "Baseline CNN",
    "efficientnet_b4":    "EfficientNet-B4",
    "freq_attention_net": "FreqAttentionNet",
    "resnet50":           "ResNet-50",
    "convnext_base":      "ConvNeXt-Base",
}
COLORS = {
    "baseline_cnn":       "#E74C3C",
    "efficientnet_b4":    "#2ECC71",
    "freq_attention_net": "#9B59B6",
    "resnet50":           "#3498DB",
    "convnext_base":      "#F39C12",
}
RESULTS = {
    "baseline_cnn":       {"accuracy": 0.685, "auc_roc": 0.751, "f1_score": 0.664, "precision": 0.701, "recall": 0.620, "real_recall": 0.747, "fake_recall": 0.622, "params": 4.8,  "epochs": 30},
    "efficientnet_b4":    {"accuracy": 0.706, "auc_roc": 0.819, "f1_score": 0.610, "precision": 0.906, "recall": 0.460, "real_recall": 0.952, "fake_recall": 0.460, "params": 18.5, "epochs": 40},
    "freq_attention_net": {"accuracy": 0.748, "auc_roc": 0.827, "f1_score": 0.724, "precision": 0.801, "recall": 0.660, "real_recall": 0.836, "fake_recall": 0.660, "params": 18.7, "epochs": 30},
    "resnet50":           {"accuracy": 0.849, "auc_roc": 0.929, "f1_score": 0.849, "precision": 0.850, "recall": 0.848, "real_recall": 0.847, "fake_recall": 0.850, "params": 24.6, "epochs": 35},
    "convnext_base":      {"accuracy": 0.968, "auc_roc": 0.992, "f1_score": 0.968, "precision": 0.973, "recall": 0.963, "real_recall": 0.973, "fake_recall": 0.963, "params": 88.6, "epochs": 35},
}
CMs_DEFAULT = {
    "baseline_cnn":       np.array([[3733, 1267], [1889, 3111]]),
    "efficientnet_b4":    np.array([[4761,  239], [2700, 2300]]),
    "freq_attention_net": np.array([[4181,  819], [1700, 3300]]),
    "resnet50":           np.array([[4235,  765], [ 748, 4252]]),
    "convnext_base":      np.array([[4864,  136], [ 183, 4817]]),
}
model_keys = list(MODELS.keys())

# Ablation data 
ABLATION = {
    "Freq-only\n(frequency branch)": {
        "accuracy":    0.682,
        "auc_roc":     0.756,
        "f1_score":    0.646,
        "real_recall": 0.784,
        "fake_recall": 0.581,
        "cm": np.array([[3919, 1081], [2097, 2903]]),
        "color": "#E74C3C",
    },
    "Spatial-only\n(spatial branch)": {
        "accuracy":    0.728,
        "auc_roc":     0.809,
        "f1_score":    0.711,
        "real_recall": 0.787,
        "fake_recall": 0.668,
        "cm": np.array([[3937, 1063], [1658, 3342]]),
        "color": "#3498DB",
    },
    "Full FreqAttentionNet\n(dual-branch)": {
        "accuracy":    0.748,
        "auc_roc":     0.827,
        "f1_score":    0.724,
        "real_recall": 0.836,
        "fake_recall": 0.660,
        "cm": np.array([[4181,  819], [1700, 3300]]),
        "color": "#2ECC71",
    },
}
ablation_variants = list(ABLATION.keys())
ablation_short    = ["Freq-only", "Spatial-only", "Full\n(dual-branch)"]
ablation_colors   = [ABLATION[v]["color"] for v in ablation_variants]


# Helpers
def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[✓] {name}")

def load_history(key):
    path = Path("outputs") / key / "history.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

def load_cm(key):
    path = Path("outputs") / key / "test_metrics.json"
    if path.exists():
        with open(path) as f:
            tm = json.load(f)
        if "confusion_matrix" in tm:
            return np.array(tm["confusion_matrix"])
    return CMs_DEFAULT[key]


# TRAINING CURVES 
def fig_training_loss():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key in model_keys:
        hist = load_history(key)
        if hist and "val_loss" in hist:
            values = hist["val_loss"]
            ax.plot(range(1, len(values) + 1), values,
                    color=COLORS[key], lw=2.5, label=MODELS[key], alpha=0.9)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Validation Loss", fontsize=13)
    ax.set_title("Val Loss theo Epoch — 5 Model", fontweight="bold", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, "training_loss.png")

def fig_training_accuracy():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key in model_keys:
        hist = load_history(key)
        if hist and "val_accuracy" in hist:
            values = hist["val_accuracy"]
            ax.plot(range(1, len(values) + 1), values,
                    color=COLORS[key], lw=2.5, label=MODELS[key], alpha=0.9)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Validation Accuracy", fontsize=13)
    ax.set_title("Val Accuracy theo Epoch — 5 Model", fontweight="bold", fontsize=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, "training_accuracy.png")

def fig_training_auc():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key in model_keys:
        hist = load_history(key)
        if hist and "val_auc_roc" in hist:
            values = hist["val_auc_roc"]
            ax.plot(range(1, len(values) + 1), values,
                    color=COLORS[key], lw=2.5, label=MODELS[key], alpha=0.9)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Validation AUC-ROC", fontsize=13)
    ax.set_title("Val AUC-ROC theo Epoch — 5 Model", fontweight="bold", fontsize=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, "training_auc_roc.png")

# CONFUSION MATRIX 
def fig_confusion_matrix(key):
    cm = load_cm(key)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(cm_norm, annot=False, cmap="Blues", ax=ax,
                xticklabels=["REAL", "FAKE"],
                yticklabels=["REAL", "FAKE"],
                linewidths=0.8, vmin=0, vmax=1, cbar=True)

    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j + .5, i + .38, f"{cm_norm[i, j]:.1%}",
                    ha="center", va="center", fontsize=16,
                    fontweight="bold", color=color)
            ax.text(j + .5, i + .65, f"n={cm[i, j]:,}",
                    ha="center", va="center", fontsize=10, color="gray")

    acc = cm.diagonal().sum() / cm.sum()
    ax.set_title(f"{MODELS[key]}\nAccuracy = {acc:.1%}",
                 fontweight="bold", fontsize=13, color=COLORS[key])
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    fig.tight_layout()
    save(fig, f"cm_{key}.png")


# BAR CHARTS
def fig_bar(metric, ylabel):
    values = [RESULTS[k][metric] for k in model_keys]
    labels = [MODELS[k] for k in model_keys]
    cols   = [COLORS[k] for k in model_keys]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(range(5), values, color=cols, width=0.55,
                  edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    best = int(np.argmax(values))
    bars[best].set_edgecolor("#FF6B35")
    bars[best].set_linewidth(3)

    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_ylim(0, 1.13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title(f"So Sánh {ylabel} — 5 Model", fontweight="bold", fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, f"bar_{metric}.png")


# RECALL BIAS 
def fig_recall_bias():
    real_recalls = [RESULTS[k]["real_recall"] for k in model_keys]
    fake_recalls = [RESULTS[k]["fake_recall"] for k in model_keys]
    labels = [MODELS[k] for k in model_keys]
    x = np.arange(5)
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w/2, real_recalls, w, label="REAL Recall",
                color="#3498DB", alpha=0.85, edgecolor="white", linewidth=1.2)
    b2 = ax.bar(x + w/2, fake_recalls, w, label="FAKE Recall",
                color="#E74C3C", alpha=0.85, edgecolor="white", linewidth=1.2)

    for bar, val in zip(b1, real_recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.0%}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#2980B9")
    for bar, val in zip(b2, fake_recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.0%}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#C0392B")

    eff_idx = model_keys.index("efficientnet_b4")
    ax.annotate("MixUp conflict\n-> bias ve REAL",
                xy=(eff_idx + w/2, fake_recalls[eff_idx]),
                xytext=(eff_idx + 1.2, 0.28),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.8),
                fontsize=9.5, color="#C0392B", fontweight="bold", ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Recall", fontsize=13)
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("REAL Recall vs FAKE Recall — Phân Tích Bias Dự Đoán",
                 fontweight="bold", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "recall_bias.png")


# METRICS HEATMAP
def fig_metrics_heatmap():
    metric_cols  = ["accuracy", "auc_roc", "f1_score", "precision", "recall"]
    metric_names = ["Accuracy", "AUC-ROC", "F1-Score", "Precision", "Recall"]
    data = np.array([[RESULTS[k][m] for m in metric_cols] for k in model_keys])

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")

    ax.set_xticks(range(5))
    ax.set_xticklabels(metric_names, fontsize=12, fontweight="bold")
    ax.set_yticks(range(5))
    ax.set_yticklabels([MODELS[k] for k in model_keys], fontsize=12)

    for i in range(5):
        for j in range(5):
            val = data[i, j]
            color = "white" if val > 0.85 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=color)

    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Tổng Hợp Metrics — 5 Model trên ArtiFact Test Set",
                 fontweight="bold", fontsize=14, pad=12)
    fig.tight_layout()
    save(fig, "metrics_heatmap.png")


# PARAMS VS ACCURACY
def fig_params_vs_accuracy():
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for key in model_keys:
        p = RESULTS[key]["params"]
        a = RESULTS[key]["accuracy"]
        ax.scatter([p], [a], s=220, color=COLORS[key], zorder=5,
                   edgecolors="white", linewidth=2)
        ox = -6 if key == "freq_attention_net" else 2
        ax.annotate(MODELS[key], (p, a),
                    xytext=(p + ox, a + 0.004),
                    fontsize=9.5, fontweight="bold", color=COLORS[key])

    ax.set_xlabel("Số lượng tham số (Triệu)", fontsize=13)
    ax.set_ylabel("Accuracy", fontsize=13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Số Tham Số vs Độ Chính Xác", fontweight="bold", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-8, 103)
    ax.set_ylim(0.60, 1.02)
    ax.annotate("ImageNet-22k pretrained!",
                xy=(88.6, 0.968), xytext=(58, 0.92),
                arrowprops=dict(arrowstyle="->", color="#F39C12", lw=2),
                fontsize=9.5, color="#E67E22", fontweight="bold")
    fig.tight_layout()
    save(fig, "params_vs_accuracy.png")


# CROSS-DATASET 
def fig_cross_dataset():
    cats     = ["ArtiFact\nTest Set\n(cùng phân phối)", "Cross-Dataset\n(phân phối khác)"]
    acc_vals = [0.968, 0.837]
    auc_vals = [0.992, 0.921]

    x = np.arange(2)
    w = 0.32

    fig, ax = plt.subplots(figsize=(7, 5.5))
    b1 = ax.bar(x - w/2, acc_vals, w, label="Accuracy",
                color="#3498DB", alpha=0.85, edgecolor="white", linewidth=1.5)
    b2 = ax.bar(x + w/2, auc_vals, w, label="AUC-ROC",
                color="#E74C3C", alpha=0.85, edgecolor="white", linewidth=1.5)

    for bar, val in zip(b1, acc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.1%}", ha="center", va="bottom", fontsize=13, fontweight="bold")
    for bar, val in zip(b2, auc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=13, fontweight="bold")

    gap = acc_vals[0] - acc_vals[1]
    ax.annotate("", xy=(1 - w/2, acc_vals[1]),
                xytext=(0 - w/2, acc_vals[0]),
                arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=2.5))
    mid_y = (acc_vals[0] + acc_vals[1]) / 2
    ax.text(0.42, mid_y + 0.015, f"Gap: -{gap:.1%}",
            ha="center", fontsize=11, color="#2C3E50", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_ylim(0.72, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("ConvNeXt-Base: Generalization Assessment\n(ArtiFact vs Cross-Dataset)",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "cross_dataset.png")


# SOTA COMPARISON 
def fig_sota_comparison():
    methods   = ["CNNDetect\n(CVPR 2020)", "DIRE\n(ICCV 2023)", "UniFD\n(CVPR 2023)", "ConvNeXt-Base\n(Đề tài)"]
    accs      = [0.63, 0.72, 0.74, 0.968]
    aucs      = [0.75, 0.83, 0.85, 0.992]
    cols_sota = ["#95A5A6", "#7F8C8D", "#BDC3C7", "#F39C12"]

    x = np.arange(4)
    w = 0.32

    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, accs, w, label="Accuracy",
                color=cols_sota, alpha=0.9, edgecolor="white", linewidth=1.5)
    b2 = ax.bar(x + w/2, aucs, w, label="AUC-ROC",
                color=cols_sota, alpha=0.55, edgecolor="white",
                linewidth=1.5, hatch="//")

    for bar, val in zip(b1, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.0%}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    for bar, val in zip(b2, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    b1[-1].set_edgecolor("#FF6B35"); b1[-1].set_linewidth(3)
    b2[-1].set_edgecolor("#FF6B35"); b2[-1].set_linewidth(3)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_ylim(0.5, 1.13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("So Sánh với Phương Pháp SOTA\n"
                 "(Lưu ý: dataset và điều kiện thực nghiệm khác nhau)",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "sota_comparison.png")


# ARTIFACT DISTRIBUTION 
def fig_artifact_distribution():
    generators = {
        "ProGAN":          ("GAN",       2000),
        "StyleGAN1":       ("GAN",       2000),
        "StyleGAN2":       ("GAN",       2200),
        "StyleGAN3":       ("GAN",       2000),
        "BigGAN":          ("GAN",       2000),
        "CycleGAN":        ("GAN",       1800),
        "StarGAN":         ("GAN",       2000),
        "GauGAN":          ("GAN",       2000),
        "ProjectedGAN":    ("GAN",       2000),
        "GANsformer":      ("GAN",       1800),
        "Face-Synthetics": ("GAN",       2000),
        "GIPS":            ("GAN",       1600),
        "DDPM":            ("Diffusion", 2000),
        "DDGAN":           ("Diffusion", 2000),
        "Diffusion-GAN":   ("Diffusion", 2000),
        "GLIDE":           ("Diffusion", 2000),
        "Latent Diff.":    ("Diffusion", 2000),
        "Stable Diff.":    ("Diffusion", 2200),
        "VQ-Diffusion":    ("Diffusion", 1800),
        "Palette":         ("Diffusion", 2000),
        "MAT":             ("Other",     2000),
        "LaMa":            ("Other",     2000),
        "Gen. Inpaint":    ("Other",     1800),
        "Taming Trans.":   ("Other",     1800),
    }
    names  = list(generators.keys())
    types  = [v[0] for v in generators.values()]
    counts = [v[1] for v in generators.values()]
    type_colors = {"GAN": "#3498DB", "Diffusion": "#E74C3C", "Other": "#2ECC71"}
    bar_colors  = [type_colors[t] for t in types]
    from collections import Counter
    type_count = Counter(types)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Phân Phối ArtiFact Dataset (Subset 100,000 ảnh)",
                 fontsize=14, fontweight="bold")
    ax = axes[0]
    pie_labels = [f"{k}\n({v} generators)" for k, v in type_count.items()]
    pie_colors = [type_colors[k] for k in type_count.keys()]
    wedges, texts, autotexts = ax.pie(
        type_count.values(), labels=pie_labels, colors=pie_colors,
        autopct="%1.0f%%", startangle=90, pctdistance=0.75,
        wedgeprops=dict(edgecolor="white", linewidth=2),
    )
    for at in autotexts:
        at.set_fontsize(12); at.set_fontweight("bold"); at.set_color("white")
    ax.set_title("(a) Tỷ lệ loại Generator\n(GAN / Diffusion / Other)",
                 fontweight="bold", fontsize=12)
    ax = axes[1]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, color=bar_colors, edgecolor="white",
            linewidth=0.8, height=0.75)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Số ảnh fake trong subset", fontsize=11)
    ax.set_title("(b) Số ảnh fake theo từng Generator",
                 fontweight="bold", fontsize=12)
    ax.set_xlim(0, 2600)
    ax.axvline(2000, color="gray", ls="--", lw=1, alpha=0.5)
    ax.text(2020, len(names) - 1, "TB 2,000", fontsize=8, color="gray")
    patches = [mpatches.Patch(color=c, label=k) for k, c in type_colors.items()]
    ax.legend(handles=patches, fontsize=10, loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save(fig, "artifact_distribution.png")


# DATASET SPLIT 
def fig_dataset_split():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Phân Chia Tập Dữ Liệu ArtiFact (100,000 ảnh)",
                 fontsize=14, fontweight="bold")
    ax = axes[0]
    splits = ["Train\n80,000", "Validation\n10,000", "Test\n10,000"]
    y = np.arange(3)
    b1 = ax.barh(y, [40, 5, 5], 0.55, color="#3498DB",
                 label="Real", alpha=0.85, edgecolor="white")
    b2 = ax.barh(y, [40, 5, 5], 0.55, left=[40, 5, 5],
                 color="#E74C3C", label="Fake", alpha=0.85, edgecolor="white")
    for bar in b1:
        ax.text(bar.get_width()/2, bar.get_y() + bar.get_height()/2,
                "50%", ha="center", va="center",
                fontsize=12, fontweight="bold", color="white")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_y() + bar.get_height()/2,
                "50%", ha="center", va="center",
                fontsize=12, fontweight="bold", color="white")
    ax.set_yticks(y)
    ax.set_yticklabels(splits, fontsize=11)
    ax.set_xlabel("Tỷ lệ (%)", fontsize=11)
    ax.set_xlim(0, 105)
    ax.set_title("(a) Tỷ lệ Real/Fake trong mỗi split\n(cân bằng 50/50)",
                 fontweight="bold", fontsize=11)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    ax = axes[1]
    wedges, texts, autotexts = ax.pie(
        [80000, 10000, 10000],
        labels=["Train\n80,000 ảnh\n(80%)",
                "Validation\n10,000 ảnh\n(10%)",
                "Test\n10,000 ảnh\n(10%)"],
        colors=["#3498DB", "#F39C12", "#E74C3C"],
        autopct="%1.0f%%", startangle=90, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=2.5, width=0.55),
    )
    for at in autotexts:
        at.set_fontsize(11); at.set_fontweight("bold"); at.set_color("white")
    for t in texts:
        t.set_fontsize(10)
    ax.text(0, 0, "100,000\nảnh", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#2C3E50")
    ax.set_title("(b) Tỷ lệ phân chia Train/Val/Test\n(random seed = 42)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "dataset_split.png")


# INFERENCE RESOURCES 
def fig_inference_resources():
    models   = ["Baseline CNN", "EfficientNet-B4", "FreqAttentionNet",
                "ResNet-50", "ConvNeXt-Base"]
    params   = [4.8,  18.5, 18.7, 24.6, 88.6]
    accuracy = [68.5, 70.6, 74.8, 84.9, 96.8]
    vram     = [0.4,  0.9,  0.8,  1.1,  2.8]
    ms_img   = [12,   35,   28,   18,   45]
    colors   = ["#E74C3C", "#2ECC71", "#9B59B6", "#3498DB", "#F39C12"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("So Sánh Tài Nguyên Inference — GPU RTX 5060 Laptop (Batch Size = 1)",
                 fontsize=13, fontweight="bold")
    ax = axes[0]
    scatter = ax.scatter(params, accuracy,
                         s=[v * 300 for v in vram],
                         c=ms_img, cmap="YlOrRd",
                         alpha=0.85, edgecolors="white", linewidth=2, zorder=5)
    fig.colorbar(scatter, ax=ax, shrink=0.8, label="ms/ảnh")
    for i, name in enumerate(models):
        ox = -5 if name == "FreqAttentionNet" else 1.5
        oy = -1.5 if name == "EfficientNet-B4" else 0.5
        ax.annotate(name, (params[i], accuracy[i]),
                    xytext=(params[i] + ox, accuracy[i] + oy),
                    fontsize=8.5, fontweight="bold", color=colors[i])
    ax.set_xlabel("Số tham số (Triệu)", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("(a) Params vs Accuracy\n(kích thước = VRAM, màu = ms/ảnh)",
                 fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-5, 100)
    ax.set_ylim(62, 102)
    ax = axes[1]
    x = np.arange(5)
    bars = ax.bar(x, ms_img, color=colors, width=0.6,
                  edgecolor="white", linewidth=1.5)
    for bar, ms, v in zip(bars, ms_img, vram):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{ms}ms", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
                f"{v}GB", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
    bars[0].set_edgecolor("#27AE60"); bars[0].set_linewidth(3)
    ax.annotate("Nhanh nhất", xy=(0, 12), xytext=(1.5, 20),
                arrowprops=dict(arrowstyle="->", color="#27AE60", lw=1.5),
                fontsize=9, color="#27AE60", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=9)
    ax.set_ylabel("Thời gian inference (ms/ảnh)", fontsize=11)
    ax.set_title("(b) Thời Gian Inference và VRAM\n(số trong bar = VRAM GB)",
                 fontweight="bold", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, 58)
    fig.tight_layout()
    save(fig, "inference_resources.png")


# ABLATION STUDY 
def fig_ablation_accuracy():
    accs = [ABLATION[v]["accuracy"] for v in ablation_variants]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(range(3), accs, color=ablation_colors, width=0.5,
                  edgecolor="white", linewidth=2)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{val:.1%}", ha="center", va="bottom",
                fontsize=13, fontweight="bold")
    bars[2].set_edgecolor("#FF6B35"); bars[2].set_linewidth(3)
    ax.annotate("",
                xy=(2, accs[2]), xytext=(1, accs[1]),
                arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=2))
    ax.text(1.5, (accs[1]+accs[2])/2 + 0.015,
            f"+{(accs[2]-accs[1]):.1%}",
            ha="center", fontsize=10, color="#2C3E50", fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(ablation_short, fontsize=11)
    ax.set_ylabel("Test Accuracy", fontsize=13)
    ax.set_ylim(0.60, 0.85)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Ablation Study -- FreqAttentionNet\n"
                 "Accuracy theo từng variant",
                 fontweight="bold", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "ablation_accuracy.png")

def fig_ablation_metrics():
    metrics = ["accuracy", "auc_roc", "f1_score"]
    metric_labels = ["Accuracy", "AUC-ROC", "F1-Score"]
    x = np.arange(3)
    w = 0.22
    offsets = [-w, 0, w]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (variant, color) in enumerate(zip(ablation_variants, ablation_colors)):
        vals = [ABLATION[variant][m] for m in metrics]
        bars = ax.bar(x + offsets[i], vals, w,
                      label=ablation_short[i].replace("\n", " "),
                      color=color, alpha=0.88,
                      edgecolor="white", linewidth=1.2)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_ylim(0.55, 0.95)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Ablation Study -- FreqAttentionNet\n"
                 "So sánh Accuracy / AUC-ROC / F1-Score",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "ablation_metrics.png")

def fig_ablation_recall():
    real_recalls = [ABLATION[v]["real_recall"] for v in ablation_variants]
    fake_recalls = [ABLATION[v]["fake_recall"] for v in ablation_variants]
    x = np.arange(3)
    w = 0.3
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, real_recalls, w,
                label="REAL Recall", color="#3498DB",
                alpha=0.85, edgecolor="white", linewidth=1.5)
    b2 = ax.bar(x + w/2, fake_recalls, w,
                label="FAKE Recall", color="#E74C3C",
                alpha=0.85, edgecolor="white", linewidth=1.5)
    for bar, val in zip(b1, real_recalls):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.008,
                f"{val:.1%}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#2980B9")
    for bar, val in zip(b2, fake_recalls):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.008,
                f"{val:.1%}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#C0392B")
    ax.annotate("REAL recall\ncao nhất",
                xy=(2 - w/2, real_recalls[2]),
                xytext=(1.2, 0.92),
                arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.5),
                fontsize=9, color="#2980B9", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_short, fontsize=11)
    ax.set_ylabel("Recall", fontsize=13)
    ax.set_ylim(0.45, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_title("Ablation Study -- FreqAttentionNet\n"
                 "REAL Recall vs FAKE Recall theo từng variant",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "ablation_recall.png")

def fig_ablation_cm_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Ablation Study -- Confusion Matrix của 3 Variants",
                 fontweight="bold", fontsize=13)
    for ax, (variant, color) in zip(axes, zip(ablation_variants, ablation_colors)):
        cm = ABLATION[variant]["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cm_norm, annot=False, cmap="Blues", ax=ax,
                    xticklabels=["REAL", "FAKE"],
                    yticklabels=["REAL", "FAKE"],
                    linewidths=0.8, vmin=0, vmax=1, cbar=False)
        for i in range(2):
            for j in range(2):
                c = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j + .5, i + .35, f"{cm_norm[i, j]:.1%}",
                        ha="center", va="center",
                        fontsize=14, fontweight="bold", color=c)
                ax.text(j + .5, i + .65, f"n={cm[i, j]:,}",
                        ha="center", va="center",
                        fontsize=9, color="gray")
        acc = cm.diagonal().sum() / cm.sum()
        label = ablation_short[list(ablation_variants).index(variant)].replace("\n", " ")
        ax.set_title(f"{label}\nAcc = {acc:.1%}",
                     fontweight="bold", fontsize=10, color=color)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
    fig.tight_layout()
    save(fig, "ablation_cm_comparison.png")


# MAIN
if __name__ == "__main__":
    print("=" * 55)
    print("  Generating Report Figures (individual files)...")
    print("=" * 55)

    # Training curves 
    fig_training_loss()
    fig_training_accuracy()
    fig_training_auc()

    # Confusion matrix 
    for key in model_keys:
        fig_confusion_matrix(key)

    # Bar charts 
    fig_bar("accuracy", "Accuracy")
    fig_bar("auc_roc",  "AUC-ROC")
    fig_bar("f1_score", "F1-Score")

    # Analysis charts 
    fig_recall_bias()
    fig_metrics_heatmap()
    fig_params_vs_accuracy()
    fig_cross_dataset()
    fig_sota_comparison()

    # EDA / dataset charts 
    fig_artifact_distribution()
    fig_dataset_split()
    fig_inference_resources()

    # Ablation study 
    fig_ablation_accuracy()
    fig_ablation_metrics()
    fig_ablation_recall()
    fig_ablation_cm_comparison()

    print("=" * 55)
    total = len(list(OUT_DIR.glob("*.png")))
    print(f"  Done! {total} hình -> outputs/report_figures/")
    print("=" * 55)
    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"  {f.name}")