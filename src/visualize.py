import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from pathlib import Path

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 180, "savefig.bbox": "tight",
})

COLORS = {
    "baseline_cnn": "#E74C3C", "resnet50": "#3498DB",
    "efficientnet_b4": "#2ECC71", "convnext_base": "#F39C12",
    "freq_attention_net": "#9B59B6",
}
LABELS = {
    "baseline_cnn": "Baseline CNN", "resnet50": "ResNet-50",
    "efficientnet_b4": "EfficientNet-B4",
    "convnext_base": "ConvNeXt-Base", "freq_attention_net": "Freq-Attention Net",
}


def plot_training_curves(history: dict, save_path: str):
    pairs = [
        ("train_loss", "val_loss", "Loss", "Cross-Entropy Loss"),
        ("train_accuracy", "val_accuracy", "Accuracy", "Accuracy"),
        ("train_f1_score", "val_f1_score", "F1-Score", "F1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (tk, vk, title, ylabel) in zip(axes, pairs):
        if tk not in history: continue
        ep = range(1, len(history[tk]) + 1)
        ax.plot(ep, history[tk], "--", color="#2196F3", alpha=0.7, lw=1.8, label="Train")
        ax.plot(ep, history[vk], "-", color="#E91E63", lw=2.5, label="Validation")
        ax.set_title(title, fontweight="bold", fontsize=13)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, alpha=0.3)
        if "acc" in vk or "f1" in vk:
            best = int(np.argmax(history[vk])) + 1
            ax.axvline(best, color="red", ls=":", alpha=0.5)
    plt.suptitle("Training Dynamics", fontsize=15, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path); plt.close()
    print(f"[✓] Training curves → {save_path}")

def plot_confusion_matrix(labels, probs, save_path: str, threshold=0.5):
    preds = (np.array(probs) >= threshold).astype(int)
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=False, cmap="Blues", ax=ax,
                xticklabels=["REAL","FAKE"], yticklabels=["REAL","FAKE"], linewidths=0.5)
    for i in range(2):
        for j in range(2):
            ax.text(j+.5, i+.4, f"{cm_norm[i,j]:.1%}", ha="center", va="center",
                    fontsize=16, fontweight="bold", color="white" if cm_norm[i,j]>.5 else "black")
            ax.text(j+.5, i+.65, f"n={cm[i,j]:,}", ha="center", va="center",
                    fontsize=10, color="gray")
    ax.set_title(f"Confusion Matrix | Acc={cm.diagonal().sum()/cm.sum():.4f}",
                 fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path); plt.close()
    print(f"[✓] Confusion matrix → {save_path}")

def plot_roc_curve(labels, probs, model_name: str, save_path: str):
    fpr, tpr, thresh = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    color = COLORS.get(model_name, "#2ECC71")
    label = LABELS.get(model_name, model_name)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(fpr, tpr, color=color, lw=3, label=f"{label}\nAUC={roc_auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.1, color=color)
    ax.plot([0,1],[0,1],"k--", lw=1.5, label="Random (AUC=0.50)")
    j = tpr - fpr; bi = np.argmax(j)
    ax.scatter(fpr[bi], tpr[bi], s=120, color="red", zorder=5,
               label=f"Best threshold={thresh[bi]:.3f}")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path); plt.close()
    print(f"[✓] ROC curve → {save_path}")
