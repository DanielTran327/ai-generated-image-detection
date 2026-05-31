import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader

# Config
MODEL_NAME  = "convnext_base"       
DATA_ROOT   = "data/artifact"
OUTPUT_DIR  = Path("outputs/report_figures")
OUTPUT_JSON = Path("outputs/calibration_results.json")
BATCH_SIZE  = 8
NUM_WORKERS = 0
IMG_SIZE    = 224
N_BINS      = 10                     
THRESH_LOW  = 0.45  # ngưỡng dưới → REAL
THRESH_HIGH = 0.65  # ngưỡng trên → FAKE

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load model + test set
def load_model_and_data():
    from src.models  import get_model
    from src.dataset import create_dataloaders

    print(f"Loading model: {MODEL_NAME}")
    model = get_model(MODEL_NAME, num_classes=2, pretrained=False)

    # Load best checkpoint
    ckpt_path = Path("outputs") / MODEL_NAME / "best_model.pth"
    if not ckpt_path.exists():
        # fallback: tìm checkpoint mới nhất
        ckpts = sorted(Path("outputs/" + MODEL_NAME).glob("checkpoint_ep*.pth"))
        if not ckpts:
            raise FileNotFoundError(f"Không tìm thấy checkpoint tại outputs/{MODEL_NAME}/")
        ckpt_path = ckpts[-1]

    state = torch.load(ckpt_path, map_location=DEVICE)
    # Handle cả EMA và non-EMA checkpoint
    if "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)

    model = model.to(DEVICE).eval()
    print(f"Loaded: {ckpt_path}")

    _, _, test_loader = create_dataloaders(
        data_root   = DATA_ROOT,
        img_size    = IMG_SIZE,
        batch_size  = BATCH_SIZE,
        num_workers = NUM_WORKERS,
    )
    return model, test_loader


# Inference → probabilities 
def get_probabilities(model, loader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs  = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)


# ECE
def compute_ece(probs, labels, n_bins=10):
    """Expected Calibration Error"""
    bins      = np.linspace(0, 1, n_bins + 1)
    ece       = 0.0
    n         = len(probs)
    bin_data  = []   

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask   = (probs >= lo) & (probs < hi) if i < n_bins - 1 else (probs >= lo) & (probs <= hi)
        if mask.sum() == 0:
            bin_data.append((lo + (hi - lo) / 2, None, 0))
            continue
        avg_conf = probs[mask].mean()
        avg_acc  = labels[mask].mean()
        count    = mask.sum()
        ece     += (count / n) * abs(avg_conf - avg_acc)
        bin_data.append((avg_conf, avg_acc, count))

    return float(ece), bins, bin_data


# Reliability Diagram
def plot_reliability_diagram(probs, labels, ece, bins, bin_data, thresh_low, thresh_high):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        f"Confidence Calibration — ConvNeXt-Base\n"
        f"ECE = {ece:.4f} ({ece*100:.2f}%)",
        fontweight="bold", fontsize=13
    )

    # Panel (a): Reliability Diagram
    ax = axes[0]
    confs, accs, counts = [], [], []
    for avg_conf, avg_acc, count in bin_data:
        if avg_acc is not None:
            confs.append(avg_conf)
            accs.append(avg_acc)
            counts.append(count)

    confs  = np.array(confs)
    accs   = np.array(accs)
    counts = np.array(counts)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Hiệu chỉnh hoàn hảo", alpha=0.6)

    # Gap (over/under confidence)
    ax.bar(confs, accs, width=1/len(bins), alpha=0.35,
           color="#3498DB", label="Accuracy thực tế", align="center")
    ax.bar(confs, confs, width=1/len(bins), alpha=0.2,
           color="#E74C3C", label="Confidence trung bình", align="center")

    # ECE annotation
    ax.text(0.05, 0.92, f"ECE = {ece*100:.2f}%",
            transform=ax.transAxes, fontsize=12,
            fontweight="bold", color="#C0392B",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#C0392B"))

    ax.set_xlabel("Confidence (P(AI))", fontsize=12)
    ax.set_ylabel("Accuracy thực tế", fontsize=12)
    ax.set_title("(a) Reliability Diagram", fontweight="bold", fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel (b): Phân tích ngưỡng 0.45/0.65 
    ax = axes[1]

    # Histogram xác suất
    ax.hist(probs[labels == 0], bins=40, alpha=0.55,
            color="#3498DB", label="REAL (ground truth)", density=True)
    ax.hist(probs[labels == 1], bins=40, alpha=0.55,
            color="#E74C3C", label="FAKE (ground truth)", density=True)

    # Ngưỡng
    ax.axvline(thresh_low,  color="#27AE60", ls="--", lw=2,
               label=f"Ngưỡng REAL ≤ {thresh_low}")
    ax.axvline(thresh_high, color="#E67E22", ls="--", lw=2,
               label=f"Ngưỡng FAKE ≥ {thresh_high}")

    # Vùng KHÔNG XÁC ĐỊNH
    ax.axvspan(thresh_low, thresh_high, alpha=0.08,
               color="gray", label=f"Vùng không xác định ({thresh_low}–{thresh_high})")

    # Tỷ lệ 3 vùng
    n_real_pred    = (probs <= thresh_low).sum()
    n_fake_pred    = (probs >= thresh_high).sum()
    n_uncertain    = ((probs > thresh_low) & (probs < thresh_high)).sum()
    pct_uncertain  = n_uncertain / len(probs) * 100

    ax.text(0.5, 0.88,
            f"Không xác định: {pct_uncertain:.1f}%\n"
            f"({n_uncertain}/{len(probs)} ảnh test)",
            transform=ax.transAxes, ha="center", fontsize=10,
            fontweight="bold", color="gray",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="gray", alpha=0.8))

    ax.set_xlabel("P(AI Generated)", fontsize=12)
    ax.set_ylabel("Mật độ xác suất", fontsize=12)
    ax.set_title(f"(b) Phân tích ngưỡng calibration\n"
                 f"REAL ≤ {thresh_low} | FAKE ≥ {thresh_high}",
                 fontweight="bold", fontsize=11)
    ax.legend(fontsize=9, loc="upper center")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 1)

    fig.tight_layout()
    out = OUTPUT_DIR / "reliability_diagram.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] reliability_diagram.png")
    return pct_uncertain, n_uncertain, n_real_pred, n_fake_pred


# Main
def main():
    print("=" * 55)
    print("  Calibration Analysis — ConvNeXt-Base")
    print("=" * 55)

    model, test_loader = load_model_and_data()

    print("Running inference on test set...")
    probs, labels = get_probabilities(model, test_loader)
    print(f"Test set: {len(probs)} ảnh | REAL: {(labels==0).sum()} | FAKE: {(labels==1).sum()}")

    # ECE
    ece, bins, bin_data = compute_ece(probs, labels, n_bins=N_BINS)
    print(f"\nECE = {ece:.4f} ({ece*100:.2f}%)")
    if ece < 0.05:
        print("→ Calibration TỐT (ECE < 5%)")
    elif ece < 0.10:
        print("→ Calibration CHẤP NHẬN ĐƯỢC (5% ≤ ECE < 10%)")
    else:
        print("→ Calibration KÉM (ECE ≥ 10%)")

    # Plot
    pct_unc, n_unc, n_real, n_fake = plot_reliability_diagram(
        probs, labels, ece, bins, bin_data, THRESH_LOW, THRESH_HIGH
    )

    # Tính accuracy trong từng vùng
    mask_real = probs <= THRESH_LOW
    mask_fake = probs >= THRESH_HIGH
    mask_unc  = (probs > THRESH_LOW) & (probs < THRESH_HIGH)

    acc_real = (labels[mask_real] == 0).mean() if mask_real.sum() > 0 else 0
    acc_fake = (labels[mask_fake] == 1).mean() if mask_fake.sum() > 0 else 0
    acc_unc  = accuracy_in_uncertain(probs, labels, THRESH_LOW, THRESH_HIGH)

    print(f"\nPhân tích ngưỡng [{THRESH_LOW} / {THRESH_HIGH}]:")
    print(f"  REAL zone   (P ≤ {THRESH_LOW}): {n_real:,} ảnh | acc = {acc_real:.1%}")
    print(f"  FAKE zone   (P ≥ {THRESH_HIGH}): {n_fake:,} ảnh | acc = {acc_fake:.1%}")
    print(f"  Uncertain   ({THRESH_LOW}<P<{THRESH_HIGH}): {n_unc:,} ảnh ({pct_unc:.1f}%)")

    # Save JSON
    results = {
        "model":           MODEL_NAME,
        "test_set_size":   int(len(probs)),
        "ece":             round(ece, 6),
        "ece_percent":     round(ece * 100, 2),
        "n_bins":          N_BINS,
        "threshold_low":   THRESH_LOW,
        "threshold_high":  THRESH_HIGH,
        "n_real_pred":     int(n_real),
        "n_fake_pred":     int(n_fake),
        "n_uncertain":     int(n_unc),
        "pct_uncertain":   round(pct_unc, 2),
        "acc_real_zone":   round(float(acc_real), 4),
        "acc_fake_zone":   round(float(acc_fake), 4),
        "calibration_note": (
            "Ngưỡng 0.45 và 0.65 được chọn thủ công dựa trên quan sát "
            "phân phối xác suất trên validation set, nhằm giảm thiểu "
            "false positive ở vùng không chắc chắn."
        ),
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] calibration_results.json")
    print("=" * 55)
    print(f"  ECE = {ece*100:.2f}%")
    print(f"  Uncertain = {pct_unc:.1f}% trên test set thực tế")
    print("=" * 55)


def accuracy_in_uncertain(probs, labels, lo, hi):
    mask = (probs > lo) & (probs < hi)
    if mask.sum() == 0:
        return 0.0
    # Trong vùng uncertain, đánh giá bằng ngưỡng 0.5
    preds = (probs[mask] >= 0.5).astype(int)
    return (preds == labels[mask]).mean()


from sklearn.metrics import accuracy_score

if __name__ == "__main__":
    main()
