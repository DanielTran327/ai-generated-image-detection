import argparse
import json
import random
import gc
import numpy as np
import torch
from pathlib import Path
from rich.console import Console

console = Console()

MODEL_CONFIGS = {
    "baseline_cnn": {
        "lr": 1e-3, "weight_decay": 1e-4,
        "epochs": 30, "batch_size": 32, "img_size": 224,
        "warmup_epochs": 3, "patience": 10,
        "amp": True, "ema": False, "mixup": False,
        "pretrained": False, "grad_accum": 1,
    },
    "resnet50": {
        "lr": 1e-5, "weight_decay": 5e-4,
        "epochs": 35, "batch_size": 16, "img_size": 224,
        "warmup_epochs": 5, "patience": 15,
        "amp": True, "ema": False, "mixup": False,
        "pretrained": True, "grad_accum": 2,
    },
    "efficientnet_b4": {
        "lr": 3e-5, "weight_decay": 5e-4,
        "epochs": 40, "batch_size": 16, "img_size": 224,
        "warmup_epochs": 5, "patience": 20,
        "amp": True, "ema": True, "mixup": True,
        "pretrained": True, "grad_accum": 3,
    },
    "convnext_base": {
        "lr": 2e-5, "weight_decay": 0.05,
        "epochs": 35, "batch_size": 8, "img_size": 224,
        "warmup_epochs": 5, "patience": 12,
        "amp": True, "ema": True, "mixup": False,
        "pretrained": True, "grad_accum": 6,
    },
    "freq_attention_net": {
        "lr": 5e-4, "weight_decay": 1e-4,
        "epochs": 30, "batch_size": 16, "img_size": 224,
        "warmup_epochs": 3, "patience": 10,
        "amp": True, "ema": False, "mixup": False,
        "pretrained": False, "grad_accum": 3,
    },
}


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def print_ram_warning(model_name, cfg, freq_mode=None, freq_ratio=None):
    eff_batch = cfg["batch_size"] * cfg["grad_accum"]
    console.print(f"\n[bold cyan]Thong so RAM cho {model_name}:[/bold cyan]")
    if model_name == "freq_attention_net":
        if freq_mode:
            console.print(f"  Ablation mode:   [yellow]{freq_mode}[/yellow]")
        if freq_ratio:
            console.print(f"  Ratio:           [yellow]{freq_ratio}[/yellow]")
    console.print(f"  Batch size:      {cfg['batch_size']} (effective: {eff_batch})")
    console.print(f"  Gradient accum:  {cfg['grad_accum']}")
    console.print(f"  Image size:      {cfg['img_size']}x{cfg['img_size']}")
    console.print(f"  AMP FP16:        {cfg['amp']}")
    console.print()

def main():
    parser = argparse.ArgumentParser(description="Train AI Image Detector")
    parser.add_argument("--model", type=str, default="efficientnet_b4",
                        choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--data", type=str, default="data/artifact")
    parser.add_argument("--output", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true", default=False)
    parser.add_argument("--no-mixup", action="store_true", default=False,
                        help="Tắt MixUp dù config mặc định bật (dùng để kiểm chứng)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--freq-mode", type=str, default="full",
        choices=["full", "spatial_only", "freq_only"],
        help="Ablation mode: full | spatial_only | freq_only",
    )
    parser.add_argument(
        "--freq-ratio", type=str, default="2:1",
        choices=["2:1", "1:1", "1:2"],
        help="Ratio spatial:freq cho FreqAttentionNet: 2:1 (default) | 1:1 | 1:2",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    # Output folder
    model_output_name = args.model
    if args.model == "freq_attention_net":
        if args.freq_mode != "full":
            model_output_name = f"{args.model}_{args.freq_mode}"
        elif args.freq_ratio != "2:1":
            ratio_tag = args.freq_ratio.replace(":", "_")
            model_output_name = f"{args.model}_ratio{ratio_tag}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold blue]  AI-Generated Image Detection -- Trainer[/bold blue]")
    console.print(f"[bold]{'='*60}[/bold]")
    console.print(f"  Model:  [green]{args.model}[/green]"
                  + (f" [mode={args.freq_mode}, ratio={args.freq_ratio}]"
                     if args.model == "freq_attention_net" else ""))
    console.print(f"  Device: [green]{device}[/green]"
                  + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    console.print(f"  Data:   [green]{args.data}[/green]")
    console.print(f"  Output: [green]{args.output}/{model_output_name}[/green]")

    cfg = MODEL_CONFIGS[args.model].copy()
    if args.epochs:     cfg["epochs"]     = args.epochs
    if args.batch_size: cfg["batch_size"] = args.batch_size

    print_ram_warning(args.model, cfg, args.freq_mode, args.freq_ratio)

    from src.dataset   import create_dataloaders, MixupCutmix
    from src.models    import get_model, count_params
    from src.trainer   import Trainer
    from src.visualize import plot_training_curves, plot_confusion_matrix, plot_roc_curve

    console.rule("Loading Dataset")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_root   = args.data,
        img_size    = cfg["img_size"],
        batch_size  = cfg["batch_size"],
        num_workers = args.num_workers,
        max_samples = args.max_samples,
    )

    console.rule("Building Model")
    model = get_model(
        args.model,
        num_classes  = 2,
        pretrained   = cfg["pretrained"],
        freq_mode    = args.freq_mode,
        freq_ratio   = args.freq_ratio,
    )
    total, trainable = count_params(model)
    console.print(f"  Total params:     [cyan]{total:,}[/cyan] ({total*4/1e6:.0f} MB FP32)")
    console.print(f"  Trainable params: [cyan]{trainable:,}[/cyan]")

    if args.no_mixup:
        cfg["mixup"] = False
        if model_output_name == args.model:
            model_output_name = f"{args.model}_nomixup"
    mixup_cutmix = MixupCutmix(0.2, 1.0, 0.5) if cfg["mixup"] else None

    trainer = Trainer(
        model         = model,
        train_loader  = train_loader,
        val_loader    = val_loader,
        model_name    = model_output_name,
        output_dir    = args.output,
        lr            = cfg["lr"],
        weight_decay  = cfg["weight_decay"],
        epochs        = cfg["epochs"],
        warmup_epochs = cfg["warmup_epochs"],
        use_amp       = cfg["amp"],
        use_ema       = cfg["ema"],
        mixup_cutmix  = mixup_cutmix,
        patience      = cfg["patience"],
        grad_accum    = cfg["grad_accum"],
        checkpoint_every = 1,
        keep_checkpoints = 3,
        auto_resume   = not args.no_resume,
    )

    history = trainer.fit()

    if test_loader:
        console.rule("Final Test Evaluation")
        metrics, probs, labels = trainer.evaluate(test_loader, use_ema=cfg["ema"])
        out_dir = Path(args.output) / model_output_name
        plot_training_curves(history, str(out_dir / "training_curves.png"))
        plot_confusion_matrix(labels, probs, str(out_dir / "confusion_matrix.png"))
        plot_roc_curve(labels, probs, args.model, str(out_dir / "roc_curve.png"))
    else:
        console.print("[yellow]No test set found.[/yellow]")

    console.print(f"\n[bold green]Done! Model saved to: outputs/{model_output_name}/[/bold green]")
    console.print(f"[bold green]Chay demo: python demo/app.py[/bold green]")

if __name__ == "__main__":
    main()