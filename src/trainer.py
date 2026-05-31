import time
import copy
import json
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
)
from pathlib import Path
from collections import defaultdict
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.table import Table
from rich.prompt import Confirm
from src.checkpoint import CheckpointManager

console = Console()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# EMA
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9998):
        self.decay  = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.copy_(ema_p * self.decay + m_p.detach() * (1 - self.decay))


# EARLY STOPPING
class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best       = None
        self.counter    = 0
        self.best_epoch = 0
        self.best_state = None

    def __call__(self, metric: float, model: nn.Module, epoch: int) -> bool:
        if self.best is None or metric > self.best + self.min_delta:
            self.best       = metric
            self.counter    = 0
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module):
        if self.best_state:
            model.load_state_dict(self.best_state)


# METRICS
def compute_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(labels, probs))
        ap  = float(average_precision_score(labels, probs))
    except Exception:
        auc, ap = 0.0, 0.0
    return {
        "accuracy":       float(accuracy_score(labels, preds)),
        "f1_score":       float(f1_score(labels, preds, average="binary", zero_division=0)),
        "precision":      float(precision_score(labels, preds, zero_division=0)),
        "recall":         float(recall_score(labels, preds, zero_division=0)),
        "auc_roc":        auc,
        "avg_precision":  ap,
    }


# TRAINER
class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        model_name: str,
        output_dir: str = "outputs",
        lr: float = 3e-5,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        warmup_epochs: int = 5,
        label_smoothing: float = 0.05,
        mixup_cutmix=None,
        use_amp: bool = True,
        use_ema: bool = True,
        ema_decay: float = 0.9998,
        gradient_clip: float = 1.0,
        grad_accum: int = 1,        
        patience: int = 10,
        checkpoint_every: int = 1,  
        keep_checkpoints: int = 3,  
        auto_resume: bool = True,  
    ):
        self.model        = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.model_name   = model_name
        self.epochs       = epochs
        self.grad_accum   = grad_accum
        self.gradient_clip = gradient_clip
        self.mixup_cutmix = mixup_cutmix
        self.checkpoint_every = checkpoint_every

        # AMP
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler  = GradScaler() if self.use_amp else None

        # EMA
        self.use_ema = use_ema
        self.ema     = ModelEMA(model, decay=ema_decay) if use_ema else None

        # Loss
        self.class_weight = torch.tensor([1.0, 1.0]).to(DEVICE)
        self.criterion = nn.CrossEntropyLoss(
            weight=self.class_weight,
            label_smoothing=label_smoothing
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, eps=1e-8
        )

        # Scheduler: warmup + cosine
        if warmup_epochs > 0:
            warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_epochs)
            cosine = CosineAnnealingWarmRestarts(
                self.optimizer, T_0=max(epochs - warmup_epochs, 1), eta_min=1e-7
            )
            self.scheduler = SequentialLR(
                self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
        else:
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer, T_0=epochs, eta_min=1e-7
            )

        # Early stopping
        self.early_stopping = EarlyStopping(patience=patience)

        # Checkpoint manager
        self.ckpt_dir = Path(output_dir) / model_name
        self.ckpt_mgr = CheckpointManager(str(self.ckpt_dir), keep_last=keep_checkpoints)

        # History
        self.history    = defaultdict(list)
        self.start_epoch = 1
        self.auto_resume = auto_resume

    # Resume
    def _try_resume(self) -> bool:
        """Tự động detect và offer resume. Trả về True nếu đã resume."""
        if not self.auto_resume or not self.ckpt_mgr.can_resume():
            return False

        info = self.ckpt_mgr.get_resume_info()
        if info is None:
            return False

        console.print(f"\n[yellow]⚠  Phát hiện checkpoint cũ![/yellow]")
        console.print(f"   Epoch {info['epoch']} | Val Acc: {info['val_acc']:.4f}")
        console.print(f"   Model: {self.model_name}")

        do_resume = Confirm.ask("   Tiếp tục từ checkpoint này?", default=True)
        if not do_resume:
            return False

        state = self.ckpt_mgr.load_latest(device=str(DEVICE))
        if state is None:
            return False

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") and self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") and self.scaler:
            self.scaler.load_state_dict(state["scaler"])
        if state.get("ema") and self.ema:
            self.ema.shadow.load_state_dict(state["ema"])
        if state.get("history"):
            for k, v in state["history"].items():
                self.history[k].extend(v)
        if state.get("best_acc"):
            self.ckpt_mgr.best_acc = state["best_acc"]
            self.early_stopping.best = state["best_acc"]

        self.start_epoch = state["epoch"] + 1
        console.print(f"[green]✓ Resumed! Tiếp tục từ epoch {self.start_epoch}/{self.epochs}[/green]\n")
        return True

    # Single epoch
    def _run_epoch(self, loader, train: bool = True):
        self.model.train() if train else self.model.eval()
        total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []
        n_batches = len(loader)

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch_idx, (images, labels) in enumerate(loader):
                images = images.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                mixed_labels = None
                if train and self.mixup_cutmix is not None:
                    images, mixed_labels = self.mixup_cutmix(images, labels)

                with autocast(enabled=self.use_amp):
                    logits = self.model(images)
                    if mixed_labels is not None:
                        log_probs = F.log_softmax(logits, 1)
                        loss = -(mixed_labels * log_probs * self.class_weight.unsqueeze(0)).sum(1).mean()
                    else:
                        loss = self.criterion(logits, labels)
                    loss = loss / self.grad_accum

                if train:
                    if self.use_amp:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    if (batch_idx + 1) % self.grad_accum == 0 or (batch_idx + 1) == n_batches:
                        if self.use_amp:
                            self.scaler.unscale_(self.optimizer)
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                            self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.ema:
                            self.ema.update(self.model)

                total_loss += loss.item() * self.grad_accum
                probs = torch.softmax(logits.detach(), 1)[:, 1].cpu().numpy()
                preds = logits.detach().argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_probs.extend(probs)
                all_labels.extend(labels.cpu().numpy())

        metrics = compute_metrics(
            np.array(all_labels), np.array(all_preds), np.array(all_probs)
        )
        metrics["loss"] = total_loss / n_batches
        return metrics, np.array(all_probs), np.array(all_labels)

    # Main fit loop
    def fit(self) -> dict:
        console.rule(f"[bold blue]Training: {self.model_name.upper()}")
        console.print(f"Device: [green]{DEVICE}[/green] | "
                      f"AMP: [green]{self.use_amp}[/green] | "
                      f"EMA: [green]{self.use_ema}[/green] | "
                      f"Grad Accum: [green]{self.grad_accum}[/green]")

        # Attempt resume
        self._try_resume()

        if self.start_epoch > self.epochs:
            console.print("[yellow]Training already complete![/yellow]")
            return dict(self.history)

        start_time = time.time()

        for epoch in range(self.start_epoch, self.epochs + 1):
            ep_t = time.time()

            # Train
            train_m, _, _ = self._run_epoch(self.train_loader, train=True)
            self.scheduler.step()

            # Validate with EMA (swap temporarily)
            orig = self.model
            if self.use_ema and self.ema:
                self.model = self.ema.shadow
            val_m, _, _ = self._run_epoch(self.val_loader, train=False)
            if self.use_ema and self.ema:
                self.model = orig

            # Log history
            for k, v in train_m.items():
                self.history[f"train_{k}"].append(v)
            for k, v in val_m.items():
                self.history[f"val_{k}"].append(v)
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])
            self.history["epoch"].append(epoch)

            ep_time = time.time() - ep_t

            # Print progress
            console.print(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"[cyan]T: loss={train_m['loss']:.4f} acc={train_m['accuracy']:.4f}[/cyan] | "
                f"[green]V: loss={val_m['loss']:.4f} acc={val_m['accuracy']:.4f} "
                f"f1={val_m['f1_score']:.4f} auc={val_m['auc_roc']:.4f}[/green] | "
                f"LR={self.history['lr'][-1]:.2e} | {ep_time:.0f}s"
            )

            # Checkpoint sau mỗi epoch 
            if epoch % self.checkpoint_every == 0:
                self.ckpt_mgr.save(
                    epoch     = epoch,
                    model     = self.model,
                    optimizer = self.optimizer,
                    scheduler = self.scheduler,
                    history   = dict(self.history),
                    val_acc   = val_m["accuracy"],
                    scaler    = self.scaler,
                    ema       = self.ema,
                    extra     = {"best_acc": self.ckpt_mgr.best_acc},
                )

            # Early stopping
            if self.early_stopping(val_m["auc_roc"], self.model, epoch):
                console.print(f"[yellow]Early stopping at epoch {epoch}. "
                              f"Best: {self.early_stopping.best:.4f} @ ep{self.early_stopping.best_epoch}[/yellow]")
                break

            # RAM cleanup
            if epoch % 5 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.early_stopping.restore(self.model)
        total_time = time.time() - start_time
        console.print(f"\n[bold green]✓ Training done in {total_time/60:.1f} min | "
                      f"Best val acc: {self.early_stopping.best:.4f}[/bold green]")

        # Save final history
        with open(self.ckpt_dir / "history.json", "w") as f:
            json.dump(dict(self.history), f, indent=2)

        return dict(self.history)

    # Evaluate on test set
    def evaluate(self, test_loader, use_ema=True) -> tuple:
        eval_model = self.ema.shadow if (use_ema and self.ema) else self.model
        orig = self.model
        self.model = eval_model
        metrics, probs, labels = self._run_epoch(test_loader, train=False)
        self.model = orig

        preds = (probs >= 0.5).astype(int)
        metrics["confusion_matrix"] = confusion_matrix(labels, preds).tolist()

        console.rule(f"[bold]Test Results — {self.model_name}")
        t = Table()
        t.add_column("Metric", style="cyan")
        t.add_column("Score", style="green")
        for k, v in metrics.items():
            if k not in ("loss", "confusion_matrix"):
                t.add_row(k, f"{v:.4f}")
        console.print(t)
        console.print(classification_report(labels, preds, target_names=["REAL","FAKE"]))
        console.print(f"CM:\n{confusion_matrix(labels, preds)}")

        with open(self.ckpt_dir / "test_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        return metrics, probs, labels
