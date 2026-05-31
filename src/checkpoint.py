import os
import torch
import json
import copy
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
from rich.console import Console

console = Console()

class CheckpointManager:
    def __init__(self, output_dir: str, keep_last: int = 3):
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.best_acc = 0.0

    # Lưu checkpoint 
    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer,
        scheduler,
        history: dict,
        val_acc: float,
        scaler=None,
        ema=None,
        extra: dict = None,
    ) -> Path:
        """Lưu toàn bộ training state. Gọi sau mỗi epoch."""

        state = {
            "epoch":       epoch,
            "val_acc":     val_acc,
            "model":       model.state_dict(),
            "optimizer":   optimizer.state_dict(),
            "scheduler":   scheduler.state_dict() if scheduler else None,
            "scaler":      scaler.state_dict() if scaler else None,
            "ema":         ema.shadow.state_dict() if ema else None,
            "history":     history,
            **(extra or {}),
        }

        # Lưu checkpoint định kỳ
        ckpt_path = self.dir / f"checkpoint_ep{epoch:03d}_{val_acc:.4f}.pth"
        torch.save(state, ckpt_path)

        # Lưu best model riêng (không bị xóa)
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            best_path = self.dir / "best_model.pth"
            torch.save(state, best_path)

            # Lưu best model weights-only riêng để dùng cho demo
            weights_path = self.dir / "best_weights.pth"
            torch.save(model.state_dict(), weights_path)

            # EMA weights riêng cho demo (thường tốt hơn)
            if ema is not None:
                ema_path = self.dir / "best_ema_weights.pth"
                torch.save(ema.shadow.state_dict(), ema_path)

            console.print(f"  [green]★ New best! Acc={val_acc:.4f} → saved best_model.pth[/green]")

        # Lưu metadata để dễ đọc
        meta = {
            "epoch": epoch, "val_acc": val_acc,
            "best_acc": self.best_acc,
            "checkpoint": str(ckpt_path.name),
        }
        with open(self.dir / "last_checkpoint.json", "w") as f:
            json.dump(meta, f, indent=2)

        # Xóa checkpoint cũ (giữ N gần nhất + best)
        self._rotate(keep=self.keep_last)

        console.print(f"  [cyan]Checkpoint saved: {ckpt_path.name}[/cyan]")
        return ckpt_path

    # Rotate (xóa checkpoint cũ)
    def _rotate(self, keep: int):
        checkpoints = sorted(
            self.dir.glob("checkpoint_ep*.pth"),
            key=lambda p: p.stat().st_mtime
        )
        # Xóa các checkpoint cũ nhất, chỉ giữ `keep` cái mới nhất
        for old_ckpt in checkpoints[:-keep]:
            old_ckpt.unlink(missing_ok=True)

    # Load checkpoint gần nhất 
    def load_latest(self, device: str = "cpu") -> Optional[Dict[str, Any]]:
        """
        Tìm checkpoint gần nhất và load.
        Trả về dict state hoặc None nếu không có.
        """
        meta_file = self.dir / "last_checkpoint.json"
        if not meta_file.exists():
            return None

        with open(meta_file) as f:
            meta = json.load(f)

        ckpt_name = meta.get("checkpoint")
        ckpt_path = self.dir / ckpt_name if ckpt_name else None

        # Nếu checkpoint file bị xóa, thử best_model.pth
        if not ckpt_path or not ckpt_path.exists():
            ckpt_path = self.dir / "best_model.pth"

        if not ckpt_path.exists():
            console.print(f"  [yellow]No valid checkpoint found in {self.dir}[/yellow]")
            return None

        console.print(f"  [green]Loading checkpoint: {ckpt_path.name}[/green]")
        state = torch.load(ckpt_path, map_location=device)
        self.best_acc = state.get("val_acc", 0.0)
        console.print(f"  [green]Resuming from epoch {state['epoch']} | val_acc={state['val_acc']:.4f}[/green]")
        return state

    # Load best weights for demo/inference 
    @staticmethod
    def load_for_inference(
        output_dir: str,
        model: torch.nn.Module,
        prefer_ema: bool = True,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Load model weights cho inference/demo.
        Ưu tiên EMA weights (thường tốt hơn), fallback sang regular weights.

        Returns dict với thông tin checkpoint.
        """
        base = Path(output_dir)

        # Try EMA weights first
        if prefer_ema:
            ema_path = base / "best_ema_weights.pth"
            if ema_path.exists():
                state_dict = torch.load(ema_path, map_location=device)
                model.load_state_dict(state_dict)
                console.print(f"[green]✓ Loaded EMA weights: {ema_path}[/green]")
                return {"source": "ema", "path": str(ema_path)}

        # Regular best weights
        weights_path = base / "best_weights.pth"
        if weights_path.exists():
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            console.print(f"[green]✓ Loaded weights: {weights_path}[/green]")
            return {"source": "best_weights", "path": str(weights_path)}

        # Full checkpoint
        ckpt_path = base / "best_model.pth"
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state["model"])
            console.print(f"[green]✓ Loaded from full checkpoint: {ckpt_path}[/green]")
            return {"source": "checkpoint", "path": str(ckpt_path), "epoch": state.get("epoch")}

        raise FileNotFoundError(
            f"No model weights found in {output_dir}.\n"
            f"Train first: python src/train.py --model efficientnet_b4 --data data/artifact"
        )

    # Check if can resume
    def can_resume(self) -> bool:
        return (self.dir / "last_checkpoint.json").exists()

    def get_resume_info(self) -> Optional[dict]:
        meta_file = self.dir / "last_checkpoint.json"
        if not meta_file.exists():
            return None
        with open(meta_file) as f:
            return json.load(f)
