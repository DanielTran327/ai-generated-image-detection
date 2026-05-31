import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional, Tuple, List
import random
import gc

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# AUGMENTATION PIPELINES
def get_transforms(split: str = "train", img_size: int = 224, level: str = "medium"):
    """Albumentations pipeline — CPU efficient, không tốn RAM thêm"""

    if split == "train":
        if level == "light":
            return A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
        else:  # medium (default)
            return A.Compose([
                A.Resize(int(img_size * 1.05), int(img_size * 1.05)),
                A.RandomCrop(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=10, p=0.3),
                A.OneOf([
                    A.RandomBrightnessContrast(0.2, 0.2),
                    A.HueSaturationValue(10, 20, 20),
                    A.CLAHE(clip_limit=2.0),
                ], p=0.4),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 5)),
                    A.MedianBlur(blur_limit=3),
                ], p=0.15),
                # JPEG compression simulation — quan trọng cho AI detection!
                A.ImageCompression(quality_lower=75, quality_upper=100, p=0.25),
                A.GaussNoise(var_limit=(5.0, 25.0), p=0.15),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])

def get_tta_transforms(img_size: int = 224):
    """Test-Time Augmentation — 5 variants"""
    base = A.Compose([A.Resize(img_size, img_size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
    return [
        base,
        A.Compose([A.Resize(img_size, img_size), A.HorizontalFlip(p=1), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
        A.Compose([A.Resize(int(img_size*1.1), int(img_size*1.1)), A.CenterCrop(img_size, img_size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
        A.Compose([A.Resize(img_size, img_size), A.RandomBrightnessContrast(0.1, 0.1, p=1), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
        A.Compose([A.Resize(img_size, img_size), A.GaussNoise(var_limit=(5, 10), p=1), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    ]


# DATASET (Lazy Loading — RAM safe)
class AIDetectionDataset(Dataset):
    """
    Lazy-loading dataset — chỉ đọc ảnh khi __getitem__ được gọi.
    KHÔNG cache ảnh vào RAM → an toàn cho 16GB RAM.

    Structure:
        root/real/*.jpg   → label=0
        root/fake/*.jpg   → label=1
    """
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        img_size: int = 224,
        aug_level: str = "medium",
        max_samples: Optional[int] = None,
    ):
        self.transform = transform or get_transforms(split, img_size, aug_level)
        self.img_size  = img_size
        self.split     = split
        self.samples: List[Tuple[str, int]] = []

        real_dir = Path(root) / "real"
        fake_dir = Path(root) / "fake"
        assert real_dir.exists(), f"Not found: {real_dir}"
        assert fake_dir.exists(), f"Not found: {fake_dir}"

        real_files = sorted([f for f in real_dir.rglob("*") if f.suffix.lower() in self.EXTENSIONS])
        fake_files = sorted([f for f in fake_dir.rglob("*") if f.suffix.lower() in self.EXTENSIONS])

        # Balance + optional cap
        rng = random.Random(42)
        rng.shuffle(real_files)
        rng.shuffle(fake_files)
        if max_samples:
            real_files = real_files[:max_samples // 2]
            fake_files = fake_files[:max_samples // 2]

        self.samples = [(str(f), 0) for f in real_files] + [(str(f), 1) for f in fake_files]
        rng.shuffle(self.samples)

        n_real = sum(1 for _, l in self.samples if l == 0)
        n_fake = sum(1 for _, l in self.samples if l == 1)
        print(f"  [{split:5s}] real={n_real:,}  fake={n_fake:,}  total={len(self.samples):,}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        # Đọc ảnh mỗi lần gọi (lazy) — không giữ trong RAM
        try:
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"cv2 failed: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            img = np.array(Image.open(path).convert("RGB"))

        if self.transform:
            img = self.transform(image=img)["image"]

        return img, label

    def get_labels(self) -> List[int]:
        return [l for _, l in self.samples]


# MIXUP / CUTMIX
class MixupCutmix:
    def __init__(self, mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5, num_classes=2):
        self.mixup_alpha   = mixup_alpha
        self.cutmix_alpha  = cutmix_alpha
        self.prob          = prob
        self.num_classes   = num_classes

    def __call__(self, images, labels):
        if random.random() > self.prob:
            return images, F.one_hot(labels, self.num_classes).float()

        labels_oh = F.one_hot(labels, self.num_classes).float()
        use_mixup = random.random() < 0.5

        if use_mixup:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            idx = torch.randperm(images.size(0))
            mixed = lam * images + (1 - lam) * images[idx]
            return mixed, lam * labels_oh + (1 - lam) * labels_oh[idx]
        else:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            idx = torch.randperm(images.size(0))
            B, C, H, W = images.shape
            cut_h = int(H * np.sqrt(1 - lam))
            cut_w = int(W * np.sqrt(1 - lam))
            cx = random.randint(0, W); cy = random.randint(0, H)
            x1 = max(cx - cut_w // 2, 0); x2 = min(cx + cut_w // 2, W)
            y1 = max(cy - cut_h // 2, 0); y2 = min(cy + cut_h // 2, H)
            imgs = images.clone()
            imgs[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
            lam_adj = 1 - (y2-y1)*(x2-x1)/(H*W)
            return imgs, lam_adj * labels_oh + (1 - lam_adj) * labels_oh[idx]


# DATALOADER FACTORY
def create_dataloaders(
    data_root: str,
    img_size: int = 224,
    batch_size: int = 48,
    num_workers: int = 4,      
    aug_level: str = "medium",
    max_samples: Optional[int] = None,
    pin_memory: bool = True,
):
    """
    Tạo train/val/test DataLoaders tối ưu cho 16GB RAM.

    RAM estimate per worker: ~400-600MB
    4 workers × 500MB = ~2GB RAM for data loading
    + PyTorch overhead ~2GB
    + Model ~1-2GB
    + GPU VRAM pinned ~1GB
    Total system RAM usage: ~6-8GB → safe cho 16GB
    """
    print(f"\n[DataLoader] img_size={img_size} | batch={batch_size} | workers={num_workers}")
    loaders = {}

    for split in ["train", "val", "test"]:
        split_dir = Path(data_root) / split
        if not split_dir.exists() and split == "val":
            alt = Path(data_root) / "valid"
            if alt.exists():
                split_dir = alt
                print(f"  [INFO] Dung 'valid' thay vi 'val'")
        if not split_dir.exists():
            print(f"  [SKIP] {split_dir} not found")
            loaders[split] = None
            continue

        ds = AIDetectionDataset(
            root=str(split_dir),
            split=split,
            img_size=img_size,
            aug_level=aug_level if split == "train" else "light",
            max_samples=max_samples,
        )

        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            drop_last=(split == "train"),
            persistent_workers=(num_workers > 0),
            prefetch_factor=2 if num_workers > 0 else None,
        )

    return loaders.get("train"), loaders.get("val"), loaders.get("test")
