import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class BaselineCNN(nn.Module):
    """Simple baseline CNN — ~2.5M params"""
    def __init__(self, num_classes=2, dropout=0.5):
        super().__init__()
        def block(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.GELU(),
                nn.Conv2d(oc, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.GELU(),
                nn.MaxPool2d(2), nn.Dropout2d(0.1),
            )
        self.features = nn.Sequential(block(3,64), block(64,128), block(128,256), block(256,512))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.head(self.features(x))

class ResNet50Detector(nn.Module):
    """ResNet-50 Transfer Learning — 24.6M params"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super().__init__()
        self.backbone = timm.create_model("resnet50", pretrained=pretrained,
                                           num_classes=0, global_pool="avg")
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2048, 512),
            nn.GELU(), nn.Dropout(dropout*0.6), nn.Linear(512, num_classes)
        )
    def forward(self, x): return self.classifier(self.backbone(x))

class EfficientNetB4Detector(nn.Module):
    """EfficientNet-B4 — 19.3M params, native 380x380"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=pretrained,
            num_classes=0, global_pool="avg", drop_rate=dropout
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(1792, 512),
            nn.SiLU(), nn.Dropout(dropout*0.5), nn.Linear(512, num_classes)
        )
    def forward(self, x): return self.classifier(self.backbone(x))
    def get_cam_layer(self): return self.backbone.conv_head

class ConvNeXtBaseDetector(nn.Module):
    """ConvNeXt-Base — 88.6M params"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model("convnext_base", pretrained=pretrained,
                                           num_classes=0, global_pool="avg", drop_path_rate=0.2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(1024), nn.Dropout(dropout),
            nn.Linear(1024, 256), nn.GELU(), nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.classifier(self.backbone(x))

class ChannelAttn(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c//r, False), nn.ReLU(), nn.Linear(c//r, c, False))
        self.sig = nn.Sigmoid()
    def forward(self, x):
        B,C,_,_ = x.shape
        a = self.fc(x.mean([-2,-1])) + self.fc(x.amax([-2,-1]))
        return self.sig(a).view(B,C,1,1) * x

class SpatialAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(1,True), x.amax(1,True)],1))) * x

class ConvBlock(nn.Module):
    def __init__(self, ic, oc, attn=False, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(oc), nn.GELU(),
            nn.Conv2d(oc, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.GELU(),
        )
        self.attn = nn.Sequential(ChannelAttn(oc), SpatialAttn()) if attn else nn.Identity()
        self.pool = nn.MaxPool2d(2)
    def forward(self, x): return self.pool(self.attn(self.conv(x)))

class FreqAttentionNet(nn.Module):
    """
    Frequency-Aware Dual-Attention Net — spatial + FFT domain

    mode:
        'full'         — spatial + frequency branch (default)
        'spatial_only' — chi spatial branch
        'freq_only'    — chi frequency branch

    ratio (chi ap dung khi mode='full'):
        '2:1' — spatial 8192 + freq 4096 (default)
        '1:1' — spatial 6144 + freq 6144
        '1:2' — spatial 4096 + freq 8192

    Lenh train ratio ablation:
        python -m src.train --model freq_attention_net --freq-mode full --freq-ratio 2:1
        python -m src.train --model freq_attention_net --freq-mode full --freq-ratio 1:1
        python -m src.train --model freq_attention_net --freq-mode full --freq-ratio 1:2
    """
    SPATIAL_RAW = 512 * 16   # 8192
    FREQ_RAW    = 256 * 16   # 4096

    RATIO_MAP = {
        '2:1': (8192, 4096),
        '1:1': (6144, 6144),
        '1:2': (4096, 8192),
    }

    def __init__(self, num_classes=2, dropout=0.5, mode='full', ratio='2:1'):
        assert mode in ('full', 'spatial_only', 'freq_only'), \
            f"mode phai la 'full' | 'spatial_only' | 'freq_only', nhan: {mode}"
        assert ratio in self.RATIO_MAP, \
            f"ratio phai la '2:1' | '1:1' | '1:2', nhan: {ratio}"
        super().__init__()
        self.mode  = mode
        self.ratio = ratio

        spatial_dim, freq_dim = self.RATIO_MAP[ratio]
        self.spatial_dim = spatial_dim
        self.freq_dim    = freq_dim

        # Spatial branch
        self.spatial = nn.Sequential(
            ConvBlock(3, 64),
            ConvBlock(64, 128, attn=True),
            ConvBlock(128, 256, attn=True),
            ConvBlock(256, 512),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        # Projection de dieu chinh dim theo ratio
        self.spatial_proj = (
            nn.Linear(self.SPATIAL_RAW, spatial_dim)
            if spatial_dim != self.SPATIAL_RAW else nn.Identity()
        )

        # Frequency branch
        self.freq_pre = nn.Sequential(
            nn.Conv2d(3, 32, 1), nn.BatchNorm2d(32), nn.GELU()
        )
        self.freq = nn.Sequential(
            ConvBlock(32, 64),
            ConvBlock(64, 128, attn=True),
            ConvBlock(128, 256),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.freq_proj = (
            nn.Linear(self.FREQ_RAW, freq_dim)
            if freq_dim != self.FREQ_RAW else nn.Identity()
        )

        # Classifier
        if mode == 'full':
            clf_in = spatial_dim + freq_dim
        elif mode == 'spatial_only':
            clf_in = spatial_dim
        else:
            clf_in = freq_dim

        self.clf = nn.Sequential(
            nn.Linear(clf_in, 1024), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256), nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes)
        )

    def _fft(self, x):
        B, C, H, W = x.shape
        maps = []
        for c in range(C):
            f = torch.fft.rfft2(x[:, c], norm="ortho")
            m = torch.log(f.abs() + 1e-8)
            m = F.interpolate(m.unsqueeze(1), (H, W),
                              mode="bilinear", align_corners=False).squeeze(1)
            maps.append(m)
        return torch.stack(maps, 1)

    def forward(self, x):
        if self.mode == 'spatial_only':
            s = self.spatial_proj(self.spatial(x).flatten(1))
            return self.clf(s)

        elif self.mode == 'freq_only':
            f = self.freq_proj(self.freq(self.freq_pre(self._fft(x))).flatten(1))
            return self.clf(f)

        else:  # full
            s = self.spatial_proj(self.spatial(x).flatten(1))
            f = self.freq_proj(self.freq(self.freq_pre(self._fft(x))).flatten(1))
            return self.clf(torch.cat([s, f], dim=1))


# Factory
MODEL_REGISTRY = {
    "baseline_cnn":       BaselineCNN,
    "resnet50":           ResNet50Detector,
    "efficientnet_b4":    EfficientNetB4Detector,
    "convnext_base":      ConvNeXtBaseDetector,
    "freq_attention_net": FreqAttentionNet,
}

def get_model(name: str, num_classes=2, pretrained=True,
              freq_mode='full', freq_ratio='2:1') -> nn.Module:
    assert name in MODEL_REGISTRY, f"Unknown: {name}. Options: {list(MODEL_REGISTRY)}"
    no_pretrain = {"baseline_cnn", "freq_attention_net"}
    if name == "freq_attention_net":
        return FreqAttentionNet(num_classes=num_classes,
                                mode=freq_mode, ratio=freq_ratio)
    if name in no_pretrain:
        return MODEL_REGISTRY[name](num_classes=num_classes)
    return MODEL_REGISTRY[name](num_classes=num_classes, pretrained=pretrained)

def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable