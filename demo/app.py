import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import numpy as np
import torch
import cv2
import gradio as gr
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from rich.console import Console

console = Console()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# GradCAM (optional)
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    GRADCAM_OK = True
except ImportError:
    GRADCAM_OK = False
    console.print("[yellow]grad-cam not installed. Run: pip install grad-cam[/yellow]")

MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)

# Confidence thresholds
THRESHOLD_FAKE = 0.65   # >= 0.65 → FAKE
THRESHOLD_REAL = 0.45   # <= 0.45 → REAL
# 0.45 < prob_fake < 0.65 → KHÔNG XÁC ĐỊNH

# AUTO-DISCOVER available trained models
def discover_models(outputs_dir: str = "outputs") -> dict:
    found = {}
    outputs = Path(outputs_dir)
    if not outputs.exists():
        return found

    for model_dir in outputs.iterdir():
        if not model_dir.is_dir():
            continue

        weights_options = [
            model_dir / "best_ema_weights.pth",
            model_dir / "best_weights.pth",
        ]
        weights_path = next((p for p in weights_options if p.exists()), None)
        if weights_path is None:
            continue

        info = {"path": str(weights_path), "name": model_dir.name}
        meta_file = model_dir / "last_checkpoint.json"
        if meta_file.exists():
            with open(meta_file) as f:
                meta = json.load(f)
            info.update(meta)

        metrics_file = model_dir / "test_metrics.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                metrics = json.load(f)
            info["test_accuracy"] = metrics.get("accuracy", 0)
            info["test_auc"]      = metrics.get("auc_roc", 0)

        found[model_dir.name] = info

    return found


# MODEL LOADER
class InferenceModel:
    def __init__(self, model_name: str, weights_path: str, img_size: int = 224):
        from src.models import get_model

        self.model_name = model_name
        self.img_size   = img_size
        self.device     = DEVICE

        self.model = get_model(model_name, num_classes=2, pretrained=False)
        self.model.to(DEVICE)

        state_dict = torch.load(weights_path, map_location=DEVICE)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        self.model.load_state_dict(state_dict)
        self.model.eval()

        console.print(f"[green]✓ Model loaded: {model_name} from {weights_path}[/green]")
        console.print(f"  Device: {DEVICE}")
        console.print(f"  Image size: {img_size}×{img_size}")

        self.transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])

        self.cam = None
        if GRADCAM_OK:
            target_layer = self._get_cam_layer()
            if target_layer:
                try:
                    self.cam = GradCAM(model=self.model, target_layers=[target_layer])
                    console.print(f"  GradCAM: [green]enabled[/green]")
                except Exception as e:
                    console.print(f"  GradCAM: [yellow]disabled ({e})[/yellow]")

    def _get_cam_layer(self):
        try:
            if hasattr(self.model, "backbone"):
                b = self.model.backbone
                if hasattr(b, "conv_head"):   return b.conv_head
                if hasattr(b, "layer4"):      return b.layer4[-1]
                if hasattr(b, "stages"):      return b.stages[-1].blocks[-1]
            if hasattr(self.model, "spatial"):  return self.model.spatial[-2].conv[-1]
            if hasattr(self.model, "features"): return self.model.features[-2]
        except Exception:
            pass
        return None

    @torch.no_grad()
    def predict(self, image_np: np.ndarray) -> dict:
        aug = self.transform(image=image_np)
        tensor = aug["image"].unsqueeze(0).to(DEVICE)

        from torch.cuda.amp import autocast
        with autocast(enabled=torch.cuda.is_available()):
            logits = self.model(tensor)

        probs = torch.softmax(logits, 1)[0].cpu().numpy()
        prob_fake = float(probs[1])
        prob_real = float(probs[0])

        # Confidence calibration
        if prob_fake >= THRESHOLD_FAKE:
            pred_idx = 1       # FAKE
        elif prob_fake <= THRESHOLD_REAL:
            pred_idx = 0       # REAL
        else:
            pred_idx = -1      # KHÔNG XÁC ĐỊNH

        if pred_idx == 1:
            confidence = prob_fake
        elif pred_idx == 0:
            confidence = prob_real
        else:
            confidence = max(prob_fake, prob_real)

        return {
            "label":        "🤖 AI-GENERATED" if pred_idx == 1 else ("📷 REAL PHOTO" if pred_idx == 0 else "⚠️ KHÔNG XÁC ĐỊNH"),
            "is_fake":      pred_idx == 1,
            "is_uncertain": pred_idx == -1,
            "prob_real":    prob_real,
            "prob_fake":    prob_fake,
            "confidence":   confidence,
            "pred_idx":     pred_idx,
        }

    def get_gradcam(self, image_np: np.ndarray) -> np.ndarray:
        if not GRADCAM_OK or self.cam is None:
            return cv2.resize(image_np, (self.img_size, self.img_size))

        aug = self.transform(image=image_np)
        tensor = aug["image"].unsqueeze(0).to(DEVICE)

        try:
            grayscale_cam = self.cam(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(1)]
            )[0]
            img_resized = cv2.resize(image_np, (self.img_size, self.img_size))
            img_float = img_resized.astype(np.float32) / 255.0
            visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
            return visualization
        except Exception:
            return cv2.resize(image_np, (self.img_size, self.img_size))


# GRADIO APP BUILDER
def build_app(inference_model: InferenceModel, model_info: dict) -> gr.Blocks:
    model_name = inference_model.model_name
    val_acc    = model_info.get("val_acc", model_info.get("test_accuracy", 0))
    epoch      = model_info.get("epoch", "?")
    test_acc   = model_info.get("test_accuracy", 0)
    test_auc   = model_info.get("test_auc", 0)

    model_display_names = {
        "baseline_cnn":       "Baseline CNN",
        "resnet50":           "ResNet-50",
        "efficientnet_b4":    "EfficientNet-B4",
        "convnext_base":      "ConvNeXt-Base ⭐",
        "freq_attention_net": "Frequency-Attention Net",
    }
    display_name = model_display_names.get(model_name, model_name)

    def process_image(image):
        if image is None:
            return None, "❌ Chưa có ảnh", 0.0, 0.0, ""

        if isinstance(image, Image.Image):
            image_np = np.array(image.convert("RGB"))
        else:
            image_np = image.astype(np.uint8)

        t_start = time.time()
        result  = inference_model.predict(image_np)
        gradcam = inference_model.get_gradcam(image_np)
        t_total = (time.time() - t_start) * 1000

        # Format result text 
        if result["pred_idx"] == -1:
            result_text = (
                f"⚠️ KẾT LUẬN: KHÔNG XÁC ĐỊNH RÕ\n\n"
                f"Model không đủ tự tin để phán đoán ảnh này.\n"
                f"Xác suất hai class quá gần nhau.\n\n"
                f"📊 Xác suất:\n"
                f"   • Real Photo:   {result['prob_real']:.4f} ({result['prob_real']:.1%})\n"
                f"   • AI Generated: {result['prob_fake']:.4f} ({result['prob_fake']:.1%})\n\n"
                f"💡 Gợi ý: Thử ảnh có độ phân giải cao hơn hoặc\n"
                f"   kiểm tra bằng mắt thường các dấu hiệu AI.\n\n"
                f"⏱  Thời gian xử lý: {t_total:.0f}ms"
            )
            verdict = "⚠️ KHÔNG XÁC ĐỊNH"

        elif result["is_fake"]:
            result_text = (
                f"🤖 KẾT LUẬN: ẢNH DO AI TẠO RA\n\n"
                f"⚠️  Độ tin cậy: {result['confidence']:.1%}\n\n"
                f"📊 Xác suất:\n"
                f"   • AI Generated: {result['prob_fake']:.4f} ({result['prob_fake']:.1%})\n"
                f"   • Real Photo:   {result['prob_real']:.4f} ({result['prob_real']:.1%})\n\n"
                f"⏱  Thời gian xử lý: {t_total:.0f}ms"
            )
            verdict = "🤖 AI-GENERATED"

        else:
            result_text = (
                f"📷 KẾT LUẬN: ẢNH THẬT (REAL PHOTO)\n\n"
                f"✅ Độ tin cậy: {result['confidence']:.1%}\n\n"
                f"📊 Xác suất:\n"
                f"   • Real Photo:   {result['prob_real']:.4f} ({result['prob_real']:.1%})\n"
                f"   • AI Generated: {result['prob_fake']:.4f} ({result['prob_fake']:.1%})\n\n"
                f"⏱  Thời gian xử lý: {t_total:.0f}ms"
            )
            verdict = "📷 REAL"

        return (
            Image.fromarray(gradcam),
            result_text,
            result["prob_real"],
            result["prob_fake"],
            verdict,
        )

    CSS = """
    .verdict-box { font-size: 22px !important; font-weight: bold !important; text-align: center; }
    .result-text { font-family: monospace; }
    footer { display: none !important; }
    """

    with gr.Blocks(title="AI Image Detector", theme=gr.themes.Soft(), css=CSS) as app:

        gr.Markdown(f"""
        # 🔍 AI-Generated Image Detector
        
        | Thông tin | Giá trị |
        |-----------|---------|
        | **Model** | {display_name} |
        | **Training Epoch** | {epoch} |
        | **Val Accuracy** | {val_acc:.4f} ({val_acc:.1%}) |
        {"| **Test Accuracy** | " + f"{test_acc:.4f} ({test_acc:.1%}) |" if test_acc else ""}
        {"| **Test AUC-ROC** | " + f"{test_auc:.4f} |" if test_auc else ""}
        | **Device** | {DEVICE} |
        | **GradCAM** | {"✅ Enabled" if GRADCAM_OK and inference_model.cam else "⚠️ Disabled"} |
        
        **Upload ảnh bất kỳ** → Model phân tích trong vài giây → Kết quả + Heatmap
        
        > **Ngưỡng phán đoán:** 🤖 FAKE nếu P(AI) ≥ 65% · ⚠️ KHÔNG XÁC ĐỊNH nếu 45% < P(AI) < 65% · 📷 REAL nếu P(AI) ≤ 45%
        """)

        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(
                    label="📤 Tải ảnh lên (kéo thả hoặc click)",
                    type="pil", height=380
                )
                with gr.Row():
                    btn_analyze = gr.Button("🔍 Phân tích", variant="primary", size="lg")
                    btn_clear   = gr.Button("🗑 Xóa", variant="secondary")

                gr.Markdown("**Ví dụ thử nghiệm:**")
                gr.Markdown("• Ảnh selfie / chụp từ điện thoại")
                gr.Markdown("• Ảnh từ Midjourney / DALL-E / SD")
                gr.Markdown("• Ảnh từ Google Images")

            with gr.Column(scale=1):
                gradcam_img = gr.Image(
                    label="🔥 GradCAM — Vùng mô hình tập trung phân tích",
                    height=380
                )
                verdict_box = gr.Textbox(
                    label="🏷️ Phán quyết",
                    lines=1, max_lines=1,
                    elem_classes=["verdict-box"],
                )

        with gr.Row():
            result_text = gr.Textbox(
                label="📋 Chi tiết kết quả",
                lines=9, max_lines=12,
                elem_classes=["result-text"],
            )
            with gr.Column():
                gr.Markdown("**Biểu đồ xác suất:**")
                real_slider = gr.Slider(0, 1, label="📷 P(Real Photo)", interactive=False)
                fake_slider = gr.Slider(0, 1, label="🤖 P(AI Generated)", interactive=False)
                gr.Markdown("""
                **Ngưỡng phán đoán:**
                - 🤖 FAKE: P(AI) ≥ **65%**
                - ⚠️ KHÔNG XÁC ĐỊNH: **45%** < P(AI) < **65%**
                - 📷 REAL: P(AI) ≤ **45%**
                """)

        btn_analyze.click(
            fn=process_image,
            inputs=[input_img],
            outputs=[gradcam_img, result_text, real_slider, fake_slider, verdict_box],
        )
        input_img.change(
            fn=process_image,
            inputs=[input_img],
            outputs=[gradcam_img, result_text, real_slider, fake_slider, verdict_box],
        )
        btn_clear.click(
            fn=lambda: (None, None, "", 0, 0, ""),
            inputs=[],
            outputs=[input_img, gradcam_img, result_text, real_slider, fake_slider, verdict_box],
        )

        gr.Markdown("""
        ---
        **Hướng dẫn đọc GradCAM:** Vùng màu đỏ/cam = mô hình tập trung mạnh nhất để đưa ra quyết định.
        Với ảnh AI-generated, thường tập trung vào: tay người, chữ viết, texture bất thường, viền vật thể.
        
        **Dataset huấn luyện:** ArtiFact (2.5M ảnh, 25 generators: Stable Diffusion, BigGAN, StyleGAN, DALL-E, Midjourney...)
        
        **Lưu ý:** Model được train trên các generator đến 2023. Ảnh từ Gemini, SDXL thế hệ mới có thể không phát hiện được.
        """)

    return app

# MAIN
def main():
    parser = argparse.ArgumentParser(description="AI Image Detection Demo")
    parser.add_argument("--model",      type=str, default=None)
    parser.add_argument("--weights",    type=str, default=None)
    parser.add_argument("--outputs",    type=str, default="outputs")
    parser.add_argument("--img-size",   type=int, default=224)
    parser.add_argument("--port",       type=int, default=7860)
    parser.add_argument("--share",      action="store_true", default=False)
    parser.add_argument("--no-gradcam", action="store_true", default=False)
    args = parser.parse_args()

    console.rule("[bold blue]AI Image Detection Demo")

    available = discover_models(args.outputs)

    if not available:
        console.print(f"[red]Không tìm thấy model đã train trong '{args.outputs}/'![/red]")
        return

    if args.model:
        model_name = args.model
        if model_name not in available:
            console.print(f"[red]Model '{model_name}' chưa được train.[/red]")
            console.print(f"Có sẵn: {list(available.keys())}")
            return
    else:
        # Ưu tiên ConvNeXt-Base vì kết quả tốt nhất
        preferred = ["convnext_base", "resnet50", "freq_attention_net", "efficientnet_b4", "baseline_cnn"]
        model_name = next((m for m in preferred if m in available), list(available.keys())[0])
        console.print(f"[cyan]Auto-selected model: [bold]{model_name}[/bold][/cyan]")

    model_info   = available[model_name]
    weights_path = args.weights or model_info["path"]
    img_size     = args.img_size

    if model_name == "efficientnet_b4" and img_size == 224:
        img_size = 380
        console.print("[cyan]EfficientNet-B4 detected → img_size=380[/cyan]")

    console.print(f"\nModel:   {model_name}")
    console.print(f"Weights: {weights_path}")
    console.print(f"Epoch:   {model_info.get('epoch', '?')}")
    console.print(f"Val Acc: {model_info.get('val_acc', 0):.4f}")
    if "test_accuracy" in model_info:
        console.print(f"Test Acc:{model_info['test_accuracy']:.4f}")

    inf_model = InferenceModel(model_name, weights_path, img_size=img_size)
    app = build_app(inf_model, model_info)

    console.print(f"\n[bold green]✓ Demo đang chạy tại: http://localhost:{args.port}[/bold green]")

    app.launch(
        server_port = args.port,
        share       = args.share,
        show_error  = True,
        quiet       = False,
    )


if __name__ == "__main__":
    main()