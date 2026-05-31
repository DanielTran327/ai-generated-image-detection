import torch
import numpy as np
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, roc_auc_score
from src.models import get_model

DEVICE = torch.device("cuda")
MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)

transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

def load_model(model_name, weights_path):
    model = get_model(model_name, num_classes=2, pretrained=False)
    state = torch.load(weights_path, map_location=DEVICE)
    if "model" in state: state = state["model"]
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    return model

def eval_folder(model, folder, label, max_imgs=500):
    folder = Path(folder)
    files = list(folder.rglob("*.jpg")) + list(folder.rglob("*.png"))
    files = files[:max_imgs]
    probs, labels = [], []
    with torch.no_grad():
        for f in files:
            img = np.array(Image.open(f).convert("RGB"))
            tensor = transform(image=img)["image"].unsqueeze(0).to(DEVICE)
            prob = torch.softmax(model(tensor), 1)[0][1].item()
            probs.append(prob)
            labels.append(label)
    return probs, labels

# Load ConvNeXt-Base
model = load_model("convnext_base", "outputs/convnext_base/best_ema_weights.pth")

all_probs, all_labels = [], []

# Test trên ảnh real từ celebahq 
p, l = eval_folder(model, r"D:\Project\ArtiFact\celebahq", label=0)
all_probs += p; all_labels += l
print(f"CelebAHQ real: {len(p)} ảnh")

# Test trên ảnh fake từ stylegan2 
p, l = eval_folder(model, r"D:\Project\ArtiFact\stylegan2", label=1)
all_probs += p; all_labels += l
print(f"StyleGAN2 fake: {len(p)} ảnh")

# Test trên ảnh fake từ stable_diffusion
p, l = eval_folder(model, r"D:\Project\ArtiFact\stable_diffusion", label=1)
all_probs += p; all_labels += l
print(f"Stable Diffusion fake: {len(p)} ảnh")

preds = [1 if p >= 0.5 else 0 for p in all_probs]
acc = accuracy_score(all_labels, preds)
auc = roc_auc_score(all_labels, all_probs)
print(f"\nCross-dataset Results:")
print(f"Accuracy: {acc:.4f}")
print(f"AUC-ROC:  {auc:.4f}")