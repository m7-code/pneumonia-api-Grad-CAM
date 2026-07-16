"""
Model loading + Grad-CAM localization logic for PneumoFusion.
Same architecture jo training notebook (efficientnet_b2 + timm) mein use hui thi.
"""
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pth"
CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def build_model() -> nn.Module:
    model = timm.create_model("efficientnet_b2", pretrained=False)
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(CLASSES)),
    )
    return model


def load_model(model_path: Path = MODEL_PATH) -> nn.Module:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {model_path}. "
            "best_model.pth ko Google Drive se download karke models/ folder mein rakho."
        )
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


class GradCAM:
    """EfficientNet-B2 ke aakhri conv layer (conv_head) par hooks laga kar
    class-activation heatmap generate karta hai."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        output = self.model(input_tensor)
        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_and_circle(
    image: Image.Image,
    cam: np.ndarray,
    threshold: float = 0.65,
    max_circles: int = 2,
    min_area: int = 150,
):
    """Heatmap overlay + sabse zyada activated (tight) regions par circles."""
    img = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB"))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    circled = img.copy()

    mask = np.uint8(cam >= threshold) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_circles]

    for c in contours:
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        center = (int(cx), int(cy))
        radius = max(int(radius), 12)
        cv2.circle(circled, center, radius, (255, 0, 0), 3)
        cv2.circle(overlay, center, radius, (255, 255, 255), 2)

    return overlay, circled


def predict_image(model: nn.Module, image: Image.Image, threshold: float = 0.65) -> dict:
    tensor = _transform(image.convert("RGB")).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    pred_idx = int(probs.argmax().item())
    pred_label = CLASSES[pred_idx]
    confidence = float(probs.max().item() * 100)

    gradcam = GradCAM(model, model.conv_head)
    cam = gradcam.generate(tensor, class_idx=1)  # PNEUMONIA channel ke liye activation

    if pred_label == "PNEUMONIA":
        overlay, circled = overlay_and_circle(image, cam, threshold=threshold)
    else:
        base = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB"))
        overlay, circled = base, base

    return {
        "prediction": pred_label,
        "confidence": round(confidence, 2),
        "normal_prob": round(float(probs[0].item() * 100), 2),
        "pneumonia_prob": round(float(probs[1].item() * 100), 2),
        "heatmap": overlay,
        "circled": circled,
    }
