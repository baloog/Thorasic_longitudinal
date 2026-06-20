# src/13_gradcam_bbox_zoom.py
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import models, transforms
from PIL import Image
from pathlib import Path


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = ["effusion","atelectasis","lung_opacity","edema",
          "cardiomegaly","pneumonia","consolidation","pneumothorax"]

IMG_SIZE = 224


# ---------------- GradCAM ----------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx]
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)

        cam = cam[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ---------------- Bounding Box ----------------
def cam_to_bbox(cam, threshold=0.4):
    mask = (cam > threshold).astype(np.uint8)
    if mask.sum() == 0:
        return None

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(c)
    return x,y,w,h


# ---------------- Main visualization ----------------
def visualize(image_path, model, disease_idx, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    img_pil = Image.open(image_path).convert("RGB")
    img_np = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)))

    x = tfm(img_pil).unsqueeze(0).to(DEVICE)

    cam_gen = GradCAM(model, model.layer4[-1])
    cam = cam_gen(x, disease_idx)

    # Heatmap overlay
    heatmap = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    # Bounding box
    bbox = cam_to_bbox(cam)
    zoom_img = img_np.copy()

    if bbox:
        x,y,w,h = bbox
        cv2.rectangle(zoom_img, (x,y), (x+w,y+h), (0,255,0), 3)
        zoom_crop = zoom_img[y:y+h, x:x+w]
    else:
        zoom_crop = zoom_img

    # Save
    cv2.imwrite(str(out_dir/"original.png"), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir/"heatmap.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir/"zoom_bbox.png"), cv2.cvtColor(zoom_crop, cv2.COLOR_RGB2BGR))


# ---------------- Example runner ----------------
if __name__ == "__main__":
    # Example usage – you will automate this next
    ROOT = Path(__file__).resolve().parents[1]
    CKPT = ROOT / "outputs" / "models" / "best_multilabel_resnet18.pt"

    IMAGE = Path("path_to_image.jpg")  # replace temporarily
    DISEASE = "pneumonia"

    ckpt = torch.load(CKPT, map_location="cpu")
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()

    visualize(
        IMAGE,
        model,
        LABELS.index(DISEASE),
        Path("outputs/figures/example")
    )
