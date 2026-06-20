# src/10_infer_split.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = [
    "effusion", "atelectasis", "lung_opacity", "edema",
    "cardiomegaly", "pneumonia", "consolidation", "pneumothorax"
]


def _resolve_path(p: str | Path) -> Path:
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    return p


class InferDataset(Dataset):
    def __init__(self, csv_path: Path, image_size: int = 224):
        csv_path = _resolve_path(csv_path)
        self.csv_path = csv_path

        self.df = pd.read_csv(csv_path)
        if "image_path" not in self.df.columns:
            raise ValueError(f"'image_path' column missing in: {csv_path}")

        # Resolve image paths (handles relative paths safely)
        def _fix_img_path(x: str) -> str:
            px = Path(str(x))
            return str(px if px.is_absolute() else ROOT / px)

        self.df["image_path"] = self.df["image_path"].astype(str).map(_fix_img_path)

        self.tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to open image idx={idx}, path='{img_path}' (csv={self.csv_path})") from e

        x = self.tfm(img)
        return x, idx


def build_model(num_labels: int) -> nn.Module:
    m = models.resnet18(weights=None)
    in_features = m.fc.in_features
    m.fc = nn.Linear(in_features, num_labels)
    return m


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "outputs" / "models" / "best_multilabel_resnet18.pt"))
    ap.add_argument("--in_csv", type=str, default=str(ROOT / "outputs" / "splits" / "test.csv"))
    ap.add_argument("--out_csv", type=str, default=str(ROOT / "outputs" / "predictions" / "test_scan_probs.csv"))
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[INFO] device:", device)

    ckpt_path = _resolve_path(args.ckpt)
    in_csv_path = _resolve_path(args.in_csv)
    out_csv_path = _resolve_path(args.out_csv)

    print("[DEBUG] ckpt  :", ckpt_path, "exists:", ckpt_path.exists())
    print("[DEBUG] in_csv:", in_csv_path, "exists:", in_csv_path.exists())

    ckpt = torch.load(ckpt_path, map_location="cpu")
    label_cols = ckpt.get("label_cols", DEFAULT_LABELS)

    model = build_model(len(label_cols))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    ds = InferDataset(in_csv_path, image_size=args.image_size)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    probs_all = np.zeros((len(ds), len(label_cols)), dtype=np.float32)

    for x, idx in dl:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))
        probs_all[idx.numpy()] = probs

    df = pd.read_csv(in_csv_path)
    for j, name in enumerate(label_cols):
        df[f"{name}_prob"] = probs_all[:, j]

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv_path, index=False)
    print("[OK] wrote", out_csv_path.resolve())


if __name__ == "__main__":
    main()
