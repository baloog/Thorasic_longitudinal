# src/09_eval_test.py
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
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

LABEL_COLS = [
    "effusion", "atelectasis", "lung_opacity", "edema",
    "cardiomegaly", "pneumonia", "consolidation", "pneumothorax"
]


def _resolve_path(p: str | Path) -> Path:
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    return p


class MultiLabelCXRDataset(Dataset):
    def __init__(self, csv_path: Path, image_size: int = 224):
        csv_path = _resolve_path(csv_path)
        self.csv_path = csv_path

        self.df = pd.read_csv(csv_path)
        if "image_path" not in self.df.columns:
            raise ValueError(
                "split CSV must contain image_path.\n"
                "Fix: regenerate splits from outputs/index/master_index_with_paths.csv."
            )

        # Resolve image paths
        def _fix_img_path(x: str) -> str:
            px = Path(str(x))
            return str(px if px.is_absolute() else ROOT / px)

        self.df["image_path"] = self.df["image_path"].astype(str).map(_fix_img_path)

        for c in LABEL_COLS:
            if c not in self.df.columns:
                raise ValueError(f"Missing label column '{c}' in {csv_path}")
            self.df[c] = pd.to_numeric(self.df[c], errors="coerce").fillna(0).astype(np.float32)

        self.tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["image_path"]

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to open image: {img_path}") from e

        x = self.tfm(img)
        y = torch.tensor(row[LABEL_COLS].to_numpy(dtype=np.float32))
        return x, y


def build_model(num_labels: int) -> nn.Module:
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_labels)
    return m


@torch.no_grad()
def evaluate_auc(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    Ys, Ps = [], []

    for x, y in loader:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))
        Ys.append(y.numpy())
        Ps.append(probs)

    Y = np.vstack(Ys)
    P = np.vstack(Ps)

    aucs = {}
    for i, name in enumerate(LABEL_COLS):
        try:
            aucs[name] = float(roc_auc_score(Y[:, i], P[:, i]))
        except Exception:
            aucs[name] = np.nan

    valid = [v for v in aucs.values() if not np.isnan(v)]
    macro = float(np.mean(valid)) if valid else np.nan
    return aucs, macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--test_csv",
        type=str,
        default=str(ROOT / "outputs" / "splits" / "test.csv"),
    )
    ap.add_argument(
        "--ckpt",
        type=str,
        default=str(ROOT / "outputs" / "models" / "best_multilabel_resnet18.pt"),
    )
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[INFO] device:", device)

    test_csv = _resolve_path(args.test_csv)
    ckpt_path = _resolve_path(args.ckpt)

    print("[DEBUG] test_csv:", test_csv, "exists:", test_csv.exists())
    print("[DEBUG] ckpt    :", ckpt_path, "exists:", ckpt_path.exists())

    ds = MultiLabelCXRDataset(test_csv, image_size=args.image_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = build_model(num_labels=len(LABEL_COLS)).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print("[OK] loaded checkpoint:", ckpt_path)

    aucs, macro = evaluate_auc(model, loader, device)
    print("\n[TEST] macro AUROC:", macro)
    for k, v in aucs.items():
        print(f"  {k:18s}: {v:.4f}")


if __name__ == "__main__":
    main()
