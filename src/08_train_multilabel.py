# src/08_train_multilabel.py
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
                f"'image_path' column missing in: {csv_path}\n"
                "Fix: generate splits from outputs/index/master_index_with_paths.csv."
            )

        # Make sure paths are strings
        self.df["image_path"] = self.df["image_path"].astype(str)

        # If image_path is relative, resolve it to project root
        # (keeps things robust across different run locations)
        def _fix_img_path(x: str) -> str:
            px = Path(x)
            if px.is_absolute():
                return str(px)
            return str(ROOT / px)

        self.df["image_path"] = self.df["image_path"].map(_fix_img_path)

        # labels should be 0/1 (treat NaN as 0)
        for c in LABEL_COLS:
            if c not in self.df.columns:
                raise ValueError(f"Label column '{c}' missing in {csv_path}. Found: {list(self.df.columns)}")
            self.df[c] = pd.to_numeric(self.df[c], errors="coerce").fillna(0).astype(np.float32)

        self.tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # [0,1]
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
            raise RuntimeError(f"Failed to open image at index={idx}, path='{img_path}' (csv={self.csv_path})") from e

        x = self.tfm(img)
        y = torch.tensor(row[LABEL_COLS].to_numpy(dtype=np.float32))
        return x, y


def build_model(num_labels: int) -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = m.fc.in_features
    m.fc = nn.Linear(in_features, num_labels)
    return m


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    all_y = []
    all_p = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))

        all_y.append(y.numpy())
        all_p.append(probs)

    Y = np.vstack(all_y)
    P = np.vstack(all_p)

    # AUROC per class (if possible)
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
    ap.add_argument("--train_csv", type=str, default=str(ROOT / "outputs" / "splits" / "train.csv"))
    ap.add_argument("--val_csv", type=str, default=str(ROOT / "outputs" / "splits" / "val.csv"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[INFO] device:", device)

    train_csv = _resolve_path(args.train_csv)
    val_csv = _resolve_path(args.val_csv)

    print("[DEBUG] train_csv:", train_csv, "exists:", train_csv.exists())
    print("[DEBUG] val_csv  :", val_csv, "exists:", val_csv.exists())

    # Quick schema check (ensure image_path exists before building datasets)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    if "image_path" not in train_df.columns or "image_path" not in val_df.columns:
        raise ValueError(
            "Your split CSVs do not contain image_path.\n"
            "Fix: rerun patient split using outputs/index/master_index_with_paths.csv as input "
            "so train/val/test contain image_path."
        )

    train_ds = MultiLabelCXRDataset(train_csv, image_size=args.image_size)
    val_ds = MultiLabelCXRDataset(val_csv, image_size=args.image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = build_model(num_labels=len(LABEL_COLS)).to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out_dir = ROOT / "outputs" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_multilabel_resnet18.pt"

    best_macro = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()

            losses.append(float(loss.item()))

        train_loss = float(np.mean(losses)) if losses else np.nan

        aucs, macro = evaluate(model, val_loader, device)
        print(f"\n[Epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f}  val_macro_AUROC={macro:.4f}")
        for k, v in aucs.items():
            print(f"  {k:18s}: {v:.4f}")

        if macro == macro and macro > best_macro:  # macro == macro checks not NaN
            best_macro = macro
            torch.save({"model_state": model.state_dict(), "label_cols": LABEL_COLS}, best_path)
            print(f"[OK] saved best -> {best_path} (macro={best_macro:.4f})")

    print("\n[DONE] best macro AUROC:", best_macro)


if __name__ == "__main__":
    main()
