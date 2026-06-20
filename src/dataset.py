# src/dataset.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image


@dataclass
class DatasetConfig:
    csv_path: Path
    image_size: int = 224
    return_mask: bool = True  # return label_mask to ignore unknown labels (NaN)


def infer_label_cols(df: pd.DataFrame) -> List[str]:
    """All columns except identifiers/metadata are treated as labels."""
    non_labels = {
        "subject_id", "study_id", "dicom_id",
        "study_datetime", "view", "view_id",
        "image_path",
        "report_path", "text_source"
    }
    label_cols = [c for c in df.columns if c not in non_labels]
    # keep only numeric-like columns (labels should be 0/1/NaN)
    return label_cols


def load_image_rgb(path: str, image_size: int) -> np.ndarray:
    """Returns float32 CHW image in [0,1]."""
    img = Image.open(path).convert("RGB")
    if image_size is not None:
        img = img.resize((image_size, image_size))
    arr = np.asarray(img).astype(np.float32) / 255.0  # HWC
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return arr


class ThoracicMultiLabelDataset:
    """
    Minimal dataset class (numpy/PIL). We keep this torch-free for Step 7 sanity.
    In Step 8 we wrap this with PyTorch Dataset + transforms.
    """

    def __init__(self, cfg: DatasetConfig):
        self.cfg = cfg
        self.df = pd.read_csv(cfg.csv_path)

        if "image_path" not in self.df.columns:
            raise ValueError("CSV must contain 'image_path'. Did you run Step 6?")

        # Ensure path exists check (fast sample check)
        sample = self.df["image_path"].iloc[0]
        if not Path(sample).exists():
            raise FileNotFoundError(f"First image_path does not exist: {sample}")

        self.label_cols = infer_label_cols(self.df)
        if len(self.label_cols) == 0:
            raise ValueError("No label columns found. Check master_index CSV columns.")

        # Drop rows where ALL labels are NaN (no usable supervision)
        lab = self.df[self.label_cols]
        keep = ~lab.isna().all(axis=1)
        self.df = self.df.loc[keep].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        row = self.df.iloc[idx]
        img = load_image_rgb(row["image_path"], self.cfg.image_size)

        y = row[self.label_cols].to_numpy(dtype=np.float32)  # may contain NaN
        if self.cfg.return_mask:
            mask = (~np.isnan(y)).astype(np.float32)  # 1 where label known
            y = np.nan_to_num(y, nan=0.0)            # fill unknown as 0 (mask will ignore later)
            return img, y, mask
        else:
            y = np.nan_to_num(y, nan=0.0)
            return img, y, None
