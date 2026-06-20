# src/14_make_true_resolution_figures.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import models

from gradcam_bbox_zoom import visualize, LABELS  # uses your utility


ROOT = Path(__file__).resolve().parents[1]


def build_model(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    model.load_state_dict(ckpt["model_state"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return model


def pick_first_last_images(test_probs_csv: Path, subject_id: str, disease: str):
    """Return (first_image_path, last_image_path) based on study_datetime ordering."""
    df = pd.read_csv(test_probs_csv)
    df["subject_id"] = df["subject_id"].astype(str)
    df["study_datetime"] = pd.to_datetime(df["study_datetime"], errors="coerce")

    df = df[df["subject_id"] == str(subject_id)].copy()
    if df.empty:
        return None, None

    # collapse to study-level mean prob, then pick first & last study_id
    prob_col = f"{disease}_prob"
    g = (df.groupby(["study_id", "study_datetime"], as_index=False)
           .agg({prob_col: "mean"}))
    g = g.sort_values("study_datetime")
    first_study = g.iloc[0]["study_id"]
    last_study = g.iloc[-1]["study_id"]

    # pick a representative image from each study (first row)
    first_img = df[df["study_id"] == first_study].iloc[0]["image_path"]
    last_img = df[df["study_id"] == last_study].iloc[0]["image_path"]
    return first_img, last_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agreement_csv", type=str, default="outputs/agreement/progression_agreement_detailed.csv")
    ap.add_argument("--test_probs_csv", type=str, default="outputs/predictions/test_scan_probs.csv")
    ap.add_argument("--ckpt", type=str, default="outputs/models/best_multilabel_resnet18.pt")
    ap.add_argument("--out_dir", type=str, default="outputs/figures_true_resolution")
    ap.add_argument("--top_k", type=int, default=25)
    ap.add_argument("--min_delta", type=float, default=0.15)
    args = ap.parse_args()

    agreement_csv = ROOT / args.agreement_csv
    test_probs_csv = ROOT / args.test_probs_csv
    ckpt_path = ROOT / args.ckpt
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load agreement table (has p_first and p_last_avg_lastk from model progression)
    df = pd.read_csv(agreement_csv)
    df["subject_id"] = df["subject_id"].astype(str)

    # Filter to TRUE resolution: both say Improved
    df = df[(df["model_trend"] == "Improved") & (df["report_trend"] == "Improved")].copy()
    if df.empty:
        print("[WARN] No true-resolution cases found in agreement CSV.")
        return

    # Rank by largest probability drop (delta should be negative; more negative = stronger improvement)
    # Our model progression file uses "delta" column; if absent, compute from p_first - p_last
    if "delta" not in df.columns:
        df["delta"] = df["p_last_avg_lastk"] - df["p_first"]
    df = df[df["delta"] <= -abs(args.min_delta)].copy()
    df = df.sort_values("delta")  # most negative first

    df = df.head(args.top_k).reset_index(drop=True)
    print(f"[INFO] generating figures for {len(df)} true-resolution cases...")

    model = build_model(ckpt_path)

    for i, row in df.iterrows():
        sid = row["subject_id"]
        disease = row["disease"]

        first_img, last_img = pick_first_last_images(test_probs_csv, sid, disease)
        if not first_img or not last_img:
            continue

        case_dir = out_dir / f"p{sid}" / disease / f"case_{i:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata for traceability
        meta = {
            "subject_id": sid,
            "disease": disease,
            "p_first": float(row.get("p_first", np.nan)),
            "p_last_avg_lastk": float(row.get("p_last_avg_lastk", np.nan)),
            "delta": float(row.get("delta", np.nan)),
            "first_img": first_img,
            "last_img": last_img,
        }
        pd.DataFrame([meta]).to_csv(case_dir / "meta.csv", index=False)

        disease_idx = LABELS.index(disease)

        # Time 0
        visualize(first_img, model, disease_idx, case_dir / "t0")
        # Time N
        visualize(last_img, model, disease_idx, case_dir / "tN")

        print(f"[OK] {i+1}/{len(df)} p{sid} {disease} -> {case_dir}")

    print(f"\n[DONE] Figures written under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
