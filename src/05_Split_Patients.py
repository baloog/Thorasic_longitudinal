# src/05_split_patients.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _infer_disease_cols(df: pd.DataFrame) -> list[str]:
    non_disease = {
        "subject_id", "study_id", "dicom_id", "study_datetime", "view", "view_id",
        "report_path", "text_source"
    }
    return [c for c in df.columns if c not in non_disease]


def main():
    default_master = PROJECT_ROOT / "outputs" / "index" / "master_index.csv"
    default_outdir = PROJECT_ROOT / "outputs" / "splits"

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--master_csv",
        type=str,
        default=str(default_master),
        help="Path to master_index.csv (absolute or relative to project root)",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=str(default_outdir),
        help="Output directory for train/val/test CSVs",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size", type=float, default=0.15)  # fraction of FULL dataset
    args = ap.parse_args()

    # Resolve paths:
    master_csv = Path(args.master_csv)
    if not master_csv.is_absolute():
        master_csv = PROJECT_ROOT / master_csv

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[DEBUG] master_csv =", master_csv)
    print("[DEBUG] exists?   =", master_csv.exists())

    df = pd.read_csv(master_csv)
    if df.empty:
        raise ValueError(f"Master index is empty: {master_csv}")

    # Basic cleaning
    df["subject_id"] = df["subject_id"].astype(str)
    df["study_id"] = df["study_id"].astype(str)
    df["dicom_id"] = df["dicom_id"].astype(str)

    disease_cols = _infer_disease_cols(df)
    if len(disease_cols) == 0:
        raise ValueError("No disease columns found in master index. Check your join/labels step.")

    # Convert labels to numeric; keep NaN as NaN
    for c in disease_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- patient-level summary for stratification ---
    patient_any_pos = (
        df.groupby("subject_id")[disease_cols]
        .max(numeric_only=True)
        .fillna(0)
    )
    any_positive = (patient_any_pos.max(axis=1) > 0).astype(int)

    patients = any_positive.index.values
    strat = any_positive.values

    # Split TEST
    trainval_pat, test_pat = train_test_split(
        patients,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=strat if len(np.unique(strat)) > 1 else None,
    )

    # Split TRAIN vs VAL (val fraction of full dataset)
    val_frac_of_trainval = args.val_size / (1.0 - args.test_size)
    strat_trainval = strat[np.isin(patients, trainval_pat)]

    train_pat, val_pat = train_test_split(
        trainval_pat,
        test_size=val_frac_of_trainval,
        random_state=args.seed,
        stratify=strat_trainval if len(np.unique(strat_trainval)) > 1 else None,
    )

    train_df = df[df["subject_id"].isin(train_pat)].copy()
    val_df = df[df["subject_id"].isin(val_pat)].copy()
    test_df = df[df["subject_id"].isin(test_pat)].copy()

    # Sanity: no leakage
    assert set(train_df["subject_id"]).isdisjoint(set(val_df["subject_id"]))
    assert set(train_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))
    assert set(val_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))

    # Save
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    # Stats
    def stats(name: str, split_df: pd.DataFrame):
        n_pat = split_df["subject_id"].nunique()
        n_img = len(split_df)
        pat_any = split_df.groupby("subject_id")[disease_cols].max(numeric_only=True).fillna(0)
        pos_pat_rate = float((pat_any.max(axis=1) > 0).mean())
        print(f"[{name}] patients={n_pat:,} images={n_img:,} any-positive-patient-rate={pos_pat_rate:.3f}")

    print("[OK] wrote splits to:", out_dir.resolve())
    stats("TRAIN", train_df)
    stats("VAL", val_df)
    stats("TEST", test_df)


if __name__ == "__main__":
    main()
