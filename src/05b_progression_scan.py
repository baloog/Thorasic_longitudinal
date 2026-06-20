# src/05b_progression_scan.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _infer_disease_cols(df: pd.DataFrame) -> list[str]:
    non_disease = {
        "subject_id", "study_id", "dicom_id", "study_datetime", "view", "view_id",
        "report_path", "text_source"
    }
    return [c for c in df.columns if c not in non_disease]


def _to_binary_series(x: pd.Series) -> pd.Series:
    # Keep only 0/1; treat NaN as missing; coerce anything else to NaN
    x = pd.to_numeric(x, errors="coerce")
    x = x.where(x.isin([0, 1]), np.nan)
    return x


def main():
    default_split = PROJECT_ROOT / "outputs" / "splits" / "test.csv"
    default_out = PROJECT_ROOT / "outputs" / "progression"

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--split_csv",
        type=str,
        default=str(default_split),
        help="Defaults to outputs/splits/test.csv. You can also pass master_index.csv.",
    )
    ap.add_argument("--out_dir", type=str, default=str(default_out))
    ap.add_argument(
        "--min_timepoints",
        type=int,
        default=2,
        help="Patient must have >= this many studies to be considered.",
    )
    ap.add_argument(
        "--sustained_k",
        type=int,
        default=2,
        help="For sustained resolution/onset: last k timepoints must be 0/1.",
    )
    args = ap.parse_args()

    split_csv = Path(args.split_csv)
    if not split_csv.is_absolute():
        split_csv = PROJECT_ROOT / split_csv

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[DEBUG] split_csv =", split_csv)
    print("[DEBUG] exists?   =", split_csv.exists())

    df = pd.read_csv(split_csv)
    if df.empty:
        raise ValueError(f"Input is empty: {split_csv}")

    df["subject_id"] = df["subject_id"].astype(str)
    df["study_id"] = df["study_id"].astype(str)

    # Ensure datetime sortable
    df["study_datetime"] = pd.to_datetime(df["study_datetime"], errors="coerce")

    disease_cols = _infer_disease_cols(df)
    if len(disease_cols) == 0:
        raise ValueError("No disease columns found. Are you passing a splits CSV/master_index with labels joined?")

    for c in disease_cols:
        df[c] = _to_binary_series(df[c])

    # --------------------------------------------------
    # Collapse to STUDY-level WITHOUT groupby.apply (no warning, no mixed types)
    # Rule: if any 1 exists => 1; else if any 0 exists => 0; else NaN
    # --------------------------------------------------
    df_sorted = df.sort_values(["subject_id", "study_datetime", "study_id"])

    collapsed_labels = (
        df_sorted.groupby(["subject_id", "study_id"], sort=False)[disease_cols]
        .max(numeric_only=True)
    )
    collapsed_time = (
        df_sorted.groupby(["subject_id", "study_id"], sort=False)["study_datetime"]
        .first()
    )

    study_df = collapsed_labels.join(collapsed_time).reset_index()

    # enforce datetime cleanly (prevents int/Timestamp mixing)
    study_df["study_datetime"] = pd.to_datetime(study_df["study_datetime"], errors="coerce")
    study_df = study_df.dropna(subset=["study_datetime"])

    # --------------------------------------------------
    # Per-patient timeline analysis
    # --------------------------------------------------
    rows_d2n = []   # disease -> normal (resolution)
    rows_n2d = []   # normal -> disease (onset)
    rows_flp = []   # fluctuating

    for sid, g in study_df.groupby("subject_id", sort=False):
        g = g.sort_values("study_datetime")
        if len(g) < args.min_timepoints:
            continue

        for d in disease_cols:
            s = g[d].dropna()
            if len(s) < args.min_timepoints:
                continue

            first = int(s.iloc[0])
            last = int(s.iloc[-1])

            # strict endpoints
            strict_resolve = (first == 1 and last == 0)
            strict_onset = (first == 0 and last == 1)

            # sustained: last k must be 0 (resolution) or 1 (onset)
            k = min(args.sustained_k, len(s))
            last_k = s.iloc[-k:].tolist()
            sustained_resolve = (first == 1 and all(v == 0 for v in last_k))
            sustained_onset = (first == 0 and all(v == 1 for v in last_k))

            # fluctuation: contains both 0 and 1 at any point, excluding sustained endpoint patterns
            has_both = (0 in set(s.tolist()) and 1 in set(s.tolist()))
            fluctuating = has_both and not sustained_resolve and not sustained_onset

            if strict_resolve or sustained_resolve:
                rows_d2n.append({
                    "subject_id": sid,
                    "disease": d,
                    "timepoints_used": int(len(s)),
                    "first": first,
                    "last": last,
                    "type": "sustained" if sustained_resolve else "strict",
                })

            if strict_onset or sustained_onset:
                rows_n2d.append({
                    "subject_id": sid,
                    "disease": d,
                    "timepoints_used": int(len(s)),
                    "first": first,
                    "last": last,
                    "type": "sustained" if sustained_onset else "strict",
                })

            if fluctuating:
                rows_flp.append({
                    "subject_id": sid,
                    "disease": d,
                    "timepoints_used": int(len(s)),
                    "pattern": "fluctuating",
                })

    d2n = pd.DataFrame(rows_d2n).sort_values(["disease", "subject_id"]) if rows_d2n else pd.DataFrame()
    n2d = pd.DataFrame(rows_n2d).sort_values(["disease", "subject_id"]) if rows_n2d else pd.DataFrame()
    flp = pd.DataFrame(rows_flp).sort_values(["disease", "subject_id"]) if rows_flp else pd.DataFrame()

    d2n.to_csv(out_dir / "disease_to_normal.csv", index=False)
    n2d.to_csv(out_dir / "normal_to_disease.csv", index=False)
    flp.to_csv(out_dir / "fluctuating.csv", index=False)

    # Summary text
    studies_n = study_df[["subject_id", "study_id"]].drop_duplicates().shape[0]
    summary_lines = [
        f"Input: {split_csv}",
        f"Patients in input: {df['subject_id'].nunique():,}",
        f"Studies analyzed (after collapse): {studies_n:,}",
        "",
        f"Disease→Normal rows: {len(d2n):,}",
        f"Normal→Disease rows: {len(n2d):,}",
        f"Fluctuating rows: {len(flp):,}",
        "",
    ]

    if not d2n.empty:
        summary_lines += ["Disease→Normal by disease:", d2n["disease"].value_counts().to_string(), ""]
    if not n2d.empty:
        summary_lines += ["Normal→Disease by disease:", n2d["disease"].value_counts().to_string(), ""]

    summary_txt = "\n".join(summary_lines)
    (out_dir / "progression_summary.txt").write_text(summary_txt, encoding="utf-8")

    print("[OK] wrote:", out_dir.resolve())
    print(summary_txt)


if __name__ == "__main__":
    main()
