# src/11_progression_report_model.py
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DISEASES = ["effusion","atelectasis","lung_opacity","edema","cardiomegaly","pneumonia","consolidation","pneumothorax"]


def classify_trend(p_first: float, p_last: float, delta: float = 0.15):
    if p_last <= p_first - delta:
        return "Improved"
    if p_last >= p_first + delta:
        return "Worsened"
    return "Stable"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, default="outputs/predictions/test_scan_probs.csv")
    ap.add_argument("--out_dir", type=str, default="outputs/progression_model")
    ap.add_argument("--min_studies", type=int, default=2)
    ap.add_argument("--delta", type=float, default=0.15)
    ap.add_argument("--sustained_k", type=int, default=2, help="use average of last k studies for robustness")
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    if not in_path.is_absolute():
        in_path = ROOT / in_path

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    df = pd.read_csv(in_path)

    df["subject_id"] = df["subject_id"].astype(str)
    df["study_id"] = df["study_id"].astype(str)
    df["study_datetime"] = pd.to_datetime(df["study_datetime"], errors="coerce")

    # drop rows with missing datetime (prevents sorting/type issues)
    df = df.dropna(subset=["study_datetime"])

    # collapse to study-level by averaging probabilities across images in same study
    prob_cols = [f"{d}_prob" for d in DISEASES]

    missing = [c for c in prob_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing probability columns in {in_path}:\n{missing}\n"
            "Fix: run src/10_infer_split.py first to generate *_prob columns."
        )

    keep_cols = ["subject_id", "study_id", "study_datetime"]
    if "view" in df.columns:
        keep_cols.append("view")
    keep_cols += prob_cols

    g = (
        df[keep_cols]
        .groupby(["subject_id", "study_id"], as_index=False)
        .agg({**{"study_datetime": "first"}, **{c: "mean" for c in prob_cols}})
    )

    g = g.sort_values(["subject_id", "study_datetime", "study_id"]).reset_index(drop=True)

    rows = []
    for sid, pg in g.groupby("subject_id"):
        if len(pg) < args.min_studies:
            continue

        first = pg.iloc[0]
        k = min(args.sustained_k, len(pg))
        lastk = pg.iloc[-k:][prob_cols].mean()

        for d in DISEASES:
            p_first = float(first[f"{d}_prob"])
            p_last = float(lastk[f"{d}_prob"])
            trend = classify_trend(p_first, p_last, delta=args.delta)

            rows.append({
                "subject_id": sid,
                "disease": d,
                "n_studies": int(len(pg)),
                "p_first": p_first,
                "p_last_avg_lastk": p_last,
                "delta": p_last - p_first,
                "trend": trend,
                "first_datetime": str(first["study_datetime"]),
                "last_datetime": str(pg.iloc[-1]["study_datetime"]),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "model_progression_by_patient_disease.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("[OK] wrote", out_csv.resolve())


if __name__ == "__main__":
    main()
