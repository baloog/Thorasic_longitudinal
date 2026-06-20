# src/12_compare_progression.py
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]

MODEL_CSV = ROOT / "outputs" / "progression_model" / "model_progression_by_patient_disease.csv"
REPORT_CSV = ROOT / "outputs" / "progression" / "report_progression_by_patient_disease.csv"
OUT_DIR = ROOT / "outputs" / "agreement"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Normalize labels
MAP = {
    "Improved": "Improved",
    "Resolved": "Improved",
    "Worsened": "Worsened",
    "Onset": "Worsened",
    "Stable": "Stable",
    "Fluctuating": "Fluctuating",
}

def main():
    m = pd.read_csv(MODEL_CSV)
    r = pd.read_csv(REPORT_CSV)

    # Standardize keys
    for df in (m, r):
        df["subject_id"] = df["subject_id"].astype(str)
        df["disease"] = df["disease"].astype(str)
        df["trend"] = df["trend"].map(MAP).fillna(df["trend"])

    # Merge
    df = m.merge(
        r[["subject_id", "disease", "trend"]].rename(columns={"trend": "report_trend"}),
        on=["subject_id", "disease"],
        how="inner",
    ).rename(columns={"trend": "model_trend"})

    # Binary task: disease → normal
    df["report_resolved"] = (df["report_trend"] == "Improved").astype(int)
    df["model_resolved"] = (df["model_trend"] == "Improved").astype(int)

    rows = []
    for disease, g in df.groupby("disease"):
        y_true = g["report_resolved"].values
        y_pred = g["model_resolved"].values

        p, r_, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        rows.append({
            "disease": disease,
            "n_cases": int(len(g)),
            "precision_resolve": float(p),
            "recall_resolve": float(r_),
            "f1_resolve": float(f1),
            "agreement_rate": float((g["model_trend"] == g["report_trend"]).mean()),
        })

    summary = pd.DataFrame(rows).sort_values("f1_resolve", ascending=False)
    summary_path = OUT_DIR / "progression_agreement_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Save detailed table
    detailed_path = OUT_DIR / "progression_agreement_detailed.csv"
    df.to_csv(detailed_path, index=False)

    print("[OK] wrote:")
    print(" -", summary_path.resolve())
    print(" -", detailed_path.resolve())
    print("\nSummary:")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
