# src/07b_make_dense_labels.py
from pathlib import Path
import pandas as pd
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

IN_CSV = ROOT / "outputs" / "labels" / "final_labels_by_study.csv"
OUT_CSV = ROOT / "outputs" / "labels" / "final_labels_dense_by_study.csv"
CFG = ROOT / "configs" / "diseases.yaml"

def main():
    df = pd.read_csv(IN_CSV)

    with open(CFG, "r") as f:
        cfg = yaml.safe_load(f)

    diseases = cfg["target_diseases"]

    # Ensure columns exist
    missing = [d for d in diseases if d not in df.columns]
    if missing:
        raise ValueError(f"Missing disease columns in labels: {missing}")

    # Convert to numeric
    for d in diseases:
        df[d] = pd.to_numeric(df[d], errors="coerce")

    # KEY RULE:
    # - Keep NaN only if uncertain (already NaN in your file)
    # - Fill remaining NaNs (i.e., not mentioned) as 0 for training
    df[diseases] = df[diseases].fillna(0).astype(int)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[OK] wrote {OUT_CSV}")
    print("[INFO] positive rates:")
    print(df[diseases].mean().sort_values(ascending=False).to_string())

if __name__ == "__main__":
    main()
