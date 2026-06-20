# src/12a_build_report_progression.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "outputs" / "progression"
OUT_CSV = IN_DIR / "report_progression_by_patient_disease.csv"

def main():
    rows = []

    # 1) Disease -> Normal  (Improved)
    d2n = pd.read_csv(IN_DIR / "disease_to_normal.csv")
    for _, r in d2n.iterrows():
        rows.append({
            "subject_id": str(r["subject_id"]),
            "disease": r["disease"],
            "trend": "Improved",
        })

    # 2) Normal -> Disease (Worsened)
    n2d = pd.read_csv(IN_DIR / "normal_to_disease.csv")
    for _, r in n2d.iterrows():
        rows.append({
            "subject_id": str(r["subject_id"]),
            "disease": r["disease"],
            "trend": "Worsened",
        })

    # 3) Fluctuating
    fl = pd.read_csv(IN_DIR / "fluctuating.csv")
    for _, r in fl.iterrows():
        rows.append({
            "subject_id": str(r["subject_id"]),
            "disease": r["disease"],
            "trend": "Fluctuating",
        })

    out = pd.DataFrame(rows).drop_duplicates(
        subset=["subject_id", "disease"], keep="first"
    )

    out.to_csv(OUT_CSV, index=False)
    print("[OK] wrote", OUT_CSV.resolve())
    print("Rows:", len(out))

if __name__ == "__main__":
    main()
