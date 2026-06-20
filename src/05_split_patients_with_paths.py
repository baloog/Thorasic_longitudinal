# src/05_split_patients_with_paths.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

IN_CSV = ROOT / "outputs" / "index" / "master_index_with_paths.csv"
OUT_DIR = ROOT / "outputs" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(IN_CSV)

    # reuse existing patient split logic by reading old split IDs
    old_train = pd.read_csv(OUT_DIR / "train.csv")["subject_id"].unique()
    old_val   = pd.read_csv(OUT_DIR / "val.csv")["subject_id"].unique()
    old_test  = pd.read_csv(OUT_DIR / "test.csv")["subject_id"].unique()

    train_df = df[df["subject_id"].isin(old_train)]
    val_df   = df[df["subject_id"].isin(old_val)]
    test_df  = df[df["subject_id"].isin(old_test)]

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print("[OK] regenerated splits with image_path")
    print("train rows:", len(train_df))
    print("val rows:", len(val_df))
    print("test rows:", len(test_df))

if __name__ == "__main__":
    main()
