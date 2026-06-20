# src/06_add_image_paths.py
"""
Step 6: Attach on-disk image_path to each row in master_index.csv.

Expected image tree (your case):
F:\Datasets\mimic_cxr_dataset\mimic-cxr-dataset\official_data_iccv_final\files\
  p10\p10000032\s50414267\<dicom_id>.jpg

We will create:
outputs/index/master_index_with_paths.csv
"""

from pathlib import Path
import pandas as pd

# ---- PROJECT ROOT (auto-detected) ----
ROOT = Path(__file__).resolve().parents[1]   # .../thorasic_longitudinal_0
# --------------------------------------

IMAGES_ROOT = Path(r"F:\Datasets\mimic_cxr_dataset\mimic-cxr-dataset\official_data_iccv_final\files")
IN_CSV = ROOT / "outputs" / "index" / "master_index.csv"
OUT_CSV = ROOT / "outputs" / "index" / "master_index_with_paths.csv"
IMG_EXT = ".jpg"



def shard_subject(subject_id: str) -> str:
    """
    MIMIC shard folder is pXX where XX are first 2 digits after 'p' in p########
    Example: p10000032 -> p10
    """
    sid = str(subject_id)
    if sid.startswith("p"):
        sid_num = sid[1:]
    else:
        sid_num = sid
    # subject id is 8 digits in MIMIC-CXR (e.g., 10000032) -> shard "p10"
    return "p" + sid_num[:2]


def ensure_prefixed(val: str, prefix: str) -> str:
    s = str(val)
    return s if s.startswith(prefix) else f"{prefix}{s}"


def build_path(row) -> Path:
    subject_id = ensure_prefixed(row["subject_id"], "p")
    study_id = ensure_prefixed(row["study_id"], "s")
    dicom_id = str(row["dicom_id"]).strip()

    shard = shard_subject(subject_id)  # p10, p11, ...
    return IMAGES_ROOT / shard / subject_id / study_id / f"{dicom_id}{IMG_EXT}"


def main():
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input CSV: {IN_CSV.resolve()}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_CSV, dtype={"subject_id": str, "study_id": str, "dicom_id": str})

    required = {"subject_id", "study_id", "dicom_id"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"master_index.csv missing columns: {sorted(missing_cols)}")

    # Build paths
    df["image_path"] = df.apply(build_path, axis=1).astype(str)

    # Verify existence (fast enough for ~56k)
    exists = df["image_path"].apply(lambda p: Path(p).exists())
    n_total = len(df)
    n_found = int(exists.sum())
    n_missing = n_total - n_found

    print(f"[INFO] images found: {n_found} / {n_total}")
    print(f"[INFO] missing: {n_missing}")

    # Save missing sample for debugging if needed
    if n_missing > 0:
        miss_df = df.loc[~exists, ["subject_id", "study_id", "dicom_id", "image_path"]].head(50)
        miss_path = OUT_CSV.parent / "missing_images_sample.csv"
        miss_df.to_csv(miss_path, index=False)
        print(f"[WARN] wrote sample missing list: {miss_path}")

    df.to_csv(OUT_CSV, index=False)
    print(f"[OK] wrote {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
