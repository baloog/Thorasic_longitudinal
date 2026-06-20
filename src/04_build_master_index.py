import pandas as pd
from pathlib import Path

# ---- project root ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Inputs
META_IN = PROJECT_ROOT / "data" / "metadata" / "metadata.csv"
LABELS_IN = PROJECT_ROOT / "outputs" / "labels" / "final_labels_dense_by_study.csv"

# Output
OUT = PROJECT_ROOT / "outputs" / "index" / "master_index.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


# Load
meta = pd.read_csv(META_IN)
labels = pd.read_csv(LABELS_IN)
# --- normalize study_id formats so merge works ---
meta["study_id"] = meta["study_id"].astype(str).str.strip()
labels["study_id"] = labels["study_id"].astype(str).str.strip().str.lstrip("s")

# ---- 1) Normalize key columns ----
# Ensure these columns exist in your metadata.csv:
# dicom_id, subject_id, study_id, ViewPosition, StudyDate, StudyTime
required = ["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime"]
missing = [c for c in required if c not in meta.columns]
if missing:
    raise ValueError(f"metadata.csv missing columns: {missing}")

# Convert IDs to consistent string format
meta["subject_id"] = meta["subject_id"].astype(str)
meta["study_id"] = meta["study_id"].astype(str)
meta["dicom_id"] = meta["dicom_id"].astype(str)


labels["study_id"] = labels["study_id"].astype(str)

# ---- 2) Build a sortable datetime ----
# StudyDate is like 21800506, StudyTime like 213014.531
meta["StudyDate"] = meta["StudyDate"].astype(str).str.replace(".0", "", regex=False)
meta["StudyTime"] = meta["StudyTime"].astype(str).str.replace(".0", "", regex=False)

# Pad StudyTime (keep only HHMMSS part if fractional exists)
meta["StudyTime_clean"] = meta["StudyTime"].str.split(".").str[0].str.zfill(6)

meta["study_datetime"] = pd.to_datetime(
    meta["StudyDate"] + meta["StudyTime_clean"],
    format="%Y%m%d%H%M%S",
    errors="coerce"
)

# ---- 3) Keep only AP/PA for now (Option A decision) ----
meta["view"] = meta["ViewPosition"].astype(str).str.upper().str.strip()
meta = meta[meta["view"].isin(["AP", "PA"])].copy()

# ---- 4) Join labels (study-level) onto images ----
merged = meta.merge(labels, on=["study_id"], how="inner")
# --- fix subject_id column name after merge ---
if "subject_id" not in merged.columns:
    if "subject_id_x" in merged.columns:
        merged = merged.rename(columns={"subject_id_x": "subject_id"})
    elif "subject_id_meta" in merged.columns:
        merged = merged.rename(columns={"subject_id_meta": "subject_id"})

# If both meta + labels had subject_id, drop the label-side one
for c in ["subject_id_y", "subject_id_labels"]:
    if c in merged.columns:
        merged = merged.drop(columns=[c])


# ---- 5) Create view_id for Option A ----
merged["view_id"] = merged["view"].map({"PA": 0, "AP": 1}).astype("int64")

# ---- 6) Sort for longitudinal use ----
merged = merged.sort_values(by=["subject_id", "study_datetime", "study_id", "dicom_id"]).reset_index(drop=True)

# ---- 7) Save a clean master index ----
# Keep useful columns only
disease_cols = [c for c in labels.columns if c not in ["subject_id", "study_id", "report_path", "text_source"]]
keep_cols = [
    "subject_id", "study_id", "dicom_id",
    "study_datetime", "view", "view_id",
] + disease_cols

merged[keep_cols].to_csv(OUT, index=False)

print(f"[OK] wrote {OUT}")
print(f"[INFO] rows (images): {len(merged)}")
print(f"[INFO] unique patients: {merged['subject_id'].nunique()}")
print(f"[INFO] unique studies: {merged['study_id'].nunique()}")
print(f"[INFO] view counts:\n{merged['view'].value_counts()}")
