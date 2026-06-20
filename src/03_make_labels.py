import yaml
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Resolve project root robustly
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# paths
LABELS_IN = PROJECT_ROOT / "outputs" / "labels" / "labels_by_study.csv"
CONFIG = PROJECT_ROOT / "configs" / "diseases.yaml"
LABELS_OUT = PROJECT_ROOT / "outputs" / "labels" / "final_labels_by_study.csv"

LABELS_OUT.parent.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# load config
# --------------------------------------------------
with open(CONFIG, "r") as f:
    cfg = yaml.safe_load(f)

DISEASES = cfg["target_diseases"]
UNCERTAIN = cfg["uncertain_value"]

# --------------------------------------------------
# load labels
# --------------------------------------------------
df = pd.read_csv(LABELS_IN)

# keep id columns
id_cols = ["study_id", "report_path", "text_source"]
keep_cols = id_cols + DISEASES
df = df[keep_cols]

# --------------------------------------------------
# replace uncertain values with NaN
# --------------------------------------------------
for d in DISEASES:
    df.loc[df[d] == UNCERTAIN, d] = pd.NA

# --------------------------------------------------
# save output
# --------------------------------------------------
df.to_csv(LABELS_OUT, index=False)
print(f"[OK] wrote {LABELS_OUT}")
