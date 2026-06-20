# Thoracic Longitudinal Disease Progression

A end-to-end pipeline for mining, labeling, modeling, and visualizing longitudinal disease progression in chest X-rays using the [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/) dataset.

---

## Overview

This project answers a key clinical question: **how do thoracic pathologies evolve over a patient's imaging history?** Starting from raw radiology reports and DICOM images, the pipeline:

1. Mines free-text radiology reports to extract structured disease labels
2. Trains a multi-label ResNet-18 classifier on the labeled images
3. Tracks per-patient disease trajectories across time-ordered studies
4. Compares model-predicted progression against report-derived ground truth
5. Generates publication-quality GradCAM figures showing disease regions at the first and last study timepoints

**Target pathologies:** effusion, atelectasis, lung opacity, edema, cardiomegaly, pneumonia, consolidation, pneumothorax

---

## Repository Layout

```
thorasic_longitudinal_0/
├── configs/
│   └── diseases.yaml              # Disease list and label encoding (-1/0/1)
├── data/
│   ├── metadata/
│   │   └── metadata.csv           # MIMIC-CXR DICOM metadata (view, date, patient IDs)
│   └── raw/
│       └── dataset_paths.txt      # Local paths to MIMIC-CXR roots (not committed)
├── outputs/
│   ├── labels/                    # Mined labels per study
│   ├── index/                     # Master index joining metadata + labels + image paths
│   ├── splits/                    # Train / val / test CSVs (patient-level split)
│   ├── models/                    # Saved best checkpoint (ResNet-18)
│   ├── predictions/               # Per-scan model probability scores
│   ├── progression/               # Report-derived progression trajectories
│   ├── progression_model/         # Model-derived progression trajectories
│   ├── agreement/                 # Cross-comparison of report vs. model trends
│   └── figures_true_resolution/   # GradCAM visualizations at full resolution
└── src/
    ├── 02_report_miner.py
    ├── 03_make_labels.py
    ├── 04_build_master_index.py
    ├── 05_Split_Patients.py
    ├── 05_split_patients_with_paths.py
    ├── 05b_progression_scan.py
    ├── 06_add_image_paths.py
    ├── 07_dataset_sanity.py
    ├── 07b_make_dense_labels.py
    ├── 08_train_multilabel.py
    ├── 09_eval_test.py
    ├── 10_infer_split.py
    ├── 11_progression_report_model.py
    ├── 12a_build_report_progression.py
    ├── 12_compare_progression.py
    ├── 14_make_true_resolution_figures.py
    ├── dataset.py
    └── gradcam_bbox_zoom.py
```

---

## Prerequisites

### Data

Request access to MIMIC-CXR on [PhysioNet](https://physionet.org/content/mimic-cxr/2.0.0/) (credentialed access required). After downloading, set the three paths in `data/raw/dataset_paths.txt`:

```
MIMIC_CXR_ROOT=<path-to-mimic-cxr-dataset>
REPORTS_ROOT=<path>/mimic-cxr-reports/files
IMAGES_ROOT=<path>/mimic-cxr-jpg/files
```

### Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision pandas scikit-learn Pillow pyyaml opencv-python
```

Python 3.10+ and PyTorch 2.x are recommended. CUDA is optional but speeds up training.

---

## Pipeline

Run the numbered scripts in order from the project root.

### Step 1 — Mine radiology reports

```bash
python src/02_report_miner.py \
  --reports_root $REPORTS_ROOT \
  --metadata_csv data/metadata/metadata.csv \
  --out_dir outputs/labels
```

Parses `IMPRESSION` / `FINDINGS` sections of each `.txt` report. Applies a rule-based disease lexicon with negation and uncertainty detection (3-state: present=1, absent=0, uncertain=-1). Outputs:
- `outputs/labels/labels_by_study.csv`
- `outputs/labels/disease_frequency.csv`
- `outputs/labels/discovered_terms.csv`

### Step 2 — Finalize labels

```bash
python src/03_make_labels.py
python src/07b_make_dense_labels.py
```

Resolves uncertain labels and produces `final_labels_dense_by_study.csv` used downstream.

### Step 3 — Build master index

```bash
python src/04_build_master_index.py
python src/06_add_image_paths.py
```

Joins DICOM metadata with study-level labels and resolves image file paths into `outputs/index/master_index_with_paths.csv`.

### Step 4 — Patient-level split

```bash
python src/05_split_patients_with_paths.py
```

Splits patients (not images) 70 / 15 / 15 into `outputs/splits/{train,val,test}.csv`, preventing data leakage across splits.

### Step 5 — Train the classifier

```bash
python src/08_train_multilabel.py \
  --epochs 5 \
  --batch_size 32 \
  --lr 1e-4
```

Fine-tunes a pre-trained **ResNet-18** with a multi-label head (8 outputs) using `BCEWithLogitsLoss`. Saves the best checkpoint by validation macro-AUROC to `outputs/models/best_multilabel_resnet18.pt`.

### Step 6 — Evaluate and infer

```bash
python src/09_eval_test.py
python src/10_infer_split.py
```

Generates per-scan probability scores in `outputs/predictions/test_scan_probs.csv`.

### Step 7 — Progression analysis

```bash
python src/12a_build_report_progression.py    # report-derived trajectories
python src/11_progression_report_model.py     # model-derived trajectories
python src/12_compare_progression.py          # cross-comparison + agreement metrics
```

For each patient–disease pair, classifies the trajectory as **Onset**, **Resolved**, **Worsened**, **Improved**, **Stable**, or **Fluctuating**. Agreement between report-derived and model-derived labels is measured with precision, recall, and F1 (binary: resolved vs. not resolved).

### Step 8 — Generate figures

```bash
python src/14_make_true_resolution_figures.py \
  --top_k 25 \
  --min_delta 0.15
```

For the top-K progression cases with the largest model-score delta, renders side-by-side GradCAM heatmaps at **full DICOM resolution** for the baseline (t₀) and final (tₙ) visits.

---

## Key Results

### Test-set progression (report labels, n=2,201 patients, 6,976 studies)

| Trajectory       | Count |
|------------------|------:|
| Normal → Disease |   352 |
| Disease → Normal |   305 |
| Fluctuating      |   759 |

Top diseases by onset frequency: **effusion** (98), edema (55), pneumonia (52).

### Model vs. report progression agreement

| Disease       | n cases | Precision | Recall | F1   | Agreement rate |
|---------------|--------:|----------:|-------:|-----:|---------------:|
| effusion      |     249 |      0.65 |   0.29 | 0.40 |           0.29 |
| edema         |     151 |      0.67 |   0.23 | 0.34 |           0.21 |
| cardiomegaly  |      83 |      0.60 |   0.18 | 0.27 |           0.10 |
| pneumothorax  |      62 |      0.75 |   0.13 | 0.21 |           0.05 |
| pneumonia     |     141 |      0.63 |   0.09 | 0.16 |           0.09 |
| consolidation |      55 |      1.00 |   0.08 | 0.15 |           0.09 |
| lung_opacity  |     111 |      0.50 |   0.09 | 0.15 |           0.05 |
| atelectasis   |     121 |      0.22 |   0.07 | 0.11 |           0.10 |

High precision but low recall indicates the model is conservative in labeling improvement — a known property of classifiers trained on individual scans without explicit temporal supervision.

---

## Configuration

`configs/diseases.yaml` controls which diseases are included in training and how uncertain labels are handled:

```yaml
target_diseases:
  - effusion
  - atelectasis
  - lung_opacity
  - edema
  - cardiomegaly
  - pneumonia
  - consolidation
  - pneumothorax

uncertain_value: -1   # rows with uncertain labels are excluded from training
present_value: 1
absent_value: 0
```

---

## Notes

- **Data access:** MIMIC-CXR requires a PhysioNet credentialed account and completion of the required training. This repository contains no patient data.
- **Label source:** Report-derived labels are produced by rule-based NLP, not CheXpert. For a direct comparison with CheXpert labels, substitute `final_labels_dense_by_study.csv` with the official CheXpert output.
- **Model:** ResNet-18 was chosen for reproducibility and speed. Replacing `build_model()` in `08_train_multilabel.py` with DenseNet-121 or a vision transformer is straightforward.
- **Reproducibility:** The patient-level split is deterministic (fixed `random_state`). Re-running any step from the same split CSV produces identical results given the same PyTorch seed.

---

## License

This code is released for research purposes. MIMIC-CXR data is subject to its own [PhysioNet Data Use Agreement](https://physionet.org/content/mimic-cxr/2.0.0/).
