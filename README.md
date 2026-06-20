# MIMIC-CXR Thoracic Longitudinal Progression

> **Tracking how chest pathologies evolve over time** — an end-to-end pipeline from raw radiology reports to GradCAM visualizations of disease progression, built on [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/).

---

## Table of Contents

- [Overview](#overview)
- [Dataset Statistics](#dataset-statistics)
- [Pipeline](#pipeline)
- [Label Mining Results](#label-mining-results)
- [Progression Analysis](#progression-analysis)
- [Model Performance](#model-performance)
- [GradCAM Visualizations](#gradcam-visualizations)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

This project answers a focused clinical question: **do thoracic conditions improve, worsen, or fluctuate across a patient's imaging history?**

The pipeline runs in three logical phases:

```
Raw MIMIC-CXR reports & DICOMs
        │
        ▼
 ┌──────────────────────┐
 │  1. Label Mining     │  NLP rule engine on radiology reports
 │     (Steps 02–07)    │  → per-study disease labels (0 / 1 / −1)
 └──────────┬───────────┘
            │
            ▼
 ┌──────────────────────┐
 │  2. Vision Model     │  ResNet-18 fine-tuned on 39 k scans
 │     (Steps 08–10)    │  → per-scan probability scores
 └──────────┬───────────┘
            │
            ▼
 ┌──────────────────────┐
 │  3. Progression &    │  Longitudinal trajectory per patient-disease
 │     Visualization    │  + GradCAM at t₀ vs tₙ
 │     (Steps 11–14)    │
 └──────────────────────┘
```

**Target pathologies (8):** effusion · atelectasis · lung opacity · edema · cardiomegaly · pneumonia · consolidation · pneumothorax

---

## Dataset Statistics

All numbers are derived from MIMIC-CXR (PhysioNet). The raw metadata covers the full cohort; the split rows reflect only studies that passed the label-mining and density filters.

### Raw MIMIC-CXR metadata (this cohort)

| Metric | Count |
|--------|------:|
| Total DICOM images | 86,565 |
| Unique patients | 15,000 |
| Unique studies | 52,434 |

### Labelled split (after NLP filtering)

| Split | Scans | Studies | Patients |
|-------|------:|--------:|---------:|
| Train | 39,000 | — | — |
| Val | 8,518 | — | — |
| Test | 8,458 | 6,976 | 2,201 |
| **Total** | **55,976** | — | — |

View types in metadata: **PA**, **Lateral / LL**, **AP (portable)**.

---

## Pipeline

### Step-by-step scripts

| Step | Script | What it does |
|------|--------|--------------|
| 02 | `02_report_miner.py` | Rule-based NLP over IMPRESSION / FINDINGS; outputs `labels_by_study.csv` |
| 03 | `03_make_labels.py` | Resolves uncertain (−1) rows per disease config |
| 04 | `04_build_master_index.py` | Joins DICOM metadata + labels → `master_index.csv` |
| 05 | `05_split_patients_with_paths.py` | Patient-level 70/15/15 split with image paths |
| 06 | `06_add_image_paths.py` | Resolves `.jpg` paths for every DICOM row |
| 07b | `07b_make_dense_labels.py` | Fills label gaps → `final_labels_dense_by_study.csv` |
| 08 | `08_train_multilabel.py` | Fine-tunes ResNet-18; saves best checkpoint by val macro-AUROC |
| 09 | `09_eval_test.py` | Evaluates checkpoint on test split |
| 10 | `10_infer_split.py` | Writes `test_scan_probs.csv` (per-scan probabilities) |
| 11 | `11_progression_report_model.py` | Derives model-based trajectory per patient-disease |
| 12a | `12a_build_report_progression.py` | Derives report-based trajectory per patient-disease |
| 12 | `12_compare_progression.py` | Cross-compares both; writes agreement metrics |
| 14 | `14_make_true_resolution_figures.py` | GradCAM figures at full DICOM resolution for top-25 cases |

---

## Label Mining Results

The report miner (`02_report_miner.py`) parses every `.txt` report in MIMIC-CXR using a curated disease lexicon with negation and uncertainty detection, producing a **3-state label**: present (1), absent (0), uncertain (−1).

### Disease mention frequency across all studies

| Disease | Mentioned | Present | Absent | Uncertain | Present rate |
|---------|----------:|--------:|-------:|----------:|-------------:|
| effusion | 19,897 | 10,565 | 8,294 | 1,038 | 53.1 % |
| atelectasis | 12,629 | 9,025 | 1,836 | 1,768 | 71.5 % |
| lung opacity | 9,288 | 7,241 | 1,852 | 195 | 78.0 % |
| support devices | 7,422 | 6,358 | 1,011 | 53 | 85.7 % |
| edema | 10,942 | 5,782 | 4,664 | 496 | 52.8 % |
| cardiomegaly | 5,909 | 4,339 | 1,426 | 144 | 73.4 % |
| pneumonia | 11,243 | 4,057 | 6,212 | 974 | 36.1 % |
| consolidation | 5,277 | 2,607 | 2,444 | 226 | 49.4 % |
| pneumothorax | 12,089 | 2,141 | 9,848 | 100 | 17.7 % |
| nodule / mass | 2,474 | 1,419 | 920 | 135 | 57.4 % |
| emphysema / COPD | 1,357 | 944 | 329 | 84 | 69.6 % |
| fracture | 1,385 | 613 | 733 | 39 | 44.3 % |

> **Normal studies** (no acute process phrases): 8,597 of 9,281 mentions (92.6 %).

---

## Progression Analysis

Each patient-disease pair is assigned a **longitudinal trajectory** by comparing the label at the first study (t₀) versus the last study (tₙ). Two parallel signals are computed: one from report labels, one from model probability scores.

### Trajectory types

| Trajectory | Definition |
|------------|------------|
| **Normal → Disease (Onset)** | Label 0 at t₀, label 1 at tₙ |
| **Disease → Normal (Resolved)** | Label 1 at t₀, label 0 at tₙ |
| **Fluctuating** | Label alternates across ≥ 3 timepoints |
| **Stable** | No change across all timepoints |
| **Worsened** | Probability monotonically increases (model only) |
| **Improved** | Probability monotonically decreases (model only) |

### Test-set report-label trajectories (2,201 patients · 6,976 studies)

#### Disease → Normal (Resolved)

| Disease | Cases |
|---------|------:|
| effusion | 68 |
| pneumonia | 54 |
| edema | 52 |
| cardiomegaly | 34 |
| lung opacity | 34 |
| atelectasis | 27 |
| pneumothorax | 24 |
| consolidation | 12 |
| **Total** | **305** |

#### Normal → Disease (Onset)

| Disease | Cases |
|---------|------:|
| effusion | 98 |
| edema | 55 |
| pneumonia | 52 |
| atelectasis | 45 |
| lung opacity | 43 |
| consolidation | 31 |
| cardiomegaly | 20 |
| pneumothorax | 8 |
| **Total** | **352** |

**Fluctuating** cases: 759

---

## Model Performance

### Classifier — ResNet-18 (fine-tuned, 5 epochs, AdamW lr=1e-4)

Training used `BCEWithLogitsLoss` (multi-label). Best checkpoint selected by **validation macro-AUROC**, saved to `outputs/models/best_multilabel_resnet18.pt`.

### Progression agreement — model vs. report (binary: Resolved / Not resolved)

| Disease | n cases | Precision | Recall | F1 | Agreement rate |
|---------|--------:|----------:|-------:|---:|---------------:|
| effusion | 249 | 0.645 | 0.294 | 0.404 | 28.9 % |
| edema | 151 | 0.667 | 0.231 | 0.343 | 21.2 % |
| cardiomegaly | 83 | 0.600 | 0.176 | 0.273 | 9.6 % |
| pneumothorax | 62 | 0.750 | 0.125 | 0.214 | 4.8 % |
| pneumonia | 141 | 0.625 | 0.093 | 0.161 | 9.2 % |
| consolidation | 55 | 1.000 | 0.083 | 0.154 | 9.1 % |
| lung opacity | 111 | 0.500 | 0.088 | 0.150 | 4.5 % |
| atelectasis | 121 | 0.222 | 0.074 | 0.111 | 9.9 % |

> **Interpretation:** High precision / low recall across diseases indicates the model is conservative in labelling resolution events — expected for a single-scan classifier without explicit temporal supervision. Effusion shows the strongest F1 (0.40), consistent with it being the most visually distinctive and frequently-labelled pathology.

---

## GradCAM Visualizations

For the top 25 progression cases (largest model-score delta, `min_delta = 0.15`), three images are saved per timepoint at **full DICOM resolution**:

| File | Description |
|------|-------------|
| `original.png` | Raw chest X-ray cropped to view |
| `heatmap.png` | GradCAM overlay (jet colormap) on the original |
| `zoom_bbox.png` | Bounding-box zoom of the peak activation region |

Figures are organised as:

```
outputs/figures_true_resolution/
└── p{subject_id}/
    └── {disease}/
        └── case_{NNN}/
            ├── meta.csv          ← p_first, p_last, delta, image paths
            ├── t0/               ← baseline study
            │   ├── original.png
            │   ├── heatmap.png
            │   └── zoom_bbox.png
            └── tN/               ← last study
                ├── original.png
                ├── heatmap.png
                └── zoom_bbox.png
```

### Sample cases

#### Effusion resolved — patient p11632236 (case_000)

Model score: **0.915 → 0.239** (Δ = −0.676)

| Timepoint | Original | GradCAM Heatmap | Zoomed Region |
|-----------|----------|-----------------|---------------|
| **t₀ (baseline)** | ![t0 original](outputs/figures_true_resolution/p11632236/effusion/case_000/t0/original.png) | ![t0 heatmap](outputs/figures_true_resolution/p11632236/effusion/case_000/t0/heatmap.png) | ![t0 zoom](outputs/figures_true_resolution/p11632236/effusion/case_000/t0/zoom_bbox.png) |
| **tₙ (last visit)** | ![tN original](outputs/figures_true_resolution/p11632236/effusion/case_000/tN/original.png) | ![tN heatmap](outputs/figures_true_resolution/p11632236/effusion/case_000/tN/heatmap.png) | ![tN zoom](outputs/figures_true_resolution/p11632236/effusion/case_000/tN/zoom_bbox.png) |

#### Edema resolved — patient p19792891 (case_004)

| Timepoint | Original | GradCAM Heatmap | Zoomed Region |
|-----------|----------|-----------------|---------------|
| **t₀ (baseline)** | ![t0 original](outputs/figures_true_resolution/p19792891/edema/case_004/t0/original.png) | ![t0 heatmap](outputs/figures_true_resolution/p19792891/edema/case_004/t0/heatmap.png) | ![t0 zoom](outputs/figures_true_resolution/p19792891/edema/case_004/t0/zoom_bbox.png) |
| **tₙ (last visit)** | ![tN original](outputs/figures_true_resolution/p19792891/edema/case_004/tN/original.png) | ![tN heatmap](outputs/figures_true_resolution/p19792891/edema/case_004/tN/heatmap.png) | ![tN zoom](outputs/figures_true_resolution/p19792891/edema/case_004/tN/zoom_bbox.png) |

#### Pneumonia resolved — patient p19193156 (case_007)

| Timepoint | Original | GradCAM Heatmap | Zoomed Region |
|-----------|----------|-----------------|---------------|
| **t₀ (baseline)** | ![t0 original](outputs/figures_true_resolution/p19193156/pneumonia/case_007/t0/original.png) | ![t0 heatmap](outputs/figures_true_resolution/p19193156/pneumonia/case_007/t0/heatmap.png) | ![t0 zoom](outputs/figures_true_resolution/p19193156/pneumonia/case_007/t0/zoom_bbox.png) |
| **tₙ (last visit)** | ![tN original](outputs/figures_true_resolution/p19193156/pneumonia/case_007/tN/original.png) | ![tN heatmap](outputs/figures_true_resolution/p19193156/pneumonia/case_007/tN/heatmap.png) | ![tN zoom](outputs/figures_true_resolution/p19193156/pneumonia/case_007/tN/zoom_bbox.png) |

#### Pneumothorax — patient p15690303 (case_022)

| Timepoint | Original | GradCAM Heatmap | Zoomed Region |
|-----------|----------|-----------------|---------------|
| **t₀ (baseline)** | ![t0 original](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/t0/original.png) | ![t0 heatmap](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/t0/heatmap.png) | ![t0 zoom](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/t0/zoom_bbox.png) |
| **tₙ (last visit)** | ![tN original](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/tN/original.png) | ![tN heatmap](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/tN/heatmap.png) | ![tN zoom](outputs/figures_true_resolution/p15690303/pneumothorax/case_022/tN/zoom_bbox.png) |

> All 25 cases span 6 pathologies: **cardiomegaly** (2), **edema** (5), **effusion** (13), **lung opacity** (1), **pneumonia** (2), **pneumothorax** (1). Full listing in `outputs/figures_true_resolution/`.

---

## Installation

### 1. Data access

Apply for credentialed access to MIMIC-CXR on [PhysioNet](https://physionet.org/content/mimic-cxr/2.0.0/). After download, set the three root paths in `data/raw/dataset_paths.txt`:

```
MIMIC_CXR_ROOT=/path/to/mimic-cxr-dataset
REPORTS_ROOT=/path/to/mimic-cxr-dataset/mimic-cxr-reports/files
IMAGES_ROOT=/path/to/mimic-cxr-dataset/mimic-cxr-jpg/files
```

### 2. Python environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install torch torchvision \
            pandas scikit-learn \
            Pillow pyyaml opencv-python
```

Python ≥ 3.10 and PyTorch ≥ 2.0 recommended. CUDA optional — training runs on CPU but is significantly slower.

---

## Running the Pipeline

Run scripts in order from the project root:

```bash
# 1. Mine labels from reports
python src/02_report_miner.py \
  --reports_root $REPORTS_ROOT \
  --metadata_csv data/metadata/metadata.csv \
  --out_dir outputs/labels

# 2. Finalize labels
python src/03_make_labels.py
python src/07b_make_dense_labels.py

# 3. Build master index + add image paths
python src/04_build_master_index.py
python src/06_add_image_paths.py

# 4. Patient-level split (70 / 15 / 15)
python src/05_split_patients_with_paths.py

# 5. Sanity check
python src/07_dataset_sanity.py

# 6. Train classifier (ResNet-18, multi-label)
python src/08_train_multilabel.py \
  --epochs 5 \
  --batch_size 32 \
  --lr 1e-4

# 7. Evaluate and infer probabilities
python src/09_eval_test.py
python src/10_infer_split.py

# 8. Build progression trajectories
python src/12a_build_report_progression.py
python src/11_progression_report_model.py

# 9. Compare report vs model progression
python src/12_compare_progression.py

# 10. Generate GradCAM figures (top 25 cases, Δ ≥ 0.15)
python src/14_make_true_resolution_figures.py \
  --top_k 25 \
  --min_delta 0.15
```

---

## Configuration

`configs/diseases.yaml` controls which pathologies are included in training and how uncertain labels are treated:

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

uncertain_value: -1   # rows with uncertain labels are excluded during training
present_value: 1
absent_value: 0
```

---

## Project Structure

```
thorasic_longitudinal_0/
├── configs/
│   └── diseases.yaml
├── data/
│   ├── metadata/
│   │   └── metadata.csv              ← MIMIC-CXR DICOM metadata
│   └── raw/
│       └── dataset_paths.txt         ← local dataset roots (not committed)
├── outputs/
│   ├── labels/
│   │   ├── labels_by_study.csv
│   │   ├── final_labels_by_study.csv
│   │   ├── final_labels_dense_by_study.csv
│   │   ├── disease_frequency.csv
│   │   └── discovered_terms.csv
│   ├── index/
│   │   ├── master_index.csv
│   │   └── master_index_with_paths.csv
│   ├── splits/
│   │   ├── train.csv                 ← 39,000 scans
│   │   ├── val.csv                   ← 8,518 scans
│   │   └── test.csv                  ← 8,458 scans
│   ├── models/
│   │   └── best_multilabel_resnet18.pt
│   ├── predictions/
│   │   └── test_scan_probs.csv
│   ├── progression/
│   │   ├── report_progression_by_patient_disease.csv
│   │   ├── disease_to_normal.csv
│   │   ├── normal_to_disease.csv
│   │   ├── fluctuating.csv
│   │   └── progression_summary.txt
│   ├── progression_model/
│   │   └── model_progression_by_patient_disease.csv
│   ├── agreement/
│   │   ├── progression_agreement_summary.csv
│   │   └── progression_agreement_detailed.csv
│   └── figures_true_resolution/      ← GradCAM PNGs (25 cases × 2 timepoints × 3 views)
└── src/
    ├── 02_report_miner.py
    ├── 03_make_labels.py
    ├── 04_build_master_index.py
    ├── 05_Split_Patients.py
    ├── 05_split_patients_with_paths.py
    ├── 05b_progression_scan.py
    ├── 06_add_image_paths.py
    ├── 07_dataset_sanity.py
    ├── 07b_ make_dense_labels.py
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

## License

Source code is released for research and educational use.

MIMIC-CXR data is governed by its own [PhysioNet Data Use Agreement](https://physionet.org/content/mimic-cxr/2.0.0/) — credentialed access and CITI training required. **No patient data is committed to this repository.**
