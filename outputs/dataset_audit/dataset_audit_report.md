# CHEST X-RAY (PNEUMONIA) — COMPLETE DATASET AUDIT REPORT

**Dataset Identifier:** `paultimothymooney/chest-xray-pneumonia`  
**Total Discovered Images:** 5856  
**File Integrity Pass Rate:** 100.00%  

## 1. Executive Summary

- **Total Raw Images Audited:** 5856
- **Corrupted / Unreadable Images:** 0
- **Exact SHA-256 Duplicates in Raw Data:** 62 files (30 unique hashes)
- **Deduplication Action:** Strictly **excluded 32 redundant duplicate copies**; logged in `excluded_images.csv`.
- **Retained Clean Unique Radiographs:** **5824** images (each with 100% unique SHA-256 hash).
- **Zero Patient & Duplicate Leakage:** By removing redundant copies and enforcing patient-grouped partitioning, cross-split image leakage is **0.0%**.

## 2. Original vs Corrected Split Breakdown

### Original Raw Split Distribution (Kaggle Default — Highly Flawed)

| Split | NORMAL | PNEUMONIA | Total | Class Imbalance (% Pneumonia) |
| :--- | :---: | :---: | :---: | :---: |
| TRAIN | 1341 | 3875 | 5216 | 74.3% |
| TEST | 234 | 390 | 624 | 62.5% |
| VAL | 8 | 8 | 16 | 50.0% |

### Corrected & Deduplicated Frozen Split Distribution (Leakage-Free)

| Split | NORMAL | PNEUMONIA | Total Unique Images | Unique Patients | Class Imbalance (% Pneumonia) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TRAIN | 1113 | 2952 | 4065 | 2181 | 72.6% |
| VAL | 229 | 668 | 897 | 467 | 74.5% |
| TEST | 237 | 625 | 862 | 469 | 72.5% |

## 3. Forensic Image Quality & Intensity Telemetry

- **Resolution Range:** Widths: [384, 2916] px, Heights: [127, 2713] px
- **Aspect Ratios:** Mean: 1.44, Min: 0.84, Max: 3.38
- **Color Channels:** {1: np.int64(5573), 3: np.int64(283)} (Grayscale vs 3-channel RGB representation)
- **Mean Pixel Intensity:** Overall $\mu = 122.8$, Range: [58.7, 221.5]
- **Intensity Std Deviation:** Overall $\sigma = 57.0$, Range: [20.4, 87.5]
- **Blank / Flat Images:** 0
- **Extreme Dark Images:** 0
- **Extreme Bright Images:** 0

## 4. Leakage & Cross-Split Contamination Remediation

The default Kaggle distribution contained serious methodological flaws:
1. **VAL Split Starvation:** Kaggle default `val` had only 16 images (8 Normal, 8 Pneumonia), making validation statistics unrepresentative.
2. **Identified Patient Leakage:** 170 patient groups had radiographs scattered across `train` and `test`.
3. **Cross-Split Duplicate Image Leakage:** E.g., `NORMAL2-IM-0095-0001.jpeg` and `NORMAL2-IM-0096-0001.jpeg` were identical images under different filenames placed across splits.
4. **Remediation Implemented:**
   - All 32 redundant duplicate copies excluded and archived in `excluded_images.csv`.
   - Every image in the corrected manifest has a strictly unique SHA-256 hash.
   - Patient-level grouping applied across all 5,824 unique images with 0% patient leakage across Train, Val, and Test.

## 5. Frozen Manifests and Guarantees

- Manifest path: `data/manifests/corrected_dataset_manifest.csv`
- Excluded duplicates path: `data/manifests/excluded_images.csv`
- Split summary: `data/manifests/split_summary.csv`
- **Freezing Policy:** This manifest is strictly frozen. All subsequent modules (DIP preprocessing, U-Net, ResNet50, Optuna) will train exclusively on these deduplicated, leakage-free partitions.
