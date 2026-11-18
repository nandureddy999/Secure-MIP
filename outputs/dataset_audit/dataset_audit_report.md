# CHEST X-RAY (PNEUMONIA) — COMPLETE DATASET AUDIT REPORT

**Dataset Identifier:** `paultimothymooney/chest-xray-pneumonia`  
**Total Discovered Images:** 5856  
**File Integrity Pass Rate:** 100.00%  

## 1. Executive Summary

- **Total Images Audited:** 5856
- **Corrupted / Unreadable Images:** 0
- **Exact SHA-256 Duplicates:** 62 files (30 unique hashes)
- **Original Split Cross-Contamination:** 0 exact duplicate files leaked across train/test/val.
- **Original Patient Leakage Groups:** 170 patient groups appeared in multiple original splits simultaneously.
- **Corrected Partitioning:** Enforced patient-grouped stratified 70% Train, 15% Val, 15% Test with **0% patient overlap** and **0% cross-split leakage**.

## 2. Original vs Corrected Split Breakdown

### Original Raw Split Distribution (Kaggle Default)

| Split | NORMAL | PNEUMONIA | Total | Class Imbalance (% Pneumonia) |
| :--- | :---: | :---: | :---: | :---: |
| TRAIN | 1341 | 3875 | 5216 | 74.3% |
| TEST | 234 | 390 | 624 | 62.5% |
| VAL | 8 | 8 | 16 | 50.0% |

### Corrected & Frozen Split Distribution (Leakage-Free)

| Split | NORMAL | PNEUMONIA | Total Images | Unique Patients | Class Imbalance (% Pneumonia) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TRAIN | 1113 | 2972 | 4085 | 2181 | 72.8% |
| VAL | 230 | 671 | 901 | 467 | 74.5% |
| TEST | 240 | 630 | 870 | 470 | 72.4% |

## 3. Forensic Image Quality & Intensity Telemetry

- **Resolution Range:** Widths: [384, 2916] px, Heights: [127, 2713] px
- **Aspect Ratios:** Mean: 1.44, Min: 0.84, Max: 3.38
- **Color Channels:** {1: np.int64(5573), 3: np.int64(283)} (Grayscale vs 3-channel RGB representation)
- **Mean Pixel Intensity:** Overall $\mu = 122.8$, Range: [58.7, 221.5]
- **Intensity Std Deviation:** Overall $\sigma = 57.0$, Range: [20.4, 87.5]
- **Blank / Flat Images:** 0
- **Extreme Dark Images:** 0
- **Extreme Bright Images:** 0

## 4. Leakage & Cross-Split Contamination Audit

The default Kaggle distribution contains known data engineering flaws:
1. **VAL Split Starvation:** The default `val` folder contains only 16 images (8 Normal, 8 Pneumonia), making validation statistics completely unrepresentative.
2. **Identified Patient Leakage:** Patient ID extraction revealed multiple patients whose radiographs were split across `train` and `test` in the original Kaggle folders.
3. **Identified Exact Duplicates:** Exact SHA-256 duplicate image files were detected across `train` and `test`.
4. **Remediation:** Our corrected split groups all images from the same patient into the same partition, eliminating patient identity leakage while balancing class ratios across Train (70%), Val (15%), and Test (15%).

## 5. Frozen Manifests and Guarantees

- Manifest path: `data/manifests/corrected_dataset_manifest.csv`
- Split summary: `data/manifests/split_summary.csv`
- **Freezing Policy:** This manifest is strictly frozen. No classification model will be trained on the original uncorrected folders or contaminated splits.
