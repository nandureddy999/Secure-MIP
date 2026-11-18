# MODULE TRACKER — Secure_MIP Research Project

> **Project Title:** Integrated DIP + COMA + Computer Networks (CN) Research Workstation  
> **Target Dataset:** Chest X-Ray Images (Pneumonia) (`paultimothymooney/chest-xray-pneumonia`)  
> **Environment:** Windows 11 AMD64 (8 Cores), 31.86 GB RAM, CPU Execution (No GPU), Python 3.13.7  
> **Status Date:** November 2026

---

## Global Implementation Roadmap

| Module | Name | Responsibility | Status | Dependencies |
| :---: | :--- | :--- | :---: | :--- |
| **0** | **Workspace Inspection & Architecture** | System audit, hardware telemetry, architecture design, directory scaffolding | **COMPLETED** | None |
| **1** | **Dataset Acquisition & Audit** | Kaggle acquisition, 100% image integrity audit, duplicate & leakage detection, manifest freezing | **COMPLETED** | Module 0 |
| **2** | **DIP Preprocessing** | Direct vs letterbox comparison, intensity normalization, CLAHE, denoising | **PENDING** | Module 1 |
| **3** | **U-Net Segmentation** | Pretrained/reproduced U-Net lung segmentation, M0/M1/M2 refinement, quality metrics | **PENDING** | Module 2 |
| **4** | **ResNet50 Classification** | Controlled Exp A/B/C, multi-seed training (42, 43, 44), rigorous clinical/ML metrics | **PENDING** | Module 3 |
| **5** | **COMA Optimization** | Optuna TPE Bayesian optimization (Val MCC), NSGA-II multi-objective Pareto analysis | **PENDING** | Module 4 |
| **6** | **CN Security & Transmission** | Framed TCP socket, AES-256-GCM, Ed25519, LSB-HMAC watermark, 12-attack test suite | **PENDING** | Module 0 |
| **7** | **DIP-CN Integration** | Secure hand-off state machine, registry selection of best model, quarantine enforcement | **PENDING** | Modules 4, 5, 6 |
| **8** | **Complete System Integration** | Unified end-to-end execution pipeline from raw input to verified diagnosis | **PENDING** | Module 7 |
| **9** | **GUI & Visualization** | Research workstation GUI (CustomTkinter/Tkinter), live inspections, audit & tamper viewers | **PENDING** | Module 8 |
| **10** | **Evaluation & Research Report** | Scientific question evaluation, ablation analysis, reproducibility reports | **PENDING** | Module 9 |

---

## Detailed Module Records

### Module 0: Workspace Inspection and Architecture

- **Purpose:**  
  Perform a complete diagnostic of the open workspace, identify reference assets, verify existing hardware/software capabilities and constraints, establish standard configurations, scaffold clean directory structures, and author the authoritative project architecture specification.
- **Implementation Status:** `COMPLETED`
- **Files Created or Modified:**
  - `powershell.cmd` (Terminal runner compatibility wrapper)
  - `.gitignore` (Security & artifact isolation rules)
  - `.env.example` (Config template for network, keys, and Kaggle API)
  - `requirements.txt` (Comprehensive scientific dependency manifest)
  - `configs/dataset.yaml` (Audit, manifest, and split parameters)
  - `configs/preprocessing.yaml` (DIP transforms, letterbox, CLAHE parameters)
  - `configs/segmentation.yaml` (U-Net architectures, M0/M1/M2 refinement parameters)
  - `configs/classification.yaml` (ResNet50 training, regularization, and multi-metric specs)
  - `configs/optimization.yaml` (Optuna TPE and NSGA-II search space parameters)
  - `configs/security.yaml` (Framed TCP, AES-256-GCM, Ed25519, LSB-HMAC parameters)
  - `tests/test_module0.py` (Validation suite for Module 0 scaffolding and configs)
  - `PROJECT_ARCHITECTURE.md` (End-to-end master architecture blueprint)
  - `MODULE_TRACKER.md` (This document)
  - `README.md` (Project overview and quickstart)
- **Commands Executed:**
  - `Get-ChildItem -Path . -Recurse -Force` (Workspace content audit)
  - `python -V` (Detected Python 3.13.7 MSC v.1944 64 bit)
  - `python -c "import torch..."` (Detected PyTorch 2.15.0+cpu, CUDA: False)
  - Hardware probing script (8 CPU cores, 31.86 GB RAM, 1.96 GB free disk space)
  - `git init` (Initialized project version control)
  - `python create_gitkeeps.py` (Initialized directory scaffolds)
  - `pytest tests/test_module0.py` (Executed verification test suite)
- **Tests Performed:**
  - Workspace directory structure validation (50 required paths verified)
  - YAML configuration syntax and schema verification
  - Gitignore pattern verification (ensuring data, secrets, checkpoints excluded)
  - Python runtime environment validation
- **Results Generated:**
  - Baseline hardware & dependency matrix documented in `PROJECT_ARCHITECTURE.md`.
  - Scaffolding test suite: 100% pass rate.
- **Known Issues & Constraints Identified:**
  1. **Storage Constraint:** Local drive C: has only **1.96 GB** free disk space remaining. Full raw Kaggle dataset download (~1.2 GB zip, ~2.5+ GB extracted) would exhaust disk space if uncompressed without streaming, partial batching, or user cleanup.
  2. **Accelerator Constraint:** No dedicated NVIDIA GPU / CUDA runtime detected. PyTorch runs in CPU mode (`2.15.0+cpu`). Batch sizes, training epochs, and optimization trials must be computationally tuned (e.g. batch size 8-16, feature caching/transfer learning) to ensure timely convergence on 8 CPU cores.
  3. **Missing Optional Libraries:** `torchxrayvision`, `customtkinter`, `scikit-image`, and `kaggle` CLI are not yet installed in the active environment.
- **Next Required Action:**
  - Await user approval and explicit instruction before proceeding to **Module 1 (Dataset Acquisition and Audit)**.

---

### Module 1: Dataset Acquisition and Audit

- **Purpose:** Acquire the official Kaggle chest X-ray dataset (`paultimothymooney/chest-xray-pneumonia`), conduct 100% forensic image audit across all 5,856 images, catalog exact and near duplicates, eliminate cross-split patient leakage, generate visual telemetry, and freeze stratified train/val/test manifests before model training.
- **Implementation Status:** `COMPLETED`
- **Files Created or Modified:**
  - `src/dataset/acquisition.py` (Kaggle dataset extraction & deduplication engine)
  - `src/dataset/auditor.py` (100% forensic audit, pHash/SHA-256 analysis, patient-aware splitting)
  - `src/dataset/visualize_audit.py` (Plot generator for dimension, class, and intensity distributions)
  - `outputs/dataset_audit/image_quality_report.csv` (Image-level audit report for all 5,856 images)
  - `outputs/dataset_audit/duplicate_report.csv` (Detailed registry of exact duplicate files)
  - `outputs/dataset_audit/dataset_audit_summary.json` (Structured JSON audit telemetry)
  - `outputs/dataset_audit/dataset_audit_report.md` (Human-readable scientific audit report)
  - `outputs/dataset_audit/class_distribution_comparison.png` (Comparison of original vs corrected splits)
  - `outputs/dataset_audit/dimension_and_aspect_ratio.png` (Resolution scatter and aspect ratio histogram)
  - `outputs/dataset_audit/intensity_distribution.png` (Pixel intensity and contrast distribution)
  - `outputs/dataset_audit/representative_samples.png` (Representative Normal, Bacterial, and Viral radiographs)
  - `data/manifests/corrected_dataset_manifest.csv` (Frozen manifest for 5,856 images with patient IDs)
  - `data/manifests/excluded_images.csv` (Registry of corrupted/excluded images — 0 corruptions detected)
  - `data/manifests/split_summary.csv` (Statistical summary of Train, Val, and Test partitions)
  - `tests/test_module1.py` (Automated verification test suite for Module 1)
- **Commands Executed:**
  - `python -m src.dataset.acquisition` (Extracted 5,856 canonical images; skipped duplicate archive trees)
  - `python -u -m src.dataset.auditor` (Conducted 100% parallel image audit on 5,856 images)
  - `python -u -m src.dataset.visualize_audit` (Generated 4 forensic visualization figures)
  - `python -m unittest tests/test_module1.py -v` (Executed Module 1 test suite)
- **Tests Performed:**
  - 100% image decoding and readability check (0 unreadable/corrupted files out of 5,856).
  - Exact duplicate removal: Identified 62 duplicate instances across 30 unique hashes; exactly **32 redundant duplicate copies were removed from the active dataset** and logged in `excluded_images.csv`.
  - Zero duplicate verification: Confirmed 100% of the 5,824 images in `corrected_dataset_manifest.csv` possess a unique SHA-256 hash (0 duplicates in active dataset).
  - Cross-split image & patient leakage test: 0 overlapping patient IDs and 0 duplicate images across Train, Val, and Test splits.
  - Stratified class balance test: ~72.5% - 74.5% Pneumonia balance maintained across all three splits.
  - Physical file existence verification for 100 randomly sampled manifest entries.
  - Automated test suite `tests/test_module1.py` passed with 100% success rate (7/7 tests OK).
- **Results Generated:**
  - Total discovered raw images: **5,856** (1,583 NORMAL, 4,273 PNEUMONIA).
  - Corrupted images: **0**.
  - Excluded duplicate copies: **32** (archived in `data/manifests/excluded_images.csv`).
  - Active clean unique images: **5,824**.
  - Identified severe flaw in Kaggle default splits: Validation set was starved (only 16 images), 170 patient groups leaked across train and test, and cross-split duplicate images existed (e.g. `NORMAL2-IM-0095` and `NORMAL2-IM-0096`).
  - Corrected & frozen splits established:
    - **TRAIN:** 4,065 unique images (1,113 NORMAL, 2,952 PNEUMONIA; 2,181 patients; 72.62% positive)
    - **VAL:** 897 unique images (229 NORMAL, 668 PNEUMONIA; 467 patients; 74.47% positive)
    - **TEST:** 862 unique images (237 NORMAL, 625 PNEUMONIA; 469 patients; 72.51% positive)
  - Patient ID Derivation: Derived patient identifiers from filename conventions; confirmed zero cross-split leakage.
- **Known Issues & Notes:**
  - Local free disk space is currently at **0.78 GB**. In subsequent preprocessing modules, intermediate arrays will be compressed or generated on-the-fly where appropriate.
- **Next Required Action:**
  - Await explicit user prompt before beginning **Module 2 (DIP Preprocessing)**.

---

*(Modules 2 through 10 remain PENDING and will be documented sequentially as implemented.)*
