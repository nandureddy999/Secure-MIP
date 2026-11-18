# PROJECT ARCHITECTURE SPECIFICATION
## Integrated DIP + COMA + Computer Networks (CN) Research Workstation

**Document Version:** 1.0.0  
**Project Root:** `c:\Users\Lenovo\Secure_MIP`  
**Classification Target:** Chest X-Ray Images (NORMAL vs PNEUMONIA)  
**Primary Research Goal:** Build an end-to-end, scientifically defensible medical imaging platform integrating secure network transmission, digital image processing, deep lung segmentation, classification, and mathematical hyperparameter optimization.

---

## 1. Executive Summary & Design Principles

The **Secure_MIP** platform unites three computational disciplines into a singular, cohesive clinical-research workflow:
1. **Computer Networks & Security (CN):** Verifiable end-to-end transport of medical radiography over TCP sockets using AES-256-GCM authenticated encryption, Ed25519 elliptic-curve signatures, replay nonce protection, and fragile block-based LSB-HMAC watermarking with tamper localization.
2. **Digital Image Processing (DIP):** Anatomical aspect-ratio preserving letterboxing (512×512), adaptive contrast enhancement (CLAHE), and deep U-Net lung segmentation with morphological refinement (M0 raw, M1 connected components, M2 closing).
3. **Computational Optimization Methods & Algorithms (COMA):** Tree-structured Parzen Estimator (TPE) Bayesian optimization and NSGA-II Pareto multi-objective search balancing diagnostic sensitivity, specificity, Matthews Correlation Coefficient (MCC), and computational latency.
4. **ResNet50 Classification & Model Registry:** Systematic comparison of baseline, preprocessed, and segmented radiographs across multiple random seeds (42, 43, 44), dynamically registering the experimentally validated best model for inference on securely received images.

```
+-------------------------------------------------------------------------------------------------------+
|                                       SECURE_MIP GLOBAL PIPELINE                                      |
+-------------------------------------------------------------------------------------------------------+
|                                                                                                       |
|  [HOSPITAL CLIENT]                                                                                    |
|    Original X-Ray ----> [Fragile Watermark (LSB-HMAC)] ----> [SHA-256 Digest]                         |
|                                                                    |                                  |
|                                                                    v                                  |
|    [Signed Packet] <---- [Ed25519 Signature] <---- [AES-256-GCM Encryption]                           |
|           |                                                                                           |
|           v (Framed TCP Protocol)                                                                     |
|  [SECURITY RECEIVER]                                                                                  |
|    1. Framing & Header Validation                                                                     |
|    2. Ed25519 Signature Check -------------------------[FAIL]----+                                    |
|    3. AES-256-GCM Authentication & Decrypt ------------[FAIL]----+                                    |
|    4. Replay Window & Nonce Verification --------------[FAIL]----+                                    |
|    5. Fragile Watermark & Tamper Localization ---------[FAIL]----+                                    |
|    6. SHA-256 Pixel Integrity Digest ------------------[FAIL]----+                                    |
|           |                                                      |                                    |
|         [PASS]                                                   v                                    |
|           |                                            [QUARANTINE ENFORCER]                          |
|           v                                              - Isolate Raw Package                        |
|  [SECURE HAND-OFF STATE MACHINE]                         - Generate Tamper Heatmap                    |
|    (RECEIVED -> VERIFYING -> ACCEPTED)                   - Record Security Audit Log                  |
|           |                                              - BLOCK FROM DIP / ML                        |
|           v                                                                                           |
|  [DIP PREPROCESSING PIPELINE]                                                                         |
|    - Aspect-Preserving Letterbox (512x512)                                                            |
|    - CLAHE Contrast Equalization / Normalization                                                      |
|    - U-Net Lung Segmentation (TorchXRayVision / Custom UNet)                                          |
|    - Morphological Refinement (M0 -> M1 -> M2)                                                        |
|           |                                                                                           |
|           v                                                                                           |
|  [BEST CLASSIFICATION MODEL (FROM MODEL REGISTRY)]                                                    |
|    - Selected via DIP + COMA Validation MCC & Sensitivity                                             |
|    - Calibrated Decision Threshold                                                                    |
|           |                                                                                           |
|           v                                                                                           |
|  [CLINICAL RESEARCH WORKSTATION GUI]                                                                  |
|    - Live Socket Receiver & Quarantine Explorer                                                       |
|    - Dual Heatmap (Tamper vs Grad-CAM) Viewer                                                         |
|    - Metrics, ROC/PR Curves, Optimization History                                                     |
+-------------------------------------------------------------------------------------------------------+
```

---

## 2. Hardware and Environment Baseline

Diagnostics conducted in Module 0 established the following parameters:

| Parameter | Detected Value | Engineering Implication |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 AMD64 (10.0.26300) | Native Windows filesystem; forward-slash path normalization required. |
| **Processor** | Intel64 Family 6 Model 142 (8 Logical Cores) | Multi-threading available for preprocessing and socket concurrency. |
| **System Memory** | 31.86 GB Total, 7.35 GB Free (76% load) | Sufficient RAM for batch caching and in-memory evaluation. |
| **Available Storage**| **1.96 GB Free** on `C:\` (147.8 GB used / 149.8 GB total) | **CRITICAL CONSTRAINT:** The raw Kaggle archive is ~1.2 GB compressed and ~2.5 GB extracted. Direct full uncompressed storage risks disk exhaustion. Ingestion must use selective streaming, batch auditing, and clean temporary artifact caching. |
| **GPU / Accelerator**| **None Detected** (PyTorch `2.15.0+cpu`) | CPU execution mode. Batch sizes (8-16), transfer learning, and Optuna pruning must be tuned for CPU efficiency. |
| **Python Environment**| Python 3.13.7 (AMD64) | Fully compatible with PyTorch 2.15, Optuna 5.1, Cryptography 50.0. |

---

## 3. Detailed Module Specifications

### Module 0: Workspace Inspection & Architecture
- **Scope:** Complete directory scaffolding, dependency validation, hardware probing, configuration definitions, and Git initialization.
- **Scaffolding:** Strict 50-directory hierarchy separating code, configs, data, experiments, checkpoints, logs, and GUI interfaces.
- **Enforcement:** `.gitignore` locks all datasets, large weights, secrets, and private keys outside version control.

### Module 1: Dataset Acquisition & Complete Audit
- **Dataset:** `paultimothymooney/chest-xray-pneumonia` (~5,800 chest X-rays).
- **100% Audit Engine:**
  - **Readability & Corruption:** Test PIL/OpenCV decoding for every image.
  - **Exact Duplicates:** SHA-256 content hashes to detect identical files.
  - **Near Duplicates:** Difference Hash (dHash) and Perceptual Hash (pHash) with Hamming distance $\le 4$.
  - **Cross-Split Leakage:** Identify patient/image overlap across original train, test, and val folders.
  - **Intensity Anomaly:** Detect blank, over-exposed (mean $> 245$), and pitch-black (mean $< 10$, $\sigma < 5$) images.
  - **Dimensions & Aspect Ratio:** Catalog distribution of widths, heights, and channels.
- **Deliverables:**
  - `data/manifests/dataset_audit_report.md`
  - `data/manifests/dataset_audit_summary.json`
  - `data/manifests/duplicate_report.csv`
  - `data/manifests/image_quality_report.csv`
  - `data/manifests/corrected_dataset_manifest.csv`
  - `data/manifests/excluded_images.csv`
  - `data/manifests/split_summary.csv` (Stratified, leakage-free 70/15/15 train/val/test splits frozen before training).

### Module 2: DIP Preprocessing
- **Objective:** Controlled evaluation of classical and adaptive image transformations.
- **Preprocessing Modes:**
  1. **Direct Resize:** Bilinear resizing to $512 \times 512$ (baseline; introduces aspect distortion).
  2. **Letterbox Resize:** Proportional scaling with symmetric border padding preserving anatomical ratios; records scale factor $s$ and padding $(dx, dy)$ for exact inverse mapping.
  3. **Intensity Normalization:** Min-Max ($[0, 1]$) and Z-score standardization ($\mu=0, \sigma=1$).
  4. **CLAHE:** Contrast Limited Adaptive Histogram Equalization (clip limit 2.0, grid $8 \times 8$).
  5. **Bilateral Denoising:** Edge-preserving smoothing ($d=5, \sigma_{\text{color}}=50, \sigma_{\text{space}}=50$).
- **Controlled Visualizations:** Side-by-side comparison grids for representative NORMAL and PNEUMONIA cases.

### Module 3: U-Net Lung Segmentation
- **Architecture:** TorchXRayVision `UNet_ResNet50_default` pretrained lung segmenter, supplemented with a modular PyTorch U-Net fallback for complete reproducibility.
- **Post-Processing Variants:**
  - **M0 (Raw Output):** Sigmoid output thresholded at $\tau = 0.5$.
  - **M1 (Topological Refinement):** Binary hole-filling + two largest connected components extraction (left and right hemithorax).
  - **M2 (Morphological Closing):** M1 refined with an elliptical structuring element ($r = 5$) to bridge broken costophrenic angles.
- **Advanced Mask Options:** Soft-masking with outside-lung alpha blending ($\alpha \in [0.0, 0.3]$), convex hull bounds, and lung boundary cropping.
- **Quality Assurance & Opacity Anomaly Check:** Quantitative tracking of lung area ratio, left/right symmetry, and detection of false exclusions caused by severe pneumonia consolidation.

### Module 4: ResNet50 Classification Module
- **Model:** ResNet50 initialized with `IMAGENET1K_V2` pretrained weights.
- **Controlled Experimental Matrix:**
  - **Experiment A:** Raw direct-resized image + ResNet50.
  - **Experiment B:** Letterboxed + CLAHE preprocessed image + ResNet50.
  - **Experiment C:** U-Net segmented lung image + ResNet50.
- **Multi-Seed Robustness:** Each experiment executed across seeds `42`, `43`, and `44`.
- **Rigorous Metrics:**
  - Matthews Correlation Coefficient (MCC) - *Primary Objective*
  - Balanced Accuracy
  - Sensitivity (Recall) - *Critical clinical priority for pneumonia detection*
  - Specificity (True Negative Rate)
  - Precision, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix
  - Brier Score Calibration curve
- **Decision Threshold Optimization:** Threshold $\tau^*$ selected on validation data to optimize Macro-F1 / MCC, then frozen before single-pass evaluation on untouched test data.

### Module 5: COMA Optimization Module
- **Bayesian Optimization (Optuna TPE):**
  - **Objective Function:** Maximize Validation MCC ($f(x) = \text{Val\_MCC}$).
  - **Search Space:**
    - Continuous: Learning rate $[10^{-5}, 10^{-3}]$, weight decay $[10^{-6}, 10^{-2}]$, dropout $[0.1, 0.5]$, label smoothing $[0.0, 0.15]$, outside-mask alpha $[0.0, 0.4]$.
    - Discrete / Categorical: Batch size $\{8, 16, 32\}$, fine-tuning depth (`fc_only`, `layer4`, `layer3_and_layer4`), morphological closing radius $\{3, 5, 7, 9\}$.
  - **Pruning:** MedianPruner to abort unpromising trials after 3 epochs.
- **Multi-Objective Optimization (NSGA-II):**
  - Explores trade-offs across 3 competing objectives:
    1. Maximize Validation MCC
    2. Maximize Sensitivity
    3. Minimize Inference Latency (ms)
  - Produces empirical Pareto frontier visualizations.

### Module 6: CN Security, Transmission & Watermarking
- **Framed TCP Protocol (`MIP-SEC-v1.0`):**
  - Robust length-prefixed framing: `[MAGIC (4B)][VERSION (2B)][MSG_TYPE (2B)][PAYLOAD_LEN (4B)][HEADER_JSON_LEN (4B)][HEADER_JSON][PAYLOAD]`.
  - Non-blocking handling of TCP chunk fragmentation and partial reads.
- **Cryptographic Suite:**
  - **Confidentiality & Authentication:** AES-256-GCM (12-byte initialization vector, 16-byte authentication tag).
  - **Non-Repudiation:** Ed25519 digital signature over `Header || Ciphertext`.
  - **Replay Protection:** Unique 64-bit monotonically increasing sequence numbers and timestamps with a strict 300-second acceptance window.
  - **Integrity Digest:** SHA-256 digest of decrypted pixel payload.
- **Fragile Watermarking & Tamper Localization:**
  - $8 \times 8$ non-overlapping spatial blocks.
  - Bit-plane 0 LSB embedding of truncated HMAC-SHA256 digests computed over the upper 7 bits of each block.
  - Receiver recalculates block HMACs and flags altered blocks, generating a tamper localization heatmap and calculating PSNR.
- **Security Attack Test Suite (12 Scenarios):**
  1. Ciphertext modification (GCM authentication tag failure)
  2. Header modification (tampered metadata detection)
  3. Invalid Ed25519 signature
  4. Unknown / untrusted sender identity
  5. Replay attack (duplicate packet retransmission)
  6. Direct pixel tampering (HMAC block watermark failure)
  7. Watermark stripping
  8. Partial frame truncation
  9. Malformed framing header
  10. Invalid / expired timestamp
  11. Nonce reuse
  12. Replayed package ID with altered payload

### Module 7: DIP-CN Integration & Model Registry
- **State Machine Enforcement:**
  $$\text{RECEIVED} \longrightarrow \text{VERIFYING} \longrightarrow \begin{cases} \text{ACCEPTED} \longrightarrow \text{SENT\_TO\_DIP} \longrightarrow \text{PROCESSING} \longrightarrow \text{COMPLETED} \\ \text{REJECTED} \longrightarrow \text{QUARANTINED} \longrightarrow \text{BLOCKED} \end{cases}$$
- **Model Registry (`src/integration/model_registry.py`):**
  - Registers all trained models with complete provenance: checkpoint path, preprocessing recipe, segmentation requirements, input size, and calibrated decision threshold.
  - Dynamically activates the **top-performing validated model** determined in Modules 4 & 5.
  - Ensures the DIP pipeline applies the exact preprocessing expected by that model.

### Module 8: Complete System Integration
- End-to-end headless CLI and integration test harness executing the full pipeline from raw hospital input to validated clinical prediction.

### Module 9: GUI & Research Workstation
- Professional desktop application built in CustomTkinter (with clean Tkinter fallback).
- Interactive tabs:
  1. **Dataset Explorer & Audit Visualizer**
  2. **DIP Preprocessing & Letterbox Inspector**
  3. **U-Net Segmentation & Refinement Suite**
  4. **Model Performance & Training Curves**
  5. **COMA Optimization & Pareto Frontier Dashboard**
  6. **CN Secure Transfer Console & Attack Simulator**
  7. **Quarantine Inspector & Tamper Heatmap Viewer**

### Module 10: Final Evaluation & Research Report
- Comprehensive scientific assessment answering the 11 research questions with empirical tables, confidence intervals, ablation analysis, and reproducibility scripts.

---

## 4. Reused vs Newly Developed Components

| Subsystem | Existing Reference / Standard | Newly Developed in Secure_MIP |
| :--- | :--- | :--- |
| **Dataset Ingestion** | Kaggle API conventions | Streamed audit engine, pHash cross-split de-duplication, frozen manifest generator |
| **DIP Transforms** | Standard OpenCV / Albumentations | Custom reversible letterboxing with coordinate un-padding, adaptive CLAHE pipeline |
| **Lung Segmentation** | TorchXRayVision `UNet_ResNet50_default` weights | M0/M1/M2 refinement pipeline, connected component filtering, opacity-loss detection |
| **Classification** | PyTorch torchvision ResNet50 | Multi-seed controlled experimental harness (Exp A, B, C), multi-metric evaluation suite |
| **Optimization** | Optuna TPE | Custom Optuna pruning trial for Val-MCC, NSGA-II multi-objective latency vs MCC front |
| **Network & Security** | Standard socket / cryptography primitives | Custom framed binary protocol `MIP-SEC-v1.0`, 8x8 LSB-HMAC tamper visualizer, 12-attack harness |
| **Integration** | None | Secure hand-off state machine, quarantine enforcer, dynamic model registry |
| **GUI Workstation** | None | Unified multi-tab research workstation with live dual heatmaps and socket listener |

---

## 5. Verification Test Plan

Every module includes dedicated automated tests in `tests/`:
- `tests/test_module0.py`: Directory hierarchy, config schemas, environment readiness.
- `tests/test_module1.py`: Audit logic, pHash accuracy, manifest format, split stratifications.
- `tests/test_module2.py`: Letterbox reversibility, padding math, normalization bounds.
- `tests/test_module3.py`: Mask refinement topology, connected components, failure fallbacks.
- `tests/test_module4.py`: Metric calculation math (MCC, balanced accuracy, calibration), model head freezing.
- `tests/test_module5.py`: Optimization search space bounds, pruning triggers, Pareto dominance checks.
- `tests/test_module6.py`: Socket framing, cryptographic verification, 12 attack rejection tests.
- `tests/test_module7.py`: Hand-off state machine, registry schema, quarantine barrier guarantee.
- `tests/test_module8.py`: Complete end-to-end pipeline execution.
- `tests/test_module9.py`: GUI component instantiations and event handlers.
- `tests/test_module10.py`: Report generation and metric serialization.
