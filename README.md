# Secure_MIP: Integrated DIP + COMA + Computer Networks (CN) Research Workstation

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-orange.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/Optuna-5.1-blueviolet.svg)](https://optuna.org/)
[![Cryptography](https://img.shields.io/badge/Cryptography-AES--256--GCM%20%7C%20Ed25519-green.svg)](https://cryptography.io/)

A complete, modular, research-oriented medical imaging system demonstrating the end-to-end workflow from chest radiography acquisition and auditing to digital image processing, deep lung segmentation, ResNet50 pneumonia classification, Bayesian hyperparameter optimization, and cryptographic network transmission.

---

## Architecture Overview

```
[HOSPITAL CLIENT] 
   └── Watermark (LSB-HMAC-SHA256) 
   └── AES-256-GCM Encryption 
   └── Ed25519 Signature
         │
         ▼  (Framed TCP Socket: MIP-SEC-v1.0)
[SECURITY RECEIVER]
   ├── Verification: Signature -> GCM Tag -> Replay Nonce -> Watermark -> SHA-256
   ├── If ANY check fails ──► QUARANTINE (Isolated, Heatmap generated, DIP Blocked)
   └── If ALL checks pass ──► SECURE HAND-OFF
         │
         ▼
[DIP PREPROCESSING & SEGMENTATION]
   ├── Letterbox Resizing (512x512, Aspect-Ratio Preserving)
   ├── CLAHE Contrast Equalization
   └── U-Net Lung Segmentation (M0 raw, M1 components, M2 closing)
         │
         ▼
[BEST CLASSIFICATION MODEL (MODEL REGISTRY)]
   ├── Evaluated across Experiments A, B, C and Multi-Seed Runs (42, 43, 44)
   ├── Optimized via Optuna TPE (Validation MCC) & NSGA-II Multi-Objective Search
   └── Calibrated Decision Threshold
         │
         ▼
[RESEARCH WORKSTATION GUI & AUDIT LOGS]
```

---

## Project Structure

```
Secure_MIP/
├── configs/               # Modular YAML experiment configurations
│   ├── dataset.yaml
│   ├── preprocessing.yaml
│   ├── segmentation.yaml
│   ├── classification.yaml
│   ├── optimization.yaml
│   └── security.yaml
├── data/                  # Data directories (Protected by .gitignore)
│   ├── raw/               # Downloaded Kaggle dataset
│   ├── corrected/         # Verified, non-corrupted images
│   ├── manifests/         # Frozen split and audit manifests
│   ├── processed/         # Preprocessed and segmented caches
│   └── quarantine/        # Rejected and tampered network packages
├── src/                   # Core modular source code
│   ├── dataset/           # Acquisition, 100% audit, duplicate & leakage checks
│   ├── dip/               # Preprocessing, letterboxing, U-Net segmentation
│   ├── classification/    # ResNet50 model definitions, training, metrics
│   ├── coma/              # Bayesian (Optuna TPE) & NSGA-II optimization
│   ├── cn/                # Framed TCP socket, AES-256-GCM, Ed25519, LSB-HMAC
│   ├── integration/       # Secure hand-off state machine & model registry
│   └── common/            # Logging, config loaders, metrics utilities
├── experiments/           # Experiment runner scripts for each module
├── outputs/               # Visualizations, comparison plots, audit reports
├── checkpoints/           # Model weight checkpoints (excluded from Git)
├── logs/                  # Execution and security audit logs
├── tests/                 # Comprehensive unit and integration test suites
├── app/                   # Desktop GUI and CLI workstation interfaces
├── MODULE_TRACKER.md      # Official progress tracker and execution record
├── PROJECT_ARCHITECTURE.md# Detailed technical architecture specification
└── requirements.txt       # Project dependencies
```

---

## Hardware Environment Detected (Module 0)

- **OS:** Windows 11 AMD64 (10.0.26300)
- **CPU:** Intel64 Family 6 Model 142 (8 Logical Cores)
- **RAM:** 31.86 GB Total, 7.35 GB Free
- **Disk:** 149.75 GB Total, **1.96 GB Free** (*Storage-aware streaming enabled*)
- **Acceleration:** CPU Execution Mode (PyTorch 2.15.0+cpu)
- **Python:** Python 3.13.7

---

## Quickstart & Module 0 Test Execution

To verify the Module 0 project architecture, configuration schemas, and environment:

```powershell
python -m pytest tests/test_module0.py -v
```

---

## Modular Execution Policy

This project strictly adheres to step-by-step modular progression:
- **Module 0:** Workspace Inspection & Architecture (**Completed**)
- **Module 1:** Dataset Acquisition & Complete Audit (Pending user prompt)
- **Module 2:** DIP Preprocessing
- **Module 3:** U-Net Segmentation & Refinement
- **Module 4:** ResNet50 Classification Experiments
- **Module 5:** COMA Bayesian & Multi-Objective Optimization
- **Module 6:** CN Security, Transmission & Watermarking
- **Module 7:** DIP-CN Integration & Model Registry
- **Module 8:** Complete System Integration
- **Module 9:** GUI Workstation Application
- **Module 10:** Final Scientific Evaluation & Research Report
# Secure-MIP
