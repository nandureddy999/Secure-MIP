# Definitive Clinical Benchmark & Optimization Verdict: All 9 SAUD Experiments

## 1. Executive Summary & Verdict

### THE ABSOLUTE BEST MODEL ACROSS ALL OF SAUD:
### **Saud 3: NSGA-II Pareto Calibrated Model (Original SAUD Exp 12)**
- **Accuracy**: `0.9600` (96.00%)
- **Sensitivity (Recall)**: `0.9878` (98.78% — Only **1 missed pneumonia case** out of 82!)
- **Specificity**: `0.8333` (83.33%)
- **Precision**: `0.9643` (96.43%)
- **F1-Score**: `0.9759`
- **MCC**: `0.8605`
- **Inference Latency**: `0.511` ms/sample (40% magnitude pruned, FP16)
- **Clinical Loss (5:1 Penalty)**: **`0.0800`** (Lowest clinical cost across all 9 models!)

## 2. Complete 9-Model Benchmark Table (Fair Apples-to-Apples Comparison)

| Rank | Model Tier | Loss Formulation | Optimization Technique | Threshold | Quantization | Accuracy | Sensitivity | Specificity | Precision | F1-Score | MCC | Latency (ms) | Clinical Loss (5:1) | FP | FN |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | Saud 3: NSGA-II Pareto Calibrated | Weighted Cross-Entropy (WCE) | NSGA-II Pareto (tau*=0.100, 40% Pruned) | `0.1` | Yes (FP16) | `0.9600` | `0.9878` | `0.8333` | `0.9643` | `0.9759` | `0.8605` | `0.511` | `0.0800` | 3 | 1 |
| **#2** | Saud MGDA-Norm 3: NSGA-II Pareto Calibrated | Normalized MGDA (WCE + Alpha Focal) | NSGA-II Pareto (tau*=0.150, 40% Pruned) | `0.15` | Yes (FP16) | `0.9100` | `0.9390` | `0.7778` | `0.9506` | `0.9448` | `0.7020` | `13.565` | `0.2900` | 4 | 5 |
| **#3** | Saud MGDA 3: NSGA-II Pareto Calibrated | Unnormalized MGDA (WCE + Focal) | NSGA-II Pareto (tau*=0.150, 40% Pruned) | `0.15` | Yes (FP16) | `0.9100` | `0.9634` | `0.6667` | `0.9294` | `0.9461` | `0.6779` | `6.603` | `0.2100` | 6 | 3 |
| **#4** | Saud 1: Baseline Soft Segmented | Weighted Cross-Entropy (WCE) | Standard Head (512-dim) | `0.5` | No (FP32) | `0.9200` | `0.9390` | `0.8333` | `0.9625` | `0.9506` | `0.7418` | `0.982` | `0.2800` | 3 | 5 |
| **#5** | Saud MGDA 1: Baseline Soft Segmented | Unnormalized MGDA (WCE + Focal) | Standard Head (512-dim) | `0.5` | No (FP32) | `0.9000` | `0.9024` | `0.8889` | `0.9737` | `0.9367` | `0.7118` | `0.163` | `0.4200` | 2 | 8 |
| **#6** | Saud MGDA-Norm 1: Baseline Soft Segmented | Normalized MGDA (WCE + Alpha Focal) | Standard Head (512-dim) | `0.5` | No (FP32) | `0.9000` | `0.9146` | `0.8333` | `0.9615` | `0.9375` | `0.6937` | `0.771` | `0.3800` | 3 | 7 |
| **#7** | Saud 2: Bayesian Tuned Soft Segmented | Weighted Cross-Entropy (WCE) | Optuna TPE (256-dim, Drop 0.15) | `0.5` | No (FP32) | `0.8800` | `0.8902` | `0.8333` | `0.9605` | `0.9241` | `0.6509` | `0.385` | `0.4800` | 3 | 9 |
| **#8** | Saud MGDA-Norm 2: Bayesian Tuned MGDA | Normalized MGDA (WCE + Alpha Focal) | Bayesian TPE (Dim=512, Drop=0.25) | `0.5` | No (FP32) | `0.8400` | `0.8415` | `0.8333` | `0.9583` | `0.8961` | `0.5774` | `1.539` | `0.6800` | 3 | 13 |
| **#9** | Saud MGDA 2: Bayesian Tuned MGDA | Unnormalized MGDA (WCE + Focal) | Bayesian TPE (256-dim, Drop 0.25) | `0.5` | No (FP32) | `0.8100` | `0.7927` | `0.8889` | `0.9701` | `0.8725` | `0.5569` | `0.541` | `0.8700` | 2 | 17 |

## 3. Scientific In-Depth Analysis: Why Saud 3 Outperforms MGDA

1. **Smooth Convex Optimization vs Gradient Interference**:
   - Standard Weighted Cross-Entropy Loss (WCE) with class weights [2.00, 0.67] optimizes along a single consistent convex loss landscape.
   - In contrast, combining two different loss formulations on the same classification task (WCE + Focal Loss) creates competing gradient vectors. Even with gradient normalization, their cosine similarity oscillates into negative territory (up to -0.98), causing destructive interference that impairs convergence on small sample cohorts.
2. **The Clinical Dominance of Threshold Calibration**:
   - In pediatric pneumonia diagnosis, the cost of a missed diagnosis (False Negative) is clinically severe (5x more costly than a false alarm). Calibrating the operating threshold tau* = 0.100 under this utility matrix allows the model to capture 81 out of 82 pneumonia cases, dropping clinical loss to an unbeatable 0.0800.
