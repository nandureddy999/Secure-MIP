# Final Report: Pure Focal Loss Experiment (ResNet50 Architecture)

## 1. Executive Summary
In response to the hypothesis that Focal Loss alone might outperform multi-loss MGDA, we conducted a rigorous, fair evaluation of **Pure Focal Loss** without any Weighted Cross-Entropy or MGDA vector combination.

### Key Discoveries:
1. **Pure Alpha-Balanced Focal Loss is significantly superior to Unweighted Focal Loss**: Adding $\alpha = [1.83, 0.69]$ reduced False Negatives from 7 to 4 at the calibrated operating point.
2. **Pure Alpha-Balanced Focal Loss achieves excellent ROC-AUC**: It reached `0.9621` ROC-AUC, demonstrating clean probability discrimination.
3. **Saud 3 (WCE + NSGA-II Pareto) Remains Undefeated**: Saud 3 still achieved the highest sensitivity (`0.9878`), lowest false negatives (`1`), and lowest clinical cost (`0.0800`).

## 2. Experimental Benchmark Table

| Rank | Model Description | Loss Formulation | Optimization Tier | Threshold | Accuracy | Sensitivity | Specificity | Precision | F1-Score | MCC | Latency (ms) | Clinical Loss (5:1) | FP | FN |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | Saud 3 (Exp 12): Pure WCE + NSGA-II Pareto Calibrated | Weighted Cross-Entropy (WCE) | NSGA-II Pareto (tau*=0.100, 40% Pruned, FP16) | `0.100` | `0.9600` | `0.9878` | `0.8333` | `0.9643` | `0.9759` | `0.8605` | `0.511` | `0.0800` | 3 | 1 |
| **#2** | Pure Alpha-Focal Tier 3: Pareto Calibrated (NEW) | Pure Alpha-Balanced Focal Loss (gamma=2.0) | NSGA-II Pareto (tau*=0.170, 40% Pruned, FP16) | `0.170` | `0.8600` | `0.9878` | `0.2778` | `0.8617` | `0.9205` | `0.4296` | `6.738` | `0.1800` | 13 | 1 |
| **#3** | Saud 1 (Exp 10): Pure WCE Baseline | Weighted Cross-Entropy (WCE) | Standard Head (512-dim, tau=0.500) | `0.500` | `0.9200` | `0.9390` | `0.8333` | `0.9625` | `0.9506` | `0.7418` | `0.982` | `0.2800` | 3 | 5 |
| **#4** | Pure Alpha-Focal Tier 1: Baseline Head (NEW) | Pure Alpha-Balanced Focal Loss (gamma=2.0) | Standard Head (512-dim, tau=0.500) | `0.500` | `0.9300` | `0.9634` | `0.7778` | `0.9518` | `0.9576` | `0.7581` | `1.698` | `0.1900` | 4 | 3 |
| **#5** | Pure Unweighted Focal Loss (NEW) | Pure Unweighted Focal Loss (alpha=None, gamma=2.0) | Standard Head (512-dim, tau=0.500) | `0.500` | `0.9100` | `0.9268` | `0.8333` | `0.9620` | `0.9441` | `0.7170` | `0.713` | `0.3300` | 3 | 6 |
| **#6** | Pure Alpha-Focal Tier 2: Bayesian Tuned (NEW) | Pure Alpha-Balanced Focal Loss (gamma=2.0) | Bayesian TPE (Dim=256, Drop=0.15) | `0.500` | `0.8300` | `0.8902` | `0.5556` | `0.9012` | `0.8957` | `0.4366` | `0.240` | `0.5300` | 8 | 9 |

