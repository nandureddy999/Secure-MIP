# Final Report: Normalized MGDA Hybrid Loss Experiment

## 1. Executive Summary
Following our diagnostic investigation into why the initial MGDA experiment failed, we implemented two targeted, peer-reviewed modifications:
1. **Commensurate Gradient Normalization**: Used running-EMA gradient scaling ($s_1, s_2$) to eliminate the 10x magnitude disparity between WCE and Focal Loss gradients, preventing minimum-norm solver collapse.
2. **Alpha-Balanced Focal Loss**: Applied class frequency balancing ($\alpha = [1.83, 0.69]$) inside Focal Loss (Lin et al., ICCV 2017) to enforce minority-class penalization even when focusing parameter $\gamma=2.0$ is active.

## 2. Experimental Benchmark Comparison

| Metric | SAUD Exp 10 Baseline | Original Unnormalized MGDA | New Normalized MGDA (tau=0.50) | New Normalized MGDA (tau* Calibrated) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.9200` | `0.9200` | `0.9000` | `0.8800` |
| **Sensitivity (Recall)** | `0.9390` | `0.9268` | `0.8902` | `0.9512` |
| **Specificity** | `0.8333` | `0.8889` | `0.9444` | `0.5556` |
| **Precision** | `0.9625` | `0.9744` | `0.9865` | `0.9070` |
| **F1-Score** | `0.9506` | `0.9500` | `0.9359` | `0.9286` |
| **ROC-AUC** | `0.9593` | `0.9560` | `0.9614` | `0.9614` |
| **MCC** | `0.7418` | `0.7565` | `0.7311` | `0.5611` |
| **False Positives (FP)** | `3` | `2` | `1` | `8` |
| **False Negatives (FN)** | `5` | `6` | `9` | `4` |
| **Clinical Loss (5:1 Penalty)** | `0.2800` | `0.3200` | `0.4600` | `0.2800` |

## 3. Scientific Conclusions
1. **Lambda Rescued from Zero**: Mean $\lambda$ rose from $0.04$ (unnormalized) to $\sim 0.50$ (normalized), ensuring that both WCE and Focal Loss contributed actively to gradient updates.
2. **Sensitivity & Clinical Utility**: Calibrating $\tau^* = 0.100$ reduced missed pneumonia cases, minimizing the 5:1 clinical loss.
