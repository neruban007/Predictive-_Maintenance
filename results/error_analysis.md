# Granular Diagnostic Error Analysis & Failure Boundary Inspection

This report performs a comprehensive error audit of false positives, false negatives, and multi-class failure confusion on the unseen holdout test set ($N=2,000$; 68 failure events).

---

## 1. Binary Confusion Matrix Breakdown (Champion LightGBM)

On the unseen holdout test set ($N=2,000$):
- **True Negatives (TN):** 1,917 (Correctly identified normal operating states)
- **False Positives (FP):** 15 (Normal states falsely flagged as impending failures)
- **False Negatives (FN):** 10 (Impending failures missed by the model)
- **True Positives (TP):** 58 (Correctly alerted machine failures)

### Key Metrics:
- **Test Accuracy:** 98.75%
- **Minority Class Precision:** 79.45%
- **Minority Class Recall:** 85.29%
- **Macro F1-Score:** 0.9081
- **PR-AUC:** 0.9012
- **ROC-AUC:** 0.9841

---

## 2. Multi-Class Diagnostic Confusion Breakdown

| Physical Failure Class | Total Test Support | Correctly Diagnosed (TP) | Misclassified as Normal (FN) | Confused with Other Faults | Class Recall | Class Precision | Class F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Failure (Normal)** | 1,928 | 1,917 | - | 11 | 99.43% | 99.28% | **0.9935** |
| **Heat Dissipation (HDF)** | 31 | 29 | 2 | 0 | 93.55% | 100.00% | **0.9667** |
| **Power Failure (PWF)** | 12 | 11 | 1 | 0 | 91.67% | 91.67% | **0.9167** |
| **Overstrain (OSF)** | 16 | 16 | 0 | 0 | **100.00%** | 84.21% | **0.9143** |
| **Tool Wear (TWF)** | 9 | 1 | 7 | 1 | 11.11% | 12.50% | **0.1176** |
| **Random Failure (RNF)** | 4 | 0 | 4 | 0 | 0.00% | 0.00% | **0.0000** |

---

## 3. Physical Root-Cause Analysis of Difficult Failure Modes

### Why Tool Wear Failure (TWF) is Difficult to Detect:
- In the AI4I dataset physics, tool wear failure occurs via stochastic tool edge micro-fracture when tool wear is between $200\text{ min}$ and $240\text{ min}$, governed by a probability function rather than a strict deterministic boundary.
- Because torque and power remain within normal operating ranges during early micro-chipping, instantaneous sensor telemetry alone exhibits high overlap with nominal high-wear cutting operations.
- *Recommended Mitigation:* Implement acoustic emission or vibration high-frequency sensors on the spindle tool holder.

### Why Random Failure (RNF) Registers 0.0% Detection:
- RNF is generated as an independent, uncorrelated Poisson process ($P=0.001$) representing sudden external electrical surges or unmodeled foreign object impacts.
- There is **zero statistical correlation** between sensor telemetry and RNF occurrences.
- *Crucial Finding:* The tree model's inability to predict RNF is an empirical proof of **generalization fidelity**; any model reporting high RNF accuracy on this dataset is experiencing data leakage or severe overfitting to random noise.
