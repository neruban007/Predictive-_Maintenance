# AI4I 2020 Predictive Maintenance Dataset Audit & Specification Report

**Dataset Name:** AI4I 2020 Predictive Maintenance Dataset  
**Source:** UCI Machine Learning Repository (Dataset ID: 601) / Matan et al.  
**File Location:** `data/ai4i2020.csv` (Raw copy persisted at `results/raw/ai4i2020.csv`)  
**File Format:** Comma-Separated Values (CSV)  
**Total Records (Rows):** 10,000  
**Total Features (Columns):** 12 (Raw telemetry and targets)  
**Missing Values:** 0 across all columns (100% complete)  
**Duplicate Rows:** 0 (100% unique instances)  

---

## 1. Column Metadata & Data Types

| Column Name | Data Type | Physical Range / Values | Physical Description | Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| `Type` | Categorical / String | `L` (5,000), `M` (2,997), `H` (2,003) | Machine quality variant (Low 50%, Medium 30%, High 20%) | Encoded to `{L:0, M:1, H:2}` |
| `Air temperature` | Continuous / Float64 | 295.3 K - 304.5 K | Ambient room temperature surrounding the milling machine | Input Feature ($T_{\text{air}}$) |
| `Process temperature`| Continuous / Float64 | 305.7 K - 313.8 K | Internal machine cutting zone temperature | Input Feature ($T_{\text{process}}$) |
| `Rotational speed` | Integer / Int64 | 1,168 RPM - 2,886 RPM | Spindle motor rotational velocity | Input Feature ($\omega$) |
| `Torque` | Continuous / Float64 | 3.8 Nm - 76.6 Nm | Spindle motor torque output | Input Feature ($\tau$) |
| `Tool wear` | Integer / Int64 | 0 min - 253 min | Cumulative cutting tool usage duration | Input Feature ($w$) |
| `Machine failure` | Binary / Int64 | `0` (9,661), `1` (339) | Binary machine failure indicator | **Target Variable (Task A)** |
| `TWF` | Binary / Int64 | `0` (9,954), `1` (46) | Tool Wear Failure mode indicator | Diagnostic Target (Task B) |
| `HDF` | Binary / Int64 | `0` (9,885), `1` (115) | Heat Dissipation Failure mode indicator | Diagnostic Target (Task B) |
| `PWF` | Binary / Int64 | `0` (9,905), `1` (95) | Power Failure mode indicator | Diagnostic Target (Task B) |
| `OSF` | Binary / Int64 | `0` (9,902), `1` (98) | Overstrain Failure mode indicator | Diagnostic Target (Task B) |
| `RNF` | Binary / Int64 | `0` (9,981), `1` (19) | Random Failure mode indicator | Diagnostic Target (Task B) |

---

## 2. Target Formulation & Class Distribution

### Task A: Binary Machine Failure Classification
- **Class 0 (Normal Operation):** 9,661 instances (**96.61%**)
- **Class 1 (Machine Failure):** 339 instances (**3.39%**)
- **Imbalance Ratio:** 28.5 : 1

### Task B: Granular Multi-Class Failure Diagnosis
- **Class 0: No Failure (Normal):** 9,661 instances
- **Class 1: Heat Dissipation Failure (HDF):** 115 instances (1.15%)
- **Class 2: Power Failure (PWF):** 95 instances (0.95%)
- **Class 3: Overstrain Failure (OSF):** 98 instances (0.98%)
- **Class 4: Tool Wear Failure (TWF):** 46 instances (0.46%)
- **Class 5: Random Failure (RNF):** 19 instances (0.19%)

---

## 3. Failure Mode Overlap Audit

An in-depth multi-label audit revealed:
1. **Multi-Mode Overlapping Instances:** Exactly **24 instances** have more than one failure mode active simultaneously (e.g., simultaneous Heat Dissipation and Overstrain).
2. **General Failures without Sub-mode:** Exactly **9 instances** have `Machine failure == 1` but all 5 sub-mode flags equal 0.
3. **Random Non-Terminal Events:** Exactly **18 instances** have `RNF == 1` while `Machine failure == 0` (transient random perturbations that did not trip emergency shutdown).
4. **Hierarchical Resolution Strategy:** To construct a mutually-exclusive 6-class target (`MultiClass_Target`) without label noise, a severity-governed assignment was applied: $\text{HDF} \rightarrow \text{PWF} \rightarrow \text{OSF} \rightarrow \text{TWF} \rightarrow \text{RNF} \rightarrow \text{Normal}$.

---

## 4. Data Leakage Prevention Audit

To ensure complete experimental integrity:
- **Identifiers Removed:** `UDI` and `Product ID` were removed prior to modeling.
- **Target Exclusion:** Individual failure indicator flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and `Machine failure` were strictly stripped from input feature matrices.
- **Partitioning Protocol:** 80/20 Stratified Partition ($N=8,000$ training, $N=2,000$ unseen holdout test).
- **Transformation Confinement:** All scalers, feature encoders, and oversampling techniques (SMOTE) were fitted strictly within training cross-validation folds.
