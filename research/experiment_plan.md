# Practical Experiment Plan for Session 2

> **Document Scope:** Comprehensive, publication-grade experiment execution roadmap designed for **Session 2**. Contains full specifications for dataset preprocessing, feature engineering, feature selection ablation, model training, hyperparameter optimization, evaluation metrics, explainability generation, and error analysis.

---

## 1. Research Objective
To design, implement, benchmark, and evaluate a unified, lightweight, and explainable ensemble framework for industrial predictive maintenance that:
1. Optimizes **feature efficiency** by identifying the minimal subset of physical sensor features required to maintain $>98.5\%$ classification performance while reducing computational overhead and inference latency.
2. Resolves **severe operational class imbalance** across both binary machine failure detection and multi-class failure modes (Tool Wear, Heat Dissipation, Power Failure, Overstrain, Random Failure).
3. Delivers **multi-perspective post-hoc explainability** (global feature rankings, local instance attributions, and actionable threshold rules) bridging opaque ensemble predictions to physical maintenance decisions.

---

## 2. Research Questions (RQs)
- **RQ1 (Feature Efficiency):** How much can multi-sensor dimensionality be reduced via intelligent feature selection without statistically compromising the classification F1-score, and what is the resulting reduction in computational inference latency?
- **RQ2 (Ensemble Generalization):** How do state-of-the-art gradient boosted tree ensembles (XGBoost, LightGBM, CatBoost) and stacking models compare against classical single-model baselines (SVM, Decision Tree, Logistic Regression, MLP, k-NN) in detecting rare industrial failure modes under extreme class imbalance?
- **RQ3 (Class Imbalance Mitigation):** Does cost-sensitive loss weighting or synthetic oversampling (SMOTE) provide superior minority-class recall and Precision-Recall AUC (PR-AUC) across competing multi-class failure types?
- **RQ4 (Explainability Fidelity & Actionability):** To what extent do global (TreeSHAP summary) and local (SHAP Waterfall, LIME) post-hoc explanations accurately reflect true physical failure thresholds (thermal differentials, torque limits, cumulative wear), and can they generate actionable maintenance rules for plant operators?

---

## 3. Hypotheses
- **$H_1$ (Efficiency Hypothesis):** Pruning 40–50% of redundant sensor features using Mutual Information and Tree-based Gini importance will yield an ensemble classifier with equivalent or superior F1-macro score ($p > 0.05$) compared to the full-feature model, while reducing inference latency by at least 35%.
- **$H_2$ (Ensemble Superiority Hypothesis):** Gradient boosted ensemble architectures (XGBoost / CatBoost / Stacking) with class-imbalance correction will outperform all individual baseline classifiers by at least 5% in Macro F1-score and PR-AUC on rare failure modes.
- **$H_3$ (Explainability Concordance Hypothesis):** Post-hoc Shapley value attributions will exhibit $>95\%$ concordance with known thermodynamic and kinematic failure boundaries of the underlying physical system.

---

## 4. Dataset Specification & Justification
- **Dataset Name:** **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository / Kaggle).
- **Physical Context:** Synthetic industrial milling machine telemetry generated from realistic physical degradation dynamics.
- **Sample Size:** 10,000 operational records.
- **Attributes:** 14 total attributes (1 identifier, 1 product ID, 1 categorical quality type, 5 raw physical sensor measurements, 1 binary failure target, 5 discrete failure mode indicators).
- **Missing Values:** 0 missing values (clean, complete telemetry).
- **Class Imbalance:**
  - `No Failure (0)`: 9,661 instances (96.61%)
  - `Machine Failure (1)`: 339 instances (3.39%)
- **Multi-Class Failure Mode Breakdown:**
  - *Heat Dissipation Failure (HDF):* 115 instances (1.15%)
  - *Power Failure (PWF):* 95 instances (0.95%)
  - *Overstrain Failure (OSF):* 98 instances (0.98%)
  - *Tool Wear Failure (TWF):* 46 instances (0.46%)
  - *Random Failures (RNF):* 19 instances (0.19%)
- **Justification:** Widely established in recent high-impact literature [REF-14, REF-23, REF-27, REF-29]. It provides exact multi-sensor telemetry, severe class imbalance, multi-class failure physics, and zero data leakage risks, making it the optimal benchmark for our feature-efficient and explainable ensemble framework.

---

## 5. Target Variable Formulation
Experiments will be conducted under two rigorous task formulations:
1. **Task A (Binary Failure Classification):**
   - Target: `Machine failure` $\in \{0 = \text{Normal Operational}, 1 = \text{Impending Failure}\}$.
2. **Task B (Granular Multi-Class Failure Diagnosis):**
   - Target: Multi-class label $\in \{0 = \text{No Failure}, 1 = \text{HDF}, 2 = \text{PWF}, 3 = \text{OSF}, 4 = \text{TWF}, 5 = \text{RNF}\}$.

---

## 6. Raw Feature Set
1. `Type`: Categorical machine variant / quality grade (`L` = Low/50%, `M` = Medium/30%, `H` = High/20%).
2. `Air temperature [K]`: Ambient operating temperature ($300.0 \pm 2.0\text{ K}$).
3. `Process temperature [K]`: Internal machine process temperature ($310.0 \pm 1.0\text{ K}$).
4. `Rotational speed [rpm]`: Spindle motor rotational velocity ($1500 \pm 200\text{ rpm}$).
5. `Torque [Nm]`: Spindle torque load ($40.0 \pm 10.0\text{ Nm}$).
6. `Tool wear [min]`: Cumulative tool usage duration ($0 \text{ to } 250\text{ min}$).

---

## 7. Feature Engineering Strategy
Based on physical failure mechanics from literature [REF-02, REF-14, REF-29], we engineer 4 physics-informed features:
1. **Temperature Difference ($\Delta T$):**
   $$\Delta T = T_{\text{process}} - T_{\text{air}}$$
   *(Physics: Captures heat dissipation efficiency; failures occur when $\Delta T < 8.6\text{ K}$ at low rotational speeds).*
2. **Mechanical Rotary Power ($P_{\text{mech}}$ in Watts):**
   $$P_{\text{mech}} = \tau \times \omega = \text{Torque [Nm]} \times \left(\text{Rotational speed [rpm]} \times \frac{2\pi}{60}\right)$$
   *(Physics: Captures motor power draw; failures occur when $P_{\text{mech}} < 3500\text{ W}$ or $P_{\text{mech}} > 9000\text{ W}$).*
3. **Cumulative Overstrain Index ($S_{\text{strain}}$):**
   $$S_{\text{strain}} = \text{Torque [Nm]} \times \text{Tool wear [min]}$$
   *(Physics: Product of torque and wear; failures occur when product exceeds variant thresholds: $11,000\text{ min}\cdot\text{Nm}$ for L, $12,000$ for M, $13,000$ for H).*
4. **Thermal Dissipation Ratio ($R_{\text{thermal}}$):**
   $$R_{\text{thermal}} = \frac{T_{\text{process}}}{T_{\text{air}}}$$

---

## 8. Feature-Selection & Feature-Efficiency Strategy
To systematically benchmark feature efficiency (RQ1), we evaluate three complementary ranking methods:
- **Method 1: Mutual Information (Information Gain):** Quantifies non-linear dependency between continuous sensor features and failure targets.
- **Method 2: Tree-Based Gini Impurity Importance:** Derived from Random Forest / Extra Trees estimators.
- **Method 3: Recursive Feature Elimination with Cross-Validation (RFECV):** Wrapper-based iterative pruning using a gradient boosting estimator.

### **Nested Feature Subset Construction for Ablation:**
- **$S_{\text{full}}$ (All 10 Features):** Raw sensors + Categorical Type + Engineered Features.
- **$S_{\text{top8}}$ (Top 8 Ranked Features):** Eliminates 2 lowest-ranked features.
- **$S_{\text{top6}}$ (Optimal Candidate - 6 Features):** Core physical & engineered sensors.
- **$S_{\text{top4}}$ (Ultra-Lightweight - 4 Features):** Minimal sensor telemetry for resource-constrained edge hardware.

---

## 9. Baseline Classifiers (Scientifically Justified)
To demonstrate the empirical necessity of the proposed ensemble, we evaluate 5 classical standalone baselines widely used in literature [REF-01, REF-10, REF-14, REF-29]:
1. **Logistic Regression (LR):** Linear baseline; $L_2$ regularization.
2. **Support Vector Machine (SVM):** Non-linear kernel baseline (RBF kernel, $C=1.0, \gamma=\text{'scale'}$).
3. **K-Nearest Neighbors (k-NN):** Non-parametric metric-distance baseline ($k=5$, Euclidean distance).
4. **Single Decision Tree (CART):** Interpretable tree baseline ($\text{max\_depth}=8$, Gini criterion).
5. **Multi-Layer Perceptron (MLP Neural Network):** Shallow neural net (100 hidden units, ReLU, Adam optimizer).

---

## 10. Proposed Ensemble Approaches
We evaluate and benchmark four advanced ensemble paradigms:
1. **Random Forest (Bagging):** Decorrelated ensemble of 200 randomized decision trees.
2. **XGBoost (Extreme Gradient Boosting):** Second-order tree boosting with regularized objective, column subsampling, and shrinkage.
3. **LightGBM (Light Gradient Boosting Machine):** Fast leaf-wise tree growth with GOSS and EFB.
4. **CatBoost (Categorical Boosting):** Oblivious trees with ordered boosting.
5. **Heterogeneous Stacking Ensemble:**
   - *Level-0 Base Learners:* Random Forest + XGBoost + LightGBM.
   - *Level-1 Meta-Learner:* Regularized Logistic Regression with 5-fold out-of-fold probability blending.

---

## 11. Class Imbalance Mitigation Strategy
We conduct a comparative ablation between two leading strategies:
- **Strategy A: Cost-Sensitive Loss Weighting:** Computing balanced class weights $w_j = \frac{N}{K \cdot n_j}$ and setting `scale_pos_weight` in gradient boosted algorithms.
- **Strategy B: Synthetic Minority Over-sampling Technique (SMOTE):** Generating synthetic minority failure instances strictly within training folds ($k=5$ neighbors) to prevent data leakage.

---

## 12. Hyperparameter Optimization & Validation Strategy
- **Data Partitioning:**
  - 80% Stratified Training Split (8,000 instances).
  - 20% Unseen Stratified Holdout Test Split (2,000 instances; preserving exact 3.39% failure ratio).
- **Cross-Validation Scheme:** 5-Fold Stratified Cross-Validation on the training set.
- **Hyperparameter Tuning:** RandomizedSearchCV / Optuna over key hyperparameters:
  - *Tree Depth:* `max_depth` $\in [3, 4, 6, 8, 10]$
  - *Learning Rate:* `learning_rate` $\in [0.01, 0.05, 0.1, 0.2]$
  - *Number of Estimators:* `n_estimators` $\in [100, 200, 300]$
  - *Subsampling:* `subsample` $\in [0.7, 0.8, 1.0]$, `colsample_bytree` $\in [0.7, 0.8, 1.0]$
  - *Regularization:* `reg_alpha` (L1) $\in [0, 0.1, 1.0]$, `reg_lambda` (L2) $\in [1.0, 5.0, 10.0]$

---

## 13. Comprehensive Evaluation Metrics

| Category | Specific Metric | Formula / Description | Purpose & Justification |
| :--- | :--- | :--- | :--- |
| **Primary Classification** | **Macro F1-Score** | $\frac{1}{K}\sum_{k=1}^K \frac{2 P_k R_k}{P_k + R_k}$ | Equal weighting to minority failure classes; eliminates majority-class bias. |
| **Diagnostic Sensitivity** | **Recall / Sensitivity** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ (per class) | Measures ability to catch every impending machine failure (minimizing catastrophic missed faults). |
| **Diagnostic Reliability** | **Precision** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ (per class) | Measures trustworthiness of triggered maintenance alarms (minimizing false work orders). |
| **Threshold-Independent** | **PR-AUC (Avg Precision)** | $\int P(R) dR$ | **Gold standard metric** for severely imbalanced failure datasets. |
| **General Discrimination** | **ROC-AUC** | Area under True Positive Rate vs False Positive Rate | Overall discrimination capability across operating thresholds. |
| **Operational Efficiency** | **Inference Latency** | Time ($\text{ms}$) per 1,000 test samples | Benchmarks edge hardware execution viability. |
| **Computational Footprint**| **Training Runtime** | Elapsed seconds for 5-fold cross-validation | Evaluates edge retraining feasibility. |

---

## 14. Ablation Study Matrix
To rigorously substantiate all claims for the IEEE paper, five targeted ablation studies will be conducted in Session 2:

```
[Ablation 1] Feature Selection Impact:
  Evaluate S_full (10 feat) vs S_top8 vs S_top6 vs S_top4 on Champion Model.
  Measure: Macro F1, Recall, Inference Latency (ms), Speedup (%).

[Ablation 2] Engineered Features Utility:
  Raw Sensors Only (6 feat) vs Raw + Engineered (10 feat).
  Measure: Delta in HDF, PWF, and OSF individual F1-scores.

[Ablation 3] Imbalance Correction Strategy:
  Unweighted Raw vs Cost-Sensitive Weighting vs SMOTE Oversampling.
  Measure: Minority Failure Recall, Precision, PR-AUC.

[Ablation 4] Model Architecture Hierarchy:
  Individual Baselines (LR, SVM, DT, MLP) vs Ensembles (RF, AdaBoost, XGB, LightGBM, CatBoost, Stacking).
  Measure: Macro F1, ROC-AUC, PR-AUC, Latency.

[Ablation 5] XAI Method Comparison:
  TreeSHAP exact attributions vs LIME local approximations vs Decision Tree Surrogates.
  Measure: Explanation computation time (ms), attribution fidelity, and rule complexity.
```

---

## 15. Error Analysis & Diagnostics
- **Confusion Matrix Analysis:** Granular breakdown of False Negatives (missed breakdowns) and False Positives (nuisance alarms) across all failure modes.
- **Boundary Instance Inspection:** Isolate misclassified test records to determine whether failure was caused by multi-failure overlap (e.g., simultaneous Heat + Tool Wear) or edge-case stochastic sensor noise (RNF).
- **SHAP Misclassification Audits:** Apply SHAP Waterfall plots to false-negative cases to explain *why* the ensemble failed to trigger an alert.

---

## 16. Expected Outputs & IEEE Publication Artifacts
1. **Summary Performance Tables:**
   - Table 1: Baseline vs. Advanced Ensemble Performance Comparison (Accuracy, Macro F1, PR-AUC, Latency).
   - Table 2: Feature Efficiency & Subset Ablation Benchmark ($S_{\text{full}}$ down to $S_{\text{top4}}$).
   - Table 3: Multi-Class Failure Diagnosis Breakdown (Per-Class Precision, Recall, F1 for TWF, HDF, PWF, OSF, RNF).
2. **Publication-Grade Figures:**
   - Fig 1: End-to-End System Architecture Diagram (Tri-Pillar Pipeline).
   - Fig 2: Multi-Class ROC and Precision-Recall Curves across candidate models.
   - Fig 3: Feature Efficiency Pareto Curve (Macro F1 vs. Number of Features vs. Inference Latency).
   - Fig 4: Global XAI: TreeSHAP Feature Importance Summary Bar Plot & Directional Beeswarm Plot.
   - Fig 5: Local XAI: SHAP Waterfall Diagnostic Plot for a Real Machine Failure Event.
   - Fig 6: Partial Dependence Plots (PDP) illustrating physical failure boundaries ($\Delta T$, Torque, Power).

---

## 17. Reproducibility Plan
- **Deterministic Seeding:** Fixed random seed (`RANDOM_STATE = 42`) across all data splits, SMOTE sampling, model initializations, and cross-validation folds.
- **Modular Pipeline Architecture:** Clean, decoupled Python code separating:
  - `src/data_loader.py`
  - `src/feature_engineering.py`
  - `src/feature_selection.py`
  - `src/models.py`
  - `src/evaluate.py`
  - `src/explainability.py`
- **Dependency Pinning:** Standardized environment specification (`scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, `lime`, `matplotlib`, `seaborn`, `pandas`, `numpy`).
- **No Data Leakage Guarantee:** All scalers, feature selectors, and oversamplers fitted strictly within training cross-validation folds; unseen test set held out until final blind evaluation.
