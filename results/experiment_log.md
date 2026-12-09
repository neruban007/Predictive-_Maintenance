# Complete Reproducibility & Experiment Execution Log

**Date of Execution:** August 30, 2026  
**Operating System:** Windows 11 Enterprise (x86_64)  
**Python Runtime:** Python 3.13.1  
**Package Versions:**
- `scikit-learn`: 1.9.0
- `xgboost`: 3.4.1
- `lightgbm`: 4.7.0
- `catboost`: 1.2.10
- `shap`: 0.52.0
- `lime`: 0.2.0.1
- `imbalanced-learn`: 0.14.2
- `pandas`: 2.2.3
- `numpy`: 2.2.3
- `matplotlib`: 3.10.0
- `seaborn`: 0.13.2

**Random State / Seed:** `42` (Fixed deterministically across all data splitting, SMOTE, and model seeds)

---

## 1. Execution Log & Debugging Fixes

1. **Pipeline Module Debugging:**
   - *Issue 1:* `accuracy_score` import missing in `src/ablations.py`.
   - *Fix:* Added `from sklearn.metrics import accuracy_score`.
   - *Issue 2:* `PartialDependenceDisplay.from_estimator` interface compatibility with standalone scaled models.
   - *Fix:* Wrapped models with `sklearn.pipeline.Pipeline([('scaler', scaler), ('model', model)])`.
   - *Issue 3:* Windows PowerShell CP1252 character encoding failure on Greek delta symbol ($\Delta T$).
   - *Fix:* Explicitly set `sys.stdout.reconfigure(encoding='utf-8')` and added UTF-8 safe fallbacks.
   - *Issue 4:* Pandas 2.x `DataFrame.to_latex()` dependency on missing `jinja2` package.
   - *Fix:* Implemented a robust, self-contained pure-Python `df_to_latex()` generator function.

2. **Final Successful Pipeline Execution:**
   - **Command:** `.\.venv\Scripts\python.exe src/run_all_experiments.py`
   - **Execution Status:** Exited with Return Code 0 (Success).
   - **Execution Time:** ~3 minutes 45 seconds.

---

## 2. Directory Layout & Persisted Outputs

```
results/
├── raw/
│   └── ai4i2020.csv
├── processed/
│   ├── train_data.csv
│   └── test_data.csv
├── metrics/
│   └── xai_summary.json
├── figures/
│   ├── fig1_system_architecture.png / .pdf
│   ├── fig2_roc_pr_curves.png / .pdf
│   ├── fig3_feature_efficiency_pareto.png / .pdf
│   ├── fig4a_shap_global_bar.png / .pdf
│   ├── fig4b_shap_global_beeswarm.png / .pdf
│   ├── fig5_shap_waterfall_hdf.png / .pdf
│   ├── fig5_shap_waterfall_pwf.png / .pdf
│   ├── fig5_shap_waterfall_osf.png / .pdf
│   ├── fig5_shap_waterfall_twf.png / .pdf
│   ├── fig6_partial_dependence_plots.png / .pdf
│   ├── fig7_multiclass_confusion_matrix.png / .pdf
│   └── lime_explanation_*.png
├── tables/
│   ├── table1_binary_models_benchmark.csv & table1_latex.tex
│   ├── table2_ablation_feature_efficiency.csv & table2_latex.tex
│   ├── table3_multiclass_models_benchmark.csv, table3_per_class_diagnosis_breakdown.csv & table3_latex.tex
│   ├── table4_ablation_imbalance_strategies.csv & table4_latex.tex
│   ├── table5_ablation_feature_engineering.csv & table5_latex.tex
│   └── table_feature_rankings.csv
├── logs/
├── dataset_report.md
├── feature_definitions.md
├── error_analysis.md
├── results_summary.md
└── experiment_log.md
```
