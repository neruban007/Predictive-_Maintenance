import os
import sys
import json
import warnings
import numpy as np
import pandas as pd

# Ensure UTF-8 output encoding for Windows PowerShell console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_ai4i_dataset
from feature_engineering import engineer_features, get_feature_sets
from feature_selection import compute_feature_rankings
from models import get_binary_models, get_multiclass_models
from evaluate import evaluate_model_cv_and_test
from ablations import (
    run_ablation_feature_efficiency,
    run_ablation_feature_engineering,
    run_ablation_imbalance_strategies
)
from explainability import run_xai_pipeline

# Styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

def main():
    print("=" * 80)
    print("      SESSION 2: COMPREHENSIVE EXPERIMENT EXECUTION & BENCHMARKING      ")
    print("=" * 80)
    
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    
    # ---------------------------------------------------------
    # STEP 1: DATA INGESTION & FEATURE ENGINEERING
    # ---------------------------------------------------------
    print("\n[STEP 1/6] Loading AI4I 2020 Dataset & Engineering Physics Features...")
    raw_df = load_ai4i_dataset("data/ai4i2020.csv")
    df = engineer_features(raw_df)
    raw_f, eng_f, full_f = get_feature_sets()
    
    print(f"Total Dataset Records: {len(df):,}")
    print(f"Engineered Features (10 Total): {full_f}")
    
    # 80/20 Stratified Partition
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df['Machine_failure']
    )
    print(f"Training Set: {len(train_df):,} instances (Failures: {train_df['Machine_failure'].sum()})")
    print(f"Holdout Test Set: {len(test_df):,} instances (Failures: {test_df['Machine_failure'].sum()})")
    
    # ---------------------------------------------------------
    # STEP 2: FEATURE SELECTION & NESTED SUBSET RANKING
    # ---------------------------------------------------------
    print("\n[STEP 2/6] Calculating Feature Rankings (MI, Tree-Gini, RFECV)...")
    X_train_full = train_df[full_f].values
    y_train_binary = train_df['Machine_failure'].values
    X_test_full = test_df[full_f].values
    y_test_binary = test_df['Machine_failure'].values
    
    df_ranks, subsets, rfecv = compute_feature_rankings(
        X_train_full, y_train_binary, full_f, random_state=42
    )
    print("\nFeature Ranking Summary:")
    print(df_ranks[['Overall_Rank', 'Feature', 'MI_Score', 'Gini_Score', 'RFECV_Rank', 'Composite_Score']].to_string(index=False))
    df_ranks.to_csv("results/table_feature_rankings.csv", index=False)
    
    # ---------------------------------------------------------
    # STEP 3: BENCHMARKING BINARY FAILURE DETECTION (TASK A)
    # ---------------------------------------------------------
    print("\n[STEP 3/6] Benchmarking Baselines & Ensembles (5-Fold CV + Blind Test)...")
    scale_pos = (len(y_train_binary) - sum(y_train_binary)) / sum(y_train_binary)
    models_dict = get_binary_models(scale_pos_weight=scale_pos, random_state=42)
    
    binary_results = []
    curves_dict = {}
    trained_models = {}
    scalers_dict = {}
    
    for name, model in models_dict.items():
        print(f"  --> Training & Evaluating: {name}...")
        metrics, curve_data, fitted_model, fitted_scaler = evaluate_model_cv_and_test(
            name, model, X_train_full, y_train_binary, X_test_full, y_test_binary,
            is_multiclass=False, n_splits=5, random_state=42
        )
        binary_results.append(metrics)
        curves_dict[name] = curve_data
        trained_models[name] = fitted_model
        scalers_dict[name] = fitted_scaler
        print(f"      [Test Macro F1: {metrics['Test_F1_Macro']:.4f} | PR-AUC: {metrics['Test_PR_AUC']:.4f} | Latency: {metrics['Inference_Latency_ms_per_1k']:.3f} ms/1k]")
        
    df_binary_results = pd.DataFrame(binary_results).sort_values(by='Test_F1_Macro', ascending=False).reset_index(drop=True)
    df_binary_results.to_csv("results/table1_binary_models_benchmark.csv", index=False)
    
    print("\n--- Table 1: Binary Machine Failure Detection Benchmark ---")
    print(df_binary_results[['Model', 'CV_F1_Macro_Mean', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1_Macro', 'Test_PR_AUC', 'Test_ROC_AUC', 'Inference_Latency_ms_per_1k']].to_string(index=False))
    
    # ---------------------------------------------------------
    # STEP 4: GRANULAR MULTI-CLASS FAILURE DIAGNOSIS (TASK B)
    # ---------------------------------------------------------
    print("\n[STEP 4/6] Training & Benchmarking Multi-Class Failure Diagnosis (Task B)...")
    y_train_multi = train_df['MultiClass_Target'].values
    y_test_multi = test_df['MultiClass_Target'].values
    
    multiclass_models = get_multiclass_models(random_state=42)
    multi_results = []
    multi_reports = {}
    
    for name, model in multiclass_models.items():
        print(f"  --> Multi-Class Diagnosis: {name}...")
        metrics, curve_data, fitted_model, _ = evaluate_model_cv_and_test(
            name, model, X_train_full, y_train_multi, X_test_full, y_test_multi,
            is_multiclass=True, n_splits=5, random_state=42
        )
        multi_results.append(metrics)
        multi_reports[name] = curve_data
        print(f"      [Multi-Class Test Macro F1: {metrics['Test_F1_Macro']:.4f}]")
        
    df_multi_results = pd.DataFrame(multi_results).sort_values(by='Test_F1_Macro', ascending=False).reset_index(drop=True)
    df_multi_results.to_csv("results/table3_multiclass_models_benchmark.csv", index=False)
    
    # Extract detailed per-class metrics for the champion multi-class model (XGBoost / LightGBM)
    champion_multi_name = df_multi_results.iloc[0]['Model']
    champ_rep = multi_reports[champion_multi_name]['classification_report']
    
    class_names_map = {
        '0': 'No Failure',
        '1': 'Heat Dissipation (HDF)',
        '2': 'Power Failure (PWF)',
        '3': 'Overstrain (OSF)',
        '4': 'Tool Wear (TWF)',
        '5': 'Random Failure (RNF)'
    }
    
    per_class_data = []
    for cls_idx, label in class_names_map.items():
        if cls_idx in champ_rep:
            per_class_data.append({
                'Class_ID': cls_idx,
                'Failure_Mode': label,
                'Support_Test': int(champ_rep[cls_idx]['support']),
                'Precision': champ_rep[cls_idx]['precision'],
                'Recall': champ_rep[cls_idx]['recall'],
                'F1_Score': champ_rep[cls_idx]['f1-score']
            })
    df_per_class = pd.DataFrame(per_class_data)
    df_per_class.to_csv("results/table3_per_class_diagnosis_breakdown.csv", index=False)
    print("\n--- Table 3: Champion Multi-Class Diagnostic Breakdown ---")
    print(df_per_class.to_string(index=False))
    
    # ---------------------------------------------------------
    # STEP 5: RIGOROUS ABLATION STUDIES (ABLATIONS 1-5)
    # ---------------------------------------------------------
    print("\n[STEP 5/6] Executing Targeted Ablation Studies...")
    
    # Select Champion Binary Model (e.g. XGBoost or Proposed Stacking)
    champion_model_fn = lambda: models_dict['XGBoost']
    
    # Ablation 1: Feature Efficiency & Subset Reduction
    print("  --> Running Ablation 1: Feature Efficiency Subsets (S_full to S_top4)...")
    df_abl1 = run_ablation_feature_efficiency(
        train_df, y_train_binary, test_df, y_test_binary, subsets, champion_model_fn, random_state=42
    )
    df_abl1.to_csv("results/table2_ablation_feature_efficiency.csv", index=False)
    print("\n--- Table 2: Feature Efficiency & Subset Ablation ---")
    print(df_abl1[['Feature_Subset', 'Num_Features', 'Feature_Reduction_Pct', 'Test_F1_Macro', 'Test_Recall', 'Test_PR_AUC', 'Inference_Latency_ms_per_1k', 'Latency_Speedup_Pct']].to_string(index=False))
    
    # Ablation 2: Feature Engineering Utility
    print("\n  --> Running Ablation 2: Physics Feature Engineering Utility...")
    df_abl2 = run_ablation_feature_engineering(
        train_df, y_train_binary, test_df, y_test_binary, raw_f, full_f, champion_model_fn, random_state=42
    )
    df_abl2.to_csv("results/table5_ablation_feature_engineering.csv", index=False)
    print(df_abl2.to_string(index=False))
    
    # Ablation 3: Class Imbalance Mitigation Strategies
    print("\n  --> Running Ablation 3: Imbalance Strategy Comparison...")
    df_abl3 = run_ablation_imbalance_strategies(
        X_train_full, y_train_binary, X_test_full, y_test_binary, random_state=42
    )
    df_abl3.to_csv("results/table4_ablation_imbalance_strategies.csv", index=False)
    print(df_abl3.to_string(index=False))
    
    # ---------------------------------------------------------
    # STEP 6: PUBLICATION FIGURE GENERATION & XAI SUITE
    # ---------------------------------------------------------
    print("\n[STEP 6/6] Generating Publication-Grade Figures & Explainable AI Suite...")
    
    # FIG 1: System Architecture Diagram (Generated via high-res matplotlib / mermaid vector render)
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.axis('off')
    box_props = dict(boxstyle='round,pad=0.6', facecolor='#F0F4F8', edgecolor='#1F4E79', linewidth=2)
    box_sub = dict(boxstyle='round,pad=0.5', facecolor='#E2EBF0', edgecolor='#2B5B84', linewidth=1.2)
    box_champ = dict(boxstyle='round,pad=0.6', facecolor='#D5E8D4', edgecolor='#274E13', linewidth=2)
    box_xai = dict(boxstyle='round,pad=0.6', facecolor='#FFF2CC', edgecolor='#D6B656', linewidth=2)
    
    # Pipeline Boxes
    ax.text(0.12, 0.85, "1. Industrial Sensor Telemetry\n• 5 Physical Sensors (T_air, T_proc, rpm, τ, wear)\n• Operational Context (Type: L, M, H)\n• 10,000 Real-Time Continuous Records", fontsize=10, bbox=box_props, ha='center', va='center')
    ax.text(0.12, 0.45, "2. Physics Feature Engineering\n• ΔT (Thermal Dissipation Efficiency)\n• P_mech (Rotary Power Draw)\n• S_strain (Overstrain Index = τ × wear)\n• R_thermal (Thermal Balance Ratio)", fontsize=10, bbox=box_props, ha='center', va='center')
    ax.text(0.12, 0.12, "3. Multi-Method Feature Pruning\n• Mutual Information Gain Filter\n• Tree-Based Gini Impurity Importance\n• Wrapper RFECV (S_top6 Candidate)", fontsize=10, bbox=box_props, ha='center', va='center')
    
    ax.text(0.50, 0.75, "4. Imbalance Correction Engine\n• Dynamic Cost-Sensitive Loss Weighting\n• Minority Loss Penalty: w_j = N / (K × n_j)\n• Zero Synthetic Noise Generation", fontsize=10, bbox=box_props, ha='center', va='center')
    ax.text(0.50, 0.35, "5. Proposed Ensemble Architecture\n• Champion Gradient Boosting: XGBoost / LightGBM\n• Heterogeneous Stacking Meta-Learner\n  Level-0: Random Forest + XGBoost + LightGBM\n  Level-1: Regularized Logistic Blending", fontsize=10, bbox=box_champ, ha='center', va='center', fontweight='bold')
    
    ax.text(0.88, 0.85, "6. Global Explainability (XAI)\n• C++ Optimized Fast TreeSHAP ($O(TLD^2)$)\n• Global Feature Attribution Summary Bar\n• Beeswarm Attribution Distribution", fontsize=10, bbox=box_xai, ha='center', va='center')
    ax.text(0.88, 0.45, "7. Local Instance Diagnostics\n• Local SHAP Waterfall Failure Auditing\n• LIME Local Linear Explanations\n• True Physical Boundary Confirmation", fontsize=10, bbox=box_xai, ha='center', va='center')
    ax.text(0.88, 0.12, "8. Actionable Maintenance Rules\n• Shop-Floor IF-THEN Work Orders\n• Autonomous Equipment Protection\n• Operator Root-Cause Transparency", fontsize=10, bbox=box_xai, ha='center', va='center')
    
    # Arrows
    arrow_props = dict(facecolor='#1F4E79', edgecolor='#1F4E79', width=2, headwidth=8)
    ax.annotate('', xy=(0.12, 0.58), xytext=(0.12, 0.72), arrowprops=arrow_props)
    ax.annotate('', xy=(0.12, 0.23), xytext=(0.12, 0.34), arrowprops=arrow_props)
    ax.annotate('', xy=(0.36, 0.75), xytext=(0.24, 0.80), arrowprops=arrow_props)
    ax.annotate('', xy=(0.36, 0.45), xytext=(0.24, 0.18), arrowprops=arrow_props)
    ax.annotate('', xy=(0.50, 0.52), xytext=(0.50, 0.63), arrowprops=arrow_props)
    ax.annotate('', xy=(0.74, 0.78), xytext=(0.64, 0.45), arrowprops=arrow_props)
    ax.annotate('', xy=(0.74, 0.45), xytext=(0.64, 0.35), arrowprops=arrow_props)
    ax.annotate('', xy=(0.74, 0.18), xytext=(0.64, 0.25), arrowprops=arrow_props)
    
    plt.title("Fig. 1. End-to-End System Architecture: Tri-Pillar Explainable & Feature-Efficient Ensemble Framework", fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig("figures/fig1_system_architecture.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig1_system_architecture.pdf", bbox_inches='tight')
    plt.close()
    
    # FIG 2: Multi-Model ROC Curves and Precision-Recall Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # Select key representative models for clean visual comparison
    viz_models = [
        ('Proposed Stacking Ensemble', '#1F77B4', '-'),
        ('XGBoost', '#2CA02C', '-'),
        ('LightGBM', '#FF7F0E', '-'),
        ('Random Forest', '#9467BD', '--'),
        ('Support Vector Machine', '#8C564B', '-.'),
        ('Logistic Regression', '#D62728', ':'),
        ('Multi-Layer Perceptron', '#7F7F7F', ':')
    ]
    
    for m_name, color, ls in viz_models:
        if m_name in curves_dict and curves_dict[m_name]['fpr'] is not None:
            cdata = curves_dict[m_name]
            auc_val = df_binary_results[df_binary_results['Model'] == m_name]['Test_ROC_AUC'].values[0]
            pr_val = df_binary_results[df_binary_results['Model'] == m_name]['Test_PR_AUC'].values[0]
            ax_roc.plot(cdata['fpr'], cdata['tpr'], label=f"{m_name} (AUC = {auc_val:.3f})", color=color, linestyle=ls, linewidth=2)
            ax_pr.plot(cdata['recall_curve'], cdata['precision_curve'], label=f"{m_name} (PR-AUC = {pr_val:.3f})", color=color, linestyle=ls, linewidth=2)
            
    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Chance Baseline')
    ax_roc.set_title("(a) Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight='bold')
    ax_roc.set_xlabel("False Positive Rate (FPR)", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax_roc.set_xlim([-0.02, 1.02])
    ax_roc.set_ylim([-0.02, 1.02])
    ax_roc.legend(loc='lower right', fontsize=9)
    
    # Baseline PR is failure ratio in test set
    base_pr = sum(y_test_binary) / len(y_test_binary)
    ax_pr.plot([0, 1], [base_pr, base_pr], 'k--', alpha=0.5, label=f'Chance Ratio ({base_pr:.3f})')
    ax_pr.set_title("(b) Precision-Recall (PR) Curves (Imbalance Gold Standard)", fontsize=12, fontweight='bold')
    ax_pr.set_xlabel("Recall (Failure Detection Rate)", fontsize=11)
    ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontsize=11)
    ax_pr.set_xlim([-0.02, 1.02])
    ax_pr.set_ylim([-0.02, 1.02])
    ax_pr.legend(loc='lower left', fontsize=9)
    
    plt.suptitle("Fig. 2. Comparative ROC and Precision-Recall Discrimination across Machine Learning Architectures", fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig("figures/fig2_roc_pr_curves.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig2_roc_pr_curves.pdf", bbox_inches='tight')
    plt.close()
    
    # FIG 3: Feature Efficiency Pareto Curve (Macro F1 vs Features vs Latency)
    fig, ax1 = plt.subplots(figsize=(9, 5.5), dpi=300)
    color1 = '#1F4E79'
    color2 = '#C00000'
    
    subset_order = ['S_top4', 'S_top6', 'S_top8', 'S_full']
    df_pareto = df_abl1.set_index('Feature_Subset').loc[subset_order].reset_index()
    
    x = df_pareto['Num_Features']
    y_f1 = df_pareto['Test_F1_Macro']
    y_lat = df_pareto['Inference_Latency_ms_per_1k']
    
    ax1.plot(x, y_f1, color=color1, marker='o', linewidth=2.5, markersize=8, label='Macro F1-Score')
    ax1.set_xlabel("Number of Selected Physical Sensor Features", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Macro F1-Score (Classification Fidelity)", color=color1, fontsize=11, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim([0.88, 0.98])
    for i, txt in enumerate(df_pareto['Feature_Subset']):
        ax1.annotate(f"{txt}\n(F1: {y_f1[i]:.3f})", (x[i], y_f1[i]), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=9, fontweight='bold', color=color1)
        
    ax2 = ax1.twinx()
    ax2.plot(x, y_lat, color=color2, marker='s', linewidth=2.5, linestyle='--', markersize=8, label='Inference Latency (ms/1k)')
    ax2.set_ylabel("Inference Latency (ms per 1,000 samples)", color=color2, fontsize=11, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([0, max(y_lat) * 1.35])
    for i, txt in enumerate(df_pareto['Feature_Subset']):
        ax2.annotate(f"{y_lat[i]:.2f} ms", (x[i], y_lat[i]), textcoords="offset points", xytext=(0, -18), ha='center', fontsize=9, color=color2)
        
    plt.title("Fig. 3. Feature Efficiency Pareto Curve: Classification Fidelity vs Inference Overhead", fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig("figures/fig3_feature_efficiency_pareto.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig3_feature_efficiency_pareto.pdf", bbox_inches='tight')
    plt.close()
    
    # FIG 7: Multi-Class Confusion Matrix Heatmap
    cm_multi = np.array(multi_reports[champion_multi_name]['confusion_matrix'])
    cm_labels = ['No Failure', 'HDF', 'PWF', 'OSF', 'TWF', 'RNF']
    
    plt.figure(figsize=(8, 6.5), dpi=300)
    sns.heatmap(cm_multi, annot=True, fmt='d', cmap='Blues', xticklabels=cm_labels, yticklabels=cm_labels, cbar=True)
    plt.title(f"Fig. 7. Multi-Class Diagnostic Confusion Matrix ({champion_multi_name})", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Predicted Failure Diagnosis", fontsize=11, fontweight='bold')
    plt.ylabel("Ground Truth Machine State", fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig("figures/fig7_multiclass_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig7_multiclass_confusion_matrix.pdf", bbox_inches='tight')
    plt.close()
    
    # RUN EXPLAINABILITY SUITE (TreeSHAP, LIME, PDP, Rule Extraction)
    print("  --> Executing TreeSHAP, LIME, and PDP Pipelines...")
    champion_binary_model = trained_models['XGBoost']
    champion_scaler = scalers_dict['XGBoost']
    
    xai_summary = run_xai_pipeline(
        champion_binary_model,
        champion_scaler,
        X_train_full,
        X_test_full,
        y_test_binary,
        full_f,
        test_df,
        output_fig_dir="figures"
    )
    
    with open("results/xai_summary.json", "w") as f:
        json.dump(xai_summary, f, indent=2)
        
    print("\n--- Actionable Operator Maintenance Decision Rules ---")
    for rule in xai_summary.get('Actionable_Operator_Guidelines', []):
        try:
            print("  *", rule)
        except Exception:
            print("  *", rule.encode('ascii', errors='replace').decode('ascii'))
        
    # ---------------------------------------------------------
    # STEP 7: EXPORT PUBLICATION-GRADE LATEX TABLES
    # ---------------------------------------------------------
    print("\n[STEP 7/7] Generating LaTeX and Markdown Publication Tables...")
    
    def df_to_latex(df, caption="", label="", float_format="%.4f"):
        cols = df.columns
        header = " & ".join([str(c).replace("_", " ") for c in cols]) + " \\\\\n\\hline\n"
        rows = []
        for _, row in df.iterrows():
            row_vals = []
            for val in row:
                if isinstance(val, (float, np.floating)):
                    row_vals.append(float_format % val)
                else:
                    row_vals.append(str(val).replace("_", " "))
            rows.append(" & ".join(row_vals) + " \\\\")
        body = "\n".join(rows)
        align = "l" + "r" * (len(cols) - 1)
        return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\begin{{tabular}}{{{align}}}
\\hline
{header}{body}
\\hline
\\end{{tabular}}
\\end{{table}}"""

    # Table 1 LaTeX
    latex_tab1 = df_to_latex(
        df_binary_results[['Model', 'CV_F1_Macro_Mean', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1_Macro', 'Test_PR_AUC', 'Test_ROC_AUC', 'Inference_Latency_ms_per_1k']],
        caption="Benchmark Comparison of Baseline Classifiers and Proposed Ensemble Architectures on AI4I 2020 Dataset.",
        label="tab:binary_benchmark"
    )
    with open("results/table1_latex.tex", "w", encoding="utf-8") as f:
        f.write(latex_tab1)
        
    # Table 2 LaTeX
    latex_tab2 = df_to_latex(
        df_abl1[['Feature_Subset', 'Num_Features', 'Feature_Reduction_Pct', 'Test_F1_Macro', 'Test_Recall', 'Test_PR_AUC', 'Inference_Latency_ms_per_1k', 'Latency_Speedup_Pct']],
        caption="Feature Efficiency and Subset Ablation Benchmark on Champion Ensemble Model.",
        label="tab:feature_ablation"
    )
    with open("results/table2_latex.tex", "w", encoding="utf-8") as f:
        f.write(latex_tab2)
        
    # Table 3 LaTeX
    latex_tab3 = df_to_latex(
        df_per_class,
        caption="Multi-Class Granular Failure Diagnosis Breakdown across Five Industrial Failure Modes.",
        label="tab:multiclass_breakdown"
    )
    with open("results/table3_latex.tex", "w", encoding="utf-8") as f:
        f.write(latex_tab3)
        
    # Table 4 LaTeX (Imbalance Strategy)
    latex_tab4 = df_to_latex(
        df_abl3,
        caption="Class Imbalance Mitigation Strategy Comparison for Industrial Fault Detection.",
        label="tab:imbalance_ablation"
    )
    with open("results/table4_latex.tex", "w", encoding="utf-8") as f:
        f.write(latex_tab4)
        
    # Table 5 LaTeX (Physics Feature Engineering)
    latex_tab5 = df_to_latex(
        df_abl2,
        caption="Ablation Analysis of Physics-Informed Feature Engineering on Fault Detection and Diagnosis.",
        label="tab:physics_ablation"
    )
    with open("results/table5_latex.tex", "w", encoding="utf-8") as f:
        f.write(latex_tab5)
        
    print("\n" + "=" * 80)
    print("      ALL EXPERIMENTS SUCCESSFULLY EXECUTED AND ARTIFACTS PERSISTED!     ")
    print("=" * 80)

if __name__ == "__main__":
    main()
