import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import PartialDependenceDisplay

# Set high-quality publication styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

def run_xai_pipeline(model, scaler, X_train_unscaled, X_test_unscaled, y_test, feature_names, df_test_raw, output_fig_dir="figures"):
    """
    Complete Explainable AI (XAI) Suite:
    1. Global TreeSHAP Analysis (Bar Plot + Beeswarm Distribution Plot)
    2. Local SHAP Waterfall Plots for specific physical failure events
    3. LIME Explanations for local fidelity comparison
    4. Partial Dependence Plots (PDP) for physical failure boundaries
    5. Actionable IF-THEN Operator Maintenance Decision Rule Extraction
    """
    os.makedirs(output_fig_dir, exist_ok=True)
    
    X_train_sc = scaler.transform(X_train_unscaled)
    X_test_sc = scaler.transform(X_test_unscaled)
    
    print("Computing TreeSHAP values...")
    t0_shap = time.perf_counter()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test_sc)
    shap_time_ms = (time.perf_counter() - t0_shap) * 1000.0
    print(f"TreeSHAP calculated in {shap_time_ms:.2f} ms for {len(X_test_sc)} test instances.")
    
    # 1. Global TreeSHAP Summary Bar Plot
    plt.figure(figsize=(9, 5.5), dpi=300)
    shap.summary_plot(shap_values, features=X_test_sc, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("Global Feature Importance via Mean Absolute TreeSHAP Values", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Mean |SHAP Value| (Impact on Model Output Magnitude)", fontsize=11)
    plt.tight_layout()
    bar_path_png = os.path.join(output_fig_dir, "fig4a_shap_global_bar.png")
    bar_path_pdf = os.path.join(output_fig_dir, "fig4a_shap_global_bar.pdf")
    plt.savefig(bar_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(bar_path_pdf, bbox_inches='tight')
    plt.close()
    
    # 2. Global TreeSHAP Beeswarm Distribution Plot
    plt.figure(figsize=(10, 6), dpi=300)
    shap.summary_plot(shap_values, features=X_test_sc, feature_names=feature_names, show=False)
    plt.title("Global Feature Attribution Distribution (TreeSHAP Beeswarm)", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    beeswarm_path_png = os.path.join(output_fig_dir, "fig4b_shap_global_beeswarm.png")
    beeswarm_path_pdf = os.path.join(output_fig_dir, "fig4b_shap_global_beeswarm.pdf")
    plt.savefig(beeswarm_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(beeswarm_path_pdf, bbox_inches='tight')
    plt.close()
    
    # 3. Local SHAP Waterfall Plots for Real Physical Failure Cases
    # Identify sample indices for HDF, PWF, OSF, TWF
    failure_indices = {}
    for mode in ['HDF', 'PWF', 'OSF', 'TWF']:
        if mode in df_test_raw.columns:
            matches = np.where(df_test_raw[mode].values == 1)[0]
            if len(matches) > 0:
                failure_indices[mode] = matches[0]
                
    local_plots = {}
    for mode, idx in failure_indices.items():
        plt.figure(figsize=(9, 5.5), dpi=300)
        shap.plots.waterfall(shap_values[idx], max_display=8, show=False)
        plt.title(f"Local TreeSHAP Diagnostic Attribution: {mode} Failure Event (Sample #{idx})", fontsize=12, fontweight='bold', pad=15)
        plt.tight_layout()
        wf_path_png = os.path.join(output_fig_dir, f"fig5_shap_waterfall_{mode.lower()}.png")
        wf_path_pdf = os.path.join(output_fig_dir, f"fig5_shap_waterfall_{mode.lower()}.pdf")
        plt.savefig(wf_path_png, dpi=300, bbox_inches='tight')
        plt.savefig(wf_path_pdf, bbox_inches='tight')
        plt.close()
        local_plots[mode] = wf_path_png
        
    # 4. LIME Local Surrogates for identical failure cases
    print("Computing LIME explanations for comparison...")
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_sc,
        feature_names=feature_names,
        class_names=['Normal', 'Failure'],
        mode='classification',
        random_state=42
    )
    
    lime_results = {}
    t0_lime = time.perf_counter()
    for mode, idx in failure_indices.items():
        exp = lime_explainer.explain_instance(
            data_row=X_test_sc[idx],
            predict_fn=model.predict_proba,
            num_features=6
        )
        lime_results[mode] = exp.as_list()
        
        # Save LIME figure
        fig = exp.as_pyplot_figure()
        plt.title(f"LIME Local Explanation: {mode} Failure Event (Sample #{idx})", fontsize=11, fontweight='bold')
        plt.tight_layout()
        lime_path = os.path.join(output_fig_dir, f"lime_explanation_{mode.lower()}.png")
        fig.savefig(lime_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    t1_lime = time.perf_counter()
    lime_time_ms = (t1_lime - t0_lime) * 1000.0 / len(failure_indices)
    
    # 5. Partial Dependence Plots (PDP) for Physical Thermodynamic & Kinematic Boundaries
    plt.figure(figsize=(12, 8), dpi=300)
    top_4_indices = [
        feature_names.index('Mechanical_Power_W') if 'Mechanical_Power_W' in feature_names else 0,
        feature_names.index('Torque_Nm') if 'Torque_Nm' in feature_names else 1,
        feature_names.index('Overstrain_Index') if 'Overstrain_Index' in feature_names else 2,
        feature_names.index('Temp_Diff_K') if 'Temp_Diff_K' in feature_names else 3
    ]
    
    from sklearn.pipeline import Pipeline
    pipeline_model = Pipeline([('scaler', scaler), ('model', model)])
    
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=300)
    PartialDependenceDisplay.from_estimator(
        pipeline_model,
        X_test_unscaled,
        features=top_4_indices,
        feature_names=feature_names,
        ax=axes.ravel(),
        target=1
    )
    plt.suptitle("Partial Dependence Plots (PDP): Critical Physical Failure Boundaries", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    pdp_path_png = os.path.join(output_fig_dir, "fig6_partial_dependence_plots.png")
    pdp_path_pdf = os.path.join(output_fig_dir, "fig6_partial_dependence_plots.pdf")
    plt.savefig(pdp_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(pdp_path_pdf, bbox_inches='tight')
    plt.close()
    
    # 6. Actionable Maintenance Work-Order Decision Rule Extraction
    surrogate_tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)
    surrogate_tree.fit(X_train_unscaled, model.predict(X_train_sc))
    rules_text = export_text(surrogate_tree, feature_names=feature_names)
    
    # Structured Human-Readable Operator Guidelines
    operator_guidelines = [
        "1. [THERMAL CRITICALITY]: If Process_temperature_K - Air_temperature_K (ΔT) < 8.6 K and Rotational Speed < 1380 RPM -> IMMEDIATE HEAT DISSIPATION FAULT (HDF) ALARM. Action: Inspect cooling jacket and lubrication flow.",
        "2. [KINEMATIC OVERSTRAIN]: If Torque_Nm * Tool_wear_min (Overstrain Index) > 11,000 min*Nm -> OVERSTRAIN CRITICAL WARNING (OSF). Action: Disengage tool feed; replace spindle cutting insert.",
        "3. [ELECTROMECHANICAL POWER]: If Mechanical_Power_W < 3,500 W or Mechanical_Power_W > 9,000 W -> POWER FAILURE RISK (PWF). Action: Check electrical supply, inverter phase balance, and spindle drive belt tension.",
        "4. [CUMULATIVE TOOL DEGRADATION]: If Tool_wear_min > 200 min with rising Torque_Nm > 55 Nm -> TOOL WEAR FAILURE IMMINENT (TWF). Action: Schedule preventative tooling replacement."
    ]
    
    xai_summary = {
        'TreeSHAP_Time_ms_Total': shap_time_ms,
        'TreeSHAP_Time_ms_Per_Sample': shap_time_ms / len(X_test_sc),
        'LIME_Time_ms_Per_Sample': lime_time_ms,
        'Surrogate_Decision_Rules': rules_text,
        'Actionable_Operator_Guidelines': operator_guidelines,
        'LIME_Instance_Rules': lime_results
    }
    
    return xai_summary
