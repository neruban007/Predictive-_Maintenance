import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    average_precision_score,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

def run_ablation_feature_efficiency(X_train_df, y_train, X_test_df, y_test, subsets, champion_model_fn, random_state=42):
    """
    Ablation 1: Feature Subset Efficiency ($S_{full}$, $S_{top8}$, $S_{top6}$, $S_{top4}$).
    Measures Macro F1, Recall, PR-AUC, Latency (ms/1k), and Computational Speedup (%).
    """
    results = []
    baseline_latency = None
    
    for subset_name, feat_list in subsets.items():
        X_tr = X_train_df[feat_list].values
        X_te = X_test_df[feat_list].values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)
        
        model = champion_model_fn()
        model.fit(X_tr_sc, y_train)
        
        # Latency benchmarking
        latencies = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = model.predict(X_te_sc)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            
        latency_ms_per_1k = (np.mean(latencies) / len(X_te)) * 1000.0
        
        if subset_name == 'S_full':
            baseline_latency = latency_ms_per_1k
            speedup_pct = 0.0
        else:
            speedup_pct = ((baseline_latency - latency_ms_per_1k) / baseline_latency) * 100.0
            
        y_pred = model.predict(X_te_sc)
        y_prob = model.predict_proba(X_te_sc)[:, 1] if hasattr(model, "predict_proba") else None
        
        results.append({
            'Feature_Subset': subset_name,
            'Num_Features': len(feat_list),
            'Feature_Reduction_Pct': ((10 - len(feat_list)) / 10.0) * 100.0,
            'Test_F1_Macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'Test_Recall': recall_score(y_test, y_pred, zero_division=0),
            'Test_Precision': precision_score(y_test, y_pred, zero_division=0),
            'Test_PR_AUC': average_precision_score(y_test, y_prob) if y_prob is not None else np.nan,
            'Test_ROC_AUC': roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan,
            'Inference_Latency_ms_per_1k': latency_ms_per_1k,
            'Latency_Speedup_Pct': speedup_pct,
            'Selected_Features': ", ".join(feat_list)
        })
        
    return pd.DataFrame(results)

def run_ablation_feature_engineering(df_train, y_train, df_test, y_test, raw_features, full_features, champion_model_fn, random_state=42):
    """
    Ablation 2: Feature Engineering Utility (Raw 6 Features vs Full 10 Features with Engineered Physics).
    Evaluates macro performance and breakdown across individual failure modes.
    """
    results = []
    configs = [
        ('Raw Sensors Only (6 Features)', raw_features),
        ('Raw + Physics-Engineered (10 Features)', full_features)
    ]
    
    for name, feat_list in configs:
        X_tr = df_train[feat_list].values
        X_te = df_test[feat_list].values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)
        
        model = champion_model_fn()
        model.fit(X_tr_sc, y_train)
        
        y_pred = model.predict(X_te_sc)
        y_prob = model.predict_proba(X_te_sc)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Evaluate breakdown on multi-failure modes
        sub_results = {
            'Configuration': name,
            'Num_Features': len(feat_list),
            'Overall_Macro_F1': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'Overall_Recall': recall_score(y_test, y_pred, zero_division=0),
            'Overall_Precision': precision_score(y_test, y_pred, zero_division=0),
            'Overall_PR_AUC': average_precision_score(y_test, y_prob) if y_prob is not None else np.nan,
        }
        
        # Per-failure mode recall on test set
        for mode in ['HDF', 'PWF', 'OSF', 'TWF', 'RNF']:
            if mode in df_test.columns:
                mask = (df_test[mode] == 1)
                if mask.sum() > 0:
                    mode_recall = recall_score(y_test[mask], y_pred[mask], zero_division=0)
                    sub_results[f'Recall_{mode}'] = mode_recall
                    
        results.append(sub_results)
        
    return pd.DataFrame(results)

def run_ablation_imbalance_strategies(X_train, y_train, X_test, y_test, random_state=42):
    """
    Ablation 3: Imbalance Strategy Comparison:
    - 1. Unweighted / Raw Loss
    - 2. Cost-Sensitive Loss Weighting (scale_pos_weight = N_neg / N_pos)
    - 3. SMOTE Oversampling inside CV folds
    """
    results = []
    scale_pos = (len(y_train) - sum(y_train)) / sum(y_train)
    
    strategies = [
        ('Unmitigated (No Weighting / Raw Loss)', 'raw'),
        ('Cost-Sensitive Loss Weighting (scale_pos_weight)', 'cost_sensitive'),
        ('Synthetic Oversampling (SMOTE k=5)', 'smote')
    ]
    
    for strat_name, strat_type in strategies:
        if strat_type == 'raw':
            model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, eval_metric='logloss', random_state=random_state, n_jobs=-1)
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train)
            X_te_sc = scaler.transform(X_test)
            model.fit(X_tr_sc, y_train)
        elif strat_type == 'cost_sensitive':
            model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, scale_pos_weight=scale_pos, eval_metric='logloss', random_state=random_state, n_jobs=-1)
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train)
            X_te_sc = scaler.transform(X_test)
            model.fit(X_tr_sc, y_train)
        elif strat_type == 'smote':
            sm = SMOTE(k_neighbors=5, random_state=random_state)
            X_res, y_res = sm.fit_resample(X_train, y_train)
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_res)
            X_te_sc = scaler.transform(X_test)
            model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, eval_metric='logloss', random_state=random_state, n_jobs=-1)
            model.fit(X_tr_sc, y_res)
            
        y_pred = model.predict(X_te_sc)
        y_prob = model.predict_proba(X_te_sc)[:, 1]
        
        results.append({
            'Imbalance_Strategy': strat_name,
            'Test_Accuracy': accuracy_score(y_test, y_pred),
            'Minority_Recall': recall_score(y_test, y_pred, zero_division=0),
            'Minority_Precision': precision_score(y_test, y_pred, zero_division=0),
            'Macro_F1': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'PR_AUC': average_precision_score(y_test, y_prob),
            'ROC_AUC': roc_auc_score(y_test, y_prob)
        })
        
    return pd.DataFrame(results)
