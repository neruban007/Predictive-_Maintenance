import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

def evaluate_model_cv_and_test(name, model, X_train, y_train, X_test, y_test, is_multiclass=False, n_splits=5, random_state=42):
    """
    Evaluates a model using 5-Fold Stratified Cross-Validation on the training split,
    followed by blind testing on the unseen holdout test split.
    Tracks training time and precise inference latency (ms per 1,000 samples).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    cv_f1_macro = []
    cv_recall = []
    cv_precision = []
    cv_roc_auc = []
    cv_pr_auc = []
    
    # 1. 5-Fold Cross Validation
    start_train_time = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_va, y_va = X_train[val_idx], y_train[val_idx]
        
        # Scaling within fold
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_va_sc = scaler.transform(X_va)
        
        m = model
        m.fit(X_tr_sc, y_tr)
        y_val_pred = m.predict(X_va_sc)
        
        cv_f1_macro.append(f1_score(y_va, y_val_pred, average='macro', zero_division=0))
        if not is_multiclass:
            cv_recall.append(recall_score(y_va, y_val_pred, zero_division=0))
            cv_precision.append(precision_score(y_va, y_val_pred, zero_division=0))
            if hasattr(m, "predict_proba"):
                y_val_prob = m.predict_proba(X_va_sc)[:, 1]
                cv_roc_auc.append(roc_auc_score(y_va, y_val_prob))
                cv_pr_auc.append(average_precision_score(y_va, y_val_prob))
            elif hasattr(m, "decision_function"):
                y_val_prob = m.decision_function(X_va_sc)
                cv_roc_auc.append(roc_auc_score(y_va, y_val_prob))
                cv_pr_auc.append(average_precision_score(y_va, y_val_prob))
    
    train_runtime_sec = time.time() - start_train_time
    
    # 2. Final fit on full training set and evaluate on Holdout Test Set
    scaler_full = StandardScaler()
    X_train_sc = scaler_full.fit_transform(X_train)
    X_test_sc = scaler_full.transform(X_test)
    
    model.fit(X_train_sc, y_train)
    
    # Measure inference latency on test set (repeated 10 times for stable benchmarking)
    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = model.predict(X_test_sc)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0) # ms for test set
    
    # Normalize latency to ms per 1,000 samples
    latency_ms_per_1k = (np.mean(latencies) / len(X_test)) * 1000.0
    
    y_test_pred = model.predict(X_test_sc)
    
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1_macro = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
    test_f1_weighted = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
    
    metrics = {
        'Model': name,
        'CV_F1_Macro_Mean': np.mean(cv_f1_macro),
        'CV_F1_Macro_Std': np.std(cv_f1_macro),
        'CV_Train_Time_s': train_runtime_sec,
        'Test_Accuracy': test_acc,
        'Test_F1_Macro': test_f1_macro,
        'Test_F1_Weighted': test_f1_weighted,
        'Inference_Latency_ms_per_1k': latency_ms_per_1k
    }
    
    if not is_multiclass:
        test_prec = precision_score(y_test, y_test_pred, zero_division=0)
        test_rec = recall_score(y_test, y_test_pred, zero_division=0)
        test_f1_binary = f1_score(y_test, y_test_pred, zero_division=0)
        
        y_test_prob = None
        if hasattr(model, "predict_proba"):
            y_test_prob = model.predict_proba(X_test_sc)[:, 1]
        elif hasattr(model, "decision_function"):
            y_test_prob = model.decision_function(X_test_sc)
            
        test_roc_auc = roc_auc_score(y_test, y_test_prob) if y_test_prob is not None else np.nan
        test_pr_auc = average_precision_score(y_test, y_test_prob) if y_test_prob is not None else np.nan
        
        metrics.update({
            'Test_Precision': test_prec,
            'Test_Recall': test_rec,
            'Test_F1_Binary': test_f1_binary,
            'Test_ROC_AUC': test_roc_auc,
            'Test_PR_AUC': test_pr_auc,
            'CV_Precision_Mean': np.mean(cv_precision) if cv_precision else np.nan,
            'CV_Recall_Mean': np.mean(cv_recall) if cv_recall else np.nan,
            'CV_ROC_AUC_Mean': np.mean(cv_roc_auc) if cv_roc_auc else np.nan,
            'CV_PR_AUC_Mean': np.mean(cv_pr_auc) if cv_pr_auc else np.nan
        })
        
        # Curves
        fpr, tpr, _ = roc_curve(y_test, y_test_prob) if y_test_prob is not None else (None, None, None)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_test_prob) if y_test_prob is not None else (None, None, None)
        cm = confusion_matrix(y_test, y_test_pred)
        
        curve_data = {
            'fpr': fpr.tolist() if fpr is not None else None,
            'tpr': tpr.tolist() if tpr is not None else None,
            'precision_curve': prec_curve.tolist() if prec_curve is not None else None,
            'recall_curve': rec_curve.tolist() if rec_curve is not None else None,
            'confusion_matrix': cm.tolist(),
            'y_test_prob': y_test_prob.tolist() if y_test_prob is not None else None,
            'y_test_pred': y_test_pred.tolist()
        }
    else:
        cm = confusion_matrix(y_test, y_test_pred)
        clf_rep = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)
        curve_data = {
            'confusion_matrix': cm.tolist(),
            'classification_report': clf_rep,
            'y_test_pred': y_test_pred.tolist()
        }
        
    return metrics, curve_data, model, scaler_full
