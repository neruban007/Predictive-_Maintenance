import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, RFECV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import json

def compute_feature_rankings(X_train, y_train, feature_names, random_state=42):
    """
    Computes feature rankings across 3 distinct methodologies:
    1. Mutual Information (non-linear filter method)
    2. Random Forest Gini Impurity (embedded tree method)
    3. RFECV with XGBoost (wrapper method)
    """
    # 1. Mutual Information
    mi_scores = mutual_info_classif(X_train, y_train, random_state=random_state)
    df_mi = pd.DataFrame({'Feature': feature_names, 'MI_Score': mi_scores})
    df_mi['MI_Rank'] = df_mi['MI_Score'].rank(ascending=False).astype(int)
    
    # 2. Tree-based Gini Importance (Random Forest + Extra Trees ensemble)
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight='balanced')
    rf.fit(X_train, y_train)
    rf_importances = rf.feature_importances_
    
    et = ExtraTreesClassifier(n_estimators=200, random_state=random_state, class_weight='balanced')
    et.fit(X_train, y_train)
    et_importances = et.feature_importances_
    
    gini_scores = (rf_importances + et_importances) / 2.0
    df_gini = pd.DataFrame({'Feature': feature_names, 'Gini_Score': gini_scores})
    df_gini['Gini_Rank'] = df_gini['Gini_Score'].rank(ascending=False).astype(int)
    
    # 3. RFECV with XGBoost
    scale_pos = (len(y_train) - sum(y_train)) / sum(y_train) if sum(y_train) > 0 else 1.0
    xgb_estimator = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos,
        random_state=random_state,
        eval_metric='logloss',
        n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rfecv = RFECV(
        estimator=xgb_estimator,
        step=1,
        cv=cv,
        scoring='f1_macro',
        min_features_to_select=4,
        n_jobs=-1
    )
    rfecv.fit(X_train, y_train)
    rfecv_ranking = rfecv.ranking_
    
    # Consolidate all rankings
    df_ranks = df_mi.merge(df_gini, on='Feature')
    df_ranks['RFECV_Rank'] = rfecv_ranking
    
    # Composite Mean Rank (Lower is better)
    df_ranks['Composite_Score'] = (df_ranks['MI_Rank'] + df_ranks['Gini_Rank'] + df_ranks['RFECV_Rank']) / 3.0
    df_ranks = df_ranks.sort_values(by='Composite_Score', ascending=True).reset_index(drop=True)
    df_ranks['Overall_Rank'] = range(1, len(df_ranks) + 1)
    
    # Define Subsets
    ranked_features = df_ranks['Feature'].tolist()
    subsets = {
        'S_full': ranked_features, # 10 features
        'S_top8': ranked_features[:8], # 8 features
        'S_top6': ranked_features[:6], # 6 features
        'S_top4': ranked_features[:4]  # 4 features
    }
    
    return df_ranks, subsets, rfecv

if __name__ == "__main__":
    from data_loader import load_ai4i_dataset
    from feature_engineering import engineer_features, get_feature_sets
    from sklearn.model_selection import train_test_split
    
    raw_df = load_ai4i_dataset()
    df_feat = engineer_features(raw_df)
    _, _, full_f = get_feature_sets()
    
    X = df_feat[full_f].values
    y = df_feat['Machine_failure'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    df_ranks, subsets, rfecv = compute_feature_rankings(X_train, y_train, full_f)
    print("\n--- Comprehensive Feature Ranking Table ---")
    print(df_ranks[['Overall_Rank', 'Feature', 'MI_Score', 'Gini_Score', 'MI_Rank', 'Gini_Rank', 'RFECV_Rank', 'Composite_Score']])
    print("\nNested Subsets:")
    for name, s in subsets.items():
        print(f"{name} ({len(s)} features): {s}")
