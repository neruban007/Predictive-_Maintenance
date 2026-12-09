import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    StackingClassifier
)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

def get_binary_models(scale_pos_weight=1.0, random_state=42):
    """
    Returns a dictionary of binary baseline and proposed ensemble models.
    All models configured with reproducible random states and balanced loss weights.
    """
    models = {
        # --- Baselines ---
        'Logistic Regression': LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=random_state
        ),
        'Support Vector Machine': SVC(
            kernel='rbf',
            C=1.0,
            probability=True,
            class_weight='balanced',
            random_state=random_state
        ),
        'K-Nearest Neighbors': KNeighborsClassifier(
            n_neighbors=5,
            weights='distance',
            metric='euclidean'
        ),
        'Decision Tree (CART)': DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            class_weight='balanced',
            random_state=random_state
        ),
        'Multi-Layer Perceptron': MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            max_iter=500,
            early_stopping=True,
            random_state=random_state
        ),
        
        # --- Ensemble Architectures ---
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight='balanced',
            n_jobs=-1,
            random_state=random_state
        ),
        'Extra Trees': ExtraTreesClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight='balanced',
            n_jobs=-1,
            random_state=random_state
        ),
        'AdaBoost': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=random_state),
            n_estimators=100,
            learning_rate=0.1,
            random_state=random_state
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=random_state,
            n_jobs=-1
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            verbosity=-1,
            n_jobs=-1
        ),
        'CatBoost': CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            auto_class_weights='Balanced',
            verbose=False,
            random_state=random_state,
            thread_count=-1
        )
    }
    
    # Heterogeneous Stacking Ensemble (RF + XGBoost + LightGBM -> Logistic Regression Meta-Learner)
    base_stack_estimators = [
        ('rf', RandomForestClassifier(n_estimators=150, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=random_state)),
        ('xgb', xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=random_state, n_jobs=-1)),
        ('lgb', lgb.LGBMClassifier(n_estimators=150, max_depth=5, num_leaves=25, learning_rate=0.05, scale_pos_weight=scale_pos_weight, random_state=random_state, verbosity=-1, n_jobs=-1))
    ]
    
    stacking_clf = StackingClassifier(
        estimators=base_stack_estimators,
        final_estimator=LogisticRegression(class_weight='balanced', max_iter=500, random_state=random_state),
        cv=5,
        n_jobs=-1
    )
    
    models['Proposed Stacking Ensemble'] = stacking_clf
    return models

def get_multiclass_models(class_weights=None, random_state=42):
    """
    Returns models configured for granular multi-class failure diagnosis (6 classes).
    """
    multiclass_models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight='balanced',
            n_jobs=-1,
            random_state=random_state
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            objective='multi:softprob',
            eval_metric='mlogloss',
            random_state=random_state,
            n_jobs=-1
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            class_weight='balanced',
            random_state=random_state,
            verbosity=-1,
            n_jobs=-1
        ),
        'CatBoost': CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function='MultiClass',
            auto_class_weights='Balanced',
            verbose=False,
            random_state=random_state,
            thread_count=-1
        )
    }
    return multiclass_models
