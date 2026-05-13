"""
model.py
Fonctions d'entraînement, évaluation et interprétabilité
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import f1_score, roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import shap
import matplotlib.pyplot as plt


FEATURES = [
    'departures', 'arrivals', 'net_flow', 'cumulative_flow_2h',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'is_weekend', 'hour', 'day_of_week',
    'dist_centre_km', 'neighbors_500m'
]

TARGET = 'target_penury'


def temporal_split(df: pd.DataFrame, time_col: str = 'slot_30min', ratio: float = 0.8):
    """Split temporel pour éviter le data leakage."""
    df_sorted = df.sort_values(time_col)
    cutoff = int(len(df_sorted) * ratio)
    train = df_sorted.iloc[:cutoff]
    test  = df_sorted.iloc[cutoff:]
    print(f"Train : {len(train):,} | Test : {len(test):,}")
    return train, test


def get_features(df: pd.DataFrame):
    """Retourne X et y depuis le DataFrame, avec seulement les colonnes disponibles."""
    available = [f for f in FEATURES if f in df.columns]
    X = df.loc[:, available].fillna(0).astype(np.float32, copy=False)
    y = df.loc[:, TARGET].astype(np.int8, copy=False)
    return X, y, available


def temporal_train_test_features(
    df: pd.DataFrame,
    time_col: str = 'slot_30min',
    ratio: float = 0.8,
):
    """Construit X/y apres le split temporel pour limiter les copies en memoire."""
    available = [f for f in FEATURES if f in df.columns]
    if TARGET not in df.columns:
        raise KeyError(f"Colonne cible manquante : {TARGET}")

    order = df[time_col].sort_values(kind='mergesort').index
    cutoff = int(len(order) * ratio)
    train_idx = order[:cutoff]
    test_idx = order[cutoff:]

    X_train = df.loc[train_idx, available].fillna(0).astype(np.float32, copy=False)
    X_test = df.loc[test_idx, available].fillna(0).astype(np.float32, copy=False)
    y_train = df.loc[train_idx, TARGET].astype(np.int8, copy=False)
    y_test = df.loc[test_idx, TARGET].astype(np.int8, copy=False)

    print(f"Train : {len(X_train):,} | Test : {len(X_test):,}")
    print(f"Features utilisees ({len(available)}) : {available}")
    return X_train, X_test, y_train, y_test, available


def train_xgboost(X_train, y_train, X_test, y_test):
    """Entraîne XGBoost avec gestion du déséquilibre de classes."""
    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=50)
    return model


def train_random_forest(X_train, y_train):
    """Entraîne un Random Forest."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, model_name: str = 'Modèle'):
    """Affiche les métriques d'évaluation."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    print(f"\n=== {model_name} ===")
    print(f"F1-score : {f1:.4f}")
    print(f"AUC-ROC  : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Pénurie']))
    return {'f1': f1, 'auc': auc, 'y_pred': y_pred, 'y_proba': y_proba}


def plot_shap(model, X_sample, feature_names, save_path: str = None):
    """Génère les SHAP plots pour l'interprétabilité."""
    booster = model.get_booster()
    dmatrix = xgb.DMatrix(X_sample, feature_names=feature_names)
    shap_values = booster.predict(dmatrix, pred_contribs=True)[:, :-1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                      plot_type='bar', show=False)
    plt.title('Importance des features (SHAP)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'SHAP plot sauvegardé : {save_path}')
    plt.show()

    return shap_values


def save_model(model, path: str):
    """Sauvegarde le modèle."""
    joblib.dump(model, path)
    print(f'Modèle sauvegardé : {path}')


def load_model(path: str):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
