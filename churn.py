"""Churn / repurchase propensity models (XGBoost vs Random Forest)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


def train_churn_models(X_tr, y_tr, X_te, y_te, cfg: dict, seed: int = 42):
    models = {
        "xgboost": XGBClassifier(**cfg["xgb_churn"], eval_metric="logloss", random_state=seed, n_jobs=-1),
        "random_forest": RandomForestClassifier(**cfg["rf_churn"], random_state=seed, n_jobs=-1),
    }
    metrics = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y_te, p)),
            "pr_auc": float(average_precision_score(y_te, p)),
        }
    return models, metrics
