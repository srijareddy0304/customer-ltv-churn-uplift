"""12-month Customer Lifetime Value regression."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor


def train_ltv_model(X_tr, y_tr, X_te, y_te, cfg: dict, seed: int = 42):
    model = XGBRegressor(**cfg["xgb_ltv"], random_state=seed, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "rmse": float(np.sqrt(np.mean((y_te - pred) ** 2))),
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
    }
    return model, pred, metrics


def ltv_tiers(pred: np.ndarray) -> pd.Series:
    """Bucket predicted LTV into Low / Mid / High / VIP tiers (quartiles)."""
    return pd.qcut(pd.Series(pred), 4, labels=["Low", "Mid", "High", "VIP"])
