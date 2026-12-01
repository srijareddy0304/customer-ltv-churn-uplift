"""Feature engineering shared by the churn, LTV and uplift models."""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "tenure_months", "recency_days", "frequency", "avg_order_value",
    "support_tickets", "discount_sensitivity", "email_open_rate", "app_sessions",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready matrix. Never includes treatment, outcomes or true_uplift."""
    X = df[RAW_FEATURES].copy()
    X["monetary"] = df["frequency"] * df["avg_order_value"]
    X["orders_per_month"] = df["frequency"] / (df["tenure_months"] + 1.0)
    X["recency_ratio"] = df["recency_days"] / (df["tenure_months"] * 30.0 + 1.0)
    X["engagement"] = df["email_open_rate"] * np.log1p(df["app_sessions"])
    X["high_tickets"] = (df["support_tickets"] >= 3).astype(int)
    for seg in ["new", "regular", "vip"]:
        X[f"segment_{seg}"] = (df["segment"] == seg).astype(int)
    return X
