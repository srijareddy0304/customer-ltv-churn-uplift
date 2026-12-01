"""Synthetic customer data with a randomized retention-offer experiment.

The generator embeds a *heterogeneous* treatment effect so uplift modeling has a real
signal to find:
  * "persuadables"   - discount-sensitive customers: the offer cuts their churn
  * "sleeping dogs"  - customers with many support tickets: the offer slightly hurts
Ground-truth uplift is returned (true_uplift) for diagnostics only; it is never used for training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_customers(n: int = 60000, seed: int = 42, treatment_prob: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.gamma(3.0, 10.0, n).round(1)
    recency_days = rng.exponential(30.0, n).clip(1, 365).round()
    frequency = rng.poisson(1 + rng.gamma(2.0, 2.0, n))
    avg_order_value = rng.lognormal(3.8, 0.5, n).round(2)
    support_tickets = rng.poisson(0.6, n)
    discount_sensitivity = rng.beta(2, 5, n)
    email_open_rate = rng.beta(2, 3, n)
    app_sessions = rng.poisson(4 * email_open_rate + 1)
    segment = rng.choice(["new", "regular", "vip"], n, p=[0.30, 0.55, 0.15])

    # Baseline (no-offer) churn: no repurchase within 90 days
    base_logit = 1.8 * (
        -0.2
        + 0.012 * recency_days
        - 0.35 * np.log1p(frequency)
        - 0.015 * tenure_months
        + 0.25 * support_tickets
        - 1.2 * email_open_rate
        - 0.08 * app_sessions
        - 0.4 * (segment == "vip")
        + 0.3 * (segment == "new")
    )
    # Heterogeneous treatment effect on churn log-odds (negative = offer reduces churn)
    tau_logit = -3.0 * (discount_sensitivity - 0.22) + 0.6 * (support_tickets >= 3) - 0.1

    p_churn_control = _sigmoid(base_logit)
    p_churn_treated = _sigmoid(base_logit + tau_logit)

    treatment = rng.binomial(1, treatment_prob, n)
    p_churn = np.where(treatment == 1, p_churn_treated, p_churn_control)
    churn_90d = rng.binomial(1, p_churn)
    repurchase_90d = 1 - churn_90d

    # 12-month revenue (the LTV target): retained customers keep ordering
    lam = (0.4 + 0.35 * frequency) * (0.3 + 0.7 * repurchase_90d)
    orders_12m = rng.poisson(lam)
    revenue_12m = (orders_12m * avg_order_value * rng.lognormal(0.0, 0.2, n)).round(2)

    return pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "tenure_months": tenure_months,
            "recency_days": recency_days,
            "frequency": frequency,
            "avg_order_value": avg_order_value,
            "support_tickets": support_tickets,
            "discount_sensitivity": discount_sensitivity.round(4),
            "email_open_rate": email_open_rate.round(4),
            "app_sessions": app_sessions,
            "segment": segment,
            "treatment": treatment,
            "churn_90d": churn_90d,
            "repurchase_90d": repurchase_90d,
            "revenue_12m": revenue_12m,
            "true_uplift": (p_churn_control - p_churn_treated).round(5),  # diagnostics only
        }
    )
