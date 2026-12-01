"""Uplift modeling (T-learner) and offline policy evaluation on randomized data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


class TLearner:
    """Two outcome models, one per arm. uplift = P(repurchase | T=1) - P(repurchase | T=0)."""

    def __init__(self, params: dict, seed: int = 42):
        kw = dict(**params, eval_metric="logloss", random_state=seed, n_jobs=-1)
        self.m1, self.m0 = XGBClassifier(**kw), XGBClassifier(**kw)

    def fit(self, X, treatment, y):
        t = np.asarray(treatment) == 1
        self.m1.fit(X[t], np.asarray(y)[t])
        self.m0.fit(X[~t], np.asarray(y)[~t])
        return self

    def predict_uplift(self, X) -> np.ndarray:
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


def ab_test(treatment, y) -> dict:
    """Two-proportion z-test of the offer on 90-day repurchase."""
    from scipy.stats import norm

    t, y = np.asarray(treatment), np.asarray(y)
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    p = y.mean()
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se
    return {
        "n_treated": int(n1), "n_control": int(n0),
        "rate_treated": float(p1), "rate_control": float(p0),
        "abs_lift": float(p1 - p0), "rel_lift": float((p1 - p0) / p0),
        "z": float(z), "p_value": float(2 * (1 - norm.cdf(abs(z)))),
    }


def qini_curve(y, treatment, score):
    """Cumulative incremental repurchases when contacting customers by descending score."""
    d = pd.DataFrame({"y": y, "t": treatment, "s": score}).sort_values("s", ascending=False)
    n_t, n_c = d["t"].cumsum(), (1 - d["t"]).cumsum()
    y_t, y_c = (d["y"] * d["t"]).cumsum(), (d["y"] * (1 - d["t"])).cumsum()
    qini = y_t - y_c * (n_t / n_c.replace(0, np.nan))
    frac = np.arange(1, len(d) + 1) / len(d)
    return frac, qini.fillna(0).to_numpy()


def auuc(y, treatment, score) -> float:
    """Area under the Qini curve, normalised by the random-targeting baseline."""
    frac, q = qini_curve(y, treatment, score)
    random_line = q[-1] * frac
    diff = q - random_line
    return float(np.sum((diff[1:] + diff[:-1]) / 2 * np.diff(frac)))


def decile_table(df: pd.DataFrame, score_col: str = "uplift_score") -> pd.DataFrame:
    d = df.copy()
    d["decile"] = pd.qcut(d[score_col].rank(method="first", ascending=False), 10, labels=range(1, 11))
    rows = []
    for k, g in d.groupby("decile", observed=True):
        t, c = g[g.treatment == 1], g[g.treatment == 0]
        rows.append({
            "decile": int(k), "n": len(g),
            "mean_predicted_uplift": g[score_col].mean(),
            "observed_uplift": t.repurchase_90d.mean() - c.repurchase_90d.mean(),
            "mean_true_uplift": g.true_uplift.mean(),
        })
    return pd.DataFrame(rows)


def evaluate_policy(df: pd.DataFrame, fraction: float, cost_per_offer: float) -> dict:
    """Compare 'treat everyone' vs 'treat top-k% by uplift' using the held-out RCT.

    Because treatment was randomized, treated-vs-control differences inside the
    targeted group are an unbiased estimate of the policy's causal effect.
    """
    def effect(g):
        t, c = g[g.treatment == 1], g[g.treatment == 0]
        return (t.repurchase_90d.mean() - c.repurchase_90d.mean(),
                t.revenue_12m.mean() - c.revenue_12m.mean())

    n = len(df)
    top = df.nlargest(int(n * fraction), "uplift_score")
    rng = np.random.default_rng(0)
    rand = df.iloc[rng.permutation(n)[: len(top)]]

    out = {}
    for name, g in {"treat_all": df, "random_targeting": rand, "uplift_targeting": top}.items():
        d_rep, d_rev = effect(g)
        out[name] = {
            "customers_contacted": int(len(g)),
            "offer_spend": float(len(g) * cost_per_offer),
            "incremental_repurchase_rate": float(d_rep),
            "incremental_repurchases": float(d_rep * len(g)),
            "incremental_revenue_per_customer": float(d_rev),
            "net_value": float(d_rev * len(g) - len(g) * cost_per_offer),
        }
    a, u = out["treat_all"], out["uplift_targeting"]
    out["summary"] = {
        "spend_reduction_vs_treat_all": 1 - u["offer_spend"] / a["offer_spend"],
        "share_of_incremental_repurchases_kept": u["incremental_repurchases"] / a["incremental_repurchases"],
        "net_value_gain_vs_treat_all": u["net_value"] - a["net_value"],
        "uplift_vs_random_targeting": u["incremental_repurchase_rate"] - out["random_targeting"]["incremental_repurchase_rate"],
    }
    return out
