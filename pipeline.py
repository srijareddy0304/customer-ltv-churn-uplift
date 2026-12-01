"""End-to-end pipeline: data -> features -> churn/LTV/uplift -> evaluation -> BI exports.

Usage:  python -m clv_uplift.pipeline --config config/config.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import yaml
from sklearn.model_selection import train_test_split

from .churn import train_churn_models
from .data import generate_customers
from .features import build_features
from .ltv import ltv_tiers, train_ltv_model
from .plots import plot_deciles, plot_qini, plot_roc
from .uplift import TLearner, ab_test, auuc, decile_table, evaluate_policy


def run(cfg: dict, reports_dir: str = "reports", artifacts_dir: str = "artifacts") -> dict:
    reports, artifacts = Path(reports_dir), Path(artifacts_dir)
    (reports / "bi").mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    df = generate_customers(cfg["n_customers"], seed, cfg["treatment_prob"])
    X = build_features(df)
    tr_idx, te_idx = train_test_split(
        df.index, test_size=cfg["test_size"], random_state=seed,
        stratify=df["treatment"].astype(str) + df["repurchase_90d"].astype(str),
    )
    tr, te = df.loc[tr_idx], df.loc[te_idx].copy()
    Xtr, Xte = X.loc[tr_idx], X.loc[te_idx]

    # 1) A/B test readout on the held-out set
    ab = ab_test(te["treatment"], te["repurchase_90d"])

    # 2) Repurchase / churn propensity (target = repurchase_90d, features exclude treatment)
    churn_models, churn_metrics = train_churn_models(Xtr, tr["repurchase_90d"], Xte, te["repurchase_90d"], cfg, seed)
    best = max(churn_metrics, key=lambda k: churn_metrics[k]["roc_auc"])
    te["repurchase_propensity"] = churn_models[best].predict_proba(Xte)[:, 1]
    te["churn_risk"] = 1 - te["repurchase_propensity"]

    # 3) LTV regression
    ltv_model, ltv_pred, ltv_metrics = train_ltv_model(Xtr, tr["revenue_12m"], Xte, te["revenue_12m"], cfg, seed)
    te["predicted_ltv"] = ltv_pred
    te["ltv_tier"] = ltv_tiers(ltv_pred).astype(str).to_numpy()

    # 4) Uplift model
    uplift = TLearner(cfg["xgb_uplift"], seed).fit(Xtr, tr["treatment"], tr["repurchase_90d"])
    te["uplift_score"] = uplift.predict_uplift(Xte)
    uplift_metrics = {
        "auuc_model": auuc(te["repurchase_90d"], te["treatment"], te["uplift_score"]),
        "auuc_propensity_baseline": auuc(te["repurchase_90d"], te["treatment"], -te["repurchase_propensity"]),
    }
    deciles = decile_table(te)
    policy = evaluate_policy(te, cfg["target_fraction"], cfg["cost_per_offer"])

    # 5) Outputs
    metrics = {
        "config": {"n_customers": cfg["n_customers"], "target_fraction": cfg["target_fraction"],
                   "cost_per_offer": cfg["cost_per_offer"], "best_churn_model": best},
        "ab_test": ab, "churn_models": churn_metrics, "ltv_model": ltv_metrics,
        "uplift_model": uplift_metrics, "policy": policy,
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_roc(te["repurchase_90d"], {k: m.predict_proba(Xte)[:, 1] for k, m in churn_models.items()}, reports / "roc.png")
    plot_qini(te["repurchase_90d"], te["treatment"], te["uplift_score"], reports / "qini.png")
    plot_deciles(deciles, reports / "uplift_deciles.png")

    # Flat CSVs for Tableau / Power BI
    te["recommended_action"] = (te["uplift_score"] >= te["uplift_score"].quantile(1 - cfg["target_fraction"])).map(
        {True: "send_offer", False: "no_offer"})
    bi_cols = ["customer_id", "segment", "ltv_tier", "predicted_ltv", "churn_risk",
               "uplift_score", "recommended_action", "treatment", "repurchase_90d", "revenue_12m"]
    te[bi_cols].to_csv(reports / "bi" / "customer_scores.csv", index=False)
    deciles.to_csv(reports / "bi" / "uplift_deciles.csv", index=False)

    joblib.dump({"churn": churn_models[best], "ltv": ltv_model, "uplift": uplift}, artifacts / "models.joblib")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    m = run(cfg)
    s = m["policy"]["summary"]
    print(f"Best churn model : {m['config']['best_churn_model']}  AUC={m['churn_models'][m['config']['best_churn_model']]['roc_auc']:.3f}")
    print(f"LTV R2           : {m['ltv_model']['r2']:.3f}   MAE=${m['ltv_model']['mae']:.2f}")
    print(f"A/B lift         : {m['ab_test']['rel_lift']*100:.1f}% relative (p={m['ab_test']['p_value']:.2g})")
    print(f"Uplift targeting : spend -{s['spend_reduction_vs_treat_all']*100:.0f}%, keeps {s['share_of_incremental_repurchases_kept']*100:.0f}% of incremental repurchases")
    print("Full results in reports/metrics.json")


if __name__ == "__main__":
    main()
