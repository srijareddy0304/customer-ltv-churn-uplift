# Customer Lifetime Value & Churn Prediction Platform with Uplift-Based Retention Targeting

End-to-end ML project that (1) predicts 12-month **Customer Lifetime Value**, (2) predicts **churn / repurchase propensity**,
and (3) uses **uplift modeling on a randomized A/B test** to decide *who should actually receive a retention offer*, so
marketing spend goes to customers the offer changes, not to customers who would have stayed anyway.

> **Data note:** this repo runs on a *synthetic* customer dataset with a built-in heterogeneous treatment effect
> (`clv_uplift/data.py`), so it is fully reproducible and contains no proprietary data. All numbers below come from running
> `python -m clv_uplift.pipeline`. They are results on synthetic data, not production results.

## Results (60k synthetic customers, 30% hold-out, seed 42)

| Component | Metric | Result |
|---|---|---|
| Repurchase propensity (XGBoost) | ROC-AUC / PR-AUC | **0.779** / 0.961 |
| Repurchase propensity (Random Forest) | ROC-AUC | 0.778 |
| 12-month LTV (XGBoost regressor) | R² / MAE | **0.470** / $60.20 |
| A/B test (offer vs control) | Repurchase lift | +2.0 pp (+2.3% relative), z-test p = 1.6e-05 |
| Uplift model (T-learner) | AUUC vs. propensity-score targeting | **100.6 vs 34.5** |
| Policy: contact top 30% by uplift | Offer spend vs. treat-all | **-70%** |
| Policy: contact top 30% by uplift | Incremental repurchases vs. treat-all | **~101% retained** (371 vs 365) |
| Policy: top 30% by uplift vs. random 30% | Incremental repurchase rate | **6.9% vs 3.3%** |

![Qini curve](reports/qini.png)
![Uplift by decile](reports/uplift_deciles.png)

Caveats worth knowing: 90-day repurchase is the optimization target; 12-month *revenue* effects are small and noisy in
this simulation, so the revenue-based net-value numbers in `reports/metrics.json` should be read with caution.
`cost_per_offer` is an assumption in `config/config.yaml`.

## Architecture

```
 raw events ──► S3 ──► Glue (feature ETL) ──► S3 (features)
                                                │
                    Step Functions / SageMaker Pipeline
                                                ▼
        ┌───────────────┬──────────────────┬──────────────────┐
        │ Churn model   │ LTV regression   │ Uplift T-learner │   (XGBoost / RF)
        └───────┬───────┴────────┬─────────┴────────┬─────────┘
                └──────── scoring + policy ──────────┘
                                  ▼
                 S3 / Redshift ──► Tableau / Power BI dashboard
```

The core modeling code is plain Python and runs locally. `aws/` contains **deployment templates** (Glue job, SageMaker
Pipeline, Step Functions definition) showing how the same steps are orchestrated on AWS; fill in your account details
before use. They are templates and are not exercised by the local test suite.

## Repo layout

```
clv_uplift/         data.py  features.py  churn.py  ltv.py  uplift.py  plots.py  pipeline.py
config/config.yaml  hyper-parameters, offer cost, target fraction
aws/                glue_job.py  sagemaker_pipeline.py  step_functions.json
bi/README.md        how to build the Tableau / Power BI dashboard from reports/bi/*.csv
reports/            metrics.json, plots, BI-ready CSVs
tests/              unit tests (data, leakage, A/B test, uplift)
```

## Quickstart

```bash
git clone https://github.com/<your-username>/clv-churn-uplift.git
cd clv-churn-uplift
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m clv_uplift.pipeline --config config/config.yaml   # ~30s
python -m pytest -q
```

## Method

1. **Experiment:** customers are randomly assigned a retention offer (50/50). The A/B test is read out with a two-proportion z-test.
2. **Churn / propensity:** XGBoost vs. Random Forest on RFM, engagement, tenure and support features, evaluated with ROC-AUC and PR-AUC. Treatment and outcome columns are excluded from features (tested in `tests/`).
3. **LTV:** XGBoost regression on 12-month revenue, then bucketed into Low / Mid / High / VIP tiers.
4. **Uplift:** T-learner (one XGBoost model per arm); uplift = P(repurchase | offer) − P(repurchase | no offer). Evaluated with a Qini curve / AUUC and observed uplift by predicted decile.
5. **Policy evaluation:** because the hold-out set is randomized, treated-vs-control differences inside the targeted group give an unbiased estimate of each targeting policy (treat-all, random, uplift top-k).
6. **Serving to BI:** `reports/bi/customer_scores.csv` has LTV tier, churn risk, uplift score and a `recommended_action` per customer.

## Possible extensions

X-/R-learner or causal forests, calibrated probabilities, budget-constrained targeting that weights uplift by predicted LTV, drift monitoring in SageMaker Model Monitor, a Streamlit scoring app.

## License

MIT
