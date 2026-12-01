# Building the dashboard (Tableau / Power BI)

Run the pipeline, then connect to the CSVs in `reports/bi/`:

| File | Grain | Key columns |
|---|---|---|
| `customer_scores.csv` | one row per hold-out customer | `segment`, `ltv_tier`, `predicted_ltv`, `churn_risk`, `uplift_score`, `recommended_action` |
| `uplift_deciles.csv` | one row per uplift decile | `mean_predicted_uplift`, `observed_uplift` |

Suggested views
1. **KPI strip:** customers scored, % flagged `send_offer`, average predicted LTV, A/B lift (from `reports/metrics.json`).
2. **LTV tier x churn risk** heatmap to find high-value, high-risk customers.
3. **Uplift by decile** bar chart (predicted vs observed) to show the model ranks customers correctly.
4. **Targeting simulator:** parameter for contact fraction, with offers sent and spend saved vs. treat-all.

In production, replace the CSV source with a Redshift / Athena table written by the scoring step.
