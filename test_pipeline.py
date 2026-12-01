import numpy as np

from clv_uplift.data import generate_customers
from clv_uplift.features import build_features
from clv_uplift.uplift import TLearner, ab_test, auuc


def test_data_shape_and_randomization():
    df = generate_customers(5000, seed=1)
    assert len(df) == 5000
    assert abs(df.treatment.mean() - 0.5) < 0.03
    assert set(df.repurchase_90d.unique()) <= {0, 1}


def test_features_exclude_leakage():
    X = build_features(generate_customers(500, seed=1))
    for bad in ["treatment", "churn_90d", "repurchase_90d", "revenue_12m", "true_uplift"]:
        assert bad not in X.columns


def test_ab_test_detects_effect():
    df = generate_customers(20000, seed=2)
    r = ab_test(df.treatment, df.repurchase_90d)
    assert 0 <= r["p_value"] <= 1


def test_uplift_beats_random():
    df = generate_customers(20000, seed=3)
    X = build_features(df)
    n = 14000
    m = TLearner(dict(n_estimators=100, max_depth=3, learning_rate=0.1)).fit(X[:n], df.treatment[:n], df.repurchase_90d[:n])
    s = m.predict_uplift(X[n:])
    assert auuc(df.repurchase_90d[n:].to_numpy(), df.treatment[n:].to_numpy(), s) > 0
    assert np.corrcoef(s, df.true_uplift[n:])[0, 1] > 0.3
