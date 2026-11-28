import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import credit_pipeline as cp


def make_applicants(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(19, 75, n),
            "job": rng.integers(0, 4, n),
            "credit_amount": rng.integers(250, 18000, n),
            "duration": rng.integers(4, 72, n),
            **{c: rng.choice(cp.ALLOWED_CATEGORIES[c], n) for c in cp.CATEGORICAL_FEATURES},
        }
    )[cp.FEATURES]


def test_expected_cost_matches_hand_calculation():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.1])
    # threshold 0.5: one bad approved (cost 5) + one good rejected (cost 1) over 5 applicants
    assert cp.expected_cost(y, p, 0.5) == pytest.approx(6 / 5)
    # approve everyone: two bad approved
    assert cp.expected_cost(y, p, 1.01) == pytest.approx(10 / 5)


def test_cost_optimal_threshold_beats_fixed_thresholds():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=500)
    y = (rng.uniform(size=500) < p).astype(int)
    threshold, cost = cp.cost_optimal_threshold(y, p)
    assert cost == pytest.approx(cp.expected_cost(y, p, threshold))
    for t in np.linspace(0, 1, 21):
        assert cost <= cp.expected_cost(y, p, t) + 1e-12


def test_threshold_recovers_bayes_optimum_on_calibrated_scores():
    # When P(bad) is exactly calibrated, the optimal cut-off is C_FP / (C_FP + C_FN) = 1/6.
    rng = np.random.default_rng(2)
    p = rng.uniform(size=50_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    threshold, _ = cp.cost_optimal_threshold(y, p)
    assert threshold == pytest.approx(1 / 6, abs=0.03)


def test_encode_target_marks_bad_as_positive():
    assert cp.encode_target(pd.Series(["good", "bad", "good"])).tolist() == [0, 1, 0]


def test_preprocessor_output_shape_and_unseen_categories():
    X = make_applicants(50)
    pre = cp.build_preprocessor().fit(X)
    n_onehot = sum(len(cp.ALLOWED_CATEGORIES[c]) for c in cp.CATEGORICAL_FEATURES)
    assert pre.transform(X).shape == (50, len(cp.NUMERIC_FEATURES) + n_onehot)

    unseen = X.head(1).assign(purpose="space travel")
    row = pre.transform(unseen)
    names = pre.get_feature_names_out()
    purpose_cols = [i for i, name in enumerate(names) if name.startswith("purpose_")]
    assert row[0, purpose_cols].sum() == 0


def test_pipeline_learns_a_simple_signal():
    X = make_applicants(600, seed=3)
    y = ((X["checking_account"] == "little") | (X["duration"] > 48)).astype(int).to_numpy()
    pipe = cp.make_pipeline(LogisticRegression(max_iter=2000), scale_numeric=True).fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))
    assert roc_auc_score(y, proba) > 0.85


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    scores = y * 0.5 + rng.uniform(size=300)
    est, low, high = cp.bootstrap_ci(y, scores, roc_auc_score, n_resamples=300)
    assert low <= est <= high
    assert 0 < high - low < 0.3
