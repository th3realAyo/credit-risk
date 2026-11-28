"""Checks on the trained artefacts the notebook exports and the app consumes."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

import credit_pipeline as cp

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "credit_risk_model.joblib"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run credit_risk.ipynb to create outputs/"
)

APPLICANT = {
    "age": 35,
    "job": 2,
    "credit_amount": 3000,
    "duration": 24,
    "housing": "own",
    "saving_accounts": "little",
    "checking_account": cp.NO_ACCOUNT,
    "purpose": "car",
}


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metrics():
    return json.loads(METRICS_PATH.read_text())


def test_model_accepts_raw_applicant_fields(model):
    assert list(model.feature_names_in_) == cp.FEATURES
    proba = model.predict_proba(pd.DataFrame([APPLICANT]))
    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


def test_metrics_are_consistent_with_code_and_data(metrics):
    assert metrics["features"] == cp.FEATURES
    assert metrics["data"]["sha256"] == cp.DATASET_SHA256
    assert 0.0 < metrics["decision_threshold"] < 1.0


def test_model_beats_trivial_policies_on_test_set(metrics):
    # Loose floors: catch a broken pipeline, not small changes in the score.
    assert metrics["test"]["roc_auc"]["estimate"] > 0.70
    policy_costs = metrics["test_policy_costs"]
    model_cost = metrics["test"]["expected_cost"]["estimate"]
    assert model_cost < policy_costs["Approve everyone"]
    assert model_cost < policy_costs["Reject everyone"]


def test_streamlit_app_runs_and_predicts():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    messages = [m.value for m in (*app.success, *app.error)]
    assert len(messages) == 1
    assert "probability of bad credit" in messages[0]
