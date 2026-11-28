"""Streamlit front-end for the credit-risk pipeline trained in credit_risk.ipynb.

Run with:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import credit_pipeline as cp

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_PATH = OUTPUT_DIR / "credit_risk_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

JOB_LEVELS = {
    0: "0 - unskilled, non-resident",
    1: "1 - unskilled, resident",
    2: "2 - skilled",
    3: "3 - highly skilled",
}
ACCOUNT_LABELS = {cp.NO_ACCOUNT: "no account"}


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("Model artefacts not found. Run credit_risk.ipynb to create outputs/.")
        st.stop()
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


model, metrics = load_artifacts()
threshold = metrics["decision_threshold"]

st.title("Credit Risk Prediction")
st.caption(
    f"{metrics['model']} trained on the German Credit dataset. "
    f"Test ROC-AUC {metrics['test']['roc_auc']['estimate']:.3f}. "
    "A decision-support demo, not a lending system."
)

left, right = st.columns(2)
with left:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    job = st.selectbox("Job", list(JOB_LEVELS), index=2, format_func=JOB_LEVELS.get)
    housing = st.selectbox("Housing", cp.ALLOWED_CATEGORIES["housing"], index=1)
    purpose = st.selectbox("Purpose", cp.ALLOWED_CATEGORIES["purpose"], index=1)
with right:
    credit_amount = st.number_input("Credit amount (DM)", min_value=1, value=2500, step=100)
    duration = st.number_input("Duration (months)", min_value=1, max_value=120, value=24)
    saving_accounts = st.selectbox(
        "Savings account",
        cp.ALLOWED_CATEGORIES["saving_accounts"],
        format_func=lambda v: ACCOUNT_LABELS.get(v, v),
    )
    checking_account = st.selectbox(
        "Checking account",
        cp.ALLOWED_CATEGORIES["checking_account"],
        format_func=lambda v: ACCOUNT_LABELS.get(v, v),
    )

applicant = pd.DataFrame(
    [
        {
            "age": age,
            "job": job,
            "credit_amount": credit_amount,
            "duration": duration,
            "housing": housing,
            "saving_accounts": saving_accounts,
            "checking_account": checking_account,
            "purpose": purpose,
        }
    ]
)[cp.FEATURES]

if st.button("Assess risk", type="primary"):
    cp.validate(applicant, training=False)
    p_bad = float(model.predict_proba(applicant)[0, 1])

    if p_bad >= threshold:
        st.error(f"Refer / reject: estimated probability of bad credit is {p_bad:.1%}.")
    else:
        st.success(f"Approve: estimated probability of bad credit is {p_bad:.1%}.")
    st.progress(p_bad, text=f"P(bad) = {p_bad:.3f}  |  decision threshold = {threshold:.3f}")
    st.caption(
        "The threshold minimises expected cost when approving a bad applicant is five "
        "times as costly as rejecting a good one, so applicants are flagged well below 50%."
    )
