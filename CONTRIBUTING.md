# Contributing

Thanks for your interest in improving this project. It is notebook-first:
`credit_risk.ipynb` is where analysis and modelling happen, and `credit_pipeline.py` holds
only the logic that must be shared with the app and the tests.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Workflow

1. Branch from `main` (`feature/<topic>` or `fix/<topic>`).
2. Make the change:
   - **Analysis or modelling**: edit the notebook. Logic needed outside the notebook
     (cleaning, validation, preprocessing, decision rules) goes in `credit_pipeline.py`
     with a test in `tests/`.
   - **New dependency**: pin it in `requirements.txt` and explain why in the PR.
3. Before committing, **restart the kernel and run all cells** so the saved outputs,
   `outputs/credit_risk_model.joblib` and `outputs/metrics.json` match the code.
   CI rejects notebooks with error outputs or out-of-order execution counts.
4. Run the same checks as CI:
   ```bash
   ruff check . && ruff format --check .
   pytest
   ```
5. Open a pull request describing what changed, why, and the effect on the metrics in
   `outputs/metrics.json`. If headline results change, update the README results table.

## Guidelines

- Never use the test set for modelling decisions (feature selection, tuning, threshold).
  It is scored once, in Section 7.
- Report uncertainty (CV standard deviation, bootstrap intervals) alongside any metric
  you claim as an improvement.
- Changes that affect who is approved or rejected should include the fairness-audit output.
- Comments explain *why*, not *what*.
