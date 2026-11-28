# Credit Risk Prediction

Predicting whether a credit applicant is a good or bad risk using the German Credit dataset.
The model's probability is turned into an approve/reject decision that minimises expected
lending cost. The analysis lives in a single notebook, backed by a small tested module, a
Streamlit demo and CI.

## Problem

Approving an applicant who defaults is far more expensive than turning away one who would
have repaid. The dataset's documentation sets this ratio at **5:1**. Accuracy is therefore
a misleading target: approving everyone is already 70% accurate. This project treats `bad`
as the positive class and optimises **expected misclassification cost per applicant**. It
also reports ranking quality (ROC-AUC, PR-AUC) and calibration (Brier score).

## Data

| | |
|---|---|
| Source | [German Credit Data with Risk](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk) (Kaggle), derived from [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), Hofmann (1994), UCI ML Repository, [doi:10.24432/C5NC77](https://doi.org/10.24432/C5NC77), CC BY 4.0 |
| Size | 1,000 applicants, 30% bad |
| Model inputs | `age`, `job`, `credit_amount`, `duration`, `housing`, `saving_accounts`, `checking_account`, `purpose` |
| Audit only | `sex`, excluded from the model as a protected attribute and used in the fairness audit |

The notebook downloads the data from Kaggle with `kagglehub`. No Kaggle account is needed
for this public dataset, and the file is cached after the first run. For reproducibility the
handle is pinned to `kabure/german-credit-data-with-risk/versions/1`, and the file's SHA-256
checksum is verified before use, so a re-upload on Kaggle cannot silently change the results.

Missing savings and
checking values are **not** missing data. Their counts (183 and 394) match the original
Statlog codes for *no savings account* and *no checking account* exactly, so they are
encoded as a `none` category. Applicants with no checking account have the lowest bad rate
(12%).

## Method

1. **Validation**: schema, range and category checks (`credit_pipeline.validate`), applied
   to training data and to every app request.
2. **Split**: stratified 80/20. The test set is scored once, at the end.
3. **Model selection**: logistic regression, decision tree, random forest, extra trees and
   XGBoost, each as a scikit-learn `Pipeline` (one-hot encoding plus model, fitted inside
   each fold). Grid search uses 5-fold CV repeated 3 times, scored by ROC-AUC, plus a
   majority-class baseline. There is no class re-weighting, so probabilities stay usable.
4. **Decision threshold**: chosen to minimise expected cost (5 x approved-bad + 1 x
   rejected-good) on **out-of-fold** training predictions, then compared with the
   Bayes-optimal 1/6.
5. **Evaluation**: held-out metrics with 2,000-sample bootstrap 95% CIs, ROC/PR/calibration
   curves, and permutation importance.
6. **Fairness audit**: rejection, false-rejection and missed-bad rates by sex and age group
   (<25 vs 25+), with approval-rate ratios.

## Results

Cross-validation on the training set (mean +/- SD over 15 folds):

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| **XGBoost** (selected) | **0.766 +/- 0.045** | 0.607 | 0.170 |
| Random forest | 0.765 +/- 0.048 | 0.611 | 0.170 |
| Logistic regression | 0.751 +/- 0.043 | 0.576 | 0.176 |
| Extra trees | 0.747 +/- 0.047 | 0.566 | 0.180 |
| Decision tree | 0.726 +/- 0.048 | 0.501 | 0.186 |
| Majority class | 0.500 | 0.300 | 0.210 |

XGBoost and random forest are statistically indistinguishable. The ranking among the
ensembles should not be over-read.

Held-out test set (n = 200), XGBoost at the cost-optimal threshold of 0.164:

| Metric | Estimate | 95% CI |
|---|---|---|
| ROC-AUC | 0.779 | 0.702 - 0.850 |
| PR-AUC | 0.654 | 0.533 - 0.770 |
| Brier score | 0.165 | 0.138 - 0.194 |
| **Expected cost / applicant** | **0.530** | 0.425 - 0.660 |
| Recall (bad) / precision (bad) | 0.917 / 0.404 | |

| Policy | Expected cost / applicant |
|---|---|
| **Model @ cost-optimal threshold** | **0.53** |
| Model @ default 0.5 threshold | 0.90 |
| Reject everyone | 0.70 |
| Approve everyone | 1.50 |

**Interpretation.** The strongest predictors are checking-account status, loan duration,
credit amount and savings. Under the 5:1 cost matrix the optimal policy is conservative: it
rejects 68% of applicants to catch 92% of bad ones.

**Fairness.** The audit flags large disparities. Approval-rate ratios are 0.54 for women vs
men (n = 60 women) and 0.10 for under-25s vs older applicants (n = 28). Good applicants in
both groups were also wrongly rejected much more often, so the gap is not explained by
base rates alone. This model is a methodological study and **must not be used for real
lending decisions** without bias mitigation, validation on current data and regulatory
review.

All figures come from the committed run of `credit_risk.ipynb` and are recorded in
[`outputs/metrics.json`](outputs/metrics.json).

## Getting started

Requires Python 3.12.

```bash
git clone https://github.com/th3realAyo/credit-risk.git
cd credit-risk
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
| Task | Command |
|---|---|
| Open the notebook | `jupyter notebook credit_risk.ipynb`, then *Restart & Run All* (3-10 min on an 8-core laptop; model search dominates) |
| Run it headless | `jupyter nbconvert --to notebook --execute --inplace credit_risk.ipynb` |
| Launch the demo app | `streamlit run app.py` |
| Run tests and lint | `pytest` and `ruff check . && ruff format --check .` |

The first notebook or test run needs internet access to download the dataset (~11 KB).
The app uses the committed model in `outputs/` and needs no data. Re-running the notebook
regenerates the model.

## License

Code is released under the [MIT License](LICENSE).
