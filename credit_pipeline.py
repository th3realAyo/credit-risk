from __future__ import annotations

import contextlib
import hashlib
import io
import logging
from collections.abc import Callable
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Pinned to a dataset version so a re-upload on Kaggle cannot silently change the data.
KAGGLE_HANDLE = "kabure/german-credit-data-with-risk/versions/1"
DATASET_FILE = "german_credit_data.csv"
# SHA-256 of that file with line endings normalised to LF (platform-independent).
DATASET_SHA256 = "42be3b82a2e5073bd5ca23bce1d1c31426b78f72d20cd892f3aacaa2ba30a075"

TARGET = "risk"
POSITIVE_LABEL = "bad"

NUMERIC_FEATURES = ["age", "job", "credit_amount", "duration"]
CATEGORICAL_FEATURES = ["housing", "saving_accounts", "checking_account", "purpose"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PROTECTED_ATTRIBUTES = ["sex", "age"]
NO_ACCOUNT = "none"

ALLOWED_CATEGORIES = {
    "sex": ["female", "male"],
    "housing": ["free", "own", "rent"],
    "saving_accounts": ["little", "moderate", "quite rich", "rich", NO_ACCOUNT],
    "checking_account": ["little", "moderate", "rich", NO_ACCOUNT],
    "purpose": [
        "business",
        "car",
        "domestic appliances",
        "education",
        "furniture/equipment",
        "radio/TV",
        "repairs",
        "vacation/others",
    ],
    TARGET: ["bad", "good"],
}

NUMERIC_RANGES = {
    "age": (18, 100),
    "job": (0, 3),
    "credit_amount": (1, 1_000_000),
    "duration": (1, 120),
}

# Statlog cost matrix: approving a bad applicant costs 5, rejecting a good one costs 1.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0


def file_sha256(path: Path) -> str:
    """Hash file content with LF line endings so the digest is platform-independent."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def download_dataset() -> Path:
    """Fetch the pinned dataset with kagglehub and verify its checksum.

    kagglehub caches the download (~/.cache/kagglehub by default), so only the first
    call needs network access. Public datasets download without Kaggle credentials.

    kagglehub's info logs and progress bar print the absolute cache path, which would
    leak machine-specific paths into the committed notebook, so both are silenced here.
    Warnings and errors still surface.
    """
    kagglehub_logger = logging.getLogger("kagglehub")
    previous_level = kagglehub_logger.level
    kagglehub_logger.setLevel(logging.WARNING)
    try:
        with contextlib.redirect_stderr(io.StringIO()):  # tqdm progress bar
            path = Path(kagglehub.dataset_download(KAGGLE_HANDLE)) / DATASET_FILE
    finally:
        kagglehub_logger.setLevel(previous_level)

    checksum = file_sha256(path)
    if checksum != DATASET_SHA256:
        raise ValueError(
            f"{KAGGLE_HANDLE}/{DATASET_FILE} has checksum {checksum}, expected {DATASET_SHA256}"
        )
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, drop the exported index and encode 'no account' explicitly."""
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.drop(columns=[c for c in df.columns if c.startswith("unnamed")])
    for col in ["saving_accounts", "checking_account"]:
        df[col] = df[col].fillna(NO_ACCOUNT)
    return df


def validate(df: pd.DataFrame, training: bool = True) -> None:
    """Raise ValueError describing every schema violation found in a cleaned frame.

    Training data must also carry the target and the audit-only `sex` column;
    inference requests need only the model features.
    """
    expected = FEATURES + (["sex", TARGET] if training else [])
    problems = [f"missing column '{c}'" for c in expected if c not in df.columns]

    for col, (low, high) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"'{col}' is not numeric")
            continue
        out_of_range = int((~df[col].between(low, high)).sum())
        if out_of_range:
            problems.append(f"{out_of_range} value(s) of '{col}' outside [{low}, {high}]")

    for col, allowed in ALLOWED_CATEGORIES.items():
        if col not in df.columns:
            continue
        unexpected = sorted(set(df[col].dropna().unique()) - set(allowed))
        if unexpected:
            problems.append(f"unexpected values in '{col}': {unexpected}")

    present = [c for c in expected if c in df.columns]
    missing = df[present].isna().sum()
    problems += [f"{n} missing value(s) in '{c}'" for c, n in missing.items() if n]

    if problems:
        raise ValueError("Data validation failed:\n  - " + "\n  - ".join(problems))


def encode_target(y: pd.Series) -> np.ndarray:
    """Map the risk label to 1 for 'bad' (the event of interest) and 0 for 'good'."""
    return (y == POSITIVE_LABEL).astype(int).to_numpy()


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """One-hot encode nominal features; scale numerics only for linear models.

    One-hot rather than label encoding: purpose and housing have no order, and the
    'none' account category does not sit on the little < moderate < rich scale.
    Unseen categories at inference time are encoded as all-zeros instead of failing.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[ALLOWED_CATEGORIES[c] for c in CATEGORICAL_FEATURES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator, scale_numeric: bool = False) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(scale_numeric)), ("model", estimator)])


def expected_cost(y_true: np.ndarray, p_bad: np.ndarray, threshold: float) -> float:
    """Average misclassification cost per applicant when rejecting p_bad >= threshold."""
    y_true = np.asarray(y_true)
    reject = np.asarray(p_bad) >= threshold
    false_negatives = np.sum((y_true == 1) & ~reject)  # bad applicant approved
    false_positives = np.sum((y_true == 0) & reject)  # good applicant rejected
    total = COST_FALSE_NEGATIVE * false_negatives + COST_FALSE_POSITIVE * false_positives
    return float(total / len(y_true))


def cost_optimal_threshold(y_true: np.ndarray, p_bad: np.ndarray) -> tuple[float, float]:
    """Return (threshold, cost) minimising expected cost over the observed scores.

    Ties are broken towards the higher threshold, i.e. the fewer rejections.
    Runs in O(n log n): after sorting by score, the errors at every candidate
    threshold follow from cumulative counts instead of a full pass per threshold.
    """
    y_true, p_bad = np.asarray(y_true), np.asarray(p_bad)
    order = np.argsort(p_bad, kind="stable")
    p_sorted, y_sorted = p_bad[order], y_true[order]

    candidates = np.append(np.unique(p_sorted), 1.0 + 1e-9)  # last one: approve everyone
    n_below = np.searchsorted(p_sorted, candidates, side="left")  # approved applicants
    bad_cum = np.concatenate([[0], np.cumsum(y_sorted == 1)])
    good_cum = np.concatenate([[0], np.cumsum(y_sorted == 0)])

    false_negatives = bad_cum[n_below]
    false_positives = good_cum[-1] - good_cum[n_below]
    total = COST_FALSE_NEGATIVE * false_negatives + COST_FALSE_POSITIVE * false_positives
    costs = total / len(y_true)
    best = np.flatnonzero(costs == costs.min())[-1]
    return float(candidates[best]), float(costs[best])


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval for a metric on a held-out set."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():  # resample lacks one class
            continue
        stats.append(metric(y_true[idx], scores[idx]))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, scores)), float(low), float(high)
