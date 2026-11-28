import pandas as pd
import pytest

import credit_pipeline as cp


@pytest.fixture(scope="module")
def raw():
    # Downloads the pinned Kaggle version on first use; kagglehub caches it afterwards.
    return pd.read_csv(cp.download_dataset())


@pytest.fixture
def clean_df(raw):
    return cp.clean(raw)


def test_download_returns_pinned_file():
    path = cp.download_dataset()
    assert path.name == cp.DATASET_FILE
    assert cp.file_sha256(path) == cp.DATASET_SHA256


def test_download_rejects_modified_data(tmp_path, monkeypatch):
    (tmp_path / cp.DATASET_FILE).write_text("tampered,data\n1,2\n")
    monkeypatch.setattr(cp.kagglehub, "dataset_download", lambda handle: str(tmp_path))
    with pytest.raises(ValueError, match="checksum"):
        cp.download_dataset()


def test_checksum_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    assert cp.file_sha256(lf) == cp.file_sha256(crlf)


def test_clean_output_passes_validation(clean_df):
    cp.validate(clean_df)
    assert not any(c.startswith("unnamed") for c in clean_df.columns)
    assert len(clean_df) == 1000


def test_missing_accounts_become_explicit_category(raw, clean_df):
    for clean_col, raw_col in [
        ("saving_accounts", "Saving accounts"),
        ("checking_account", "Checking account"),
    ]:
        assert (clean_df[clean_col] == cp.NO_ACCOUNT).sum() == raw[raw_col].isna().sum()


def test_clean_does_not_mutate_input(raw):
    before = raw.copy()
    cp.clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_validate_reports_every_problem(clean_df):
    bad = clean_df.drop(columns="duration").copy()
    bad.loc[0, "age"] = -5
    bad.loc[1, "purpose"] = "yacht"
    bad.loc[2, "housing"] = None

    with pytest.raises(ValueError) as exc:
        cp.validate(bad)

    message = str(exc.value)
    assert "missing column 'duration'" in message
    assert "'age' outside" in message
    assert "yacht" in message
    assert "missing value(s) in 'housing'" in message


def test_validate_inference_mode_needs_only_features(clean_df):
    cp.validate(clean_df[cp.FEATURES].head(1), training=False)
    with pytest.raises(ValueError, match="missing column 'sex'"):
        cp.validate(clean_df[cp.FEATURES])


def test_sex_is_not_a_model_feature():
    assert "sex" not in cp.FEATURES
    assert cp.TARGET not in cp.FEATURES
