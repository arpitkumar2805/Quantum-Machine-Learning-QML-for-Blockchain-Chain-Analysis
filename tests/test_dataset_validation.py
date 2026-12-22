import pandas as pd
import pytest

from services.dataset_validation_service import DatasetValidationError, validate_dataset

VALID_ROWS = {
    'total ether received': [1.0, 2.0, 3.0, 4.0],
    'total Ether sent': [0.5, 1.5, 2.5, 3.5],
    'Sent tnx': [5, 6, 7, 8],
    'Received Tnx': [1, 2, 3, 4],
    'avg val sent': [0.1, 0.2, 0.3, 0.4],
    'avg val received': [0.2, 0.3, 0.4, 0.5],
    'FLAG': [0, 1, 0, 1],
}


def make_df(overrides=None, drop_cols=None):
    data = {k: list(v) for k, v in VALID_ROWS.items()}
    if overrides:
        data.update(overrides)
    df = pd.DataFrame(data)
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


def test_valid_dataset_passes():
    df = make_df()
    flag_col, df_mapped = validate_dataset(df)
    assert flag_col == 'FLAG'
    for feature in ('val_in', 'val_out', 'sent_tnx', 'received_tnx', 'avg val sent', 'avg val received'):
        assert feature in df_mapped.columns


def test_missing_label_column_raises():
    df = make_df(drop_cols=['FLAG'])
    with pytest.raises(DatasetValidationError, match='label column'):
        validate_dataset(df)


def test_one_class_dataset_raises():
    df = make_df(overrides={'FLAG': [0, 0, 0, 0]})
    with pytest.raises(DatasetValidationError, match='at least two classes'):
        validate_dataset(df)


def test_invalid_feature_type_raises():
    df = make_df(overrides={'total ether received': ['abc', 'def', '1.0', '2.0']})
    with pytest.raises(DatasetValidationError, match='non-numeric'):
        validate_dataset(df)


def test_missing_feature_column_raises():
    df = make_df(drop_cols=['Sent tnx'])
    with pytest.raises(DatasetValidationError, match='Missing required feature columns'):
        validate_dataset(df)


def test_empty_dataset_raises():
    with pytest.raises(DatasetValidationError, match='empty'):
        validate_dataset(pd.DataFrame())


def test_non_binary_label_raises():
    df = make_df(overrides={'FLAG': [0, 1, 2, 1]})
    with pytest.raises(DatasetValidationError, match='binary'):
        validate_dataset(df)
