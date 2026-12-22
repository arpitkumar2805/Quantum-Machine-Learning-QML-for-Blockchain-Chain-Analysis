"""Strict dataset schema validation.

Applied to every dataset before it is used for preprocessing/training,
whether it's the bundled historical CSV or a user upload. Nothing here
invents labels, invents features, or silently fills missing values with
zero — a dataset that doesn't satisfy the schema is rejected with a clear
error instead.
"""
import pandas as pd

from services.feature_service import FEATURE_NAMES, apply_column_mapping, resolve_flag_column
from utils.errors import ApiError


class DatasetValidationError(ApiError):
    """Raised when a dataset fails strict schema validation."""
    status_code = 422


def validate_dataset(df):
    """Validate df against the canonical feature/label schema.

    Returns (flag_col, df_mapped) on success.
    Raises DatasetValidationError with a full list of problems on failure.
    """
    if df is None or len(df) == 0:
        raise DatasetValidationError("Dataset is empty.")

    errors = []

    # 1 & 2. Label column must exist and carry at least two classes.
    flag_col = resolve_flag_column(df)
    if flag_col is None:
        errors.append(
            f"Missing required label column. Expected one of: {list(('FLAG', 'flag'))}."
        )
    else:
        label_values = df[flag_col].dropna()
        distinct_classes = label_values.unique()
        if len(distinct_classes) < 2:
            errors.append(
                f"Label column '{flag_col}' must contain at least two classes; "
                f"found {len(distinct_classes)} ({list(distinct_classes)})."
            )
        else:
            non_binary = [v for v in distinct_classes if v not in (0, 1)]
            if non_binary:
                errors.append(
                    f"Label column '{flag_col}' must be binary (0/1); "
                    f"found unexpected values: {non_binary}."
                )

    # 3. Required feature columns must be present (after honest renaming only).
    df_mapped = apply_column_mapping(df)
    missing_features = [f for f in FEATURE_NAMES if f not in df_mapped.columns]
    if missing_features:
        errors.append(
            f"Missing required feature columns: {missing_features}. "
            "No zero-fallback or proxy substitution is applied for missing features."
        )

    # 4. Feature columns that ARE present must be numeric (or safely coercible).
    present_features = [f for f in FEATURE_NAMES if f not in missing_features]
    for f in present_features:
        col = df_mapped[f]
        coerced = pd.to_numeric(col, errors='coerce')
        invalid_mask = col.notna() & coerced.isna()
        if invalid_mask.any():
            bad_examples = col[invalid_mask].unique()[:3].tolist()
            errors.append(
                f"Feature column '{f}' contains non-numeric values that cannot be "
                f"safely converted (examples: {bad_examples})."
            )

    if errors:
        raise DatasetValidationError(" | ".join(errors))

    return flag_col, df_mapped
