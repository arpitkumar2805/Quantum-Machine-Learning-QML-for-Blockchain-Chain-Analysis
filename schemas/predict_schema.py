"""Request validation for POST /predict."""
from services.feature_service import FEATURE_NAMES
from utils.errors import ApiError
from utils.validators import parse_finite_float


class ValidationError(ApiError):
    status_code = 400


def _safe_repr(value):
    """Bounded, quoted representation for error messages — never echoes
    more than a short prefix of arbitrary user input back to the client."""
    text = str(value)
    if len(text) > 80:
        text = text[:80] + '…'
    return repr(text)


def parse_predict_payload(payload):
    """Validate and coerce a /predict JSON payload into an ordered list of
    floats matching FEATURE_NAMES. Missing fields default to 0.0 (matching
    prior behavior); non-numeric or non-finite (NaN/Infinity) fields raise
    ValidationError rather than being silently coerced or passed through."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    values = []
    for key in FEATURE_NAMES:
        raw = payload.get(key, 0.0)
        try:
            values.append(parse_finite_float(raw, key))
        except ValueError:
            raise ValidationError(f"Field '{key}' must be a finite number, got {_safe_repr(raw)}")
    return values
