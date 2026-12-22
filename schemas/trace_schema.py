"""Request validation for POST /trace/wallet."""
from services.feature_service import FEATURE_NAMES
from utils.errors import ApiError
from utils.validators import is_valid_ethereum_address, parse_finite_float


class ValidationError(ApiError):
    status_code = 400


def _safe_repr(value):
    text = str(value)
    if len(text) > 80:
        text = text[:80] + '…'
    return repr(text)


def parse_trace_request(payload):
    """Return ('wallet_address', address) or ('features', [values...]).

    Exactly one input mode is accepted per request: a wallet address to
    look up in the active dataset, or a full manually-provided feature
    vector — never a silent mix of the two.
    """
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    address = payload.get('wallet_address')
    if address:
        if not isinstance(address, str) or not address.strip():
            raise ValidationError("wallet_address must be a non-empty string.")
        address = address.strip()
        if not is_valid_ethereum_address(address):
            raise ValidationError(
                "wallet_address is not a validly formatted Ethereum address "
                "(expected 0x followed by 40 hex characters)."
            )
        return 'wallet_address', address

    missing = [k for k in FEATURE_NAMES if k not in payload]
    if missing:
        raise ValidationError(
            "Provide either 'wallet_address' or all feature fields: "
            f"missing {missing}."
        )

    values = []
    for key in FEATURE_NAMES:
        raw = payload.get(key, 0.0)
        try:
            values.append(parse_finite_float(raw, key))
        except ValueError:
            raise ValidationError(f"Field '{key}' must be a finite number, got {_safe_repr(raw)}")
    return 'features', values
