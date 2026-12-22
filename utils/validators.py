"""Shared input validators used at request boundaries (schemas/routes)."""
import math

from web3 import Web3


def is_valid_ethereum_address(address):
    """Format-validates an Ethereum address (0x + 40 hex chars; also
    accepts and verifies EIP-55 checksummed addresses via web3.py).
    Never resolves anything on-chain — this is pure format validation."""
    if not isinstance(address, str):
        return False
    try:
        return Web3.is_address(address)
    except Exception:
        return False


def parse_finite_float(value, field_name):
    """Coerce value to a finite float, rejecting NaN/Infinity — Python's
    json module accepts the non-standard tokens "NaN"/"Infinity" by
    default, which would otherwise flow silently into scaling/model code."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Field '{field_name}' must be numeric, got {value!r}")
    if not math.isfinite(f):
        raise ValueError(f"Field '{field_name}' must be a finite number, got {value!r}")
    return f
