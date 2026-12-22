"""Deterministic content hashing for dataset provenance."""
import hashlib


def sha256_of_dataframe(df):
    """SHA-256 over a canonical CSV serialization of df's current content.
    Deterministic for a given set of rows/columns/values regardless of
    whether df came from disk or an upload."""
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(csv_bytes).hexdigest()
