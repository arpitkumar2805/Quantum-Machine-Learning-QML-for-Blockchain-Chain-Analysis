"""Data source boundary between the pipeline and where transactions come from.

Today only DATA_SOURCE_MODE=historical is implemented: it serves the
bundled/uploaded CSV. DATA_SOURCE_MODE=live is a real interface stub for
Phase 7 (live Ethereum RPC monitoring) — it deliberately raises rather
than returning fabricated or silently-empty data.
"""
import os
import threading

import pandas as pd

from config import config
from utils.logging import get_logger
from utils.thread_safe_cache import ThreadSafeCache

logger = get_logger(__name__)

_state = ThreadSafeCache({'df': None})
_load_lock = threading.Lock()


def _load_historical_dataset():
    if os.path.exists(config.DEFAULT_CSV):
        return pd.read_csv(config.DEFAULT_CSV)
    raise FileNotFoundError(
        f"Default dataset not found at {config.DEFAULT_CSV}. "
        "Upload a CSV via /upload or restore ethereum_fraud.csv."
    )


def get_dataset():
    """Return the currently active dataset for DATA_SOURCE_MODE=historical.

    Raises NotImplementedError if DATA_SOURCE_MODE=live, since there is no
    live Ethereum ingestion implemented yet.
    """
    if config.DATA_SOURCE_MODE == 'live':
        raise NotImplementedError(
            "DATA_SOURCE_MODE=live is not implemented yet. Live Ethereum "
            "monitoring is planned for a later phase. Set DATA_SOURCE_MODE="
            "historical to use the CSV-based pipeline."
        )

    if _state.get('df') is None:
        with _load_lock:
            # Re-check inside the lock: another thread may have already
            # loaded it while this thread was waiting.
            if _state.get('df') is None:
                _state['df'] = _load_historical_dataset()
    return _state['df']


def set_dataset(df):
    """Replace the active dataset (used by the /upload endpoint)."""
    _state['df'] = df


def reset_dataset():
    _state['df'] = None


def find_wallet_row(address):
    """Look up a wallet by address in the currently active historical
    dataset. Returns the matching row (pandas Series) or None if the
    dataset has no address column, or no row matches — never fabricates
    a row."""
    df = get_dataset()
    address_col = next((c for c in df.columns if c.strip().lower() == 'address'), None)
    if address_col is None:
        return None
    matches = df[df[address_col].astype(str).str.lower() == str(address).lower()]
    if matches.empty:
        return None
    return matches.iloc[0]
