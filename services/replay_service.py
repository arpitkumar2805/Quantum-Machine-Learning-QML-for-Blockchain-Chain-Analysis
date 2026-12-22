"""Ethereum blockchain monitoring — MODE 2: Offline Historical Replay.

Replays rows of the bundled/uploaded historical dataset (ethereum_fraud.csv
or an uploaded equivalent) through the EXACT SAME preprocessing, scoring,
and trace pipeline used for a live wallet analysis (services.trace_service)
— so the API/UI data path is identical between modes.

This mode is always explicitly labeled "Offline Historical Replay" in its
output and never fabricates a block number or timestamp: the historical
dataset carries neither, and trace_service already reports
block_window_info as unavailable for DATA_SOURCE_MODE=historical rather
than inventing one.
"""
import pandas as pd

from services import blockchain_service, trace_service
from services.feature_service import FEATURE_NAMES, apply_column_mapping

MODE_LABEL = "Offline Historical Replay"


def _address_column(df):
    return next((c for c in df.columns if c.strip().lower() == 'address'), None)


def replay_row(row_index):
    """Replay a single historical row through the live analysis pipeline."""
    df = blockchain_service.get_dataset()
    if row_index < 0 or row_index >= len(df):
        raise IndexError(f"Row index {row_index} out of range for the active dataset ({len(df)} rows).")

    row = df.iloc[row_index]
    address_col = _address_column(df)
    address = str(row[address_col]) if address_col is not None and pd.notna(row[address_col]) else None

    if address:
        trace = trace_service.analyze_wallet(wallet_address=address)
    else:
        mapped = apply_column_mapping(pd.DataFrame([row]))
        raw_values = mapped[FEATURE_NAMES].astype(float).iloc[0].tolist()
        trace = trace_service.analyze_wallet(raw_feature_values=raw_values)

    trace['replay_mode'] = MODE_LABEL
    trace['replay_row_index'] = row_index
    return trace


def replay_batch(start_index=0, count=10):
    df = blockchain_service.get_dataset()
    end = min(start_index + count, len(df))
    return [replay_row(i) for i in range(start_index, end)]


def get_status():
    df = blockchain_service.get_dataset()
    return {
        'mode': 'offline_historical_replay',
        'mode_label': MODE_LABEL,
        'dataset_rows': len(df),
        'note': (
            'Replaying pre-recorded historical dataset rows through the live '
            'analysis pipeline. This is NOT live blockchain data — no block '
            'numbers or timestamps are attached beyond what the dataset itself '
            'contains (none).'
        ),
    }
