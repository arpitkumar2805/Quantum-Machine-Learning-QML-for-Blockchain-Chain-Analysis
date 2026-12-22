import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model
from services import blockchain_service, replay_service


def _make_dataset(n=40, seed=0):
    rng = np.random.default_rng(seed)
    n_fraud = n // 4
    n_normal = n - n_fraud

    def rows(count, fraud):
        base = 5.0 if fraud else 1.0
        return {
            'total ether received': rng.normal(base, 1.0, count).clip(min=0),
            'total Ether sent': rng.normal(base * 0.8, 1.0, count).clip(min=0),
            'Sent tnx': rng.integers(1, 50, count),
            'Received Tnx': rng.integers(1, 50, count),
            'avg val sent': rng.normal(0.5, 0.1, count).clip(min=0),
            'avg val received': rng.normal(0.5, 0.1, count).clip(min=0),
            'FLAG': [1 if fraud else 0] * count,
        }

    normal_rows = rows(n_normal, fraud=False)
    fraud_rows = rows(n_fraud, fraud=True)
    df = pd.concat([pd.DataFrame(normal_rows), pd.DataFrame(fraud_rows)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, 'Address', [f"0xreplay{i:04d}" for i in range(len(df))])
    return df


@pytest.fixture()
def trained_dataset():
    df = _make_dataset()
    blockchain_service.set_dataset(df)
    train_classical_model(df, test_size=0.2, random_state=42)
    return df


def test_replay_row_is_clearly_labeled_offline_replay(trained_dataset):
    trace = replay_service.replay_row(0)
    assert trace['replay_mode'] == 'Offline Historical Replay'
    assert trace['replay_row_index'] == 0
    assert trace['source_mode'] == 'historical'


def test_replay_never_fabricates_block_or_timestamp(trained_dataset):
    trace = replay_service.replay_row(0)
    assert trace['block_window_info'] is None
    assert 'not applicable' in trace['block_window_note'].lower()


def test_replay_uses_same_trace_pipeline_shape_as_live_wallet_trace(trained_dataset):
    from services import trace_service

    address = trained_dataset.iloc[1]['Address']
    direct_trace = trace_service.analyze_wallet(wallet_address=address)
    replay_trace = replay_service.replay_row(1)

    assert set(direct_trace.keys()) <= set(replay_trace.keys())
    assert replay_trace['wallet_address'] == direct_trace['wallet_address']
    assert replay_trace['classical_evidence']['predicted_label'] == direct_trace['classical_evidence']['predicted_label']


def test_replay_batch_returns_requested_count(trained_dataset):
    traces = replay_service.replay_batch(start_index=0, count=3)
    assert len(traces) == 3
    assert all(t['replay_mode'] == 'Offline Historical Replay' for t in traces)


def test_replay_row_out_of_range_raises(trained_dataset):
    with pytest.raises(IndexError):
        replay_service.replay_row(10_000)


def test_replay_status_reports_offline_mode(trained_dataset):
    status = replay_service.get_status()
    assert status['mode'] == 'offline_historical_replay'
    assert status['mode_label'] == 'Offline Historical Replay'
    assert status['dataset_rows'] == len(trained_dataset)
