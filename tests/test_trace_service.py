import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model
from ml.quantum_model import train_quantum_model
from services import trace_service
from services.trace_service import (
    TraceModelUnavailableError,
    WalletNotFoundError,
)


def _make_dataset(n=200, seed=0, with_address=False):
    rng = np.random.default_rng(seed)
    n_fraud = n // 4
    n_normal = n - n_fraud

    def rows(count, fraud):
        base = 5.0 if fraud else 1.0
        data = {
            'total ether received': rng.normal(base, 1.0, count).clip(min=0),
            'total Ether sent': rng.normal(base * 0.8, 1.0, count).clip(min=0),
            'Sent tnx': rng.integers(1, 50, count),
            'Received Tnx': rng.integers(1, 50, count),
            'avg val sent': rng.normal(0.5, 0.1, count).clip(min=0),
            'avg val received': rng.normal(0.5, 0.1, count).clip(min=0),
            'FLAG': [1 if fraud else 0] * count,
        }
        return data

    normal_rows = rows(n_normal, fraud=False)
    fraud_rows = rows(n_fraud, fraud=True)
    df = pd.concat([pd.DataFrame(normal_rows), pd.DataFrame(fraud_rows)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if with_address:
        df.insert(0, 'Address', [f"0xwallet{i:04d}" for i in range(len(df))])
    return df


@pytest.fixture()
def dataset():
    return _make_dataset(with_address=True)


@pytest.fixture()
def trained(dataset):
    from services import blockchain_service
    blockchain_service.set_dataset(dataset)
    train_classical_model(dataset, test_size=0.2, random_state=42)
    train_quantum_model(sample_size=40, test_size=0.25, random_state=7)
    return dataset


def test_trace_requires_classical_model():
    from services import blockchain_service
    blockchain_service.reset_dataset()
    with pytest.raises(TraceModelUnavailableError):
        trace_service.analyze_wallet(raw_feature_values=[1.0, 1.0, 5, 5, 0.1, 0.1])


def test_trace_with_manual_features_has_all_required_top_level_fields(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])

    for key in (
        'trace_id', 'wallet_address', 'source_mode', 'network',
        'block_window_info', 'request_timestamp', 'model_run_ids',
        'dataset_sha256', 'processing_duration_seconds',
        'raw_evidence', 'feature_evidence', 'quantum_evidence',
        'classical_evidence', 'final_result', 'timeline',
    ):
        assert key in trace, f"missing top-level field: {key}"

    assert trace['wallet_address'] is None
    assert trace['source_mode'] == 'historical'
    assert trace['model_run_ids']['classical']
    assert trace['model_run_ids']['quantum']
    assert trace['raw_evidence']['source'] == 'manually_provided_features'


def test_trace_feature_evidence_contents(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    fe = trace['feature_evidence']

    assert set(fe['raw_feature_values'].keys()) == {
        'val_in', 'val_out', 'sent_tnx', 'received_tnx', 'avg val sent', 'avg val received'
    }
    assert len(fe['feature_definitions']) == 6
    assert set(fe['standardized_values'].keys()) == set(fe['raw_feature_values'].keys())
    assert fe['pca_values'] is not None and len(fe['pca_values']) == 2
    assert isinstance(fe['warnings'], list)
    assert fe['preprocessing_duration_seconds'] >= 0


def test_trace_classical_evidence_contents(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    ce = trace['classical_evidence']

    assert ce['predicted_class'] in (0, 1)
    # The threshold is cross-validated per training run (not a fixed 0.5)
    # — just check it's a genuine probability-shaped value and that the
    # predicted class is actually consistent with it.
    assert 0.0 < ce['decision_threshold'] < 1.0
    assert (ce['raw_output_probabilities']['fraud'] >= ce['decision_threshold']) == (ce['predicted_class'] == 1)
    assert 'legitimate' in ce['raw_output_probabilities'] and 'fraud' in ce['raw_output_probabilities']
    assert ce['local_feature_contributions']['available'] is True
    assert ce['processing_duration_seconds'] >= 0


def test_trace_quantum_evidence_contents(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    qe = trace['quantum_evidence']

    assert qe['available'] is True
    assert 'RY' in qe['circuit_diagram']
    assert qe['device']['name'] == 'default.qubit'
    assert qe['device']['shots'] is None
    assert 'kernel_evidence' in qe
    assert 'decision_score' in qe
    assert 'not a calibrated' in qe['decision_score_note'].lower()


def test_trace_final_result_and_explanation_use_only_trace_data(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    fr = trace['final_result']

    assert fr['selected_model'] == 'classical_random_forest'
    assert fr['risk_level'] in ('LOW', 'MEDIUM', 'HIGH')
    assert 'label' in fr['score_labels']['classical_fraud_probability']
    assert str(trace['classical_evidence']['predicted_label']) in fr['explanation']
    assert f"{fr['risk_level']}" in fr['explanation'] or fr['risk_level'].lower() in fr['explanation'].lower()


def test_trace_timeline_is_monotonic_and_has_no_fake_progress(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    timeline = trace['timeline']

    assert timeline[0]['event'] == 'trace_started'
    assert timeline[-1]['event'] == 'trace_finalized'
    elapsed = [e['elapsed_seconds'] for e in timeline]
    assert elapsed == sorted(elapsed)
    # Every event must correspond to a real, named backend step.
    allowed_events = {
        'trace_started', 'wallet_resolved', 'wallet_not_found', 'wallet_lookup_unavailable',
        'raw_evidence_resolved', 'feature_evidence_computed', 'classical_inference_completed',
        'quantum_inference_completed', 'quantum_inference_unavailable', 'quantum_inference_skipped',
        'trace_finalized',
    }
    assert all(e['event'] in allowed_events for e in timeline)


def test_trace_wallet_lookup_by_address(trained, dataset):
    address = dataset.iloc[0]['Address']
    trace = trace_service.analyze_wallet(wallet_address=address)

    assert trace['wallet_address'] == address
    assert trace['raw_evidence']['source'] == 'historical_dataset_lookup'
    assert trace['raw_evidence']['transaction_hashes'] == []
    assert 'not available' in trace['raw_evidence']['transaction_hashes_note'].lower()
    assert trace['raw_evidence']['gas_fee_values'] is None


def test_trace_wallet_not_found_raises(trained):
    with pytest.raises(WalletNotFoundError):
        trace_service.analyze_wallet(wallet_address='0xdoesnotexist')


def test_trace_persisted_and_retrievable(trained):
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    fetched = trace_service.get_trace(trace['trace_id'])
    assert fetched is not None
    assert fetched['trace_id'] == trace['trace_id']
    assert fetched['final_result']['risk_level'] == trace['final_result']['risk_level']


def test_trace_list_returns_recent_traces(trained):
    trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    trace_service.analyze_wallet(raw_feature_values=[1.0, 1.0, 5, 5, 0.1, 0.1])
    traces = trace_service.list_traces(limit=10)
    assert len(traces) >= 2


def test_trace_without_quantum_model_marks_unavailable_not_fake(dataset):
    from services import blockchain_service
    blockchain_service.set_dataset(dataset)
    train_classical_model(dataset, test_size=0.2, random_state=42)
    # Quantum intentionally not trained.
    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    assert trace['quantum_evidence']['available'] is False
    assert 'reason' in trace['quantum_evidence']
    assert trace['final_result']['score_labels']['quantum_decision_score'] is None


def test_trace_falls_back_to_live_monitor_window_when_not_in_dataset(trained, monkeypatch):
    """An address absent from the historical CSV but actively monitored with a
    real scanned block window is scored from that live activity instead of
    raising, and keeps every live-vs-lifetime honesty disclaimer."""
    from services.live_monitor_service import monitor_service

    address = '0xdAC17F958D2ee523a2206206994597C13D831ec7'
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'wss://fake-rpc.invalid')
    monitor_service._monitored_wallets = []
    monitor_service._wallet_activity = {}
    monitor_service._wallet_activity_window = None
    try:
        monitor_service.add_monitored_wallet(address)
        monitor_service._wallet_activity[address] = {
            'sent_tnx': 12, 'received_tnx': 34,
            'val_in_eth': 5.6, 'val_out_eth': 3.2,
            'gas_fees_paid_wei': 123456789,
        }
        monitor_service._wallet_activity_window = {'from_block': 1000, 'to_block': 1049}

        trace = trace_service.analyze_wallet(wallet_address=address)

        assert trace['wallet_address'] == address
        assert trace['source_mode'] == 'live'
        assert trace['raw_evidence']['source'] == 'live_monitor_window'
        assert trace['block_window_info'] == {'from_block': 1000, 'to_block': 1049}
        # The lifetime-aggregate vs short-window caveat must survive the fallback.
        assert 'lifetime aggregate' in trace['block_window_note']
        events = [e['event'] for e in trace['timeline']]
        assert 'live_monitor_fallback_used' in events
        fallback = next(e for e in trace['timeline'] if e['event'] == 'live_monitor_fallback_used')
        assert fallback['detail']['source'] == 'live_monitor_window'
        assert trace_service.get_trace(trace['trace_id']) is not None
    finally:
        monitor_service._monitored_wallets = []
        monitor_service._wallet_activity = {}
        monitor_service._wallet_activity_window = None


def test_trace_wallet_not_found_when_unmonitored_mentions_live_monitoring(trained):
    """Unchanged not-found behaviour when the address is neither in the CSV
    nor monitored — still a WalletNotFoundError, now pointing at the option."""
    with pytest.raises(WalletNotFoundError) as excinfo:
        trace_service.analyze_wallet(wallet_address='0xdoesnotexist')
    message = str(excinfo.value)
    assert 'No feature values were invented' in message
    assert 'POST /monitor/wallets' in message
