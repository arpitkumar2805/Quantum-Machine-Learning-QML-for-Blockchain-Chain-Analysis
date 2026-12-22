import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model
from services import blockchain_service, live_scoring_service
from services.live_monitor_service import monitor_service
from services.live_scoring_service import LiveScoringUnavailableError


def _make_dataset(n=200, seed=0):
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

    df = pd.concat([pd.DataFrame(rows(n_normal, False)), pd.DataFrame(rows(n_fraud, True))], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


ADDRESS = '0xdAC17F958D2ee523a2206206994597C13D831ec7'


@pytest.fixture()
def trained_classical():
    df = _make_dataset()
    blockchain_service.set_dataset(df)
    train_classical_model(df, test_size=0.2, random_state=42)
    return df


@pytest.fixture(autouse=True)
def _reset_monitor_state(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'wss://fake-rpc.invalid')
    monitor_service._monitored_wallets = []
    monitor_service._wallet_activity = {}
    monitor_service._wallet_activity_window = None
    yield
    monitor_service._monitored_wallets = []
    monitor_service._wallet_activity = {}
    monitor_service._wallet_activity_window = None


def test_score_fails_when_live_mode_disabled(trained_classical, monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', '')
    with pytest.raises(LiveScoringUnavailableError, match='disabled'):
        live_scoring_service.score_monitored_wallet(ADDRESS)


def test_score_fails_when_wallet_not_monitored(trained_classical):
    with pytest.raises(LiveScoringUnavailableError, match='not currently monitored'):
        live_scoring_service.score_monitored_wallet(ADDRESS)


def test_score_fails_when_no_window_scanned_yet(trained_classical):
    monitor_service.add_monitored_wallet(ADDRESS)
    with pytest.raises(LiveScoringUnavailableError, match='No activity window'):
        live_scoring_service.score_monitored_wallet(ADDRESS)


def test_score_succeeds_with_real_observed_activity(trained_classical):
    monitor_service.add_monitored_wallet(ADDRESS)
    monitor_service._wallet_activity[ADDRESS] = {
        'sent_tnx': 12, 'received_tnx': 34,
        'val_in_eth': 5.6, 'val_out_eth': 3.2,
        'gas_fees_paid_wei': 123456789,
    }
    monitor_service._wallet_activity_window = {'from_block': 1000, 'to_block': 1049}

    trace = live_scoring_service.score_monitored_wallet(ADDRESS)

    assert trace['wallet_address'] == ADDRESS
    assert trace['source_mode'] == 'live'
    assert trace['block_window_info'] == {'from_block': 1000, 'to_block': 1049}
    assert '50 blocks' in trace['block_window_note']
    assert 'lifetime aggregate' in trace['block_window_note']

    re = trace['raw_evidence']
    assert re['source'] == 'live_monitor_window'
    assert re['transaction_count'] == {'sent': 12, 'received': 34, 'total': 46}
    assert re['total_incoming_flow'] == 5.6
    assert re['total_outgoing_flow'] == 3.2

    fe = trace['feature_evidence']['raw_feature_values']
    assert fe['val_in'] == 5.6
    assert fe['val_out'] == 3.2
    assert fe['sent_tnx'] == 12
    assert fe['received_tnx'] == 34
    assert fe['avg val sent'] == pytest.approx(3.2 / 12)
    assert fe['avg val received'] == pytest.approx(5.6 / 34)

    assert 'classical_evidence' in trace
    assert 'final_result' in trace
    assert trace['final_result']['risk_level'] in ('LOW', 'MEDIUM', 'HIGH')


def test_score_fails_when_wallet_has_zero_activity_in_window(trained_classical):
    """A wallet with genuinely zero sent AND received transactions in the
    scanned window must be refused, not silently scored — an all-zero
    input is a fundamentally different (and far rarer) signal to a model
    trained on lifetime aggregates than 'this wallet was quiet for a
    ~10-minute window', so presenting a confident score from it would be
    misleading rather than an honest computation."""
    monitor_service.add_monitored_wallet(ADDRESS)
    monitor_service._wallet_activity[ADDRESS] = {
        'sent_tnx': 0, 'received_tnx': 0,
        'val_in_eth': 0.0, 'val_out_eth': 0.0,
        'gas_fees_paid_wei': 0,
    }
    monitor_service._wallet_activity_window = {'from_block': 1000, 'to_block': 1049}

    with pytest.raises(LiveScoringUnavailableError, match='no observed transactions'):
        live_scoring_service.score_monitored_wallet(ADDRESS)


def test_score_handles_zero_sent_or_received_without_division_error(trained_classical):
    monitor_service.add_monitored_wallet(ADDRESS)
    monitor_service._wallet_activity[ADDRESS] = {
        'sent_tnx': 0, 'received_tnx': 5,
        'val_in_eth': 2.0, 'val_out_eth': 0.0,
        'gas_fees_paid_wei': 0,
    }
    monitor_service._wallet_activity_window = {'from_block': 1, 'to_block': 50}

    trace = live_scoring_service.score_monitored_wallet(ADDRESS)
    fe = trace['feature_evidence']['raw_feature_values']
    assert fe['avg val sent'] == 0.0
    assert fe['avg val received'] == pytest.approx(2.0 / 5)


def test_persisted_trace_matches_enriched_version(trained_classical):
    from services import trace_service

    monitor_service.add_monitored_wallet(ADDRESS)
    monitor_service._wallet_activity[ADDRESS] = {
        'sent_tnx': 3, 'received_tnx': 7,
        'val_in_eth': 1.1, 'val_out_eth': 0.9,
        'gas_fees_paid_wei': 42,
    }
    monitor_service._wallet_activity_window = {'from_block': 500, 'to_block': 549}

    trace = live_scoring_service.score_monitored_wallet(ADDRESS)
    fetched = trace_service.get_trace(trace['trace_id'])

    assert fetched['wallet_address'] == ADDRESS
    assert fetched['source_mode'] == 'live'
    assert fetched['raw_evidence']['source'] == 'live_monitor_window'
