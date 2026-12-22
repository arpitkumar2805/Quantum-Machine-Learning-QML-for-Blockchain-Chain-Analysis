import asyncio
import threading
import time

import pytest

from services.ethereum_client import EthereumConnectionError
from services.live_monitor_service import (
    LiveMonitorService,
    LiveMonitoringUnavailableError,
    MODE_LIVE,
    MODE_OFFLINE_REPLAY,
)


def _wait_until(predicate, timeout=2.0, interval=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@pytest.fixture(autouse=True)
def _historical_mode(monkeypatch):
    monkeypatch.setattr('config.config.DATA_SOURCE_MODE', 'historical')
    yield


def test_offline_mode_when_rpc_not_configured(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', '')
    service = LiveMonitorService()

    assert service.is_live_enabled() is False
    assert service.get_mode() == MODE_OFFLINE_REPLAY
    assert service.get_mode_label() == 'Offline Historical Replay'

    with pytest.raises(LiveMonitoringUnavailableError):
        service.start()


def test_unavailable_rpc_reports_error_without_crashing(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    def failing_builder(url):
        raise EthereumConnectionError(f"Could not connect to Ethereum RPC endpoint: {url}")

    service = LiveMonitorService(sync_client_builder=failing_builder)
    assert service.get_mode() == MODE_LIVE

    service.start()
    try:
        assert _wait_until(lambda: service.get_status()['provider_status'] == 'error')
        status = service.get_status()
        assert status['provider_status'] == 'error'
        assert 'Could not connect' in status['last_error']
        assert status['latest_observed_block'] is None
    finally:
        service.stop()


def test_provider_failure_mid_stream_marks_error_and_keeps_retrying(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    call_count = {'n': 0}

    class FakeEth:
        def get_block(self, identifier):
            call_count['n'] += 1
            if call_count['n'] >= 3:
                raise ConnectionError("RPC endpoint dropped the connection")
            return {'number': 100 + call_count['n'], 'timestamp': time.time()}

    class FakeW3:
        eth = FakeEth()

    service = LiveMonitorService(sync_client_builder=lambda url: FakeW3())
    service.start()
    try:
        assert _wait_until(lambda: service.get_status()['latest_observed_block'] is not None)
        assert _wait_until(lambda: service.get_status()['provider_status'] == 'error', timeout=3.0)
        status = service.get_status()
        assert status['provider_status'] == 'error'
        assert 'dropped the connection' in status['last_error']
    finally:
        service.stop()


def test_monitoring_status_structure(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', '')
    service = LiveMonitorService()
    status = service.get_status()

    for key in (
        'provider_status', 'transport', 'latest_observed_block',
        'ingestion_lag_seconds', 'monitored_wallet_count', 'monitored_wallets',
        'mode', 'mode_label', 'max_monitored_wallets', 'network',
        'poll_interval_seconds', 'monitor_window_blocks', 'rpc_configured',
    ):
        assert key in status, f"missing status field: {key}"

    assert status['mode'] == MODE_OFFLINE_REPLAY
    assert status['monitored_wallet_count'] == 0
    assert status['rpc_configured'] is False
    assert status['provider_status'] == 'not_configured'


def test_provider_status_is_idle_not_not_configured_when_enabled_but_unstarted(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    service = LiveMonitorService()

    status = service.get_status()
    assert status['rpc_configured'] is True
    assert status['provider_status'] == 'idle'


def test_monitored_wallet_add_remove_and_cap(monkeypatch):
    monkeypatch.setattr('config.config.MAX_MONITORED_WALLETS', 2)
    service = LiveMonitorService()

    service.add_monitored_wallet('0xaaa')
    service.add_monitored_wallet('0xbbb')
    assert service.get_status()['monitored_wallet_count'] == 2

    with pytest.raises(ValueError, match='Maximum monitored wallets'):
        service.add_monitored_wallet('0xccc')

    service.remove_monitored_wallet('0xaaa')
    assert service.get_status()['monitored_wallet_count'] == 1
    service.add_monitored_wallet('0xccc')
    assert service.get_status()['monitored_wallet_count'] == 2


def test_successful_polling_updates_latest_block_and_lag(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    class FakeEth:
        def get_block(self, identifier):
            return {'number': 12345, 'timestamp': time.time() - 2}

    class FakeW3:
        eth = FakeEth()

    service = LiveMonitorService(sync_client_builder=lambda url: FakeW3())
    service.start()
    try:
        assert _wait_until(lambda: service.get_status()['latest_observed_block'] == 12345)
        status = service.get_status()
        assert status['provider_status'] == 'connected'
        assert status['transport'] == 'http_polling'
        assert status['ingestion_lag_seconds'] is not None
        # Lag is measured against the block's real timestamp, not just
        # "0 because we observed it the instant it changed".
        assert status['ingestion_lag_seconds'] >= 1.5
    finally:
        service.stop()


def test_stop_is_prompt_and_status_reflects_actual_thread_state(monkeypatch):
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    class FakeEth:
        def get_block(self, identifier):
            return {'number': 1, 'timestamp': time.time()}

    class FakeW3:
        eth = FakeEth()

    service = LiveMonitorService(sync_client_builder=lambda url: FakeW3())
    service.start()
    assert _wait_until(lambda: service.get_status()['provider_status'] == 'connected')

    start = time.time()
    service.stop()
    elapsed = time.time() - start

    assert elapsed < 2.0, f"stop() took {elapsed:.2f}s — should return promptly for a fast poll interval"
    assert service.get_status()['provider_status'] == 'stopped'
    assert service._thread.is_alive() is False


def test_stop_status_eventually_reaches_stopped_even_if_join_times_out(monkeypatch):
    """A slow shutdown (e.g. a websocket close handshake outliving
    stop()'s bounded join) must not leave provider_status stuck on
    'stopping' forever once the thread has actually finished."""
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'http://fake-rpc.invalid:8545')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    release_shutdown = threading.Event()

    class FakeEth:
        def get_block(self, identifier):
            return {'number': 1, 'timestamp': time.time()}

    class FakeW3:
        eth = FakeEth()

    service = LiveMonitorService(sync_client_builder=lambda url: FakeW3())

    real_run_polling_loop = service._run_polling_loop

    def slow_shutdown_polling_loop():
        real_run_polling_loop()
        # Simulate a shutdown step that outlives stop()'s join window.
        release_shutdown.wait(timeout=5)

    service._run_polling_loop = slow_shutdown_polling_loop
    service.start()
    assert _wait_until(lambda: service.get_status()['provider_status'] == 'connected')

    service.stop()
    assert service.get_status()['provider_status'] == 'stopping'

    release_shutdown.set()
    assert _wait_until(lambda: service.get_status()['provider_status'] == 'stopped', timeout=3.0), (
        "provider_status got stuck on 'stopping' after the thread actually finished"
    )


def test_websocket_subscription_stream_ending_triggers_reconnect(monkeypatch):
    """If process_subscriptions() ends without raising (a silent drop),
    the service must reconnect rather than leaving the thread dead while
    status still claims 'connected'."""
    monkeypatch.setattr('config.config.ETHEREUM_RPC_URL', 'wss://fake-rpc.invalid')
    monkeypatch.setattr('config.config.POLL_INTERVAL_SECONDS', 0.05)

    attempt = {'n': 0}

    class FakeSocket:
        def __init__(self, outer):
            self._outer = outer

        def process_subscriptions(self):
            async def gen():
                attempt['n'] += 1
                if attempt['n'] == 1:
                    # First connection: stream ends immediately with no
                    # message and no exception (silent drop).
                    return
                    yield  # pragma: no cover - makes this an async generator
                else:
                    yield {'result': {'number': 999, 'timestamp': time.time()}}
                    while not self._outer._stop_event.is_set():
                        await asyncio.sleep(0.02)
            return gen()

    class FakeEth:
        async def subscribe(self, name):
            return '0xsub'

    class FakeConnectedW3:
        def __init__(self, outer):
            self.eth = FakeEth()
            self.socket = FakeSocket(outer)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    service = LiveMonitorService(async_client_builder=lambda url: FakeConnectedW3(service))
    service.start()
    try:
        assert _wait_until(lambda: service.get_status()['latest_observed_block'] == 999, timeout=3.0)
        assert attempt['n'] >= 2, "expected a reconnect after the first stream ended silently"
    finally:
        service.stop()


def test_websocket_window_scan_reuses_cached_blocks(monkeypatch):
    """A repeated window scan across consecutive heads must not re-fetch
    blocks that are still inside the window from the previous scan."""
    monkeypatch.setattr('config.config.MONITOR_WINDOW_BLOCKS', 3)
    fetch_log = []

    class FakeEth:
        async def get_block(self, number, full_transactions=True):
            fetch_log.append(number)
            return {'number': number, 'transactions': []}

        def from_wei(self, v, unit):
            return v / 10**18

    class FakeConnectedW3:
        eth = FakeEth()

        def from_wei(self, v, unit):
            return v / 10**18

    service = LiveMonitorService()
    service.add_monitored_wallet('0xabc')

    asyncio.run(service._scan_window_for_wallets_async(FakeConnectedW3(), 10))
    assert fetch_log == [7, 8, 9, 10]

    fetch_log.clear()
    asyncio.run(service._scan_window_for_wallets_async(FakeConnectedW3(), 11))
    assert fetch_log == [11], f"expected only the new block to be fetched, got {fetch_log}"
