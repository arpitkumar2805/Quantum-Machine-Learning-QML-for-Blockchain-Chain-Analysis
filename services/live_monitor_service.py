"""Ethereum blockchain monitoring — MODE 1: Live Monitoring Mode.

Enabled ONLY when ETHEREUM_RPC_URL is configured. Uses a real WebSocket
push subscription (eth_subscribe "newHeads") when the configured URL is
ws://|wss://; falls back to HTTP polling of eth_blockNumber otherwise.

A ws://|wss:// URL has no HTTP endpoint to fail over to, so a dropped or
failed WebSocket subscription is handled by reconnecting the same
WebSocket subscription with exponential backoff (capped) rather than by
switching transport — attempting to open an HTTPProvider against a
ws://|wss:// URL cannot succeed and would silently wedge monitoring.

All wallet-activity features are computed from real fetched block/
transaction data within a rolling window of the most recent
MONITOR_WINDOW_BLOCKS blocks — nothing here fabricates a feature value.
Fetched blocks are cached in memory per-service-instance so a window scan
only fetches blocks newly entering the window, not the whole window on
every new head.

If ETHEREUM_RPC_URL is not configured, this service reports mode
"offline_historical_replay" and refuses to start — see
services.replay_service for MODE 2.

Connection attempts try ETHEREUM_RPC_URL first and, only if that fails
(refused connection, timeout, auth/quota error), fall back to
ETHEREUM_RPC_FALLBACK_URL (see config.py) — every attempt, success, and
fallback is recorded both in this service's own event log (get_events)
and in utils.activity_log for the frontend's system-wide activity panel.
"""
import asyncio
import threading
import time
from collections import deque
from datetime import datetime, timezone

from config import config
from services import ethereum_client
from utils import activity_log
from utils.errors import ApiError
from utils.logging import get_logger

logger = get_logger(__name__)

MODE_LIVE = 'live'
MODE_OFFLINE_REPLAY = 'offline_historical_replay'

# WebSocket reconnect backoff bounds (seconds). Backoff starts at
# POLL_INTERVAL_SECONDS and doubles on each consecutive failure up to
# WS_MAX_BACKOFF_SECONDS, then resets once a connection stays up.
WS_MAX_BACKOFF_SECONDS = 60
# How often the WebSocket receive loop re-checks the stop flag while
# idle waiting for the next subscription message.
WS_STOP_CHECK_INTERVAL_SECONDS = 1.0


class LiveMonitoringUnavailableError(ApiError):
    status_code = 409


class LiveMonitorService:
    def __init__(self, sync_client_builder=None, async_client_builder=None):
        self._sync_client_builder = sync_client_builder or ethereum_client.build_sync_client
        self._async_client_builder = async_client_builder or ethereum_client.build_async_ws_client
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._monitored_wallets = []
        self._wallet_activity = {}
        self._wallet_activity_window = None
        self._events = deque(maxlen=200)
        # block_number -> fetched block (with full_transactions=True).
        # Only ever touched from the single active monitor thread (sync
        # polling XOR async websocket, never both at once), so it needs
        # no lock of its own.
        self._block_cache = {}
        self._status = {
            'provider_status': 'idle',
            'transport': None,
            'active_rpc_endpoint': None,  # 'primary' | 'fallback' | None
            'latest_observed_block': None,
            'last_observed_at': None,
            'ingestion_lag_seconds': None,
            'last_error': None,
            'started_at': None,
        }

    # --- Mode ---
    def is_live_enabled(self):
        return bool(config.ETHEREUM_RPC_URL)

    def get_mode(self):
        return MODE_LIVE if self.is_live_enabled() else MODE_OFFLINE_REPLAY

    def get_mode_label(self):
        return 'Live Monitoring Mode' if self.is_live_enabled() else 'Offline Historical Replay'

    # --- Status ---
    def get_status(self):
        with self._lock:
            status = dict(self._status)
            status['monitored_wallet_count'] = len(self._monitored_wallets)
            status['monitored_wallets'] = list(self._monitored_wallets)
            status['wallet_activity_window'] = self._wallet_activity_window
        if not self.is_live_enabled():
            # Config, not runtime state, is authoritative here — never
            # report a stale 'connected'/'error' left over from a
            # previous configuration.
            status['provider_status'] = 'not_configured'
        status['mode'] = self.get_mode()
        status['mode_label'] = self.get_mode_label()
        status['max_monitored_wallets'] = config.MAX_MONITORED_WALLETS
        status['network'] = config.ETHEREUM_NETWORK
        status['poll_interval_seconds'] = config.POLL_INTERVAL_SECONDS
        status['monitor_window_blocks'] = config.MONITOR_WINDOW_BLOCKS
        status['rpc_configured'] = self.is_live_enabled()
        return status

    def get_wallet_activity(self, address):
        with self._lock:
            return self._wallet_activity.get(address)

    # --- Real event log (no fake progress, only actual backend transitions) ---
    def _log_event(self, event, detail=None, broadcast=True):
        with self._lock:
            self._events.append({
                'event': event,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'detail': detail,
            })
        # broadcast=False is used only for very high-frequency events
        # (a new block roughly every 12s) that would otherwise flood the
        # shared system-wide activity panel — they stay visible in this
        # service's own get_events() feed either way.
        if broadcast:
            level = 'error' if event in ('provider_error', 'rpc_connect_failed') else 'info'
            activity_log.record('ethereum_rpc', event, detail=detail, level=level)

    def get_events(self, limit=50):
        with self._lock:
            events = list(self._events)
        return events[-limit:]

    # --- RPC connection with fallback ---
    def _candidate_urls(self):
        """Primary URL first, then the configured fallback (if set,
        distinct, and the same transport as the primary) — tried in that
        order on every (re)connect attempt. The monitor thread's transport
        (WebSocket subscription vs HTTP polling) is chosen once from the
        primary URL at start() and never switches mid-run (see module
        docstring), so a fallback using the other transport can't actually
        be used and is skipped rather than silently attempted and failing."""
        primary = config.ETHEREUM_RPC_URL
        urls = [('primary', primary)]
        fallback = config.ETHEREUM_RPC_FALLBACK_URL
        if fallback and fallback != primary:
            if ethereum_client.is_websocket_url(fallback) == ethereum_client.is_websocket_url(primary):
                urls.append(('fallback', fallback))
            else:
                self._log_event('rpc_fallback_skipped', {
                    'reason': 'fallback URL transport does not match primary URL transport',
                })
        return urls

    def _connect_sync_with_fallback(self):
        last_err = None
        for label, url in self._candidate_urls():
            try:
                w3 = self._sync_client_builder(url)
                with self._lock:
                    self._status['active_rpc_endpoint'] = label
                self._log_event('rpc_connected', {'endpoint': label, 'transport': 'http_polling'})
                return w3
            except Exception as e:
                safe_error = ethereum_client.redact_rpc_url_from_message(str(e), url)
                last_err = e
                self._log_event('rpc_connect_failed', {'endpoint': label, 'error': safe_error})
                logger.warning("RPC endpoint (%s) connection failed: %s", label, safe_error)
        raise last_err

    async def _connect_async_with_fallback(self):
        last_err = None
        for label, url in self._candidate_urls():
            try:
                w3 = self._async_client_builder(url)
                connected_w3 = await w3.__aenter__()
                with self._lock:
                    self._status['active_rpc_endpoint'] = label
                self._log_event('rpc_connected', {'endpoint': label, 'transport': 'websocket_subscription'})
                return w3, connected_w3
            except Exception as e:
                safe_error = ethereum_client.redact_rpc_url_from_message(str(e), url)
                last_err = e
                self._log_event('rpc_connect_failed', {
                    'endpoint': label, 'error': safe_error, 'transport': 'websocket',
                })
                logger.warning("RPC endpoint (%s) websocket connection failed: %s", label, safe_error)
        raise last_err

    def _redact_all_candidate_urls(self, message):
        """A raised connection error can carry either the primary or the
        fallback URL depending on which one it came from — strip both
        before it reaches status/logs, not just the primary."""
        for url in (config.ETHEREUM_RPC_URL, config.ETHEREUM_RPC_FALLBACK_URL):
            if url:
                message = ethereum_client.redact_rpc_url_from_message(message, url)
        return message

    # --- Monitored wallets ---
    def add_monitored_wallet(self, address):
        with self._lock:
            if address in self._monitored_wallets:
                return
            if len(self._monitored_wallets) >= config.MAX_MONITORED_WALLETS:
                raise ValueError(f"Maximum monitored wallets ({config.MAX_MONITORED_WALLETS}) reached.")
            self._monitored_wallets.append(address)

    def remove_monitored_wallet(self, address):
        with self._lock:
            if address in self._monitored_wallets:
                self._monitored_wallets.remove(address)
            self._wallet_activity.pop(address, None)

    # --- Lifecycle ---
    def start(self):
        if not self.is_live_enabled():
            raise LiveMonitoringUnavailableError(
                "ETHEREUM_RPC_URL is not configured; Live Monitoring Mode is disabled. "
                "Use Offline Historical Replay instead."
            )
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._block_cache.clear()
        with self._lock:
            self._status['started_at'] = datetime.now(timezone.utc).isoformat()
            self._status['provider_status'] = 'connecting'
            self._status['last_error'] = None
            self._status['active_rpc_endpoint'] = None
        self._log_event('monitor_started', {
            'rpc_url_scheme': config.ETHEREUM_RPC_URL.split(':')[0],
            'fallback_configured': bool(
                config.ETHEREUM_RPC_FALLBACK_URL and config.ETHEREUM_RPC_FALLBACK_URL != config.ETHEREUM_RPC_URL
            ),
        })

        target = (
            self._run_websocket_loop
            if ethereum_client.is_websocket_url(config.ETHEREUM_RPC_URL)
            else self._run_polling_loop
        )

        def _run_until_stopped():
            try:
                target()
            finally:
                # The thread itself is the only reliable authority on when
                # it has actually finished — stop() below can only wait a
                # bounded amount of time and must never claim "stopped"
                # for a thread that is still shutting down (e.g. closing
                # a websocket handshake), nor leave the status stuck on a
                # transitional value forever if that shutdown outlives
                # stop()'s own wait.
                with self._lock:
                    self._status['provider_status'] = 'stopped'
                self._log_event('monitor_stopped')

        self._thread = threading.Thread(target=_run_until_stopped, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        thread = self._thread
        if not thread:
            with self._lock:
                self._status['provider_status'] = 'stopped'
            return
        # The websocket loop re-checks the stop flag at least every
        # WS_STOP_CHECK_INTERVAL_SECONDS and the polling loop's blocking
        # waits are threading.Event.wait() calls that return immediately
        # once the event is set, so shutdown itself is prompt — this join
        # is just a bounded wait to let a fast shutdown finish before the
        # HTTP response goes out. A slower one (e.g. a websocket close
        # handshake) is still genuinely finishing; the thread's own
        # finally-block above reports 'stopped' once it actually is,
        # rather than this method guessing.
        thread.join(timeout=WS_STOP_CHECK_INTERVAL_SECONDS + 2)
        if thread.is_alive():
            with self._lock:
                self._status['provider_status'] = 'stopping'
            logger.info("Live monitor shutdown still in progress after the request's wait window.")

    # --- HTTP polling transport ---
    def _run_polling_loop(self):
        while not self._stop_event.is_set():
            try:
                w3 = self._connect_sync_with_fallback()
                with self._lock:
                    self._status['provider_status'] = 'connected'
                    self._status['transport'] = self._status.get('transport') or 'http_polling'
                    self._status['last_error'] = None
                while not self._stop_event.is_set():
                    self._poll_once(w3)
                    self._stop_event.wait(config.POLL_INTERVAL_SECONDS)
            except Exception as e:
                safe_error = self._redact_all_candidate_urls(str(e))
                with self._lock:
                    self._status['provider_status'] = 'error'
                    self._status['last_error'] = safe_error
                self._log_event('provider_error', {'error': safe_error})
                logger.warning("Ethereum polling connection failed: %s", safe_error)
                self._stop_event.wait(config.POLL_INTERVAL_SECONDS)

    def _poll_once(self, w3):
        # Fetch the block header (not just the number) so ingestion lag
        # can be measured against the block's real on-chain timestamp
        # rather than against our own previous observation time.
        block = w3.eth.get_block('latest')
        latest = block['number']
        block_timestamp = block['timestamp']
        now = time.time()
        with self._lock:
            self._status['latest_observed_block'] = latest
            self._status['last_observed_at'] = now
            self._status['provider_status'] = 'connected'
            self._status['ingestion_lag_seconds'] = max(0.0, round(now - block_timestamp, 3))
            is_new_block = self._block_cache.get('_last_polled') != latest
        if is_new_block:
            self._block_cache['_last_polled'] = latest
            self._log_event('new_block_observed', {'block_number': latest}, broadcast=False)

        if self._monitored_wallets:
            try:
                self._scan_window_for_wallets(w3, latest)
            except Exception as e:
                logger.warning("Wallet activity scan failed for block window ending at %s: %s", latest, e)

    def _accumulate_block_activity(self, block, wallets_lower, activity, to_ether):
        """Fold one fetched block's transactions into `activity` in place.
        Shared by both the sync (HTTP polling) and async (WebSocket
        subscription) wallet-activity scans below."""
        for tx in block['transactions']:
            frm = (tx.get('from') or '').lower()
            to = (tx.get('to') or '').lower() if tx.get('to') else None
            value_eth = float(to_ether(tx['value']))

            if frm in wallets_lower:
                addr = wallets_lower[frm]
                activity[addr]['sent_tnx'] += 1
                activity[addr]['val_out_eth'] += value_eth
                activity[addr]['gas_fees_paid_wei'] += int(tx.get('gas', 0)) * int(tx.get('gasPrice', 0))
            if to and to in wallets_lower:
                addr = wallets_lower[to]
                activity[addr]['received_tnx'] += 1
                activity[addr]['val_in_eth'] += value_eth

    def _new_activity_accumulator(self, wallets):
        wallets_lower = {w.lower(): w for w in wallets}
        activity = {
            w: {'sent_tnx': 0, 'received_tnx': 0, 'val_in_eth': 0.0, 'val_out_eth': 0.0, 'gas_fees_paid_wei': 0}
            for w in wallets
        }
        return wallets_lower, activity

    def _evict_block_cache(self, window_start):
        """Drop cached blocks that have scrolled out of the rolling
        window so the cache stays bounded to ~MONITOR_WINDOW_BLOCKS
        entries instead of growing without limit."""
        stale = [n for n in self._block_cache if isinstance(n, int) and n < window_start]
        for n in stale:
            del self._block_cache[n]

    def _scan_window_for_wallets(self, w3, latest_block):
        """Sync scan used by the HTTP polling transport. Only blocks not
        already in the cache (i.e. newly entered the window since the
        last scan) are actually fetched over RPC."""
        with self._lock:
            wallets = list(self._monitored_wallets)
        if not wallets:
            return

        window_start = max(0, latest_block - config.MONITOR_WINDOW_BLOCKS)
        wallets_lower, activity = self._new_activity_accumulator(wallets)

        for block_num in range(window_start, latest_block + 1):
            block = self._block_cache.get(block_num)
            if block is None:
                block = w3.eth.get_block(block_num, full_transactions=True)
                self._block_cache[block_num] = block
            self._accumulate_block_activity(block, wallets_lower, activity, lambda v: w3.from_wei(v, 'ether'))
        self._evict_block_cache(window_start)

        with self._lock:
            self._wallet_activity.update(activity)
            self._wallet_activity_window = {'from_block': window_start, 'to_block': latest_block}

    async def _scan_window_for_wallets_async(self, connected_w3, latest_block):
        """Async counterpart used by the WebSocket push subscription
        transport — the polling transport's sync scan can't be reused
        directly since AsyncWeb3's calls must be awaited. Shares the same
        in-memory block cache as the sync scan."""
        with self._lock:
            wallets = list(self._monitored_wallets)
        if not wallets:
            return

        window_start = max(0, latest_block - config.MONITOR_WINDOW_BLOCKS)
        wallets_lower, activity = self._new_activity_accumulator(wallets)

        for block_num in range(window_start, latest_block + 1):
            block = self._block_cache.get(block_num)
            if block is None:
                block = await connected_w3.eth.get_block(block_num, full_transactions=True)
                self._block_cache[block_num] = block
            self._accumulate_block_activity(block, wallets_lower, activity, lambda v: connected_w3.from_wei(v, 'ether'))
        self._evict_block_cache(window_start)

        with self._lock:
            self._wallet_activity.update(activity)
            self._wallet_activity_window = {'from_block': window_start, 'to_block': latest_block}

    # --- WebSocket transport (real eth_subscribe push, with reconnect) ---
    def _run_websocket_loop(self):
        """Keeps a WebSocket 'newHeads' subscription alive for the life
        of the monitor. Any failure (connect failure, dropped connection,
        or the subscription stream ending unexpectedly) is treated as
        transient and retried with exponential backoff. There is no
        HTTP fallback for a ws://|wss:// URL — retrying the same transport
        is the only real reconnection strategy available — but each retry
        does try the primary RPC endpoint then the fallback endpoint (see
        _connect_async_with_fallback), which is a same-transport swap, not
        a transport switch."""
        backoff = max(config.POLL_INTERVAL_SECONDS, 1)
        while not self._stop_event.is_set():
            try:
                asyncio.run(self._subscribe_new_heads())
                break  # _subscribe_new_heads only returns cleanly on stop_event
            except Exception as e:
                safe_error = self._redact_all_candidate_urls(str(e))
                with self._lock:
                    self._status['provider_status'] = 'error'
                    self._status['transport'] = 'websocket_subscription'
                    self._status['last_error'] = safe_error
                self._log_event('provider_error', {
                    'error': safe_error, 'transport': 'websocket', 'retry_in_seconds': backoff,
                })
                logger.warning(
                    "Ethereum websocket subscription failed, reconnecting in %.1fs: %s", backoff, safe_error,
                )
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2, WS_MAX_BACKOFF_SECONDS)

    async def _subscribe_new_heads(self):
        w3, connected_w3 = await self._connect_async_with_fallback()
        try:
            with self._lock:
                self._status['provider_status'] = 'connected'
                self._status['transport'] = 'websocket_subscription'
                self._status['last_error'] = None
            await connected_w3.eth.subscribe('newHeads')
            stream = connected_w3.socket.process_subscriptions()
            while not self._stop_event.is_set():
                try:
                    payload = await asyncio.wait_for(stream.__anext__(), timeout=WS_STOP_CHECK_INTERVAL_SECONDS)
                except asyncio.TimeoutError:
                    # No message within the check interval — loop back to
                    # re-check the stop flag; not an error.
                    continue
                except StopAsyncIteration:
                    raise ethereum_client.EthereumConnectionError(
                        "WebSocket subscription stream ended unexpectedly (connection likely dropped)."
                    )
                await self._handle_new_head(connected_w3, payload)
        finally:
            await w3.__aexit__(None, None, None)

    async def _handle_new_head(self, connected_w3, payload):
        # web3.py's async provider decodes 'number'/'timestamp' to plain
        # ints before this handler ever sees the payload (verified live
        # against a real newHeads subscription) — no hex parsing needed.
        result = payload.get('result', {})
        block_number = result.get('number')
        block_timestamp = result.get('timestamp')
        now = time.time()
        with self._lock:
            self._status['latest_observed_block'] = block_number
            self._status['last_observed_at'] = now
            if block_timestamp is not None:
                self._status['ingestion_lag_seconds'] = max(0.0, round(now - block_timestamp, 3))
        self._log_event('new_block_observed', {'block_number': block_number}, broadcast=False)
        if self._monitored_wallets and block_number is not None:
            try:
                await self._scan_window_for_wallets_async(connected_w3, block_number)
            except Exception as e:
                logger.warning(
                    "Wallet activity scan failed for block window ending at %s: %s",
                    block_number, e,
                )


monitor_service = LiveMonitorService()
