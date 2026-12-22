"""Thin wrappers around web3.py for building real Ethereum RPC connections.

Kept separate from the monitor orchestration (services.live_monitor_service)
so tests can substitute fake builders at this boundary without needing an
actual network connection or a real RPC endpoint.
"""
import ssl
from urllib.parse import urlsplit

import certifi
from web3 import AsyncWeb3, Web3
from web3.providers import WebSocketProvider

# The underlying `websockets` library defaults to a 1 MiB max frame size.
# A busy block fetched with full_transactions=True over the SAME
# persistent connection used for the newHeads subscription can exceed
# that easily (observed live: a ~1.1MB block on a moderately active
# wallet), which the library treats as a hard protocol violation (close
# code 1009) and drops the connection entirely — not a bug in our code,
# but a limit that's too tight for what this app actually sends over
# that socket. Real Ethereum blocks essentially never exceed a few MB
# even when full; this is a generous ceiling, not an unbounded one.
WEBSOCKET_MAX_FRAME_SIZE_BYTES = 20 * 1024 * 1024


class EthereumConnectionError(RuntimeError):
    pass


def is_websocket_url(url):
    return url.startswith('ws://') or url.startswith('wss://')


def redact_rpc_url(url):
    """Scheme + host only (e.g. 'https://mainnet.infura.io') — many RPC
    providers (Infura, Alchemy, etc.) embed the API key in the URL path,
    so the full URL must never reach a log line or an API response."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname or ''}"


def redact_rpc_url_from_message(message, rpc_url):
    """Scrub any verbatim occurrence of the full RPC URL out of an
    exception message before it's logged or returned to a caller — covers
    both our own error messages and ones raised by web3.py/websockets
    internals that we don't control the wording of."""
    if not rpc_url:
        return message
    return message.replace(rpc_url, redact_rpc_url(rpc_url))


def build_sync_client(rpc_url):
    """Synchronous Web3 client for HTTP(S) polling. Raises
    EthereumConnectionError immediately if the endpoint is unreachable —
    never returns a client silently pointed at nothing."""
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise EthereumConnectionError(
            f"Could not connect to Ethereum RPC endpoint: {redact_rpc_url(rpc_url)}"
        )
    return w3


def build_async_ws_client(rpc_url):
    """Return an AsyncWeb3 configured with a persistent WebSocketProvider
    for real eth_subscribe-based push notifications. Caller connects via
    `async with` and subscribes.

    Explicitly uses certifi's CA bundle for the TLS handshake — some
    Python installations (notably python.org macOS builds) ship without
    a usable system CA trust store, which otherwise fails wss:// connections
    with CERTIFICATE_VERIFY_FAILED even though the certificate is valid."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    return AsyncWeb3(WebSocketProvider(rpc_url, websocket_kwargs={
        'ssl': ssl_context,
        'max_size': WEBSOCKET_MAX_FRAME_SIZE_BYTES,
    }))
