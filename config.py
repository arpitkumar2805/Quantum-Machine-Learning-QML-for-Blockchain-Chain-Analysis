"""
Central application configuration.

All configuration is sourced from environment variables (optionally loaded
from a local .env file). Nothing here is hardcoded application data or a
fabricated secret default — see .env.example for the full list of variables
and their meaning.
"""
import os

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load a local .env file if present. Real environment variables always win.
load_dotenv(os.path.join(BASE_DIR, '.env'), override=False)


def _get_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name}={raw!r} is not a valid integer")


class Config:
    BASE_DIR = BASE_DIR

    # --- Runtime ---
    FLASK_ENV = os.environ.get('FLASK_ENV', 'development')
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

    # --- Data source ---
    # Governs what dataset backs classical/quantum training and prediction.
    # "historical": use the bundled/uploaded CSV dataset (implemented).
    # "live": train/predict against a live-sourced dataset instead of a CSV
    #   (NOT implemented — distinct from live Ethereum monitoring below,
    #   which is controlled by ETHEREUM_RPC_URL and is fully implemented).
    DATA_SOURCE_MODE = os.environ.get('DATA_SOURCE_MODE', 'historical')

    # --- Live Ethereum monitoring (Phase 7, implemented) ---
    # Enables Live Monitoring Mode as soon as this is set, independent of
    # DATA_SOURCE_MODE above — see services.live_monitor_service.
    ETHEREUM_RPC_URL = os.environ.get('ETHEREUM_RPC_URL', '')
    # Tried automatically if ETHEREUM_RPC_URL fails to connect (e.g. a paid
    # provider's quota/rate limit is hit) — defaults to a free public
    # endpoint so live monitoring degrades gracefully instead of going
    # dark. Set to '' to disable fallback entirely.
    ETHEREUM_RPC_FALLBACK_URL = os.environ.get(
        'ETHEREUM_RPC_FALLBACK_URL', 'wss://ethereum-rpc.publicnode.com'
    )
    ETHEREUM_NETWORK = os.environ.get('ETHEREUM_NETWORK', 'mainnet')
    POLL_INTERVAL_SECONDS = _get_int('POLL_INTERVAL_SECONDS', 15)
    MONITOR_WINDOW_BLOCKS = _get_int('MONITOR_WINDOW_BLOCKS', 50)
    MAX_MONITORED_WALLETS = _get_int('MAX_MONITORED_WALLETS', 25)

    # --- AI assistant ---
    # No hardcoded fallback key: if unset, the assistant runs in offline mode.
    GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')
    GROQ_MODEL = os.environ.get('GROQ_MODEL', 'openai/gpt-oss-120b')

    # --- CORS ---
    # Comma-separated origin allowlist (e.g. "http://localhost:3000,
    # https://example.com"). Empty = no cross-origin access granted (the
    # frontend is same-origin, server-rendered by this same Flask app, so
    # that's the correct default — CORS only needs enabling if a separate
    # frontend origin is introduced later).
    ALLOWED_ORIGINS = [
        o.strip() for o in os.environ.get('ALLOWED_ORIGINS', '').split(',') if o.strip()
    ]

    # --- Rate limiting ---
    # In-memory storage — correct for this single-process dev server. A
    # multi-worker/multi-process production deployment would need a
    # shared backend (e.g. Redis) since each worker would otherwise keep
    # its own independent counters.
    RATE_LIMIT_STORAGE_URI = os.environ.get('RATE_LIMIT_STORAGE_URI', 'memory://')
    RATE_LIMIT_DEFAULT = os.environ.get('RATE_LIMIT_DEFAULT', '200 per minute')
    RATE_LIMIT_CHAT = os.environ.get('RATE_LIMIT_CHAT', '10 per minute')
    RATE_LIMIT_TRAINING = os.environ.get('RATE_LIMIT_TRAINING', '5 per minute')

    # --- Reproducibility ---
    RANDOM_SEED = _get_int('RANDOM_SEED', 42)

    # --- Storage ---
    MODEL_ARTIFACT_DIR = os.environ.get(
        'MODEL_ARTIFACT_DIR', os.path.join(BASE_DIR, 'model_artifacts')
    )
    DATABASE_PATH = os.environ.get(
        'DATABASE_PATH', os.path.join(BASE_DIR, 'storage', 'app.db')
    )

    # --- Existing dataset default ---
    DEFAULT_CSV = os.path.join(BASE_DIR, 'ethereum_fraud.csv')

    @classmethod
    def validate(cls):
        """Fail loudly on nonsensical configuration instead of silently
        falling back to guessed values."""
        if cls.DATA_SOURCE_MODE not in ('historical', 'live'):
            raise ValueError(
                f"DATA_SOURCE_MODE must be 'historical' or 'live', got {cls.DATA_SOURCE_MODE!r}"
            )
        if cls.DATA_SOURCE_MODE == 'live' and not cls.ETHEREUM_RPC_URL:
            raise ValueError(
                "DATA_SOURCE_MODE=live requires ETHEREUM_RPC_URL to be set."
            )


config = Config()
