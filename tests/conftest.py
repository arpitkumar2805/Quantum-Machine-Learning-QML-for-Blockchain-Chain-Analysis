import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

_TEST_DB_PATH = os.path.join(tempfile.gettempdir(), 'qml_test_app.db')
os.environ['DATABASE_PATH'] = _TEST_DB_PATH
os.environ['MODEL_ARTIFACT_DIR'] = os.path.join(tempfile.gettempdir(), 'qml_test_model_artifacts')

from app import create_app
from services import blockchain_service


@pytest.fixture()
def app():
    if os.path.exists(_TEST_DB_PATH):
        os.remove(_TEST_DB_PATH)
    flask_app = create_app()
    flask_app.config.update({'TESTING': True})
    # Rate limiting is disabled by default for tests: the shared limiter
    # storage isn't reset between test apps, so limits could otherwise
    # leak across unrelated tests. Dedicated rate-limit tests re-enable
    # it explicitly on their own client (see test_security.py).
    flask_app.config['RATELIMIT_ENABLED'] = False
    yield flask_app


@pytest.fixture()
def client(app):
    blockchain_service.reset_dataset()
    return app.test_client()


@pytest.fixture(autouse=True)
def _reset_model_caches():
    """Module-level model caches (classical_model_cache, quantum_model_cache)
    must not leak trained models/state across tests."""
    from ml.classical import classical_model_cache
    from ml.quantum_model import quantum_model_cache

    for cache in (classical_model_cache, quantum_model_cache):
        for key in list(cache.keys()):
            cache[key] = None
    yield
    for cache in (classical_model_cache, quantum_model_cache):
        for key in list(cache.keys()):
            cache[key] = None
