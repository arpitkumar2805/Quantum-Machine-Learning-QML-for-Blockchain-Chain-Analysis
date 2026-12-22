import io
import json
import logging
import threading

import pytest

from utils.errors import ApiError
from utils.thread_safe_cache import ThreadSafeCache
from utils.validators import is_valid_ethereum_address, parse_finite_float


# ---------------------------------------------------------------------
# 1/2/3. Credentials never exposed
# ---------------------------------------------------------------------
def test_groq_api_key_never_appears_in_any_response(client, monkeypatch):
    monkeypatch.setattr('config.config.GROQ_API_KEY', 'gsk_supersecrettestkey123')
    secret = 'gsk_supersecrettestkey123'

    for path, method in [('/health', 'get'), ('/dataset/metadata', 'get'), ('/monitor/status', 'get')]:
        resp = getattr(client, method)(path)
        assert secret not in resp.get_data(as_text=True)


def test_env_example_has_no_real_secret_value():
    with open('.env.example') as f:
        content = f.read()
    assert 'GROQ_API_KEY=' in content
    # The example file must not ship a real-looking key.
    for line in content.splitlines():
        if line.startswith('GROQ_API_KEY='):
            assert line.strip() == 'GROQ_API_KEY='


# ---------------------------------------------------------------------
# 4. Uploaded file validation
# ---------------------------------------------------------------------
def test_upload_rejects_non_csv_extension(client):
    resp = client.post(
        '/upload',
        data={'file': (io.BytesIO(b'not a csv, just an executable-looking blob'), 'malware.exe')},
        content_type='multipart/form-data',
    )
    assert resp.status_code == 400
    assert 'csv' in resp.get_json()['error'].lower()


def test_upload_rejects_no_file(client):
    resp = client.post('/upload', data={}, content_type='multipart/form-data')
    assert resp.status_code == 400


# ---------------------------------------------------------------------
# 5. JSON validation — malformed body never echoed back
# ---------------------------------------------------------------------
def test_malformed_json_body_returns_clean_400(client):
    resp = client.post(
        '/chat',
        data='{not valid json!!!',
        content_type='application/json',
    )
    assert resp.status_code == 400
    body = resp.get_json()
    assert body['success'] is False
    assert 'not valid json' not in body['error'].lower()
    assert 'valid json' in body['error'].lower()


def test_missing_json_body_returns_clean_400(client):
    resp = client.post('/predict', content_type='application/json')
    assert resp.status_code == 400


# ---------------------------------------------------------------------
# 6. Ethereum address validation
# ---------------------------------------------------------------------
def test_is_valid_ethereum_address():
    assert is_valid_ethereum_address('0x00009277775ac7d0d59eaad8fee3d10ac6c805e8') is True
    assert is_valid_ethereum_address('0xwallet0000') is False
    assert is_valid_ethereum_address('not-an-address') is False
    assert is_valid_ethereum_address('') is False
    assert is_valid_ethereum_address(None) is False


def test_trace_route_rejects_invalid_wallet_address_format(client):
    resp = client.post('/trace/wallet', json={'wallet_address': '0xnotarealaddress'})
    assert resp.status_code == 400
    assert 'address' in resp.get_json()['error'].lower()


def test_monitor_add_wallet_rejects_invalid_address_format(client):
    resp = client.post('/monitor/wallets', json={'wallet_address': '0xshort'})
    assert resp.status_code == 422
    assert 'address' in resp.get_json()['error'].lower()


# ---------------------------------------------------------------------
# 7. Numeric input validation (reject NaN / Infinity, not just non-numeric)
# ---------------------------------------------------------------------
def test_parse_finite_float_rejects_nan_and_infinity():
    with pytest.raises(ValueError):
        parse_finite_float(float('nan'), 'val_in')
    with pytest.raises(ValueError):
        parse_finite_float(float('inf'), 'val_in')
    assert parse_finite_float('3.5', 'val_in') == 3.5


def test_predict_rejects_infinity_payload(client):
    # Python's json module accepts the non-standard "Infinity" token by
    # default; the schema layer must still reject it.
    resp = client.post(
        '/predict',
        data=json.dumps({
            'val_in': float('inf'), 'val_out': 1.0, 'sent_tnx': 1, 'received_tnx': 1,
            'avg val sent': 0.1, 'avg val received': 0.1,
        }),
        content_type='application/json',
    )
    assert resp.status_code == 400
    assert 'finite' in resp.get_json()['error'].lower()


def test_predict_rejects_non_numeric_payload(client):
    resp = client.post('/predict', json={
        'val_in': '<script>alert(1)</script>', 'val_out': 1.0, 'sent_tnx': 1, 'received_tnx': 1,
        'avg val sent': 0.1, 'avg val received': 0.1,
    })
    assert resp.status_code == 400
    # The echoed-back value must be bounded (never a raw unbounded reflection).
    assert len(resp.get_json()['error']) < 300


# ---------------------------------------------------------------------
# 8. No raw Python stack traces / internal exception text leaked
# ---------------------------------------------------------------------
def test_uncaught_exception_never_leaks_internal_message(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("leaked secret path: /etc/shadow and a DB password: hunter2")

    monkeypatch.setattr('services.analysis_service.analyze', boom)
    resp = client.get('/analyze')
    assert resp.status_code == 500
    body = resp.get_json()
    assert body['success'] is False
    assert 'hunter2' not in body['error']
    assert '/etc/shadow' not in body['error']
    assert 'request_id' in body
    assert body['request_id']  # a real correlation id was issued
    assert 'Traceback' not in body['error']


def test_api_error_message_is_returned_verbatim_since_it_is_deliberate():
    """ApiError messages ARE meant to reach the client — only genuinely
    unexpected exceptions get masked."""
    err = ApiError("Deliberate, safe, user-facing message.", status_code=409)
    assert err.message == "Deliberate, safe, user-facing message."
    assert err.status_code == 409


# ---------------------------------------------------------------------
# 9. Avoid mutable global state — caches must be thread-safe
# ---------------------------------------------------------------------
def test_thread_safe_cache_survives_concurrent_writes():
    cache = ThreadSafeCache({'value': 0})
    errors = []

    def writer(n):
        try:
            for _ in range(200):
                cache.update({'value': n})
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert cache.get('value') in range(8)  # a real, non-corrupted final value


def test_thread_safe_cache_snapshot_is_atomic():
    cache = ThreadSafeCache({'a': 1, 'b': 2})
    snap = cache.snapshot()
    assert snap == {'a': 1, 'b': 2}
    cache['a'] = 999
    assert snap['a'] == 1  # snapshot is a copy, not a live view


# ---------------------------------------------------------------------
# Structured logging carries the required correlation fields
# ---------------------------------------------------------------------
def test_log_event_emits_valid_structured_json(caplog):
    from utils.logging import log_event, get_logger

    logger = get_logger('test.security')
    with caplog.at_level(logging.INFO, logger='test.security'):
        log_event(
            logger, logging.INFO, 'test_event',
            request_id='req123', trace_id='trace456', run_id='run789',
            source_mode='historical', duration_ms=12.5, error_category=None,
        )
    assert len(caplog.records) == 1
    parsed = json.loads(caplog.records[0].message)
    assert parsed['message'] == 'test_event'
    assert parsed['request_id'] == 'req123'
    assert parsed['trace_id'] == 'trace456'
    assert parsed['run_id'] == 'run789'
    assert parsed['source_mode'] == 'historical'
    assert parsed['duration_ms'] == 12.5
    assert 'error_category' not in parsed  # None fields are dropped, not sent as null


def test_request_gets_a_correlation_id_and_header(client):
    resp = client.get('/health')
    assert 'X-Request-ID' in resp.headers
    assert len(resp.headers['X-Request-ID']) > 0


# ---------------------------------------------------------------------
# 9. Rate limiting — disabled by default in tests (see conftest.py), but
# must genuinely take effect when enabled.
# ---------------------------------------------------------------------
def test_rate_limit_blocks_requests_over_the_configured_ceiling(app, monkeypatch):
    monkeypatch.setattr('config.config.RATE_LIMIT_CHAT', '2 per minute')
    app.config['RATELIMIT_ENABLED'] = True
    rl_client = app.test_client()

    statuses = [
        rl_client.post('/chat', json={'message': 'hello'}).status_code for _ in range(3)
    ]
    assert statuses[:2] == [200, 200]
    assert statuses[2] == 429


def test_rate_limited_response_is_structured_json_not_default_html(app, monkeypatch):
    monkeypatch.setattr('config.config.RATE_LIMIT_CHAT', '1 per minute')
    app.config['RATELIMIT_ENABLED'] = True
    rl_client = app.test_client()

    rl_client.post('/chat', json={'message': 'hi'})
    resp = rl_client.post('/chat', json={'message': 'hi again'})
    assert resp.status_code == 429
    body = resp.get_json()
    assert body['success'] is False
    assert 'error' in body
