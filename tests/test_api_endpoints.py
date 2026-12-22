import time

import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model


def _wait_until(predicate, timeout=15.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _make_dataset(n=120, seed=0, with_address=False):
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
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if with_address:
        df.insert(0, 'Address', [f"0xapi{i:04d}" for i in range(len(df))])
    return df


@pytest.fixture()
def dataset_ready(client):
    from services import blockchain_service
    df = _make_dataset(with_address=True)
    blockchain_service.set_dataset(df)
    train_classical_model(df, test_size=0.2, random_state=42)
    return df


def test_health_endpoint(client):
    resp = client.get('/health')
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['success'] is True
    assert body['data']['status'] == 'ok'
    assert body['data']['database_ok'] is True


def test_dataset_metadata_endpoint(dataset_ready, client):
    resp = client.get('/dataset/metadata')
    assert resp.status_code == 200
    body = resp.get_json()['data']
    assert body['rows'] == len(dataset_ready)
    assert len(body['dataset_sha256']) == 64
    assert 'val_in' in body['feature_names']


def test_upload_invalid_returns_structured_422(client):
    import io
    resp = client.post(
        '/upload',
        data={'file': (io.BytesIO(b''), 'empty.csv')},
        content_type='multipart/form-data',
    )
    assert resp.status_code == 422
    body = resp.get_json()
    assert body['success'] is False
    assert 'error' in body
    assert 'error_type' in body


def test_train_classical_returns_queued_job(client):
    resp = client.post('/train/classical')
    assert resp.status_code == 202
    body = resp.get_json()['data']
    assert body['status'] == 'queued'
    run_id = body['run_id']
    assert run_id.startswith('classical_')

    assert _wait_until(
        lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] == 'completed'
    )
    status_body = client.get(f'/runs/{run_id}/status').get_json()['data']
    assert status_body['status'] == 'completed'

    run_body = client.get(f'/runs/{run_id}').get_json()['data']
    assert run_body['metrics']['accuracy'] is not None
    assert run_body['metadata']['model_config']['algorithm'] == 'RandomForestClassifier'


def test_train_quantum_job_fails_cleanly_without_classical(client):
    resp = client.post('/train/quantum')
    assert resp.status_code == 202
    run_id = resp.get_json()['data']['run_id']

    assert _wait_until(
        lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] in ('completed', 'failed')
    )
    status_body = client.get(f'/runs/{run_id}/status').get_json()['data']
    assert status_body['status'] == 'failed'
    assert 'classical' in status_body['error'].lower()


def test_train_quantum_job_succeeds_after_classical(dataset_ready, client):
    resp = client.post('/train/quantum')
    assert resp.status_code == 202
    run_id = resp.get_json()['data']['run_id']
    assert run_id.startswith('quantum_')

    assert _wait_until(
        lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] == 'completed',
        timeout=30.0,
    )
    status_body = client.get(f'/runs/{run_id}/status').get_json()['data']
    assert status_body['status'] == 'completed'

    run_body = client.get(f'/runs/{run_id}').get_json()['data']
    assert run_body['metrics']['accuracy'] is not None
    assert run_body['metadata']['model_config']['algorithm'] == 'SVC'


def test_run_status_shows_real_named_stage_not_percentage(dataset_ready, client):
    resp = client.post('/train/classical')
    run_id = resp.get_json()['data']['run_id']

    seen_stages = set()
    deadline = time.time() + 10
    while time.time() < deadline:
        body = client.get(f'/runs/{run_id}/status').get_json()['data']
        if body['current_stage']:
            seen_stages.add(body['current_stage'])
        if body['status'] == 'completed':
            break
        time.sleep(0.02)

    known_stages = {
        'loading_and_validating_dataset', 'splitting_train_test', 'fitting_scaler_and_pca',
        'tuning_hyperparameters', 'evaluating_test_fold', 'generating_plots', 'persisting_artifacts',
    }
    assert seen_stages, "expected at least one named stage to be observed"
    assert seen_stages <= known_stages
    assert all('%' not in s for s in seen_stages)


def test_runs_status_404_for_unknown_run(client):
    resp = client.get('/runs/does-not-exist/status')
    assert resp.status_code == 404
    assert resp.get_json()['success'] is False


def test_list_runs(dataset_ready, client):
    resp = client.post('/train/classical')
    run_id = resp.get_json()['data']['run_id']
    _wait_until(lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] == 'completed')

    listing = client.get('/runs').get_json()['data']
    assert any(r['run_id'] == run_id for r in listing)


def test_artifacts_endpoint_serves_persisted_plot(dataset_ready, client):
    resp = client.post('/train/classical')
    run_id = resp.get_json()['data']['run_id']
    _wait_until(lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] == 'completed')

    artifact_resp = client.get(f'/artifacts/{run_id}/metadata.json')
    assert artifact_resp.status_code == 200

    plot_resp = client.get(f'/artifacts/{run_id}/plots/classical_cm.png')
    assert plot_resp.status_code == 200
    assert plot_resp.content_type == 'image/png'


def test_artifacts_endpoint_rejects_path_traversal(dataset_ready, client):
    resp = client.post('/train/classical')
    run_id = resp.get_json()['data']['run_id']
    _wait_until(lambda: client.get(f'/runs/{run_id}/status').get_json()['data']['status'] == 'completed')

    traversal_resp = client.get(f'/artifacts/{run_id}/../../../etc/passwd')
    assert traversal_resp.status_code in (404, 400)


def test_artifacts_404_for_unknown_run(client):
    resp = client.get('/artifacts/does-not-exist/metadata.json')
    assert resp.status_code == 404


def test_predict_endpoint_still_works(dataset_ready, client):
    resp = client.post('/predict', json={
        'val_in': 2.0, 'val_out': 1.0, 'sent_tnx': 10, 'received_tnx': 8,
        'avg val sent': 0.2, 'avg val received': 0.3,
    })
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['success'] is True
    assert body['data']['prediction'] in (0, 1)


def test_predict_trace_endpoint(dataset_ready, client):
    resp = client.post('/predict/trace', json={
        'val_in': 2.0, 'val_out': 1.0, 'sent_tnx': 10, 'received_tnx': 8,
        'avg val sent': 0.2, 'avg val received': 0.3,
    })
    assert resp.status_code == 200
    body = resp.get_json()['data']
    assert 'trace_id' in body
    assert 'final_result' in body


def test_alerts_endpoints(client):
    from services import alert_service
    alert_id = alert_service.raise_alert('warning', 'test alert for API coverage')

    listing = client.get('/alerts').get_json()['data']
    assert any(a['id'] == alert_id for a in listing)

    single = client.get(f'/alerts/{alert_id}')
    assert single.status_code == 200
    assert single.get_json()['data']['id'] == alert_id

    missing = client.get('/alerts/999999')
    assert missing.status_code == 404


def test_monitor_events_endpoint(client):
    resp = client.get('/monitor/events')
    assert resp.status_code == 200
    assert isinstance(resp.get_json()['data'], list)


def test_unmatched_route_returns_structured_404(client):
    resp = client.get('/this/route/does/not/exist')
    assert resp.status_code == 404
    body = resp.get_json()
    assert body['success'] is False
    assert 'error' in body


def test_wrong_method_returns_structured_405(client):
    resp = client.get('/train/classical')  # POST-only route
    assert resp.status_code == 405
    body = resp.get_json()
    assert body['success'] is False
