import json
import os

import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model
from services.feature_service import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, apply_column_mapping
from storage import model_run_store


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

    normal_rows = rows(n_normal, fraud=False)
    fraud_rows = rows(n_fraud, fraud=True)
    df = pd.concat([pd.DataFrame(normal_rows), pd.DataFrame(fraud_rows)], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.fixture()
def dataset():
    return _make_dataset()


def test_split_before_scaling_no_leakage(dataset):
    """The scaler/PCA must be fit on the training fold only. We verify this
    indirectly: refitting a scaler on the FULL dataset must differ from the
    persisted training-fold scaler's mean, proving the training-fold scaler
    was not fit on the combined train+test data."""
    from sklearn.preprocessing import StandardScaler

    metrics = train_classical_model(dataset, test_size=0.2, random_state=1)
    run_id = metrics['run_id']
    preprocessing = model_run_store.load_artifact(run_id, 'preprocessing.joblib')
    scaler = preprocessing['scaler']

    mapped = apply_column_mapping(dataset)
    full_scaler = StandardScaler().fit(mapped[FEATURE_NAMES].astype(float))

    assert not np.allclose(scaler.mean_, full_scaler.mean_), (
        "Training-fold scaler matches full-dataset scaler — split must happen before fitting."
    )


def test_metrics_contain_required_fields(dataset):
    metrics = train_classical_model(dataset, test_size=0.25, random_state=2)

    for key in (
        'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix',
        'roc_auc', 'pr_auc', 'class_distribution', 'training_duration_seconds',
        'inference_duration_seconds', 'dataset_size',
    ):
        assert key in metrics, f"missing metric: {key}"

    assert metrics['roc_auc'] is not None
    assert metrics['pr_auc'] is not None
    assert set(metrics['class_distribution']['train'].keys()) == {'normal', 'fraud', 'total'}


def test_run_persisted_with_required_layout(dataset):
    metrics = train_classical_model(dataset, test_size=0.2, random_state=3)
    run_id = metrics['run_id']
    run_path = model_run_store.run_dir(run_id)

    assert os.path.isfile(os.path.join(run_path, 'metadata.json'))
    assert os.path.isfile(os.path.join(run_path, 'metrics.json'))
    assert os.path.isfile(os.path.join(run_path, 'preprocessing.joblib'))
    assert os.path.isfile(os.path.join(run_path, 'classical_model.joblib'))
    assert os.path.isfile(os.path.join(run_path, 'training_reference_data.joblib'))
    assert os.path.isdir(os.path.join(run_path, 'plots'))
    assert os.path.isdir(os.path.join(run_path, 'logs'))
    assert os.path.isfile(os.path.join(run_path, 'logs', 'run.log'))

    with open(os.path.join(run_path, 'metadata.json')) as f:
        metadata = json.load(f)

    assert metadata['feature_schema_version'] == FEATURE_SCHEMA_VERSION
    assert metadata['feature_names'] == FEATURE_NAMES
    assert 'dataset_sha256' in metadata and len(metadata['dataset_sha256']) == 64
    assert metadata['random_seed'] == 3
    assert metadata['train_test_split']['test_size'] == 0.2
    assert metadata['model_config']['algorithm'] == 'RandomForestClassifier'


def test_configurable_random_seed_changes_split(dataset):
    m1 = train_classical_model(dataset, test_size=0.2, random_state=10)
    m2 = train_classical_model(dataset, test_size=0.2, random_state=11)
    assert m1['run_id'] != m2['run_id']


def test_dataset_sha256_is_deterministic(dataset):
    from utils.hashing import sha256_of_dataframe
    assert sha256_of_dataframe(dataset) == sha256_of_dataframe(dataset.copy())


def test_local_explanation_is_local_not_global(dataset):
    from services import explanation_service

    metrics = train_classical_model(dataset, test_size=0.2, random_state=4)
    run_id = metrics['run_id']
    model = model_run_store.load_artifact(run_id, 'classical_model.joblib')
    preprocessing = model_run_store.load_artifact(run_id, 'preprocessing.joblib')
    scaler = preprocessing['scaler']

    mapped = apply_column_mapping(dataset)
    row = mapped[FEATURE_NAMES].astype(float).iloc[[0]]
    scaled = scaler.transform(row)[0]
    prediction = int(model.predict(scaled.reshape(1, -1))[0])

    result = explanation_service.explain_local(model, FEATURE_NAMES, scaled, prediction)

    assert result['available'] is True
    assert result['method'] == 'TreeSHAP'
    contributions = result['contributions']
    assert len(contributions) == len(FEATURE_NAMES)
    # Local explanation values must differ across two different wallets —
    # if they didn't, this would just be the global importance repeated.
    row2 = mapped[FEATURE_NAMES].astype(float).iloc[[-1]]
    scaled2 = scaler.transform(row2)[0]
    prediction2 = int(model.predict(scaled2.reshape(1, -1))[0])
    result2 = explanation_service.explain_local(model, FEATURE_NAMES, scaled2, prediction2)

    values1 = [c['shap_value'] for c in sorted(contributions, key=lambda c: c['feature'])]
    values2 = [c['shap_value'] for c in sorted(result2['contributions'], key=lambda c: c['feature'])]
    assert values1 != values2
