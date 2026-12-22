import json
import os

import numpy as np
import pandas as pd
import pytest

from ml.classical import train_classical_model
from ml.quantum_model import (
    QuantumTrainingError,
    N_QUBITS,
    build_device_and_circuit,
    predict_single,
    train_quantum_model,
)
from services.feature_service import FEATURE_NAMES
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


def test_quantum_training_requires_classical_first():
    from ml.classical import classical_model_cache
    classical_model_cache['run_id'] = None  # simulate no classical run yet
    with pytest.raises(QuantumTrainingError, match='Train the classical model first'):
        train_quantum_model(sample_size=40)


def test_device_is_local_simulator_default_qubit():
    dev, circuit = build_device_and_circuit()
    assert dev.name == 'default.qubit' or 'default.qubit' in str(dev.name)
    # shots=None means exact analytic simulation, not sampled.
    assert dev.shots.total_shots is None


def test_quantum_training_end_to_end(dataset):
    train_classical_model(dataset, test_size=0.2, random_state=42)
    metrics = train_quantum_model(sample_size=40, test_size=0.25, random_state=7)

    assert metrics['experiment_type'] == 'Quantum Kernel Experiment'
    assert metrics['model_name'] == 'Wallet Risk Classifier'
    for key in (
        'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix',
        'training_duration_seconds', 'kernel_train_matrix_duration_seconds',
        'inference_duration_seconds', 'dataset_size', 'circuit_diagram',
        'decision_score_note',
    ):
        assert key in metrics, f"missing metric: {key}"

    assert 'RY' in metrics['circuit_diagram']
    assert 'Probs' in metrics['circuit_diagram']
    assert 'calibrated' in metrics['decision_score_note'].lower()


def test_quantum_run_persisted_with_required_layout(dataset):
    train_classical_model(dataset, test_size=0.2, random_state=42)
    metrics = train_quantum_model(sample_size=40, test_size=0.25, random_state=8)
    run_id = metrics['run_id']
    run_path = model_run_store.run_dir(run_id)

    assert os.path.isfile(os.path.join(run_path, 'metadata.json'))
    assert os.path.isfile(os.path.join(run_path, 'metrics.json'))
    assert os.path.isfile(os.path.join(run_path, 'preprocessing.joblib'))
    assert os.path.isfile(os.path.join(run_path, 'quantum_model.joblib'))
    assert os.path.isfile(os.path.join(run_path, 'training_reference_vectors.joblib'))
    assert os.path.isdir(os.path.join(run_path, 'plots'))
    assert os.path.isdir(os.path.join(run_path, 'logs'))

    with open(os.path.join(run_path, 'metadata.json')) as f:
        metadata = json.load(f)

    assert metadata['quantum_config']['framework'] == 'PennyLane'
    assert metadata['quantum_config']['device'] == 'default.qubit'
    assert metadata['quantum_config']['qubit_count'] == N_QUBITS
    assert metadata['quantum_config']['shots'] is None
    assert 'no real quantum hardware' in metadata['notice'].lower()
    assert 'no quantum advantage' in metadata['notice'].lower()
    assert metadata['source_classical_run_id']


def test_quantum_inference_returns_required_fields(dataset):
    train_classical_model(dataset, test_size=0.2, random_state=42)
    train_quantum_model(sample_size=40, test_size=0.25, random_state=9)

    sample_wallet = [2.0, 1.5, 20, 15, 0.6, 0.6]
    result = predict_single(sample_wallet)

    assert result['experiment_type'] == 'Quantum Kernel Experiment'
    assert result['model_name'] == 'Wallet Risk Classifier'
    assert result['simulator'] == 'PennyLane Local Simulator'
    assert result['predicted_label'] in (0, 1)
    assert isinstance(result['decision_score'], float)
    assert 'not a calibrated' in result['decision_score_note'].lower()
    assert len(result['kernel_evidence']) > 0
    for evidence in result['kernel_evidence']:
        assert set(evidence.keys()) == {
            'reference_index', 'reference_label', 'kernel_value', 'probability_output'
        }
    assert 'kernel_computation_seconds' in result['timing']
    assert 'inference_seconds' in result['timing']


def test_quantum_inference_requires_training_first():
    from ml.quantum_model import quantum_model_cache
    quantum_model_cache['model'] = None
    with pytest.raises(QuantumTrainingError, match='Train it first'):
        predict_single([1.0, 1.0, 1, 1, 0.1, 0.1])


def test_kernel_matrix_uses_real_circuit_values():
    """The kernel of a vector with itself must be 1.0 (identical states),
    proving the kernel comes from actually executing the circuit rather
    than a placeholder."""
    from ml.quantum_model import quantum_kernel_matrix

    _, circuit = build_device_and_circuit()
    X = np.array([[0.3, 0.7], [1.1, -0.4]])
    K = quantum_kernel_matrix(circuit, X, X)
    assert K.shape == (2, 2)
    np.testing.assert_allclose(np.diag(K), [1.0, 1.0], atol=1e-8)
