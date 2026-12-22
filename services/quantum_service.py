"""Service boundary around ml.quantum_model (Quantum Kernel Experiment /
Wallet Risk Classifier).

Runs entirely on PennyLane's default.qubit LOCAL SIMULATOR. No quantum
hardware, no quantum advantage claim — see ml/quantum_model.py.
"""
from ml.quantum_model import (
    train_quantum_model as _train_quantum_model,
    predict_single as _predict_single,
    get_quantum_cache,
)
from services.run_service import track_run


def train(sample_size=250, test_size=0.2, random_state=None, run_id=None, stage_callback=None):
    with track_run('train_quantum') as set_metrics:
        metrics = _train_quantum_model(
            sample_size=sample_size, test_size=test_size, random_state=random_state,
            run_id=run_id, stage_callback=stage_callback,
        )
        set_metrics(metrics)
        return metrics


def predict(raw_feature_values):
    return _predict_single(raw_feature_values)


def get_cache():
    return get_quantum_cache()
