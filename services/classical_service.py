"""Service boundary around ml.classical (Random Forest baseline).

Owns fetching the active dataset and handing it to the training pipeline,
which performs its own leakage-safe split/scale/fit and persists a full
run under storage.model_run_store.
"""
from services import blockchain_service
from ml.classical import train_classical_model as _train_classical_model, get_classical_cache
from services.run_service import track_run


def train(test_size=0.2, random_state=None, n_estimators=100, run_id=None, stage_callback=None):
    df = blockchain_service.get_dataset()
    with track_run('train_classical') as set_metrics:
        metrics = _train_classical_model(
            df, test_size=test_size, random_state=random_state, n_estimators=n_estimators,
            run_id=run_id, stage_callback=stage_callback,
        )
        set_metrics(metrics)
        return metrics


def get_cache():
    return get_classical_cache()
