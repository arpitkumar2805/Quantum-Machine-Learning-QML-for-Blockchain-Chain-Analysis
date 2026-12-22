"""Service boundary around ml.preprocess. Adds run tracking on top of the
existing (unchanged) preprocessing implementation."""
from ml.preprocess import preprocess_dataset as _preprocess_dataset, get_processed_data
from services.run_service import track_run


def preprocess(df):
    with track_run('preprocess') as set_metrics:
        result = _preprocess_dataset(df)
        set_metrics(result)
        return result


def get_cache():
    return get_processed_data()
