"""Filesystem persistence for a single model training run.

Layout for a run_id:

    <MODEL_ARTIFACT_DIR>/runs/<run_id>/
        metadata.json
        metrics.json
        preprocessing.joblib
        classical_model.joblib
        training_reference_data.joblib
        plots/
        logs/
"""
import json
import os

import joblib

from config import config

RUNS_ROOT = os.path.join(config.MODEL_ARTIFACT_DIR, 'runs')


def run_dir(run_id):
    return os.path.join(RUNS_ROOT, run_id)


def plots_dir(run_id):
    return os.path.join(run_dir(run_id), 'plots')


def logs_dir(run_id):
    return os.path.join(run_dir(run_id), 'logs')


def prepare_run_dirs(run_id):
    d = run_dir(run_id)
    os.makedirs(plots_dir(run_id), exist_ok=True)
    os.makedirs(logs_dir(run_id), exist_ok=True)
    return d


def save_metadata(run_id, metadata):
    with open(os.path.join(run_dir(run_id), 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2, default=str)


def save_metrics(run_id, metrics):
    with open(os.path.join(run_dir(run_id), 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2, default=str)


def save_artifact(run_id, filename, obj):
    joblib.dump(obj, os.path.join(run_dir(run_id), filename))


def load_artifact(run_id, filename):
    path = os.path.join(run_dir(run_id), filename)
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def append_log(run_id, message):
    path = os.path.join(logs_dir(run_id), 'run.log')
    with open(path, 'a') as f:
        f.write(message + '\n')


def get_metadata(run_id):
    path = os.path.join(run_dir(run_id), 'metadata.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def get_metrics(run_id):
    path = os.path.join(run_dir(run_id), 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def list_run_ids():
    if not os.path.isdir(RUNS_ROOT):
        return []
    return sorted(
        d for d in os.listdir(RUNS_ROOT) if os.path.isdir(os.path.join(RUNS_ROOT, d))
    )
