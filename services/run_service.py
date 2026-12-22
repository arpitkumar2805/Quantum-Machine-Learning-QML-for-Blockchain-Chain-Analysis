"""Tracks pipeline executions (preprocess / train / predict) as durable runs.

This gives every pipeline stage an auditable record — a real prerequisite
for the prediction trace & verification work planned in Phase 6 — instead
of results only living in transient in-process caches.
"""
from contextlib import contextmanager

from config import config
from storage import run_store
from utils.logging import get_logger

logger = get_logger(__name__)


@contextmanager
def track_run(stage):
    """Create a run record, mark it completed/failed based on what happens
    inside the `with` block, and yield a callback to attach metrics."""
    run_id = run_store.create_run(stage=stage, data_source_mode=config.DATA_SOURCE_MODE)
    logger.info("run %s started: stage=%s", run_id, stage)

    result_holder = {}

    def set_metrics(metrics):
        result_holder['metrics'] = metrics

    try:
        yield set_metrics
    except Exception as exc:
        run_store.fail_run(run_id, exc)
        logger.exception("run %s failed: stage=%s", run_id, stage)
        raise
    else:
        run_store.complete_run(run_id, result_holder.get('metrics', {}))
        logger.info("run %s completed: stage=%s", run_id, stage)


def get_run(run_id):
    return run_store.get_run(run_id)


def list_runs(stage=None, limit=50):
    return run_store.list_runs(stage=stage, limit=limit)
