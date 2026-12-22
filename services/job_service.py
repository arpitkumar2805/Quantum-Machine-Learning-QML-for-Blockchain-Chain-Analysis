"""Background job execution for long-running tasks (classical/quantum
training).

Reports only real states: queued -> running -> completed | failed. When
exact progress isn't known, the job's `current_stage` field carries the
actual named checkpoint the training code just reached (e.g.
"training_model", "computing_test_kernel_matrix") — never a fabricated
percentage.
"""
import logging
import threading
import time
import uuid
from datetime import datetime, timezone

from config import config
from storage import run_store
from utils import activity_log
from utils.logging import get_logger, log_event
from utils.request_context import get_request_id

logger = get_logger(__name__)

_threads = {}
_threads_lock = threading.Lock()


def generate_job_id(prefix):
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


def submit(stage, prefix, work_fn):
    """work_fn(job_id, stage_callback) -> metrics dict.

    Allocates job_id immediately and records a 'queued' row, then runs
    work_fn in a background thread. Returns job_id right away so the
    caller (an HTTP route) doesn't block on the long-running task.
    """
    job_id = generate_job_id(prefix)
    db_id = run_store.create_run(
        stage=stage, data_source_mode=config.DATA_SOURCE_MODE, status='queued', job_id=job_id
    )
    # Captured here (inside the submitting request) since the background
    # thread has no Flask request context of its own to read it from.
    submitting_request_id = get_request_id()
    log_event(
        logger, logging.INFO, 'job_queued',
        run_id=job_id, stage=stage, request_id=submitting_request_id,
        source_mode=config.DATA_SOURCE_MODE,
    )
    activity_log.record('training_job', 'queued', {'run_id': job_id, 'stage': stage})

    def _runner():
        run_store.mark_running(db_id)
        log_event(
            logger, logging.INFO, 'job_running',
            run_id=job_id, stage=stage, request_id=submitting_request_id,
            source_mode=config.DATA_SOURCE_MODE,
        )
        activity_log.record('training_job', 'running', {'run_id': job_id, 'stage': stage})
        start = time.perf_counter()

        def stage_cb(label):
            run_store.update_stage(db_id, label)
            activity_log.record('training_job', 'stage', {'run_id': job_id, 'stage': stage, 'current_stage': label})

        try:
            metrics = work_fn(job_id, stage_cb)
            run_store.complete_run(db_id, metrics)
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            log_event(
                logger, logging.INFO, 'job_completed',
                run_id=job_id, stage=stage, request_id=submitting_request_id,
                source_mode=config.DATA_SOURCE_MODE,
                duration_ms=duration_ms,
            )
            activity_log.record('training_job', 'completed', {'run_id': job_id, 'stage': stage, 'duration_ms': duration_ms})
        except Exception as e:
            run_store.fail_run(db_id, e)
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            log_event(
                logger, logging.WARNING, 'job_failed',
                run_id=job_id, stage=stage, request_id=submitting_request_id,
                source_mode=config.DATA_SOURCE_MODE, error_category=type(e).__name__,
                duration_ms=duration_ms,
            )
            activity_log.record(
                'training_job', 'failed',
                {'run_id': job_id, 'stage': stage, 'error': type(e).__name__, 'duration_ms': duration_ms},
                level='error',
            )

    thread = threading.Thread(target=_runner, daemon=True)
    with _threads_lock:
        _threads[job_id] = thread
    thread.start()
    return job_id


def get_status(job_id):
    return run_store.get_run_by_job_id(job_id)


def list_jobs(stage=None, limit=50):
    return run_store.list_runs(stage=stage, limit=limit, jobs_only=True)
