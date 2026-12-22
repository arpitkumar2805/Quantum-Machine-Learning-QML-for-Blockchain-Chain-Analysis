import re
import time

import pytest

from services import job_service


def _wait_until(predicate, timeout=5.0, interval=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def test_generate_job_id_format():
    job_id = job_service.generate_job_id('classical')
    assert re.match(r'^classical_\d{8}T\d{6}Z_[0-9a-f]{8}$', job_id)


def test_generate_job_id_is_unique():
    ids = {job_service.generate_job_id('classical') for _ in range(20)}
    assert len(ids) == 20


def test_submit_transitions_queued_running_completed(app):
    seen_stages = []

    def work_fn(job_id, stage_cb):
        stage_cb('doing_work')
        seen_stages.append('doing_work')
        return {'accuracy': 99.9}

    job_id = job_service.submit('train_classical', 'classical', work_fn)
    assert job_id.startswith('classical_')

    assert _wait_until(lambda: job_service.get_status(job_id)['status'] == 'completed')
    status = job_service.get_status(job_id)
    assert status['status'] == 'completed'
    assert status['current_stage'] == 'doing_work'
    assert seen_stages == ['doing_work']


def test_submit_marks_failed_with_real_exception_message(app):
    def work_fn(job_id, stage_cb):
        raise ValueError("training blew up: bad feature matrix")

    job_id = job_service.submit('train_quantum', 'quantum', work_fn)

    assert _wait_until(lambda: job_service.get_status(job_id)['status'] == 'failed')
    status = job_service.get_status(job_id)
    assert status['status'] == 'failed'
    assert 'training blew up: bad feature matrix' in status['error']


def test_get_status_unknown_job_returns_none(app):
    assert job_service.get_status('does-not-exist') is None


def test_list_jobs_filters_by_stage(app):
    def work_fn(job_id, stage_cb):
        return {}

    classical_job = job_service.submit('train_classical', 'classical', work_fn)
    quantum_job = job_service.submit('train_quantum', 'quantum', work_fn)

    assert _wait_until(lambda: job_service.get_status(classical_job)['status'] == 'completed')
    assert _wait_until(lambda: job_service.get_status(quantum_job)['status'] == 'completed')

    classical_jobs = job_service.list_jobs(stage='train_classical')
    assert any(j['job_id'] == classical_job for j in classical_jobs)
    assert all(j['stage'] == 'train_classical' for j in classical_jobs)
    assert not any(j['job_id'] == quantum_job for j in classical_jobs)


def test_list_jobs_only_returns_rows_with_a_job_id(app):
    from storage import run_store

    # A plain (non-job) run, e.g. from a synchronous /preprocess call —
    # must never show up in the job listing since it has no job_id.
    run_store.create_run(stage='preprocess', data_source_mode='historical', status='completed')

    def work_fn(job_id, stage_cb):
        return {}

    job_id = job_service.submit('train_classical', 'classical', work_fn)
    assert _wait_until(lambda: job_service.get_status(job_id)['status'] == 'completed')

    jobs = job_service.list_jobs(limit=100)
    assert all(j['job_id'] for j in jobs)
    assert any(j['job_id'] == job_id for j in jobs)
