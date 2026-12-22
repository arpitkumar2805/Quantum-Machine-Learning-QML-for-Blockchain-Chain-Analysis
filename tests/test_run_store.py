"""Regression coverage for storage/run_store.py's dynamic WHERE-clause
builder in list_runs(): the clause skeleton is built with an f-string,
but every value (including the caller-supplied `stage`) must stay a
bound parameter, never interpolated directly into the SQL text."""
from storage import run_store


def test_list_runs_filters_by_stage(app):
    run_store.create_run(stage='train_classical', data_source_mode='historical', status='completed')
    run_store.create_run(stage='train_quantum', data_source_mode='historical', status='completed')

    classical_runs = run_store.list_runs(stage='train_classical', limit=50)
    assert classical_runs
    assert all(r['stage'] == 'train_classical' for r in classical_runs)


def test_list_runs_stage_value_is_a_bound_parameter_not_interpolated(app):
    """An arbitrary/malicious `stage` string must never change the query
    structure — it can only ever fail to match any row, never widen or
    corrupt the query. This is the concrete regression check for the
    f-string-built WHERE-clause skeleton in run_store.list_runs()."""
    run_store.create_run(stage='train_classical', data_source_mode='historical', status='completed')

    injection_attempt = "train_classical' OR '1'='1"
    rows = run_store.list_runs(stage=injection_attempt, limit=50)
    assert rows == []  # no row has that literal stage value, and no rows leaked through

    # A stage value containing a real SQL keyword must also just fail to
    # match, not raise or alter query structure.
    rows2 = run_store.list_runs(stage="x'; DROP TABLE runs; --", limit=50)
    assert rows2 == []

    # The table must still be intact and queryable afterwards.
    assert run_store.list_runs(stage='train_classical', limit=50)


def test_list_runs_jobs_only_excludes_non_job_runs(app):
    run_store.create_run(stage='preprocess', data_source_mode='historical', status='completed')
    job_run_id = run_store.create_run(
        stage='train_classical', data_source_mode='historical', status='completed', job_id='classical_abc123'
    )

    jobs = run_store.list_runs(jobs_only=True, limit=50)
    assert all(r['job_id'] for r in jobs)
    assert any(r['id'] == job_run_id for r in jobs)
