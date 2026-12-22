"""Persistence for pipeline "runs" (a preprocess/train/predict execution).

Also backs the background-job status tracking used by the async
training endpoints (Phase 8): a row can carry a `job_id` — the same
string run_id used as the model_artifacts/runs/<run_id> directory name —
plus a `current_stage` label reporting real progress (never a fabricated
percentage).
"""
import json

from storage.db import get_connection


def create_run(stage, data_source_mode, status='running', job_id=None):
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO runs (stage, status, data_source_mode, job_id)
               VALUES (?, ?, ?, ?)""",
            (stage, status, data_source_mode, job_id),
        )
        return cur.lastrowid


def mark_running(run_id):
    with get_connection() as conn:
        conn.execute(
            "UPDATE runs SET status = 'running', started_at = datetime('now') WHERE id = ?",
            (run_id,),
        )


def update_stage(run_id, stage_label):
    with get_connection() as conn:
        conn.execute(
            "UPDATE runs SET current_stage = ? WHERE id = ?", (stage_label, run_id)
        )


def complete_run(run_id, metrics):
    with get_connection() as conn:
        conn.execute(
            """UPDATE runs
               SET status = 'completed', metrics_json = ?, completed_at = datetime('now')
               WHERE id = ?""",
            (json.dumps(metrics, default=str), run_id),
        )


def fail_run(run_id, error):
    with get_connection() as conn:
        conn.execute(
            """UPDATE runs
               SET status = 'failed', error = ?, completed_at = datetime('now')
               WHERE id = ?""",
            (str(error), run_id),
        )


def get_run(run_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None


def get_run_by_job_id(job_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM runs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def list_runs(stage=None, limit=50, jobs_only=False):
    with get_connection() as conn:
        clauses = []
        params = []
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        if jobs_only:
            clauses.append("job_id IS NOT NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"SELECT * FROM runs {where} ORDER BY id DESC LIMIT ?", params
        ).fetchall()
        return [dict(r) for r in rows]
