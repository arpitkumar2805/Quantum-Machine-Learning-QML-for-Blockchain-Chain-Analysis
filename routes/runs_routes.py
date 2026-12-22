from flask import Blueprint, jsonify, request

from services import job_service
from storage import model_run_store
from utils.errors import NotFoundError

runs_bp = Blueprint('runs', __name__)


def _job_row_to_summary(row):
    return {
        'run_id': row['job_id'],
        'stage': row['stage'],
        'status': row['status'],
        'current_stage': row['current_stage'],
        'created_at': row['created_at'],
        'started_at': row['started_at'],
        'completed_at': row['completed_at'],
        'error': row['error'],
    }


@runs_bp.route('/runs', methods=['GET'])
def list_runs():
    stage = request.args.get('stage')
    limit = request.args.get('limit', default=50, type=int)
    rows = job_service.list_jobs(stage=stage, limit=limit)
    return jsonify({'success': True, 'data': [_job_row_to_summary(r) for r in rows]})


@runs_bp.route('/runs/<run_id>', methods=['GET'])
def get_run(run_id):
    job_row = job_service.get_status(run_id)
    if job_row is None:
        raise NotFoundError(f"Run '{run_id}' not found.")

    data = _job_row_to_summary(job_row)
    if job_row['status'] == 'completed':
        data['metadata'] = model_run_store.get_metadata(run_id)
        data['metrics'] = model_run_store.get_metrics(run_id)
    return jsonify({'success': True, 'data': data})


@runs_bp.route('/runs/<run_id>/status', methods=['GET'])
def get_run_status(run_id):
    job_row = job_service.get_status(run_id)
    if job_row is None:
        raise NotFoundError(f"Run '{run_id}' not found.")
    return jsonify({'success': True, 'data': _job_row_to_summary(job_row)})
