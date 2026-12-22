from flask import Blueprint, jsonify

from config import config
from services import classical_service, job_service
from utils.rate_limit import limiter

classical_bp = Blueprint('classical', __name__)


@classical_bp.route('/train/classical', methods=['POST'])
@limiter.limit(lambda: config.RATE_LIMIT_TRAINING)
def train_classical():
    """Submits classical training as a background job and returns
    immediately with a real 'queued' status — poll GET /runs/<run_id>/status
    for progress (named stages, never a fake percentage)."""
    def work(job_id, stage_callback):
        return classical_service.train(run_id=job_id, stage_callback=stage_callback)

    run_id = job_service.submit('train_classical', 'classical', work)
    return jsonify({'success': True, 'data': {'run_id': run_id, 'status': 'queued'}}), 202
