from flask import Blueprint, jsonify

from config import config
from schemas.predict_schema import parse_predict_payload
from services import job_service, quantum_service
from utils.rate_limit import limiter
from utils.request_helpers import parse_json_body

quantum_bp = Blueprint('quantum', __name__)


@quantum_bp.route('/train/quantum', methods=['POST'])
@limiter.limit(lambda: config.RATE_LIMIT_TRAINING)
def train_quantum():
    """Submits quantum training as a background job. If the classical
    model hasn't been trained yet, the job will fail quickly with a clear
    error visible via GET /runs/<run_id>/status — it does not block this
    request waiting to find out."""
    def work(job_id, stage_callback):
        return quantum_service.train(run_id=job_id, stage_callback=stage_callback)

    run_id = job_service.submit('train_quantum', 'quantum', work)
    return jsonify({'success': True, 'data': {'run_id': run_id, 'status': 'queued'}}), 202


@quantum_bp.route('/predict/quantum', methods=['POST'])
def predict_quantum():
    payload = parse_json_body()
    input_vals = parse_predict_payload(payload)
    result = quantum_service.predict(input_vals)
    return jsonify({'success': True, 'data': result})
