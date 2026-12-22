from flask import Blueprint, jsonify, request

from schemas.trace_schema import parse_trace_request
from services import trace_service
from utils.errors import NotFoundError
from utils.request_helpers import parse_json_body

trace_bp = Blueprint('trace', __name__)


def _create_trace():
    payload = parse_json_body()
    mode, value = parse_trace_request(payload)
    if mode == 'wallet_address':
        trace = trace_service.analyze_wallet(wallet_address=value)
    else:
        trace = trace_service.analyze_wallet(raw_feature_values=value)
    return jsonify({'success': True, 'data': trace})


@trace_bp.route('/trace/wallet', methods=['POST'])
def create_trace():
    return _create_trace()


@trace_bp.route('/predict/trace', methods=['POST'])
def create_trace_via_predict():
    """Alias of POST /trace/wallet under the /predict/* namespace."""
    return _create_trace()


@trace_bp.route('/trace/<trace_id>', methods=['GET'])
def read_trace(trace_id):
    trace = trace_service.get_trace(trace_id)
    if trace is None:
        raise NotFoundError(f"Trace '{trace_id}' not found.")
    return jsonify({'success': True, 'data': trace})


@trace_bp.route('/trace', methods=['GET'])
def list_traces_route():
    limit = request.args.get('limit', default=50, type=int)
    traces = trace_service.list_traces(limit=limit)
    return jsonify({'success': True, 'data': traces})
