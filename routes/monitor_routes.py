from flask import Blueprint, jsonify, request

from services import live_scoring_service, replay_service
from services.live_monitor_service import monitor_service
from utils.errors import BadRequestError, NotFoundError, UnprocessableEntityError
from utils.request_helpers import parse_json_body
from utils.validators import is_valid_ethereum_address

monitor_bp = Blueprint('monitor', __name__)


@monitor_bp.route('/monitor/status', methods=['GET'])
def monitor_status():
    return jsonify({'success': True, 'data': monitor_service.get_status()})


@monitor_bp.route('/monitor/start', methods=['POST'])
def monitor_start():
    monitor_service.start()
    return jsonify({'success': True, 'data': monitor_service.get_status()})


@monitor_bp.route('/monitor/stop', methods=['POST'])
def monitor_stop():
    monitor_service.stop()
    return jsonify({'success': True, 'data': monitor_service.get_status()})


@monitor_bp.route('/monitor/events', methods=['GET'])
def monitor_events():
    limit = request.args.get('limit', default=50, type=int)
    return jsonify({'success': True, 'data': monitor_service.get_events(limit=limit)})


@monitor_bp.route('/monitor/wallets', methods=['POST'])
def monitor_add_wallet():
    payload = parse_json_body()
    address = payload.get('wallet_address')
    if not address:
        raise BadRequestError("'wallet_address' is required.")
    if not is_valid_ethereum_address(address):
        raise UnprocessableEntityError(
            "wallet_address is not a validly formatted Ethereum address "
            "(expected 0x followed by 40 hex characters)."
        )
    try:
        monitor_service.add_monitored_wallet(address)
    except ValueError as e:
        raise UnprocessableEntityError(str(e))
    return jsonify({'success': True, 'data': monitor_service.get_status()})


@monitor_bp.route('/monitor/wallets/<address>', methods=['DELETE'])
def monitor_remove_wallet(address):
    monitor_service.remove_monitored_wallet(address)
    return jsonify({'success': True, 'data': monitor_service.get_status()})


@monitor_bp.route('/monitor/wallets/<address>/activity', methods=['GET'])
def monitor_wallet_activity(address):
    """Real transaction activity (sent/received counts, ETH flow, gas fees
    paid) computed from actual fetched blocks in the current rolling
    window — null if the wallet isn't being monitored or no window has
    been scanned yet, never a fabricated value."""
    return jsonify({'success': True, 'data': monitor_service.get_wallet_activity(address)})


@monitor_bp.route('/monitor/wallets/<address>/score', methods=['POST'])
def monitor_wallet_score(address):
    """Scores a live-monitored wallet using its REAL observed on-chain
    activity from the current rolling window, through the same
    classical+quantum trace pipeline used for historical wallets. See
    services.live_scoring_service for the honesty caveats this carries
    (short window vs. lifetime-aggregate training data)."""
    trace = live_scoring_service.score_monitored_wallet(address)
    return jsonify({'success': True, 'data': trace})


@monitor_bp.route('/replay/status', methods=['GET'])
def replay_status():
    return jsonify({'success': True, 'data': replay_service.get_status()})


@monitor_bp.route('/replay/row', methods=['POST'])
def replay_row():
    payload = parse_json_body()
    row_index = payload.get('row_index')
    if row_index is None:
        raise BadRequestError("'row_index' is required.")
    try:
        row_index = int(row_index)
    except (TypeError, ValueError):
        raise BadRequestError("'row_index' must be an integer.")
    try:
        trace = replay_service.replay_row(row_index)
    except IndexError as e:
        raise NotFoundError(str(e))
    return jsonify({'success': True, 'data': trace})


@monitor_bp.route('/replay/batch', methods=['POST'])
def replay_batch():
    # Body is optional here (defaults apply), so a missing/empty body is
    # fine — only malformed JSON should be rejected.
    payload = request.get_json(silent=True) or {}
    try:
        start_index = int(payload.get('start_index', 0))
        count = int(payload.get('count', 10))
    except (TypeError, ValueError):
        raise BadRequestError("'start_index' and 'count' must be integers.")
    traces = replay_service.replay_batch(start_index=start_index, count=count)
    return jsonify({'success': True, 'data': traces})
