from flask import Blueprint, jsonify, request

from utils import activity_log

system_bp = Blueprint('system', __name__)


@system_bp.route('/system/activity', methods=['GET'])
def system_activity():
    """Recent real backend events (RPC connects/fallbacks, Groq assistant
    calls, training job stages) for the frontend's system activity log
    panel. `since_id` (optional) returns only events after that id, for
    incremental polling."""
    limit = request.args.get('limit', default=100, type=int)
    since_id = request.args.get('since_id', default=None, type=int)
    events = activity_log.get_recent(limit=limit, since_id=since_id)
    return jsonify({'success': True, 'data': events})
