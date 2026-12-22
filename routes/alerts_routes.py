from flask import Blueprint, jsonify, request

from services import alert_service
from utils.errors import NotFoundError

alerts_bp = Blueprint('alerts', __name__)


@alerts_bp.route('/alerts', methods=['GET'])
def list_alerts():
    limit = request.args.get('limit', default=100, type=int)
    acknowledged_param = request.args.get('acknowledged')
    acknowledged = None
    if acknowledged_param is not None:
        acknowledged = acknowledged_param.lower() in ('1', 'true', 'yes')
    alerts = alert_service.list_alerts(acknowledged=acknowledged, limit=limit)
    return jsonify({'success': True, 'data': alerts})


@alerts_bp.route('/alerts/<int:alert_id>', methods=['GET'])
def get_alert(alert_id):
    alert = alert_service.get_alert(alert_id)
    if alert is None:
        raise NotFoundError(f"Alert '{alert_id}' not found.")
    return jsonify({'success': True, 'data': alert})
