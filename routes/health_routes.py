from datetime import datetime, timezone

from flask import Blueprint, jsonify

from config import config
from storage.db import get_connection
from utils.logging import get_logger

logger = get_logger(__name__)

health_bp = Blueprint('health', __name__)


@health_bp.route('/health', methods=['GET'])
def health():
    db_ok = True
    db_error = None
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1")
    except Exception as e:
        db_ok = False
        # The real exception (which can include the DB file path) is
        # logged server-side only — /health is public and unauthenticated,
        # so the client only ever gets a generic message.
        logger.exception("Health check database connectivity failed")
        db_error = 'database connectivity check failed'

    status = 'ok' if db_ok else 'degraded'
    return jsonify({
        'success': True,
        'data': {
            'status': status,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'data_source_mode': config.DATA_SOURCE_MODE,
            'database_ok': db_ok,
            'database_error': db_error,
        }
    }), 200 if db_ok else 503
