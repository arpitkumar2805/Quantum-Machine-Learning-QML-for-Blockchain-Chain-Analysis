from flask import Blueprint, jsonify

from config import config
from schemas.chat_schema import parse_chat_payload
from services import assistant_service
from utils.rate_limit import limiter
from utils.request_helpers import parse_json_body

chat_bp = Blueprint('chat', __name__)


@chat_bp.route('/chat', methods=['POST'])
@limiter.limit(lambda: config.RATE_LIMIT_CHAT)
def chat_assistant():
    payload = parse_json_body()
    user_message = parse_chat_payload(payload)
    bot_response = assistant_service.chat(user_message)
    return jsonify({'success': True, 'data': {'response': bot_response}})
