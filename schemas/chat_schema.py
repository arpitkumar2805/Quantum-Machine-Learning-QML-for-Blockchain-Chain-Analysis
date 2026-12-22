"""Request validation for POST /chat."""
from utils.errors import ApiError

MAX_MESSAGE_LENGTH = 2000


class ValidationError(ApiError):
    status_code = 400


def parse_chat_payload(payload):
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")
    message = str(payload.get('message', '')).strip()
    if not message:
        raise ValidationError("Message cannot be empty")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise ValidationError(f"Message must be at most {MAX_MESSAGE_LENGTH} characters.")
    return message
