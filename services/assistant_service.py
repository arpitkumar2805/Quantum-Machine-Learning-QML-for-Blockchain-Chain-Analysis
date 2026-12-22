"""Service boundary around ml.assistant (Groq-backed chat assistant)."""
from ml.assistant import generate_ai_response


def chat(message):
    return generate_ai_response(message)
