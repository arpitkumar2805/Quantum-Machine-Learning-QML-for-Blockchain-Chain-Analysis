"""Shared request-body parsing so every route validates JSON the same way
instead of each hand-rolling request.get_json(force=True) (which raises a
werkzeug exception whose message echoes back the raw malformed body)."""
from flask import request

from utils.errors import BadRequestError


def parse_json_body():
    """Return the parsed JSON body, or raise a clean BadRequestError (400)
    if the body is missing or not valid JSON — never lets the raw
    malformed payload leak into the error response."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise BadRequestError("Request body must be valid JSON.")
    return payload
