"""Per-request correlation ID, usable both inside a Flask request context
and captured for later use inside a background job thread (which has no
Flask request context of its own)."""
import uuid

from flask import g, has_request_context


def get_request_id():
    """Return the current request's correlation ID, creating one on first
    access. Returns None outside of a request context (e.g. at import
    time, or inside a background job thread that didn't capture one)."""
    if not has_request_context():
        return None
    if not hasattr(g, 'request_id'):
        g.request_id = new_request_id()
    return g.request_id


def new_request_id():
    return uuid.uuid4().hex[:12]
