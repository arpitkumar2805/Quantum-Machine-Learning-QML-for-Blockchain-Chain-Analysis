"""Centralized API exception handling.

ApiError is a base class carrying its own HTTP status code; routes raise
it (or a subclass) and never need to hand-write a try/except + jsonify
block for the common cases. A generic Flask-level handler still exists
so ANY uncaught exception (custom or not) produces a structured JSON
error instead of an HTML error page — including 404/405 for unmatched
routes/methods, which Flask would otherwise render as HTML.

Security note: only ApiError messages (deliberately written, safe to show
a client) are ever returned verbatim. An unexpected/uncaught exception's
real message and traceback are logged server-side only, tagged with the
request's correlation ID; the client gets a generic message plus that ID
to quote when asking for help — never a raw Python stack trace or
internal exception text.
"""
import logging

from flask import jsonify
from werkzeug.exceptions import HTTPException

from utils.logging import get_logger, log_event
from utils.request_context import get_request_id

logger = get_logger(__name__)


class ApiError(Exception):
    status_code = 500

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class BadRequestError(ApiError):
    status_code = 400


class NotFoundError(ApiError):
    status_code = 404


class ConflictError(ApiError):
    status_code = 409


class UnprocessableEntityError(ApiError):
    status_code = 422


class NotImplementedApiError(ApiError):
    status_code = 501


def register_error_handlers(app):
    @app.errorhandler(ApiError)
    def handle_api_error(err):
        return jsonify({
            'success': False,
            'error': err.message,
            'error_type': type(err).__name__,
            'request_id': get_request_id(),
        }), err.status_code

    @app.errorhandler(HTTPException)
    def handle_http_exception(err):
        # Covers Flask/Werkzeug's own 404 (unmatched route) / 405 (wrong
        # method) / 413 (payload too large) / etc. with structured JSON
        # instead of an HTML page. Werkzeug's own descriptions here are
        # generic (never echo request content), safe to return as-is.
        return jsonify({
            'success': False,
            'error': err.description or err.name,
            'error_type': err.name.replace(' ', ''),
            'request_id': get_request_id(),
        }), err.code

    @app.errorhandler(Exception)
    def handle_uncaught_exception(err):
        request_id = get_request_id()
        # Full details (message + traceback) go server-side only, keyed by
        # request_id — never returned to the client.
        log_event(
            logger, logging.ERROR, 'unhandled_exception',
            request_id=request_id, error_category=type(err).__name__,
        )
        logger.exception("Unhandled exception (request_id=%s)", request_id)
        return jsonify({
            'success': False,
            'error': 'An unexpected server error occurred.',
            'error_type': type(err).__name__,
            'request_id': request_id,
        }), 500
