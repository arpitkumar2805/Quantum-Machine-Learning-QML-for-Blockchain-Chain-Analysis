"""Centralized logging setup honoring LOG_LEVEL from config.

log_event() emits a structured (JSON) log line so entries can carry a
consistent set of correlation fields — request_id, trace_id, run_id,
source_mode, duration_ms, error_category — without ever including a raw
exception message intended for the client (see utils.errors for that
boundary). Not every field applies to every event; omit what doesn't.
"""
import json
import logging
import sys


def setup_logging(level_name):
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    if root.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    ))
    root.addHandler(handler)


def get_logger(name):
    return logging.getLogger(name)


def log_event(logger, level, message, **fields):
    """Emit one structured log line: a JSON object with `message` plus
    whichever of request_id/trace_id/run_id/source_mode/duration_ms/
    error_category (or other fields) are relevant, dropping any that are
    None so lines stay compact."""
    record = {'message': message}
    record.update({k: v for k, v in fields.items() if v is not None})
    logger.log(level, json.dumps(record, default=str))
