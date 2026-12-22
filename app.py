import logging
import os
import time

from config import config

os.environ['MPLCONFIGDIR'] = os.path.join(config.BASE_DIR, '.matplotlib_cache')

from flask import Flask, g, request
from flask_cors import CORS

from routes.alerts_routes import alerts_bp
from routes.artifacts_routes import artifacts_bp
from routes.chat_routes import chat_bp
from routes.classical_routes import classical_bp
from routes.dataset_routes import dataset_bp
from routes.health_routes import health_bp
from routes.predict_routes import predict_bp
from routes.preprocess_routes import preprocess_bp
from routes.quantum_routes import quantum_bp
from routes.monitor_routes import monitor_bp
from routes.results_routes import results_bp
from routes.runs_routes import runs_bp
from routes.system_routes import system_bp
from routes.trace_routes import trace_bp
from routes.web_routes import web_bp
from services import blockchain_service, classical_service, preprocessing_service, quantum_service
from storage.db import init_db
from utils.errors import register_error_handlers
from utils.logging import get_logger, log_event, setup_logging
from utils.rate_limit import limiter
from utils.request_context import get_request_id

setup_logging(config.LOG_LEVEL)
logger = get_logger(__name__)
access_logger = get_logger('http.access')


def create_app():
    config.validate()
    init_db()

    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max upload

    # CORS: same-origin only (no CORS headers added at all) unless
    # ALLOWED_ORIGINS is explicitly configured — the frontend is served
    # by this same Flask app, so cross-origin access is opt-in, not
    # granted by default.
    if config.ALLOWED_ORIGINS:
        CORS(app, origins=config.ALLOWED_ORIGINS)

    # Rate limiting: in-memory (single-process dev server); see
    # config.RATE_LIMIT_* for the tunable values and their rationale.
    app.config['RATELIMIT_STORAGE_URI'] = config.RATE_LIMIT_STORAGE_URI
    app.config['RATELIMIT_DEFAULT'] = config.RATE_LIMIT_DEFAULT
    limiter.init_app(app)

    register_error_handlers(app)

    @app.before_request
    def _start_request_timer():
        g.request_id = get_request_id()
        g._start_time = time.perf_counter()

    @app.after_request
    def _log_request(response):
        # Every response — success or error — gets one structured access
        # log line with the correlation fields security/observability
        # requires: request_id, source_mode, duration, and (via the status
        # code) whether it errored.
        duration_ms = None
        if hasattr(g, '_start_time'):
            duration_ms = round((time.perf_counter() - g._start_time) * 1000, 2)
        log_event(
            access_logger, logging.INFO, 'http_request',
            request_id=get_request_id(), method=request.method, path=request.path,
            status_code=response.status_code, duration_ms=duration_ms,
            source_mode=config.DATA_SOURCE_MODE,
        )
        response.headers['X-Request-ID'] = get_request_id() or ''
        return response

    app.register_blueprint(web_bp)
    app.register_blueprint(dataset_bp)
    app.register_blueprint(preprocess_bp)
    app.register_blueprint(classical_bp)
    app.register_blueprint(quantum_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(results_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(trace_bp)
    app.register_blueprint(monitor_bp)
    app.register_blueprint(health_bp)
    app.register_blueprint(runs_bp)
    app.register_blueprint(artifacts_bp)
    app.register_blueprint(alerts_bp)
    app.register_blueprint(system_bp)

    return app


def init_app_data():
    """Pre-load the default dataset and train baseline models, if the
    dataset is available and DATA_SOURCE_MODE=historical."""
    if config.DATA_SOURCE_MODE != 'historical':
        logger.info("Skipping baseline pre-load: DATA_SOURCE_MODE=%s", config.DATA_SOURCE_MODE)
        return
    try:
        if os.path.exists(config.DEFAULT_CSV):
            logger.info("Pre-loading dataset and training baseline models...")
            df = blockchain_service.get_dataset()
            preprocessing_service.preprocess(df)
            classical_service.train()
            quantum_service.train(sample_size=150)
            logger.info("Pre-loading complete: all metrics pre-populated.")
    except Exception as e:
        logger.warning("Pre-loading failed: %s", e)


app = create_app()

if __name__ == '__main__':
    init_app_data()

    port = int(os.environ.get('PORT', 5050))
    import socket

    def is_port_in_use(p):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('127.0.0.1', p)) == 0

    if is_port_in_use(port):
        for fallback in [5051, 8080, 8000, 5000]:
            if not is_port_in_use(fallback):
                port = fallback
                break

    logger.info("Server starting on http://localhost:%s", port)
    app.run(host='0.0.0.0', port=port, debug=False)
