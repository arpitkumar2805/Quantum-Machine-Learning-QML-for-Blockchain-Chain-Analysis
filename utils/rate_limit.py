"""Shared Flask-Limiter instance.

Defined here (not in app.py) so route modules can import `limiter` and
decorate individual endpoints (e.g. /chat, /train/classical) with a
stricter limit than the app-wide default, without a circular import on
app.py. Bound to the Flask app via `limiter.init_app(app)` in
app.create_app().
"""
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
