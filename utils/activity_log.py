"""In-memory ring buffer of real backend activity events, surfaced to the
frontend's system log panel so a user can see what the backend is actually
doing right now — RPC connects/fallbacks, Groq assistant calls, background
training job stages. Every entry here is recorded at the moment the real
event happened in the code; nothing is fabricated or interpolated, and
there is no percentage/progress value, only named events (consistent with
the rest of the app's "no fake progress" rule — see services.job_service).

Process-local and unbounded-in-time (oldest entries just age out of the
deque) — correct for this single-process dev server, same scope as
services.live_monitor_service's own per-connection event log.
"""
import itertools
import threading
from collections import deque
from datetime import datetime, timezone

_lock = threading.Lock()
_events = deque(maxlen=500)
_id_counter = itertools.count(1)


def record(component, event, detail=None, level='info'):
    """component: short source tag, e.g. 'ethereum_rpc', 'groq_assistant',
    'training_job'. event: short machine-readable label, e.g.
    'rpc_connected', 'request_failed'. detail: optional dict of real,
    already-computed values (never invented)."""
    entry = {
        'id': next(_id_counter),
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'component': component,
        'event': event,
        'level': level,
        'detail': detail,
    }
    with _lock:
        _events.append(entry)
    return entry


def get_recent(limit=100, since_id=None):
    with _lock:
        events = list(_events)
    if since_id is not None:
        events = [e for e in events if e['id'] > since_id]
    return events[-limit:]
