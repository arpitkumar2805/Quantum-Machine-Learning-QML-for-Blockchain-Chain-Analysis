"""A dict-like cache safe for concurrent access from multiple threads.

Training now runs in background job threads (Phase 8). The module-level
caches that hold the currently-active trained model/scaler (ml.classical,
ml.quantum_model, services.blockchain_service) must not be bare mutable
dicts written from multiple threads with no synchronization — a second
training run finishing while a request is mid-read could otherwise hand
back a torn/inconsistent combination of model+scaler. This wraps a plain
dict with a lock while keeping the same call sites working unchanged
(`cache['x']`, `cache.get('x')`, `cache['x'] = y`, `cache.keys()`).
"""
import threading


class ThreadSafeCache:
    def __init__(self, initial=None):
        self._lock = threading.RLock()
        self._data = dict(initial or {})

    def get(self, key, default=None):
        with self._lock:
            return self._data.get(key, default)

    def __getitem__(self, key):
        with self._lock:
            return self._data[key]

    def __setitem__(self, key, value):
        with self._lock:
            self._data[key] = value

    def __contains__(self, key):
        with self._lock:
            return key in self._data

    def keys(self):
        with self._lock:
            return list(self._data.keys())

    def update(self, mapping):
        with self._lock:
            self._data.update(mapping)

    def snapshot(self):
        """Atomic read of every field at once, so a caller never sees a
        partially-updated combination (e.g. a new model with the old scaler)."""
        with self._lock:
            return dict(self._data)
