"""SQLite connection helper and schema initialization.

A real embedded database is used instead of in-memory dicts so that run
history and alerts survive process restarts. No mock/fake data is ever
written here — tables start empty and are only populated by real service
calls.
"""
import os
import sqlite3
from contextlib import contextmanager

from config import config


def _ensure_parent_dir():
    os.makedirs(os.path.dirname(config.DATABASE_PATH), exist_ok=True)


@contextmanager
def get_connection():
    _ensure_parent_dir()
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                data_source_mode TEXT NOT NULL,
                job_id TEXT,
                current_stage TEXT,
                metrics_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                started_at TEXT,
                completed_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                wallet_address TEXT,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (run_id) REFERENCES runs (id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                wallet_address TEXT,
                created_at TEXT NOT NULL,
                classical_run_id TEXT,
                quantum_run_id TEXT,
                trace_json TEXT NOT NULL
            )
        """)
