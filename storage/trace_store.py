"""Persistence for wallet-analysis prediction traces (Phase 6).

Each trace is a full, self-contained JSON record of everything that went
into one wallet risk analysis — stored verbatim so a trace can be
retrieved later for verification. A few columns are pulled out for
indexed lookup; the full trace is the source of truth.
"""
import json

from storage.db import get_connection


def init_trace_table():
    with get_connection() as conn:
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


def save_trace(trace):
    init_trace_table()
    with get_connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO traces
               (trace_id, wallet_address, created_at, classical_run_id, quantum_run_id, trace_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                trace['trace_id'],
                trace.get('wallet_address'),
                trace['request_timestamp'],
                trace.get('model_run_ids', {}).get('classical'),
                trace.get('model_run_ids', {}).get('quantum'),
                json.dumps(trace, default=str),
            ),
        )


def get_trace(trace_id):
    init_trace_table()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT trace_json FROM traces WHERE trace_id = ?", (trace_id,)
        ).fetchone()
        return json.loads(row['trace_json']) if row else None


def list_traces(limit=50):
    init_trace_table()
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT trace_id, wallet_address, created_at, classical_run_id, quantum_run_id
               FROM traces ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
