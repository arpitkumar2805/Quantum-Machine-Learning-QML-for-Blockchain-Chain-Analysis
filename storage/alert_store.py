"""Persistence for alerts.

Nothing populates this table yet: alerts can only be created by real
detections, and there is no live monitoring source until Phase 7. The
store exists now so the alert service has a real backing store to write
to once that source exists, rather than being bolted on later.
"""
from storage.db import get_connection


def create_alert(severity, message, run_id=None, wallet_address=None):
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO alerts (run_id, wallet_address, severity, message)
               VALUES (?, ?, ?, ?)""",
            (run_id, wallet_address, severity, message),
        )
        return cur.lastrowid


def get_alert(alert_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return dict(row) if row else None


def list_alerts(acknowledged=None, limit=100):
    with get_connection() as conn:
        if acknowledged is None:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM alerts WHERE acknowledged = ? ORDER BY id DESC LIMIT ?",
                (1 if acknowledged else 0, limit),
            ).fetchall()
        return [dict(r) for r in rows]


def acknowledge_alert(alert_id):
    with get_connection() as conn:
        conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
