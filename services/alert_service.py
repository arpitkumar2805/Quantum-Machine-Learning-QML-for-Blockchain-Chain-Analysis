"""Alert management.

No alerts are generated yet: real alerts require a real detection source
(the live Ethereum monitor from Phase 7, or a batch prediction run flagged
as fraudulent). This service only exposes create/list/acknowledge against
the durable alert store so later phases have somewhere real to write to —
it never synthesizes an alert on its own.
"""
from storage import alert_store

VALID_SEVERITIES = ('info', 'warning', 'critical')


def raise_alert(severity, message, run_id=None, wallet_address=None):
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"severity must be one of {VALID_SEVERITIES}, got {severity!r}")
    return alert_store.create_alert(
        severity=severity, message=message, run_id=run_id, wallet_address=wallet_address
    )


def get_alert(alert_id):
    return alert_store.get_alert(alert_id)


def list_alerts(acknowledged=None, limit=100):
    return alert_store.list_alerts(acknowledged=acknowledged, limit=limit)


def acknowledge_alert(alert_id):
    alert_store.acknowledge_alert(alert_id)
