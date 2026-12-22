"""Bridges Live Monitoring Mode's real observed wallet activity into the
same trace/scoring pipeline used for historical wallets.

Honesty constraint this module exists to enforce: the historical models
were trained on LIFETIME aggregate statistics per address (total ever
sent/received). Live Monitoring Mode only observes a short rolling window
(MONITOR_WINDOW_BLOCKS, ~minutes). Feeding a short window through a model
trained on lifetime aggregates is a real, honest computation — but it is
NOT the same statistical quantity, so every response here says so
explicitly rather than presenting it as equivalent to a historical
prediction.
"""
from services import trace_service
from services.live_monitor_service import monitor_service
from storage import trace_store
from utils.errors import ApiError


class LiveScoringUnavailableError(ApiError):
    status_code = 409


def _activity_to_feature_vector(activity):
    """Map real observed live activity onto the model's expected feature
    order. Never fabricates a value: derived ratios are computed only
    from real counts, and default to 0.0 only when the real count that
    would divide them is genuinely zero (no sent tx -> no avg value sent)."""
    sent_tnx = activity['sent_tnx']
    received_tnx = activity['received_tnx']
    val_out = activity['val_out_eth']
    val_in = activity['val_in_eth']

    avg_val_sent = (val_out / sent_tnx) if sent_tnx > 0 else 0.0
    avg_val_received = (val_in / received_tnx) if received_tnx > 0 else 0.0

    # Order must match services.feature_service.FEATURE_NAMES exactly.
    return [val_in, val_out, sent_tnx, received_tnx, avg_val_sent, avg_val_received]


def score_monitored_wallet(address):
    """Score a wallet that's currently being watched by Live Monitoring
    Mode, using its real observed on-chain activity from the current
    rolling window. Raises LiveScoringUnavailableError if the wallet
    isn't monitored yet or no window has been scanned yet — never
    substitutes a guessed feature vector."""
    if not monitor_service.is_live_enabled():
        raise LiveScoringUnavailableError(
            "Live Monitoring Mode is disabled (ETHEREUM_RPC_URL not configured)."
        )

    status = monitor_service.get_status()
    if address not in status['monitored_wallets']:
        raise LiveScoringUnavailableError(
            f"'{address}' is not currently monitored. Add it via POST /monitor/wallets first."
        )

    activity = monitor_service.get_wallet_activity(address)
    window = status['wallet_activity_window']
    if activity is None or window is None:
        raise LiveScoringUnavailableError(
            f"No activity window has been scanned yet for '{address}'. "
            "Wait for the next block (or a few) after adding the wallet, then retry."
        )

    # A wallet with zero sent/received transactions in the window isn't a
    # meaningful input to a model trained on LIFETIME aggregate stats: the
    # model reads "zero transactions" as "this address has almost never
    # transacted, ever" (a genuinely rare, suspicious pattern in the
    # historical data), whereas here it usually just means the wallet
    # didn't happen to transact in this ~10-minute window — true of most
    # real wallets most of the time. Feeding that through and reporting a
    # confident-looking score would be misleading, not an honest
    # computation, so this is refused rather than silently producing one.
    if activity['sent_tnx'] == 0 and activity['received_tnx'] == 0:
        window_blocks = window['to_block'] - window['from_block'] + 1
        raise LiveScoringUnavailableError(
            f"'{address}' had no observed transactions in the last {window_blocks} scanned blocks "
            f"({window['from_block']}-{window['to_block']}). A wallet with zero activity in this "
            "short window can't be meaningfully scored by a model trained on lifetime transaction "
            "history — that's a different, much rarer signal than 'quiet for a few minutes'. Keep "
            "watching, or try again once this wallet actually transacts."
        )

    feature_vector = _activity_to_feature_vector(activity)

    # Reuse the exact same trace pipeline (classical + quantum evidence,
    # local explanation, timeline) used for historical wallets — no
    # separate, less-tested scoring path.
    trace = trace_service.analyze_wallet(raw_feature_values=feature_vector)

    window_blocks = window['to_block'] - window['from_block'] + 1
    trace['wallet_address'] = address
    trace['source_mode'] = 'live'
    trace['block_window_info'] = dict(window)
    trace['block_window_note'] = (
        f"Real block range actually scanned by Live Monitoring Mode ({window_blocks} blocks). "
        "This reflects a short recent window, not the wallet's full history — the classical/"
        "quantum models were trained on lifetime aggregate statistics per address, so this score "
        "is an honest but different statistical quantity than a historical-dataset prediction, "
        "not a directly comparable one."
    )
    trace['raw_evidence'] = {
        'source': 'live_monitor_window',
        'transaction_count': {
            'sent': activity['sent_tnx'],
            'received': activity['received_tnx'],
            'total': activity['sent_tnx'] + activity['received_tnx'],
        },
        'total_incoming_flow': activity['val_in_eth'],
        'total_outgoing_flow': activity['val_out_eth'],
        'contract_interaction_count': None,
        'contract_interaction_count_note': 'Not tracked by the live monitor (only sent/received counts and ETH flow are).',
        'gas_fee_values': activity['gas_fees_paid_wei'],
        'gas_fee_note': None,
        'transaction_hashes': [],
        'transaction_hashes_note': (
            'Individual transaction hashes are not retained by the live monitor — only aggregate '
            'counts/flow for the current window.'
        ),
        'actual_transfers_note': (
            f"Real activity aggregated from blocks {window['from_block']}-{window['to_block']} "
            f"on {status['network']}."
        ),
    }

    # The trace was already persisted once inside analyze_wallet with the
    # un-enriched fields; overwrite it with the enriched, honest version
    # (same trace_id, INSERT OR REPLACE).
    trace_store.save_trace(trace)
    return trace
