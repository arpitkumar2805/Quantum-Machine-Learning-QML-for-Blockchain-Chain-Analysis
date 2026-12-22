"""Prediction trace and verification system.

Builds one complete, persisted, auditable record of a wallet risk
analysis: what data went in, what preprocessing/feature values were
derived, what the classical and quantum models actually computed, and a
final result whose explanation is built only from those computed fields
— never free-text generation. The timeline records only real backend
events with real timestamps; there is no simulated/fake progress.
"""
import logging
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import config
from ml.quantum_model import QuantumTrainingError
from services import blockchain_service, classical_service, explanation_service, quantum_service
from services.live_monitor_service import monitor_service
from services.feature_service import FEATURE_CATALOG, FEATURE_NAMES, apply_column_mapping
from storage import model_run_store, trace_store
from utils.errors import ApiError
from utils.logging import get_logger
from utils.logging import log_event as log_structured_event
from utils.request_context import get_request_id

logger = get_logger(__name__)

RISK_THRESHOLDS = {'low_below_percent': 20.0, 'medium_below_percent': 60.0}


class WalletNotFoundError(ApiError):
    status_code = 404


class WalletLookupUnavailableError(ApiError):
    status_code = 501


class TraceModelUnavailableError(ApiError):
    status_code = 409


def _new_trace_id():
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f"trace_{ts}_{uuid.uuid4().hex[:8]}"


def _risk_level(prob_fraud_pct):
    if prob_fraud_pct < RISK_THRESHOLDS['low_below_percent']:
        return 'LOW'
    if prob_fraud_pct < RISK_THRESHOLDS['medium_below_percent']:
        return 'MEDIUM'
    return 'HIGH'


def _build_explanation(classical_evidence, quantum_evidence, risk_level, prob_fraud_pct):
    """Deterministic, template-only explanation — every fact used here is
    read directly from the trace's own computed fields, nothing invented."""
    parts = [
        f"Random Forest classified this wallet as {classical_evidence['predicted_label']} "
        f"with a {prob_fraud_pct:.2f}% predicted fraud probability, yielding a {risk_level} risk level."
    ]
    local = classical_evidence['local_feature_contributions']
    if local.get('available'):
        top = local['contributions'][:3]
        top_desc = ", ".join(f"{c['feature']} (SHAP={c['shap_value']:.3f})" for c in top)
        parts.append(f"Top contributing features (local TreeSHAP): {top_desc}.")
    else:
        parts.append(f"Local feature-level explanation was not available: {local.get('reason')}")

    if quantum_evidence.get('available'):
        parts.append(
            f"The Quantum Kernel Experiment (supplementary, {quantum_evidence['simulator']}) "
            f"predicted {quantum_evidence['label']} with an uncalibrated decision score of "
            f"{quantum_evidence['decision_score']:.4f}."
        )
    else:
        parts.append(f"Quantum Kernel Experiment evidence was not available: {quantum_evidence.get('reason')}")

    return " ".join(parts)


def _resolve_raw_evidence(resolved_row):
    if resolved_row is None:
        return {
            'source': 'manually_provided_features',
            'note': (
                'No wallet address was resolved; all itemized per-wallet raw '
                'evidence fields are not applicable because features were '
                'supplied directly rather than looked up from chain/dataset activity.'
            ),
            'transaction_count': None,
            'total_incoming_flow': None,
            'total_outgoing_flow': None,
            'contract_interaction_count': None,
            'gas_fee_values': None,
            'transaction_hashes': [],
        }

    def _get(col):
        return float(resolved_row[col]) if col in resolved_row.index and pd.notna(resolved_row[col]) else None

    sent = _get('Sent tnx')
    received = _get('Received Tnx')
    contract_count = _get('Number of Created Contracts')

    return {
        'source': 'historical_dataset_lookup',
        'transaction_count': {
            'sent': int(sent) if sent is not None else None,
            'received': int(received) if received is not None else None,
            'total': int(sent + received) if sent is not None and received is not None else None,
        },
        'total_incoming_flow': _get('total ether received'),
        'total_outgoing_flow': _get('total Ether sent'),
        'contract_interaction_count': int(contract_count) if contract_count is not None else None,
        'contract_interaction_count_note': (
            None if contract_count is not None
            else "Not available: 'Number of Created Contracts' column not present in this dataset."
        ),
        'gas_fee_values': None,
        'gas_fee_note': (
            'Not available: the historical dataset carries no gas price/gas used columns.'
        ),
        'transaction_hashes': [],
        'transaction_hashes_note': (
            'Not available: DATA_SOURCE_MODE=historical has no per-transaction records '
            '(only pre-aggregated per-address statistics). Per-transaction hashes require '
            'DATA_SOURCE_MODE=live (not yet implemented).'
        ),
        'actual_transfers_note': (
            'Not available in itemized form; the aggregate incoming/outgoing flow above is '
            'the only transfer evidence the historical dataset provides for this address.'
        ),
    }


def _live_fallback_available(wallet_address):
    """True when Live Monitoring Mode is enabled, is watching this exact
    address, and has already scanned a real block window for it. Only a
    scanned window makes a live score possible at all; whether that window
    actually contains usable activity is decided by
    live_scoring_service's own guard, not here."""
    if not monitor_service.is_live_enabled():
        return False
    status = monitor_service.get_status()
    if wallet_address not in status['monitored_wallets']:
        return False
    if status.get('wallet_activity_window') is None:
        return False
    return monitor_service.get_wallet_activity(wallet_address) is not None


def analyze_wallet(wallet_address=None, raw_feature_values=None):
    if not wallet_address and raw_feature_values is None:
        raise ValueError("Provide either wallet_address or raw_feature_values.")

    trace_id = _new_trace_id()
    start = time.perf_counter()
    request_timestamp = datetime.now(timezone.utc).isoformat()
    timeline = []

    def log_event(name, detail=None):
        timeline.append({
            'event': name,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.perf_counter() - start, 6),
            'detail': detail,
        })

    log_event('trace_started')

    warnings = []
    resolved_row = None
    resolved_address = None

    if wallet_address:
        try:
            resolved_row = blockchain_service.find_wallet_row(wallet_address)
        except NotImplementedError as e:
            log_event('wallet_lookup_unavailable', {'reason': str(e)})
            raise WalletLookupUnavailableError(str(e))

        if resolved_row is not None:
            resolved_address = wallet_address
            mapped = apply_column_mapping(pd.DataFrame([resolved_row]))
            raw_feature_values = mapped[FEATURE_NAMES].astype(float).iloc[0].tolist()
            log_event('wallet_resolved', {'address': wallet_address})
        else:
            # Not in the historical dataset. If Live Monitoring Mode is
            # already watching this address and has scanned a real block
            # window for it, score it from that real observed activity
            # instead of failing. This delegates to live_scoring_service,
            # which owns the honesty-critical zero-activity refusal, the
            # ratio computation, and the lifetime-vs-short-window
            # disclaimers — none of that is reimplemented here.
            if _live_fallback_available(wallet_address):
                log_event('live_monitor_fallback_used', {
                    'address': wallet_address,
                    'source': 'live_monitor_window',
                    'reason': (
                        'Address is not in the active historical dataset but is currently '
                        'monitored with a scanned block window; scored from real observed '
                        'live activity instead.'
                    ),
                })
                # Imported lazily: live_scoring_service imports this module.
                from services import live_scoring_service
                live_trace = live_scoring_service.score_monitored_wallet(wallet_address)
                # Chronologically this event precedes the inner trace's own
                # timeline (its elapsed_seconds are relative to its own start).
                live_trace['timeline'] = timeline + live_trace['timeline']
                trace_store.save_trace(live_trace)
                return live_trace

            log_event('wallet_not_found', {'address': wallet_address})
            raise WalletNotFoundError(
                f"Wallet address '{wallet_address}' was not found in the active "
                f"{config.DATA_SOURCE_MODE} dataset. No feature values were invented. "
                "If this is a real Ethereum address, you can either supply its feature "
                "values directly, or add it to Live Monitoring Mode "
                "(POST /monitor/wallets) and wait for a scanned block window, then retry."
            )

    raw_evidence = _resolve_raw_evidence(resolved_row)
    log_event('raw_evidence_resolved')

    # --- Feature evidence ---
    # snapshot() reads model/scaler/pca/decision_threshold/run_id together
    # atomically — several separate subscript reads here could otherwise
    # observe a torn combination (e.g. a new model paired with an old
    # threshold) if a training run completes mid-request.
    classical_cache = classical_service.get_cache().snapshot()
    if not classical_cache.get('model'):
        raise TraceModelUnavailableError(
            "No classical model trained yet. Train it first (POST /train/classical)."
        )
    scaler = classical_cache['scaler']
    pca = classical_cache.get('pca')

    feature_values_dict = dict(zip(FEATURE_NAMES, raw_feature_values))
    input_df = pd.DataFrame([raw_feature_values], columns=FEATURE_NAMES)

    t0 = time.perf_counter()
    standardized = scaler.transform(input_df)[0]
    pca_values = pca.transform(standardized.reshape(1, -1))[0] if pca is not None else None
    preprocessing_duration = time.perf_counter() - t0

    standardized_dict = dict(zip(FEATURE_NAMES, [float(v) for v in standardized]))

    feature_warnings = []
    for name, z in standardized_dict.items():
        if abs(z) > 3:
            feature_warnings.append(
                f"Feature '{name}' standardized value {z:.2f} is a statistical outlier "
                "(|z| > 3) relative to the classical model's training distribution."
            )
    excluded = [f for f in FEATURE_CATALOG if not f['offline_available']]
    if excluded:
        feature_warnings.append(
            "Excluded from this model (not available from the historical dataset): "
            + ", ".join(f['name'] for f in excluded)
        )

    feature_definitions = [f for f in FEATURE_CATALOG if f['name'] in FEATURE_NAMES]

    log_event('feature_evidence_computed')

    # --- Classical evidence ---
    t0 = time.perf_counter()
    model = classical_cache['model']
    probs = model.predict_proba(standardized.reshape(1, -1))[0]
    # The decision threshold is tuned per training run (cross-validated to
    # weight catching real fraud over avoiding false alarms — see
    # ml.classical._select_hyperparameters_and_threshold) and persisted
    # alongside the model, rather than a naive fixed 0.5/argmax.
    decision_threshold = classical_cache.get('decision_threshold')
    if decision_threshold is None:
        decision_threshold = 0.5  # only for a model cached before this field existed
    predicted_class = int(probs[1] >= decision_threshold)
    classical_duration = time.perf_counter() - t0

    local_explanation = explanation_service.explain_local(
        model, FEATURE_NAMES, standardized, predicted_class
    )

    classical_evidence = {
        'model_run_id': classical_cache['run_id'],
        'raw_output_probabilities': {'legitimate': float(probs[0]), 'fraud': float(probs[1])},
        'predicted_class': predicted_class,
        'predicted_label': 'FRAUDULENT' if predicted_class == 1 else 'LEGITIMATE',
        'decision_threshold': decision_threshold,
        'decision_threshold_note': (
            f'Predicted FRAUDULENT when fraud probability >= {decision_threshold:.2%} — this '
            'threshold was chosen by cross-validation on the training data to weight catching '
            'real fraud over avoiding false alarms on legitimate wallets (not a naive 50%). '
            'See the model run\'s metrics for the exact method used.'
        ),
        'local_feature_contributions': local_explanation,
        'processing_duration_seconds': round(classical_duration, 6),
    }
    log_event('classical_inference_completed')

    # --- Quantum evidence ---
    quantum_cache = quantum_service.get_cache().snapshot()
    if quantum_cache.get('model'):
        try:
            quantum_evidence = dict(quantum_service.predict(raw_feature_values))
            quantum_evidence['available'] = True
            # The quantum model's preprocessing was captured once, at
            # quantum-training time, from whichever classical run was
            # cached then — it does not update if classical is retrained
            # afterward. Surface that explicitly rather than silently
            # presenting classical and quantum evidence as if they were
            # guaranteed to derive from the same preprocessing lineage.
            source_run = quantum_cache.get('source_classical_run_id')
            current_classical_run = classical_cache.get('run_id')
            if source_run and current_classical_run and source_run != current_classical_run:
                quantum_evidence['preprocessing_staleness_warning'] = (
                    f"This quantum model was trained using classical run '{source_run}', but "
                    f"the currently active classical model is '{current_classical_run}' "
                    "(retrained since). The classical evidence above reflects the current "
                    "model; this quantum evidence still reflects the older one's preprocessing. "
                    "Retrain the Quantum Kernel Experiment to bring it back in sync."
                )
            log_event('quantum_inference_completed')
        except QuantumTrainingError as e:
            quantum_evidence = {'available': False, 'reason': str(e)}
            log_event('quantum_inference_unavailable', {'reason': str(e)})
    else:
        quantum_evidence = {
            'available': False,
            'reason': 'No trained Quantum Kernel Experiment available yet.',
        }
        log_event('quantum_inference_skipped', {'reason': quantum_evidence['reason']})

    # --- Final result ---
    prob_fraud_pct = round(float(probs[1]) * 100, 2)
    risk_level = _risk_level(prob_fraud_pct)

    final_result = {
        'selected_model': 'classical_random_forest',
        'selected_model_note': (
            'The Quantum Kernel Experiment is exploratory and shown as supplementary '
            'comparative evidence; the wallet risk classification is based on the '
            'classical Random Forest baseline.'
        ),
        'predicted_label': classical_evidence['predicted_label'],
        'risk_level': risk_level,
        'risk_level_thresholds': RISK_THRESHOLDS,
        'score_labels': {
            'classical_fraud_probability': {
                'value_percent': prob_fraud_pct,
                'label': (
                    'Random Forest predicted probability (fraction of trees voting fraud) '
                    '— not independently calibrated.'
                ),
            },
            'quantum_decision_score': (
                {
                    'value': quantum_evidence['decision_score'],
                    'label': quantum_evidence['decision_score_note'],
                }
                if quantum_evidence.get('available') else None
            ),
        },
        'explanation': _build_explanation(classical_evidence, quantum_evidence, risk_level, prob_fraud_pct),
    }

    log_event('trace_finalized')

    classical_run_meta = model_run_store.get_metadata(classical_cache['run_id']) or {}

    trace = {
        'trace_id': trace_id,
        'wallet_address': resolved_address,
        'source_mode': config.DATA_SOURCE_MODE,
        'network': config.ETHEREUM_NETWORK,
        'block_window_info': None,
        'block_window_note': (
            'Not applicable: DATA_SOURCE_MODE=historical has no block/window concept. '
            'Will be populated once live monitoring is implemented.'
        ),
        'request_timestamp': request_timestamp,
        'model_run_ids': {
            'classical': classical_cache['run_id'],
            'quantum': quantum_cache.get('run_id'),
        },
        'dataset_sha256': classical_run_meta.get('dataset_sha256'),
        'processing_duration_seconds': round(time.perf_counter() - start, 6),
        'raw_evidence': raw_evidence,
        'feature_evidence': {
            'raw_feature_values': feature_values_dict,
            'feature_definitions': feature_definitions,
            'standardized_values': standardized_dict,
            'pca_values': [float(v) for v in pca_values] if pca_values is not None else None,
            'warnings': feature_warnings + warnings,
            'preprocessing_duration_seconds': round(preprocessing_duration, 6),
        },
        'quantum_evidence': quantum_evidence,
        'classical_evidence': classical_evidence,
        'final_result': final_result,
        'timeline': timeline,
    }

    trace_store.save_trace(trace)
    log_structured_event(
        logger, logging.INFO, 'trace_completed',
        trace_id=trace_id, request_id=get_request_id(), source_mode=config.DATA_SOURCE_MODE,
        duration_ms=round(trace['processing_duration_seconds'] * 1000, 2),
    )
    return trace


def get_trace(trace_id):
    return trace_store.get_trace(trace_id)


def list_traces(limit=50):
    return trace_store.list_traces(limit=limit)
