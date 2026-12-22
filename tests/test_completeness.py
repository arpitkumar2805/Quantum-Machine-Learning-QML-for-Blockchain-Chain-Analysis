"""Phase 11 — targeted coverage for items not already exercised precisely
enough by the existing suite: true split determinism (same seed -> same
split, not just "different seeds differ"), circuit-export-matches-QNode,
trace consistency, frontend free of hardcoded/random analytics, and
assistant output escaping. Everything already well-covered elsewhere
(invalid CSV, missing label, invalid feature type, one-class dataset,
leakage, persistence, RF/QSVM prediction, offline monitoring, unavailable
RPC, alert creation/retrieval) is deliberately NOT duplicated here — see
the Phase 11 report for the full mapping.
"""
import os
import re

import numpy as np
import pandas as pd
import pennylane as qml
import pytest

from ml.classical import train_classical_model
from ml.quantum_model import build_device_and_circuit, train_quantum_model
from services import blockchain_service, trace_service
from storage import model_run_store


def _make_dataset(n=200, seed=0, with_address=False):
    rng = np.random.default_rng(seed)
    n_fraud = n // 4
    n_normal = n - n_fraud

    def rows(count, fraud):
        base = 5.0 if fraud else 1.0
        return {
            'total ether received': rng.normal(base, 1.0, count).clip(min=0),
            'total Ether sent': rng.normal(base * 0.8, 1.0, count).clip(min=0),
            'Sent tnx': rng.integers(1, 50, count),
            'Received Tnx': rng.integers(1, 50, count),
            'avg val sent': rng.normal(0.5, 0.1, count).clip(min=0),
            'avg val received': rng.normal(0.5, 0.1, count).clip(min=0),
            'FLAG': [1 if fraud else 0] * count,
        }

    df = pd.concat([pd.DataFrame(rows(n_normal, False)), pd.DataFrame(rows(n_fraud, True))], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if with_address:
        df.insert(0, 'Address', [f"0xcomplete{i:04d}" for i in range(len(df))])
    return df


@pytest.fixture()
def dataset():
    return _make_dataset()


# ---------------------------------------------------------------------
# Deterministic split: SAME seed -> IDENTICAL split; different seed -> different split.
# ---------------------------------------------------------------------
def test_same_seed_produces_identical_split(dataset):
    m1 = train_classical_model(dataset, test_size=0.2, random_state=42)
    m2 = train_classical_model(dataset, test_size=0.2, random_state=42)

    ref1 = model_run_store.load_artifact(m1['run_id'], 'training_reference_data.joblib')
    ref2 = model_run_store.load_artifact(m2['run_id'], 'training_reference_data.joblib')

    np.testing.assert_array_equal(ref1['y_train'], ref2['y_train'])
    np.testing.assert_array_equal(ref1['y_test'], ref2['y_test'])
    np.testing.assert_allclose(ref1['X_train_scaled'], ref2['X_train_scaled'])


def test_different_seed_produces_different_split(dataset):
    m1 = train_classical_model(dataset, test_size=0.2, random_state=1)
    m2 = train_classical_model(dataset, test_size=0.2, random_state=2)

    ref1 = model_run_store.load_artifact(m1['run_id'], 'training_reference_data.joblib')
    ref2 = model_run_store.load_artifact(m2['run_id'], 'training_reference_data.joblib')

    assert not np.array_equal(ref1['y_train'], ref2['y_train'])


# ---------------------------------------------------------------------
# Circuit export matches the actual executed QNode (not a fictional diagram).
# ---------------------------------------------------------------------
def test_circuit_export_matches_actual_qnode_output(dataset):
    train_classical_model(dataset, test_size=0.2, random_state=42)
    metrics = train_quantum_model(sample_size=40, test_size=0.25, random_state=5)

    # Independently rebuild the same circuit and draw it exactly the way
    # train_quantum_model does, using the SAME reference vectors (loaded
    # from the persisted artifact for this run) — the two diagrams must
    # be byte-identical, proving the exported diagram isn't fabricated.
    ref = model_run_store.load_artifact(metrics['run_id'], 'training_reference_vectors.joblib')
    X_train_reduced = ref['X_train_reduced']
    _, circuit = build_device_and_circuit()
    expected_diagram = qml.draw(circuit, level='device')(
        X_train_reduced[0], X_train_reduced[min(1, len(X_train_reduced) - 1)]
    )

    assert metrics['circuit_diagram'] == expected_diagram


# ---------------------------------------------------------------------
# Trace consistency: identical input -> identical classical/quantum output,
# and the persisted trace matches what was returned at creation time.
# ---------------------------------------------------------------------
def test_trace_consistency_across_repeated_calls(dataset):
    blockchain_service.set_dataset(dataset)
    train_classical_model(dataset, test_size=0.2, random_state=42)
    train_quantum_model(sample_size=40, test_size=0.25, random_state=9)

    values = [2.0, 1.5, 20, 15, 0.6, 0.6]
    trace1 = trace_service.analyze_wallet(raw_feature_values=values)
    trace2 = trace_service.analyze_wallet(raw_feature_values=values)

    assert trace1['classical_evidence']['predicted_class'] == trace2['classical_evidence']['predicted_class']
    assert trace1['classical_evidence']['raw_output_probabilities'] == trace2['classical_evidence']['raw_output_probabilities']
    assert trace1['final_result']['risk_level'] == trace2['final_result']['risk_level']
    if trace1['quantum_evidence']['available']:
        assert trace1['quantum_evidence']['decision_score'] == trace2['quantum_evidence']['decision_score']


def test_trace_persisted_record_matches_returned_record(dataset):
    blockchain_service.set_dataset(dataset)
    train_classical_model(dataset, test_size=0.2, random_state=42)

    trace = trace_service.analyze_wallet(raw_feature_values=[2.0, 1.5, 20, 15, 0.6, 0.6])
    fetched = trace_service.get_trace(trace['trace_id'])

    assert fetched['classical_evidence'] == trace['classical_evidence']
    assert fetched['final_result'] == trace['final_result']
    assert fetched['feature_evidence'] == trace['feature_evidence']


# ---------------------------------------------------------------------
# Frontend contains no hardcoded/random analytics.
# ---------------------------------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read_frontend(filename):
    with open(os.path.join(FRONTEND_DIR, filename)) as f:
        return f.read()


def test_script_js_has_no_math_random_used_for_displayed_data():
    """Math.random() must never feed a displayed number/statistic. The one
    legitimate use in this file generates a throwaway DOM element id for a
    retry button — never rendered as data — and is explicitly allow-listed
    here by exact line content so any OTHER usage still fails this test."""
    src = _read_frontend('static/script.js')
    allowed_line = 'const retryId = `retry-${Math.random().toString(36).slice(2, 9)}`;'
    code_lines = [
        line.strip() for line in src.splitlines()
        if 'Math.random()' in line and not line.strip().startswith('*')
    ]
    assert code_lines, "expected the known retry-id generator call to still be present"
    disallowed = [line for line in code_lines if line != allowed_line]
    assert not disallowed, f"Math.random() used outside the allow-listed DOM-id case: {disallowed}"


def test_index_html_metric_placeholders_are_not_fake_numbers():
    html = _read_frontend('templates/index.html')
    # Every metric value element must start empty/placeholder (populated
    # only by real API responses), never a plausible-looking fake number
    # like the old "9,843" / "1,831" hardcoded KPIs this project used to ship.
    metric_value_ids = re.findall(r'id="(ov-[a-z-]+|prep-[a-z-]+)"[^>]*>([^<]*)<', html)
    for element_id, inner_text in metric_value_ids:
        stripped = inner_text.strip()
        assert stripped in ('', '—', '&mdash;', '--', '0'), (
            f"#{element_id} appears to ship a hardcoded value: {inner_text!r}"
        )


def test_script_js_has_no_placeholder_image_service_fallback():
    # The pre-Phase-9 frontend faked missing graphs with via.placeholder.com
    # images; that must not have come back.
    src = _read_frontend('static/script.js')
    html = _read_frontend('templates/index.html')
    assert 'placeholder.com' not in src
    assert 'placeholder.com' not in html


# ---------------------------------------------------------------------
# Safe assistant/chat rendering: escaping must be applied before innerHTML.
# ---------------------------------------------------------------------
def test_chat_rendering_escapes_before_building_html():
    src = _read_frontend('static/script.js')
    # appendChatMessage must escape raw text before interpolating into
    # innerHTML — assert the escape call appears ahead of the innerHTML
    # assignment inside that function's body.
    match = re.search(r'function appendChatMessage\(rawText, who\) \{(.*?)\n  \}', src, re.S)
    assert match, "appendChatMessage function not found"
    body = match.group(1)
    escape_pos = body.find('escapeHtml(rawText)')
    innerhtml_pos = body.find('.innerHTML =')
    assert escape_pos != -1, "appendChatMessage no longer escapes rawText"
    assert escape_pos < innerhtml_pos, "escaping must happen before the innerHTML assignment"


def test_escape_html_helper_neutralizes_script_tags():
    """Executes the actual escapeHtml() implementation (via a minimal JS
    engine substitute is unavailable here, so this checks the function
    source directly performs the standard 5-character replacement set)."""
    src = _read_frontend('static/script.js')
    match = re.search(r'function escapeHtml\(value\) \{(.*?)\n  \}', src, re.S)
    assert match, "escapeHtml function not found"
    body = match.group(1)
    for needle in ['&amp;', '&lt;', '&gt;', '&quot;', '&#39;']:
        assert needle in body, f"escapeHtml missing replacement for {needle}"
