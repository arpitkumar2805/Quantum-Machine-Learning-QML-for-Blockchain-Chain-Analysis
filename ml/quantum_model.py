"""Quantum Kernel Experiment — Wallet Risk Classifier.

Runs on PennyLane's `default.qubit` device: a LOCAL CLASSICAL SIMULATOR of a
small quantum circuit. Nothing here runs on, or claims to run on, real
quantum hardware, and no quantum advantage is claimed anywhere — this is an
experimental quantum-kernel SVM benchmarked against the classical baseline,
using PennyLane's exact (shots=None, analytic) statevector simulation.

Methodology mirrors the classical pipeline's leakage-safe approach, but
reuses rather than re-fits preprocessing: quantum training loads a
completed classical run's ALREADY-FITTED scaler + PCA ("saved
preprocessing", fit on that run's training fold only) and its persisted
train/test split, so both pipelines are evaluated on identical folds. A
quantum-sized, CLASS-BALANCED (~50/50 fraud/legitimate, not proportional
to the real ~19-22% fraud prevalence) subsample is then drawn separately
from within the classical train indices and within the classical test
indices (never mixing the two), because quantum kernel matrix computation
is O(n^2) in circuit evaluations and a small sample needs both classes
well represented to train/evaluate meaningfully.

Because of that forced balance, the quantum test fold has a different
class prior than the classical test fold — so raw accuracy numbers
between the two are NOT a like-for-like comparison (a trivial "always
predict legitimate" classifier would already score ~78-81% on the
classical fold's real prior, but only ~50% on the quantum fold's forced
balance). Precision/recall/F1 are less prior-sensitive and are the fairer
numbers to compare; this caveat is also surfaced in the persisted metrics
as `class_balance_note`.

The circuit diagram recorded with every run is produced by qml.draw()
against the actual QNode that was executed for that run — never a
hand-written/fictional diagram.
"""
import os
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_auc_score, average_precision_score,
)

from config import config
from services.feature_service import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from storage import model_run_store
from utils.errors import ApiError
from utils.hashing import sha256_of_dataframe
from utils.thread_safe_cache import ThreadSafeCache

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

EXPERIMENT_TYPE = "Quantum Kernel Experiment"
MODEL_NAME = "Wallet Risk Classifier"
SIMULATOR_LABEL = "PennyLane Local Simulator"
N_QUBITS = 2  # supported quantum dimension: PCA reduces features to this many components

quantum_model_cache = ThreadSafeCache({
    'model': None,
    'metrics': None,
    'scaler': None,
    'pca': None,
    'training_reference_vectors': None,
    'training_reference_labels': None,
    'run_id': None,
    'source_classical_run_id': None,
})


class QuantumTrainingError(ApiError):
    status_code = 409


def _new_run_id():
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f"quantum_{ts}_{uuid.uuid4().hex[:8]}"


def _class_distribution(y):
    y = np.asarray(y)
    return {'normal': int((y == 0).sum()), 'fraud': int((y == 1).sum()), 'total': int(len(y))}


def build_device_and_circuit():
    """Build the actual PennyLane device + QNode used for every kernel
    evaluation. shots=None (the default.qubit default) means exact
    analytic simulation — no measurement sampling noise."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def kernel_circuit(x1, x2):
        qml.AngleEmbedding(x1, wires=range(N_QUBITS), rotation='Y')
        qml.adjoint(qml.AngleEmbedding)(x2, wires=range(N_QUBITS), rotation='Y')
        return qml.probs(wires=range(N_QUBITS))

    return dev, kernel_circuit


def quantum_kernel_matrix(kernel_circuit, X1, X2):
    """|<psi(x1)|psi(x2)>|^2 for every pair, read off as the probability of
    measuring the all-zero computational basis state after the embedding
    of x1 followed by the adjoint embedding of x2."""
    matrix = np.zeros((len(X1), len(X2)))
    for i in range(len(X1)):
        for j in range(len(X2)):
            probs = kernel_circuit(X1[i], X2[j])
            matrix[i, j] = probs[0]
    return matrix


def _class_balanced_subsample(X, y, n_target, rng):
    """Draws roughly equal counts of each class — NOT proportional to the
    real class ratio (that would be `stratified` sampling; this
    deliberately is not, see the module docstring for why)."""
    if len(X) <= n_target:
        return X, y
    idx_fraud = np.where(y == 1)[0]
    idx_norm = np.where(y == 0)[0]
    n_half = max(1, n_target // 2)
    sub_fraud = rng.choice(idx_fraud, min(n_half, len(idx_fraud)), replace=False)
    sub_norm = rng.choice(idx_norm, min(n_half, len(idx_norm)), replace=False)
    idx = np.concatenate([sub_fraud, sub_norm])
    rng.shuffle(idx)
    return X[idx], y[idx]


def _load_saved_preprocessing():
    """Load the most recently trained classical run's fitted scaler/PCA and
    its persisted train/test split. Quantum training does not fit its own
    preprocessing — it reuses this ("apply saved preprocessing"), so both
    pipelines are compared on identical, leakage-safe folds."""
    from ml.classical import get_classical_cache

    classical_cache = get_classical_cache()
    classical_run_id = classical_cache.get('run_id')
    if not classical_run_id:
        raise QuantumTrainingError(
            "No classical preprocessing available yet. Train the classical "
            "model first (POST /train/classical) — the Quantum Kernel "
            "Experiment reuses its fitted scaler/PCA rather than fitting "
            "its own, to keep both pipelines on identical folds."
        )

    preprocessing = model_run_store.load_artifact(classical_run_id, 'preprocessing.joblib')
    reference_data = model_run_store.load_artifact(classical_run_id, 'training_reference_data.joblib')
    if preprocessing is None or reference_data is None:
        raise QuantumTrainingError(
            f"Classical run '{classical_run_id}' is missing persisted preprocessing "
            "or training reference data; retrain the classical model."
        )
    return classical_run_id, preprocessing, reference_data


def train_quantum_model(sample_size=250, test_size=0.2, random_state=None,
                         run_id=None, stage_callback=None):
    """stage_callback(label: str), if given, is called at each real
    checkpoint below — used to report actual named stages for a
    background job (never a fabricated percentage)."""
    global quantum_model_cache

    def report(label):
        if stage_callback:
            stage_callback(label)

    random_state = config.RANDOM_SEED if random_state is None else random_state
    run_id = run_id or _new_run_id()
    model_run_store.prepare_run_dirs(run_id)
    model_run_store.append_log(
        run_id, f"[{datetime.now(timezone.utc).isoformat()}] {EXPERIMENT_TYPE} started (local simulator, no quantum hardware)"
    )

    report('loading_saved_preprocessing')
    classical_run_id, preprocessing, reference_data = _load_saved_preprocessing()
    scaler = preprocessing['scaler']
    pca = preprocessing['pca']

    X_train_scaled_full = reference_data['X_train_scaled']
    X_test_scaled_full = reference_data['X_test_scaled']
    y_train_full = reference_data['y_train']
    y_test_full = reference_data['y_test']

    rng = np.random.RandomState(random_state)
    n_train_target = int(round(sample_size * (1 - test_size)))
    n_test_target = sample_size - n_train_target

    X_train_scaled, y_train = _class_balanced_subsample(X_train_scaled_full, y_train_full, n_train_target, rng)
    X_test_scaled, y_test = _class_balanced_subsample(X_test_scaled_full, y_test_full, n_test_target, rng)

    # 3. Reduce features to the supported quantum dimension (N_QUBITS) using
    # the ALREADY-FITTED (train-fold-only) PCA — not refit here.
    X_train_reduced = pca.transform(X_train_scaled)
    X_test_reduced = pca.transform(X_test_scaled)

    # 4/5. Real PennyLane circuit + kernel matrix generation.
    report('building_quantum_circuit')
    dev, kernel_circuit = build_device_and_circuit()

    report('computing_training_kernel_matrix')
    t0 = time.perf_counter()
    K_train = quantum_kernel_matrix(kernel_circuit, X_train_reduced, X_train_reduced)
    kernel_train_duration = time.perf_counter() - t0

    report('computing_test_kernel_matrix')
    t0 = time.perf_counter()
    K_test = quantum_kernel_matrix(kernel_circuit, X_test_reduced, X_train_reduced)
    kernel_test_duration = time.perf_counter() - t0

    # 6. Train SVC(kernel="precomputed").
    report('training_qsvm')
    qsvm = SVC(kernel='precomputed', C=1.0, random_state=random_state)
    t0 = time.perf_counter()
    qsvm.fit(K_train, y_train)
    training_duration = time.perf_counter() - t0

    report('evaluating_test_fold')
    t0 = time.perf_counter()
    y_pred = qsvm.predict(K_test)
    decision_scores = qsvm.decision_function(K_test)
    inference_duration = time.perf_counter() - t0

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    classes_in_test = set(np.unique(y_test).tolist())
    if classes_in_test == {0, 1}:
        roc_auc = float(roc_auc_score(y_test, decision_scores))
        pr_auc = float(average_precision_score(y_test, decision_scores))
    else:
        roc_auc = None
        pr_auc = None

    # Circuit diagram generated from the ACTUAL executed QNode, decomposed
    # to the device's native gates (level='device') using real training
    # vectors as the drawing arguments — not a fictional/hand-written diagram.
    circuit_diagram = qml.draw(kernel_circuit, level='device')(
        X_train_reduced[0], X_train_reduced[min(1, len(X_train_reduced) - 1)]
    )

    classical_accuracy = None
    try:
        from ml.classical import get_classical_cache
        classical_metrics = get_classical_cache().get('metrics')
        if classical_metrics:
            classical_accuracy = classical_metrics.get('accuracy')
    except Exception:
        classical_accuracy = None

    # --- Plots ---
    report('generating_plots')
    import seaborn as sns
    sns.set_theme(style="dark")
    plt.rcParams.update({
        'figure.facecolor': '#0a0a0f', 'axes.facecolor': '#12121a',
        'text.color': '#f3f4f6', 'axes.labelcolor': '#f3f4f6',
        'xtick.color': '#9ca3af', 'ytick.color': '#9ca3af'
    })

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=ax,
                xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'],
                cbar_kws={'label': 'Count'})
    ax.set_title(f'{MODEL_NAME} — Quantum Kernel SVM Confusion Matrix (test fold)', fontsize=12, pad=12)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    fig.savefig(os.path.join(model_run_store.plots_dir(run_id), 'quantum_cm.png'),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close(fig)

    os.makedirs(GRAPHS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if classical_accuracy is not None:
        models = ['Classical (Random Forest)', 'Quantum Kernel SVM']
        accuracies = [classical_accuracy, round(acc * 100, 2)]
        colors = ['#3b82f6', '#7c3aed']
    else:
        models = ['Quantum Kernel SVM']
        accuracies = [round(acc * 100, 2)]
        colors = ['#7c3aed']
    bars = ax.bar(models, accuracies, color=colors, width=0.45, edgecolor='#4c1d95', linewidth=1.5)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 105)
    ax.set_title('Classical vs Quantum Kernel Experiment — Accuracy (test fold)', fontsize=12, pad=12)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 2, f'{yval:.1f}%', ha='center', va='bottom', fontweight='bold')
    if classical_accuracy is not None:
        ax.text(
            0.5, -0.16,
            'Not a like-for-like comparison: the quantum test fold is class-balanced (~50/50),\n'
            'the classical test fold reflects the real ~19-22% fraud prevalence.',
            transform=ax.transAxes, ha='center', va='top', fontsize=8.5, color='#9ca3af', style='italic',
        )
    fig.savefig(os.path.join(model_run_store.plots_dir(run_id), 'model_comparison.png'),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    fig.savefig(os.path.join(GRAPHS_DIR, 'model_comparison.png'),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close(fig)

    dataset_size = {
        'classical_train_pool': int(len(y_train_full)),
        'classical_test_pool': int(len(y_test_full)),
        'quantum_train_subsample': int(len(y_train)),
        'quantum_test_subsample': int(len(y_test)),
    }

    metrics = {
        'run_id': run_id,
        'experiment_type': EXPERIMENT_TYPE,
        'model_name': MODEL_NAME,
        'accuracy': round(acc * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1': round(f1 * 100, 2),
        'confusion_matrix': cm,
        'roc_auc': round(roc_auc, 4) if roc_auc is not None else None,
        'pr_auc': round(pr_auc, 4) if pr_auc is not None else None,
        'class_distribution': {
            'train': _class_distribution(y_train),
            'test': _class_distribution(y_test),
        },
        'training_duration_seconds': round(training_duration, 4),
        'kernel_train_matrix_duration_seconds': round(kernel_train_duration, 4),
        'kernel_test_matrix_duration_seconds': round(kernel_test_duration, 4),
        'inference_duration_seconds': round(inference_duration, 4),
        'dataset_size': dataset_size,
        'classical_accuracy_for_comparison': classical_accuracy,
        'class_balance_note': (
            'The quantum train/test subsample is class-balanced (~50/50 fraud/legitimate), '
            'not proportional to the real ~19-22% fraud prevalence the classical model\'s '
            'test fold uses — so classical_accuracy_for_comparison and this run\'s accuracy '
            'are evaluated against different class priors and are NOT a like-for-like '
            'comparison. Precision/recall/F1 are less prior-sensitive and are the fairer '
            'numbers to compare between the two models.'
        ),
        'circuit_diagram': circuit_diagram,
        'comparison_graph_url': '/static/graphs/model_comparison.png',
        'decision_score_note': (
            'decision_function output is an uncalibrated SVM margin distance, '
            'not a calibrated probability — no probability calibration (e.g. '
            'Platt scaling) has been fit for this model.'
        ),
    }

    metadata = {
        'run_id': run_id,
        'experiment_type': EXPERIMENT_TYPE,
        'model_name': MODEL_NAME,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'data_source_mode': config.DATA_SOURCE_MODE,
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'feature_names': FEATURE_NAMES,
        'random_seed': random_state,
        'source_classical_run_id': classical_run_id,
        'sample_size_requested': sample_size,
        'train_test_split': {
            'test_size': test_size,
            'random_state': random_state,
            'note': (
                'Class-balanced (~50/50, not proportional to the real class ratio) subsample '
                'drawn from the classical run\'s already-fitted train/test folds; never mixed '
                'across folds. See class_balance_note in metrics for the comparability caveat.'
            ),
            'train_rows': int(len(y_train)),
            'test_rows': int(len(y_test)),
        },
        'model_config': {
            'algorithm': 'SVC',
            'kernel': 'precomputed',
            'C': 1.0,
            'random_state': random_state,
        },
        'quantum_config': {
            'framework': 'PennyLane',
            'framework_version': qml.version(),
            'device': 'default.qubit',
            'simulator': SIMULATOR_LABEL,
            'qubit_count': N_QUBITS,
            'feature_encoding': (
                'AngleEmbedding (Y-rotation) per qubit for the first vector, '
                'adjoint AngleEmbedding for the second vector; kernel value = '
                'probability of measuring the all-zero computational basis state '
                'after both embeddings, i.e. |<psi(x1)|psi(x2)>|^2.'
            ),
            'shots': dev.shots.total_shots if getattr(dev, 'shots', None) else None,
            'shots_note': 'shots=None means exact analytic simulation (no sampling noise), not a shot-based measurement estimate.',
            'output_type': 'qml.probs over the computational basis (length-2^N_QUBITS probability vector)',
        },
        'notice': (
            'Executed entirely on PennyLane\'s default.qubit LOCAL SIMULATOR. '
            'No real quantum hardware was used. No quantum advantage is claimed — '
            'this is an experimental comparison against the classical baseline.'
        ),
    }

    report('persisting_artifacts')
    model_run_store.save_metadata(run_id, metadata)
    model_run_store.save_metrics(run_id, metrics)
    # Self-contained copy of the reused preprocessing, so quantum inference
    # doesn't have a fragile runtime dependency on the classical run's files.
    model_run_store.save_artifact(run_id, 'preprocessing.joblib', {'scaler': scaler, 'pca': pca})
    model_run_store.save_artifact(run_id, 'quantum_model.joblib', qsvm)
    model_run_store.save_artifact(run_id, 'training_reference_vectors.joblib', {
        'X_train_reduced': X_train_reduced, 'y_train': y_train,
    })
    model_run_store.append_log(
        run_id,
        f"[{datetime.now(timezone.utc).isoformat()}] {EXPERIMENT_TYPE} completed: accuracy={metrics['accuracy']}",
    )

    # Single atomic update: a concurrent reader must never see a torn
    # combination (e.g. a new model paired with the old reference vectors).
    quantum_model_cache.update({
        'model': qsvm,
        'metrics': metrics,
        'scaler': scaler,
        'pca': pca,
        'training_reference_vectors': X_train_reduced,
        'training_reference_labels': y_train,
        'run_id': run_id,
        'source_classical_run_id': classical_run_id,
    })

    return metrics


def get_quantum_cache():
    return quantum_model_cache


def predict_single(raw_feature_values):
    """Inference for one wallet feature vector (already validated/ordered
    to match FEATURE_NAMES).

    1. Apply the saved preprocessing (this run's fitted scaler + PCA).
    2. Compute kernel values against the persisted training reference
       vectors using the same real PennyLane circuit used at training time.
    3. Run the trained QSVM.
    4. Return predicted label, decision score, kernel evidence, timing.
    """
    cache = quantum_model_cache
    model = cache.get('model')
    scaler = cache.get('scaler')
    pca = cache.get('pca')
    reference_vectors = cache.get('training_reference_vectors')
    reference_labels = cache.get('training_reference_labels')

    if model is None or scaler is None or pca is None or reference_vectors is None:
        raise QuantumTrainingError(
            "No trained Quantum Kernel Experiment available yet. "
            "Train it first (POST /train/quantum)."
        )

    raw_df = pd.DataFrame([raw_feature_values], columns=FEATURE_NAMES)

    t0 = time.perf_counter()
    scaled = scaler.transform(raw_df)
    reduced = pca.transform(scaled)[0]

    dev, kernel_circuit = build_device_and_circuit()
    probs_per_reference = [kernel_circuit(reduced, ref) for ref in reference_vectors]
    kernel_row = np.array([p[0] for p in probs_per_reference]).reshape(1, -1)
    kernel_duration = time.perf_counter() - t0

    t0 = time.perf_counter()
    predicted_label = int(model.predict(kernel_row)[0])
    decision_score = float(model.decision_function(kernel_row)[0])
    inference_duration = time.perf_counter() - t0

    top_k = min(5, kernel_row.shape[1])
    top_indices = np.argsort(kernel_row[0])[::-1][:top_k]
    kernel_evidence = [
        {
            'reference_index': int(i),
            'reference_label': int(reference_labels[i]),
            'kernel_value': float(kernel_row[0][i]),
            'probability_output': [float(p) for p in probs_per_reference[i]],
        }
        for i in top_indices
    ]

    # Real diagram for one of the circuits actually executed above (the
    # wallet's reduced vector against its top quantum-kernel match).
    top_reference_vector = reference_vectors[int(top_indices[0])]
    circuit_diagram = qml.draw(kernel_circuit, level='device')(reduced, top_reference_vector)

    return {
        'experiment_type': EXPERIMENT_TYPE,
        'model_name': MODEL_NAME,
        'simulator': SIMULATOR_LABEL,
        'predicted_label': predicted_label,
        'label': 'FRAUDULENT' if predicted_label == 1 else 'LEGITIMATE',
        'decision_score': round(decision_score, 6),
        'decision_score_note': (
            'Uncalibrated SVM margin distance, not a calibrated confidence/probability.'
        ),
        'kernel_evidence': kernel_evidence,
        'circuit_diagram': circuit_diagram,
        'qubit_mapping': (
            'PCA component 1 -> qubit 0 (RY rotation), PCA component 2 -> qubit 1 (RY rotation)'
        ),
        'device': {
            'framework': 'PennyLane',
            'framework_version': qml.version(),
            'name': 'default.qubit',
            'qubit_count': N_QUBITS,
            'shots': dev.shots.total_shots if getattr(dev, 'shots', None) else None,
            'simulator_status': 'LOCAL SIMULATOR — no quantum hardware used.',
        },
        'output_type': 'qml.probs over the computational basis (length-4 probability vector for 2 qubits)',
        'timing': {
            'kernel_computation_seconds': round(kernel_duration, 6),
            'inference_seconds': round(inference_duration, 6),
        },
        'run_id': cache.get('run_id'),
    }
