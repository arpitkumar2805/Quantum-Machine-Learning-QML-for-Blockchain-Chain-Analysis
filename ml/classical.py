"""Classical baseline: Random Forest, trained with a leakage-safe pipeline.

Methodology (this is the part that changed from the original implementation):
    1. Split train/test BEFORE any scaling/dimensionality reduction.
    2. Fit StandardScaler on the training fold only.
    3. Fit PCA on the training fold only (used for the PCA scatter plot and
       persisted for reproducibility — the model itself trains on the
       scaled features, not the PCA projection).
    4. Transform the test fold using the fitted scaler/PCA — never refit
       on test data.

Every run is persisted under storage.model_run_store's runs/<run_id>/
layout: metadata (dataset hash, feature schema version, split info, model
config, timestamps), metrics, the fitted scaler/PCA, the fitted model, a
reference copy of the train/test split, plots, and a log file.
"""
import os
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, roc_auc_score, average_precision_score, precision_recall_curve,
    make_scorer,
)

from config import config
from services.dataset_validation_service import validate_dataset
from services.feature_service import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from storage import model_run_store
from utils.hashing import sha256_of_dataframe
from utils.thread_safe_cache import ThreadSafeCache

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

# Recall is weighted 1.5x as important as precision when tuning
# hyperparameters and the decision threshold below — an explicit, named
# choice (not a hidden default) reflecting that missing real fraud is
# treated as costlier than an extra false alarm on a legitimate wallet,
# but not so aggressively that safe/low-risk wallets routinely get
# flagged HIGH (an earlier, stronger setting of 2.0 did exactly that —
# dialed back after real-world testing showed it was too aggressive).
RECALL_WEIGHT_BETA = 1.5
_f2_scorer = make_scorer(fbeta_score, beta=RECALL_WEIGHT_BETA, zero_division=0)

# Small, deliberately bounded grid: enough to fix the untuned defaults
# (no depth limit, no class-imbalance handling) without turning every
# training run into a long-running search.
HYPERPARAM_GRID = {
    'max_depth': [8, 16, None],
    'min_samples_leaf': [1, 4],
    'class_weight': ['balanced', 'balanced_subsample'],
}

# Used only when the training fold is too small to cross-validate honestly
# (see _select_hyperparameters_and_threshold) — still recall-aware, just
# not empirically tuned for this specific run.
FALLBACK_HYPERPARAMS = {'max_depth': 12, 'min_samples_leaf': 2, 'class_weight': 'balanced'}
FALLBACK_DECISION_THRESHOLD = 0.35

classical_model_cache = ThreadSafeCache({
    'model': None,
    'metrics': None,
    'scaler': None,
    'pca': None,
    'feature_names': None,
    'run_id': None,
    'decision_threshold': None,
})


def _f2_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    beta_sq = RECALL_WEIGHT_BETA ** 2
    return (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)


def _select_hyperparameters_and_threshold(X_train_scaled, y_train, n_estimators, random_state):
    """Cross-validate hyperparameters and a decision threshold on the
    TRAINING fold only (the test fold is never touched here), scoring by
    F2 (recall weighted 2x precision) per the configured preference.

    Falls back to fixed, still recall-aware defaults if the training fold
    is too small for a fold count >= 2 per class — this is an honesty
    guard, not a tuning shortcut: a "cross-validated" score computed from
    1-2 samples per fold would not be a real estimate."""
    y_train = np.asarray(y_train)
    minority_count = int(min((y_train == 0).sum(), (y_train == 1).sum()))
    cv_folds = min(3, minority_count) if minority_count >= 2 else 0

    if cv_folds < 2:
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, **FALLBACK_HYPERPARAMS
        )
        model.fit(X_train_scaled, y_train)
        return {
            'model': model,
            'hyperparameters': dict(FALLBACK_HYPERPARAMS),
            'decision_threshold': FALLBACK_DECISION_THRESHOLD,
            'threshold_method': (
                "Training fold too small to cross-validate a threshold honestly; used a "
                f"fixed, reduced threshold ({FALLBACK_DECISION_THRESHOLD}) biased toward "
                "catching more fraud rather than an untuned 0.5 default."
            ),
            'cv_f2_score': None,
        }

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        RandomForestClassifier(n_estimators=n_estimators, random_state=random_state),
        param_grid=HYPERPARAM_GRID, scoring=_f2_scorer, cv=cv, refit=True, n_jobs=-1,
    )
    grid.fit(X_train_scaled, y_train)
    model = grid.best_estimator_
    cv_f2_mean = float(grid.best_score_)
    cv_f2_std = float(grid.cv_results_['std_test_score'][grid.best_index_])

    # Pick the decision threshold from cross-validated OUT-OF-FOLD
    # probabilities on the training fold — never from the test fold, and
    # never from the final model's own (in-sample, optimistic) training
    # predictions.
    oof_proba = cross_val_predict(
        model, X_train_scaled, y_train, cv=cv, method='predict_proba', n_jobs=-1
    )[:, 1]
    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_train, oof_proba)
    f2_scores = [_f2_score(prec_arr[i], rec_arr[i]) for i in range(len(thresh_arr))]
    best_idx = int(np.argmax(f2_scores)) if f2_scores else None
    decision_threshold = float(thresh_arr[best_idx]) if best_idx is not None else FALLBACK_DECISION_THRESHOLD

    return {
        'model': model,
        'hyperparameters': dict(grid.best_params_),
        'decision_threshold': decision_threshold,
        'threshold_method': (
            f"Threshold chosen to maximize F{RECALL_WEIGHT_BETA:.0f} (recall weighted "
            f"{RECALL_WEIGHT_BETA:.0f}x precision) on {cv_folds}-fold cross-validated "
            "out-of-fold probabilities from the training fold only."
        ),
        'cv_f2_score': {'mean': round(cv_f2_mean, 4), 'std': round(cv_f2_std, 4), 'folds': cv_folds},
    }


def _new_run_id():
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f"classical_{ts}_{uuid.uuid4().hex[:8]}"


def _class_distribution(y):
    y = np.asarray(y)
    return {'normal': int((y == 0).sum()), 'fraud': int((y == 1).sum()), 'total': int(len(y))}


def _save_fig(fig, run_id, filename, also_static_as=None):
    fig.savefig(os.path.join(model_run_store.plots_dir(run_id), filename),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    if also_static_as:
        os.makedirs(GRAPHS_DIR, exist_ok=True)
        fig.savefig(os.path.join(GRAPHS_DIR, also_static_as),
                    dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close(fig)


def train_classical_model(df, test_size=0.2, random_state=None, n_estimators=100,
                           run_id=None, stage_callback=None):
    """stage_callback(label: str), if given, is called at each real
    checkpoint below — used to report actual named stages for a
    background job (never a fabricated percentage)."""
    global classical_model_cache

    def report(label):
        if stage_callback:
            stage_callback(label)

    random_state = config.RANDOM_SEED if random_state is None else random_state
    run_id = run_id or _new_run_id()
    model_run_store.prepare_run_dirs(run_id)
    model_run_store.append_log(run_id, f"[{datetime.now(timezone.utc).isoformat()}] classical training run started")

    report('loading_and_validating_dataset')
    dataset_sha256 = sha256_of_dataframe(df)
    rows_before = len(df)

    # Row-level cleaning (dropping incomplete/duplicate rows), same as the
    # rest of the pipeline — this is not a per-column zero-fallback.
    df_clean = df.dropna().drop_duplicates()

    flag_col, df_mapped = validate_dataset(df_clean)

    X_raw = df_mapped[FEATURE_NAMES].apply(lambda col: col.astype(float))
    y = df_mapped[flag_col].astype(int).values

    report('splitting_train_test')
    # 1. Split BEFORE any scaling/PCA fitting.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=random_state, stratify=y
    )

    report('fitting_scaler_and_pca')
    # 2. Fit StandardScaler on training data only.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # 3. Fit PCA on training data only (for visualization/persistence).
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    pca_variance_ratio = float(pca.explained_variance_ratio_.sum() * 100)

    # Train — hyperparameters and the decision threshold are both chosen by
    # cross-validation on the training fold only (see the function's
    # docstring); the test fold below is used exactly once, purely to
    # report final metrics, never to pick anything.
    report('tuning_hyperparameters')
    t0 = time.perf_counter()
    selection = _select_hyperparameters_and_threshold(
        X_train_scaled, y_train, n_estimators=n_estimators, random_state=random_state
    )
    training_duration = time.perf_counter() - t0
    rf = selection['model']
    decision_threshold = selection['decision_threshold']

    # Inference on held-out test fold only, using the threshold selected
    # above — never the library's naive default 0.5/argmax.
    report('evaluating_test_fold')
    t0 = time.perf_counter()
    y_proba = rf.predict_proba(X_test_scaled)
    y_pred = (y_proba[:, 1] >= decision_threshold).astype(int)
    inference_duration = time.perf_counter() - t0

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    classes_in_test = set(np.unique(y_test).tolist())
    if classes_in_test == {0, 1}:
        roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
        pr_auc = float(average_precision_score(y_test, y_proba[:, 1]))
    else:
        roc_auc = None
        pr_auc = None

    # --- Plots ---
    report('generating_plots')
    sns.set_theme(style="dark")
    plt.rcParams.update({
        'figure.facecolor': '#0a0a0f', 'axes.facecolor': '#12121a',
        'text.color': '#f3f4f6', 'axes.labelcolor': '#f3f4f6',
        'xtick.color': '#9ca3af', 'ytick.color': '#9ca3af'
    })

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'],
                cbar_kws={'label': 'Count'})
    ax.set_title('Random Forest Confusion Matrix (test fold)', fontsize=13, pad=12)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    _save_fig(fig, run_id, 'classical_cm.png', also_static_as='classical_cm.png')

    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [FEATURE_NAMES[i] for i in indices]
    sorted_importances = importances[indices]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(sorted_features[::-1], sorted_importances[::-1], color='#3b82f6', edgecolor='#1d4ed8')
    ax.set_xlabel('Relative Importance Score')
    ax.set_title('Random Forest Feature Importance (global — not a per-wallet explanation)', fontsize=12, pad=12)
    ax.grid(axis='x', linestyle='--', alpha=0.2, color='#4b5563')
    _save_fig(fig, run_id, 'feature_importance.png', also_static_as='feature_importance.png')

    if roc_auc is not None:
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color='#7c3aed', linewidth=2, label=f'ROC-AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], color='#4b5563', linestyle='--', linewidth=1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve (test fold)', fontsize=13, pad=12)
        ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
        _save_fig(fig, run_id, 'roc_curve.png')

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba[:, 1])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec_curve, prec_curve, color='#10b981', linewidth=2, label=f'PR-AUC = {pr_auc:.3f}')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve (test fold)', fontsize=13, pad=12)
        ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
        _save_fig(fig, run_id, 'pr_curve.png')

    fig, ax = plt.subplots(figsize=(9, 6))
    mask_normal = (y_train == 0)
    mask_fraud = (y_train == 1)
    ax.scatter(X_train_pca[mask_normal, 0], X_train_pca[mask_normal, 1], c='#10b981', alpha=0.5, label='Normal (0)', s=20, edgecolors='none')
    ax.scatter(X_train_pca[mask_fraud, 0], X_train_pca[mask_fraud, 1], c='#ef4444', alpha=0.7, label='Fraud (1)', s=30, edgecolors='none')
    ax.set_title(f'2D PCA Scatter — Train Fold Only (Variance Retained: {pca_variance_ratio:.1f}%)', fontsize=13, pad=12)
    ax.set_xlabel('PCA Component 1')
    ax.set_ylabel('PCA Component 2')
    ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
    _save_fig(fig, run_id, 'pca_scatter.png', also_static_as='pca_scatter.png')

    dataset_size = {
        'rows_before_cleaning': rows_before,
        'rows_after_cleaning': int(len(df_clean)),
        'train_rows': int(len(y_train)),
        'test_rows': int(len(y_test)),
    }

    metrics = {
        'run_id': run_id,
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
        'inference_duration_seconds': round(inference_duration, 4),
        'dataset_size': dataset_size,
        'pca_variance_ratio': round(pca_variance_ratio, 2),
        'decision_threshold': round(decision_threshold, 4),
        'decision_threshold_method': selection['threshold_method'],
        'hyperparameters': selection['hyperparameters'],
        'cv_f2_score': selection['cv_f2_score'],
        'cm_graph_url': '/static/graphs/classical_cm.png',
        'fi_graph_url': '/static/graphs/feature_importance.png',
    }

    metadata = {
        'run_id': run_id,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'data_source_mode': config.DATA_SOURCE_MODE,
        'dataset_sha256': dataset_sha256,
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'feature_names': FEATURE_NAMES,
        'label_column': flag_col,
        'random_seed': random_state,
        'train_test_split': {
            'test_size': test_size,
            'random_state': random_state,
            'stratify': True,
            'train_rows': int(len(y_train)),
            'test_rows': int(len(y_test)),
        },
        'model_config': {
            'algorithm': 'RandomForestClassifier',
            'n_estimators': n_estimators,
            'random_state': random_state,
            'max_depth': selection['hyperparameters'].get('max_depth'),
            'min_samples_leaf': selection['hyperparameters'].get('min_samples_leaf'),
            'class_weight': selection['hyperparameters'].get('class_weight'),
            'decision_threshold': round(decision_threshold, 4),
        },
    }

    report('persisting_artifacts')
    model_run_store.save_metadata(run_id, metadata)
    model_run_store.save_metrics(run_id, metrics)
    model_run_store.save_artifact(run_id, 'preprocessing.joblib', {'scaler': scaler, 'pca': pca})
    model_run_store.save_artifact(run_id, 'classical_model.joblib', rf)
    model_run_store.save_artifact(run_id, 'training_reference_data.joblib', {
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_train': y_train, 'y_test': y_test, 'feature_names': FEATURE_NAMES,
    })
    model_run_store.append_log(run_id, f"[{datetime.now(timezone.utc).isoformat()}] classical training run completed: accuracy={metrics['accuracy']}")

    # Single atomic update: a concurrent reader must never see a torn
    # combination (e.g. the new model paired with the old scaler).
    classical_model_cache.update({
        'model': rf,
        'metrics': metrics,
        'scaler': scaler,
        'pca': pca,
        'feature_names': FEATURE_NAMES,
        'run_id': run_id,
        'decision_threshold': decision_threshold,
    })

    return metrics


def get_classical_cache():
    return classical_model_cache
