import os
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.matplotlib_cache')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from services.feature_service import FEATURE_NAMES
from services.dataset_validation_service import validate_dataset
from utils.thread_safe_cache import ThreadSafeCache

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

# Global cache for processed data
processed_cache = ThreadSafeCache({
    'df_cleaned': None,
    'X_scaled': None,
    'X_pca': None,
    'y': None,
    'scaler': None,
    'pca': None,
    'features': None
})

def preprocess_dataset(df):
    global processed_cache
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    
    rows_before = len(df)
    
    # Cleaning steps: drop rows with missing values rather than fabricating
    # them. This is a row-level cleaning decision, not a fallback for
    # missing feature columns (see dataset_validation_service for that).
    df_clean = df.dropna().copy()
    df_clean = df_clean.drop_duplicates()
    rows_after = len(df_clean)

    # Strict schema validation: raises DatasetValidationError if the label
    # column is missing/single-class, or if required feature columns are
    # missing or non-numeric. No zero-fallback, no invented labels/features.
    flag_col, df_clean = validate_dataset(df_clean)

    X = df_clean[FEATURE_NAMES].copy()
    for f in FEATURE_NAMES:
        X[f] = pd.to_numeric(X[f], errors='raise')

    y = df_clean[flag_col].astype(int).values

    # Step 3: StandardScaler normalization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Step 4: PCA reduction (n_components=2)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    var_explained = float(pca.explained_variance_ratio_.sum() * 100)

    # PCA Scatter Plot (Normal vs Fraud)
    plt.figure(figsize=(9, 6), facecolor='#0a0a0f')
    ax = plt.gca()
    ax.set_facecolor('#12121a')
    
    # Scatter plot normal vs fraud
    mask_normal = (y == 0)
    mask_fraud = (y == 1)
    
    ax.scatter(X_pca[mask_normal, 0], X_pca[mask_normal, 1],
               c='#10b981', alpha=0.5, label='Normal (0)', s=20, edgecolors='none')
    ax.scatter(X_pca[mask_fraud, 0], X_pca[mask_fraud, 1],
               c='#ef4444', alpha=0.7, label='Fraud (1)', s=30, edgecolors='none')
               
    ax.set_title(f'2D PCA Scatter Plot (Variance Retained: {var_explained:.1f}%)', color='#f3f4f6', fontsize=14, pad=15)
    ax.set_xlabel('PCA Component 1', color='#f3f4f6')
    ax.set_ylabel('PCA Component 2', color='#f3f4f6')
    ax.tick_params(colors='#9ca3af')
    ax.grid(True, linestyle='--', alpha=0.2, color='#4b5563')
    ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
    
    plt.tight_layout()
    # Deliberately a DIFFERENT filename from ml/classical.py's leakage-safe,
    # train-fold-only 'pca_scatter.png' — this preview fits PCA on the
    # whole dataset (no train/test split at all, by design, since this is
    # just a preprocessing-tab visualization). The two must never share a
    # filename: doing so let this one silently overwrite the honest plot
    # with no on-screen indication of which version was actually showing.
    pca_plot_path = os.path.join(GRAPHS_DIR, 'pca_scatter_whole_dataset.png')
    plt.savefig(pca_plot_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    # Update global cache
    processed_cache.update({
        'df_cleaned': df_clean,
        'X_scaled': X_scaled,
        'X_pca': X_pca,
        'y': y,
        'scaler': scaler,
        'pca': pca,
        'features': FEATURE_NAMES,
    })

    return {
        'rows_before': rows_before,
        'rows_after': rows_after,
        'features_selected': FEATURE_NAMES,
        'pca_variance_ratio': round(var_explained, 2),
        'graph_url': '/static/graphs/pca_scatter_whole_dataset.png',
        'graph_note': (
            'PCA fit on the whole dataset for this preview (no train/test split) — not the '
            'leakage-safe, train-fold-only PCA the classical model actually trains on '
            '(that one is shown on the Classical Baseline tab).'
        ),
    }

def get_processed_data():
    return processed_cache
