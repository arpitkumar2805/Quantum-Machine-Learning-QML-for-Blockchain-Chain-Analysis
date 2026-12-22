"""Local, per-instance explanation for a single classical-model prediction.

This is deliberately separate from the Random Forest's global
feature_importances_ chart (rendered in ml/classical.py as
feature_importance.png): that chart describes what the model relies on
*overall*, across the whole training set, and must never be presented as
an explanation of any one specific wallet's prediction. This module
answers "why did the model say THIS wallet is fraudulent/legitimate",
using TreeSHAP where available.
"""
import numpy as np

try:
    import shap
    _SHAP_AVAILABLE = True
except (ImportError, OSError):
    _SHAP_AVAILABLE = False


def explain_local(model, feature_names, scaled_row, predicted_class):
    """Return a per-instance explanation for one scaled input row.

    `scaled_row` must be a 1D array in the same feature order as
    `feature_names` (i.e. already run through the model's fitted scaler).

    If SHAP is unavailable, returns available=False with an explicit
    reason rather than silently substituting the model's global feature
    importances as if they explained this instance.
    """
    if not _SHAP_AVAILABLE:
        return {
            'method': None,
            'available': False,
            'reason': 'shap is not installed; no local explanation was computed.',
            'contributions': [],
        }

    explainer = shap.TreeExplainer(model)
    raw_shap_values = explainer.shap_values(np.asarray(scaled_row).reshape(1, -1))

    # RandomForestClassifier (binary) can return either a list of
    # per-class arrays, or a single (n_samples, n_features, n_classes) array
    # depending on the installed shap version.
    if isinstance(raw_shap_values, list):
        class_values = raw_shap_values[predicted_class][0]
    else:
        arr = np.asarray(raw_shap_values)
        class_values = arr[0, :, predicted_class] if arr.ndim == 3 else arr[0]

    contributions = [
        {
            'feature': name,
            'scaled_input_value': float(scaled_row[i]),
            'shap_value': float(class_values[i]),
        }
        for i, name in enumerate(feature_names)
    ]
    contributions.sort(key=lambda c: abs(c['shap_value']), reverse=True)

    return {
        'method': 'TreeSHAP',
        'available': True,
        'reason': None,
        'contributions': contributions,
    }
