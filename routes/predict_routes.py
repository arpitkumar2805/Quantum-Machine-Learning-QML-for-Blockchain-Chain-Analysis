import pandas as pd
from flask import Blueprint, jsonify

from schemas.predict_schema import parse_predict_payload
from services import classical_service, explanation_service
from services.feature_service import FEATURE_NAMES
from utils.errors import ConflictError
from utils.request_helpers import parse_json_body

predict_bp = Blueprint('predict', __name__)


@predict_bp.route('/predict', methods=['POST'])
def predict():
    payload = parse_json_body()
    input_vals = parse_predict_payload(payload)
    input_df = pd.DataFrame([input_vals], columns=FEATURE_NAMES)

    # Model + the scaler fitted on THAT model's training fold only
    # (never a scaler fit on the full/combined dataset). snapshot() reads
    # model/scaler/feature_names together atomically so a training run
    # completing mid-request can't hand back a mismatched combination.
    cache = classical_service.get_cache().snapshot()
    model = cache.get('model')
    scaler = cache.get('scaler')

    if model is None or scaler is None:
        # No silent, untracked in-request retrain here — training is
        # always an explicit, job-tracked action (POST /train/classical),
        # never something a predict call kicks off on the caller's behalf.
        raise ConflictError(
            "No trained classical model is available yet. "
            "Start training via POST /train/classical and poll "
            "/runs/<run_id>/status, then retry this request."
        )

    scaled_vals = scaler.transform(input_df)

    probs = model.predict_proba(scaled_vals)[0]
    # Tuned per training run (cross-validated to weight catching real
    # fraud over avoiding false alarms), persisted alongside the model —
    # never a naive 50%/argmax. See services/trace_service.py for the
    # same rule applied to trace evidence.
    decision_threshold = cache.get('decision_threshold')
    if decision_threshold is None:
        decision_threshold = 0.5  # only for a model cached before this field existed
    prediction = int(probs[1] >= decision_threshold)
    confidence = float(probs[prediction] * 100)

    label = "FRAUDULENT" if prediction == 1 else "LEGITIMATE"
    color = "red" if prediction == 1 else "green"

    local_explanation = explanation_service.explain_local(
        model, cache['feature_names'], scaled_vals[0], prediction
    )

    return jsonify({
        'success': True,
        'data': {
            'prediction': prediction,
            'label': label,
            'color': color,
            'confidence': round(confidence, 2),
            'prob_normal': round(float(probs[0]) * 100, 2),
            'prob_fraud': round(float(probs[1]) * 100, 2),
            'local_explanation': local_explanation,
        },
    })
