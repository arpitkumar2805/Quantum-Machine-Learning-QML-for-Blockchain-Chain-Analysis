from flask import Blueprint, jsonify

from services import classical_service, preprocessing_service, quantum_service

results_bp = Blueprint('results', __name__)


@results_bp.route('/results', methods=['GET'])
def get_results():
    cls_cache = classical_service.get_cache()
    q_cache = quantum_service.get_cache()
    p_cache = preprocessing_service.get_cache()

    return jsonify({
        'success': True,
        'data': {
            'classical': cls_cache.get('metrics'),
            'quantum': q_cache.get('metrics'),
            'preprocessing': {
                'rows_after': len(p_cache['y']) if p_cache.get('y') is not None else None,
                'pca_variance': float(p_cache['pca'].explained_variance_ratio_.sum() * 100) if p_cache.get('pca') else None
            },
            'graphs': [
                '/static/graphs/fraud_distribution.png',
                '/static/graphs/volume_distribution.png',
                '/static/graphs/correlation_heatmap.png',
                '/static/graphs/pca_scatter.png',
                '/static/graphs/classical_cm.png',
                '/static/graphs/feature_importance.png',
                '/static/graphs/model_comparison.png'
            ]
        }
    })
