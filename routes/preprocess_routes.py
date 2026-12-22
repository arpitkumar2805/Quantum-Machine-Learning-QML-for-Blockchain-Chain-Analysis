from flask import Blueprint, jsonify

from services import blockchain_service, preprocessing_service

preprocess_bp = Blueprint('preprocess', __name__)


@preprocess_bp.route('/preprocess', methods=['POST'])
def preprocess():
    df = blockchain_service.get_dataset()
    res = preprocessing_service.preprocess(df)
    return jsonify({'success': True, 'data': res})
