import pandas as pd
from flask import Blueprint, jsonify, request

from config import config
from schemas.dataset_schema import validate_upload
from services import analysis_service, blockchain_service
from services.dataset_validation_service import validate_dataset
from services.feature_service import FEATURE_CATALOG, FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from utils.errors import UnprocessableEntityError
from utils.hashing import sha256_of_dataframe

dataset_bp = Blueprint('dataset', __name__)


@dataset_bp.route('/dataset/metadata', methods=['GET'])
def dataset_metadata():
    df = blockchain_service.get_dataset()
    return jsonify({
        'success': True,
        'data': {
            'rows': int(len(df)),
            'columns': list(df.columns),
            'dataset_sha256': sha256_of_dataframe(df),
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'feature_names': FEATURE_NAMES,
            'source_mode': config.DATA_SOURCE_MODE,
        }
    })


@dataset_bp.route('/features/catalog', methods=['GET'])
def features_catalog():
    return jsonify({
        'success': True,
        'data': {
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'catalog': FEATURE_CATALOG,
            'active_feature_names': FEATURE_NAMES,
        }
    })


@dataset_bp.route('/upload', methods=['POST'])
def upload_csv():
    file = validate_upload(request.files)
    try:
        df = pd.read_csv(file)
    except Exception as e:
        raise UnprocessableEntityError(f'Invalid CSV: {e}')

    # Strict schema validation: reject the dataset outright rather than
    # accepting it and silently fabricating missing labels/features later.
    validate_dataset(df)

    blockchain_service.set_dataset(df)
    return jsonify({
        'success': True,
        'data': {
            'message': f'Uploaded successfully! Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns.',
            'rows': df.shape[0],
            'cols': df.shape[1],
        },
    })


@dataset_bp.route('/analyze', methods=['GET'])
def analyze():
    df = blockchain_service.get_dataset()
    res = analysis_service.analyze(df)
    return jsonify({'success': True, 'data': res})
