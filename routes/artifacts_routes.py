import os

from flask import Blueprint, send_from_directory

from storage import model_run_store
from utils.errors import NotFoundError

artifacts_bp = Blueprint('artifacts', __name__)


@artifacts_bp.route('/artifacts/<run_id>/<path:artifact_name>', methods=['GET'])
def get_artifact(run_id, artifact_name):
    run_dir = model_run_store.run_dir(run_id)
    if not os.path.isdir(run_dir):
        raise NotFoundError(f"Run '{run_id}' has no persisted artifacts.")

    # send_from_directory itself guards against path traversal outside
    # run_dir (raises 404 on an escaping path); this early check just
    # produces our own structured error message for a bad run_id.
    full_path = os.path.normpath(os.path.join(run_dir, artifact_name))
    if not full_path.startswith(os.path.normpath(run_dir) + os.sep):
        raise NotFoundError(f"Artifact '{artifact_name}' not found for run '{run_id}'.")
    if not os.path.isfile(full_path):
        raise NotFoundError(f"Artifact '{artifact_name}' not found for run '{run_id}'.")

    directory, filename = os.path.split(full_path)
    return send_from_directory(directory, filename)
