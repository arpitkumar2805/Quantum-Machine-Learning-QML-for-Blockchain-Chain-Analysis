"""Request validation for POST /upload."""
from utils.errors import ApiError

ALLOWED_EXTENSIONS = ('.csv',)


class ValidationError(ApiError):
    status_code = 400


def validate_upload(files):
    if 'file' not in files:
        raise ValidationError("No file submitted")
    file = files['file']
    if file.filename == '':
        raise ValidationError("No selected file")
    if not file.filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise ValidationError(
            f"Unsupported file type. Only {', '.join(ALLOWED_EXTENSIONS)} files are accepted."
        )
    return file
