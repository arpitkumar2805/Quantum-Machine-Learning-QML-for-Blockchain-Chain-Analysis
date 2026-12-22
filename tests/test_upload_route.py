import io

VALID_CSV = (
    "total ether received,total Ether sent,Sent tnx,Received Tnx,"
    "avg val sent,avg val received,FLAG\n"
    "1.0,0.5,5,1,0.1,0.2,0\n"
    "2.0,1.5,6,2,0.2,0.3,1\n"
    "3.0,2.5,7,3,0.3,0.4,0\n"
    "4.0,3.5,8,4,0.4,0.5,1\n"
)

MISSING_LABEL_CSV = (
    "total ether received,total Ether sent,Sent tnx,Received Tnx,"
    "avg val sent,avg val received\n"
    "1.0,0.5,5,1,0.1,0.2\n"
)

ONE_CLASS_CSV = (
    "total ether received,total Ether sent,Sent tnx,Received Tnx,"
    "avg val sent,avg val received,FLAG\n"
    "1.0,0.5,5,1,0.1,0.2,0\n"
    "2.0,1.5,6,2,0.2,0.3,0\n"
)

NOT_A_CSV = b"\x00\x01\x02\x03 this is not a csv file \xff\xfe"


def _upload(client, content, filename='data.csv'):
    return client.post(
        '/upload',
        data={'file': (io.BytesIO(content.encode() if isinstance(content, str) else content), filename)},
        content_type='multipart/form-data',
    )


def test_valid_upload_succeeds(client):
    resp = _upload(client, VALID_CSV)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['success'] is True
    assert body['data']['rows'] == 4


def test_missing_label_upload_returns_422(client):
    resp = _upload(client, MISSING_LABEL_CSV)
    assert resp.status_code == 422
    body = resp.get_json()
    assert body['success'] is False
    assert 'label column' in body['error']


def test_one_class_upload_returns_422(client):
    resp = _upload(client, ONE_CLASS_CSV)
    assert resp.status_code == 422
    assert 'at least two classes' in resp.get_json()['error']


def test_invalid_csv_upload_returns_422(client):
    resp = _upload(client, NOT_A_CSV, filename='data.csv')
    assert resp.status_code == 422
    assert resp.get_json()['success'] is False


def test_no_file_returns_400(client):
    resp = client.post('/upload', data={}, content_type='multipart/form-data')
    assert resp.status_code == 400
