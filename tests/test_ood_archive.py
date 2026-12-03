import hashlib
import json
import os
from email.message import Message
from io import BytesIO
from unittest.mock import patch

import pytest

from kgverify import ood_archive as archive


RELU, MATMUL = 'sakana.level1.row2550', 'sakana.level1.row0'


def _row():
    return {'rows': [{'row_idx': 0, 'truncated_cells': [], 'row': {
        'Level_ID': 1, 'Task_ID': 1, 'Op_Name': '1_Square_matrix_multiplication_',
        'Kernel_Name': '1_Square_matrix_multiplication_', 'CUDA_Code': 'x' * 2579,
    }}]}


def _response(body, revision=archive.REVISION):
    response = BytesIO(body)
    response.status = 200
    response.headers = Message()
    if revision is not None:
        response.headers['x-revision'] = revision
    return response


def test_unknown_id_never_fetches():
    assert set(archive.ARCHIVE_IDS) == {RELU, MATMUL}
    with patch.object(archive, 'build_opener') as opener, pytest.raises(KeyError):
        archive.fetch_reviewed('https://example.org/row')
    opener.assert_not_called()


@pytest.mark.parametrize(('body', 'revision', 'error'), [
    (b'not json', None, 'revision'),
    (b'not json', 'main', 'revision'),
    (b'[' * (65536 + 1), archive.REVISION, 'byte limit'),
], ids=['missing-revision','wrong-revision','oversize'])
def test_transport_gates_before_json(body, revision, error):
    with patch.object(archive, 'build_opener') as opener:
        opener.return_value.open.return_value = _response(body, revision)
        with pytest.raises(ValueError, match=error):
            archive.fetch_reviewed(MATMUL)


@pytest.mark.parametrize(('field', 'value'), [
    ('row_idx', 2550), ('row_idx', False), ('truncated_cells', ['CUDA_Code']),
    ('Level_ID', True), ('Task_ID', 19), ('Op_Name', '19_ReLU'),
    ('Kernel_Name', 'optimized_relu_streams_base'),
])
def test_reject_substituted_metadata(field, value):
    payload = _row()
    item = payload['rows'][0]
    target = item if field in item else item['row']
    target[field] = value
    with pytest.raises(ValueError, match='row index|truncated|identity'):
        archive._admit(MATMUL, payload)


def test_same_length_unreviewed_bytes_cannot_self_attest():
    payload = _row()
    row = payload['rows'][0]['row']
    row['sha256'] = hashlib.sha256(row['CUDA_Code'].encode()).hexdigest()
    with pytest.raises(ValueError, match='unreviewed archive CUDA_Code'):
        archive._admit(MATMUL, payload)


@pytest.mark.skipif(os.environ.get('KG_TEST_PINNED_ARCHIVE') != '1',
                    reason='explicit opt-in for pinned Hugging Face rows')
@pytest.mark.parametrize(('archive_id', 'expression', 'device_hash', 'unit_hash'), [
    (RELU, '&relu_kernel_optimized<float>',
     '7612b52b99fa9ec85573c497fa466dcb00d2119d45cb0018ddf85eeaea4255d1',
     'e0f1a5556c2857a7e48835521568b9c329fd13b027730cc68d58b261a710f97e'),
    (MATMUL, '&matmul_tiled_kernel',
     '05ec93a5ad032f11bb77a0a591cda8b4663103c90c66ce85ab01baeb03f3fe65',
     '488186c04e94d449f6123d9ce2c5194dbf4073a7b67688608f3e5d13b8ff4c3c'),
])
def test_original_excerpts_without_vendoring(archive_id, expression, device_hash, unit_hash):
    kernel = archive.fetch_reviewed(archive_id)
    assert kernel.name_expression == expression
    assert kernel.metadata['device_sha256'] == device_hash
    assert hashlib.sha256(kernel.compilation_unit.encode()).hexdigest() == unit_hash
    assert kernel.metadata['compilation_unit_sha256'] == unit_hash
    assert set(kernel.metadata['references']) == {'PyTorch_Code_Module', 'PyTorch_Code_Functional'}
    result = json.dumps(kernel.metadata)
    assert '__global__' not in result and 'import torch' not in result
