"""Admit two reviewed Sakana rows as inert data. No filesystem or compiler access."""

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from urllib.request import HTTPRedirectHandler, build_opener


DATASET = 'SakanaAI/AI-CUDA-Engineer-Archive'
REVISION = '4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b'
_BLOB = f'https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/'
_ROWS = ('https://datasets-server.huggingface.co/rows?dataset=SakanaAI%2FAI-CUDA-Engineer-Archive'
         '&config=default&split=level_1&offset={}&length=1&revision=' + REVISION)
_LIMIT = 64 * 1024


@dataclass(frozen=True)
class _Pin:
    index: int
    task: int
    op_name: str
    kernel_name: str
    operation: str
    name_expression: str
    source_bytes: int
    source_sha256: str
    device_range: tuple[int, int]  # UTF-8 bytes, half-open; excludes trailing LF
    module_sha256: str
    functional_sha256: str


_PINS = MappingProxyType({
    'sakana.level1.row2550': _Pin(
        2550, 19, '19_ReLU', 'optimized_relu_streams_base', 'relu',
        '&relu_kernel_optimized<float>', 1922,
        '16d63fc420d064634869e2ed4058620d60d5850effd7dbfe8dc72f8a7b78e6d0', (160, 482),
        '1b0829ac7344b3231074f25a134063e9eb73db33918624ad03f936f82e5794ea',
        '0dc02c0953a4f1b74b169959f28e1c69efd464864ddd081dbcd1d6a7c2c87fc8'),
    'sakana.level1.row0': _Pin(
        0, 1, '1_Square_matrix_multiplication_', '1_Square_matrix_multiplication_', 'matmul',
        '&matmul_tiled_kernel', 2579,
        'c8fa2a53ced2b18a6154f04e29d5c58e3b1c6bfabb6c41208bbca3f61f51e9ee', (456, 1536),
        '2236697c81f2920086f85c7a1d5c3a4125664487388b8e1d07c761cd7aa3c0f0',
        '4755303459891a570654a618e71eb967c3fb508fb37d9e607c8314c2f4f5672b'),
})
ARCHIVE_IDS = tuple(_PINS)


@dataclass(frozen=True)
class ReviewedKernel:
    operation: str
    name_expression: str
    compilation_unit: str = field(repr=False)
    metadata: dict  # Only this field belongs in persisted results.


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_reviewed(archive_id: str) -> ReviewedKernel:
    """Fetch one fixed row. Unknown ID: KeyError. Invalid row: ValueError."""
    pin = _PINS[archive_id]
    with build_opener(_NoRedirect()).open(_ROWS.format(pin.index), timeout=20) as response:
        if response.status != 200 or response.headers.get_all('x-revision') != [REVISION]:
            raise ValueError('unexpected archive response status or revision')
        data = response.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise ValueError('archive response exceeds byte limit')
    return _admit(archive_id, json.loads(data.decode('utf-8')))


def _admit(archive_id, payload):
    pin = _PINS[archive_id]
    rows = payload.get('rows') if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError('expected one archive row')
    item = rows[0]
    if (type(item.get('row_idx')) is not int or item['row_idx'] != pin.index
            or item.get('truncated_cells') != []):
        raise ValueError('wrong row index or truncated row')
    row = item.get('row')
    identity = {'Level_ID': 1, 'Task_ID': pin.task, 'Op_Name': pin.op_name,
                'Kernel_Name': pin.kernel_name}
    if not isinstance(row, dict) or any(
        type(row.get(k)) is not type(v) or row[k] != v for k, v in identity.items()
    ):
        raise ValueError('wrong archive row identity')

    def verified_bytes(key, digest, length=None):
        value = row.get(key)
        if not isinstance(value, str):
            raise ValueError(f'missing archive {key}')
        raw = value.encode('utf-8')
        if (length is not None and len(raw) != length) or _sha(raw) != digest:
            raise ValueError(f'unreviewed archive {key}')
        return raw

    source = verified_bytes('CUDA_Code', pin.source_sha256, pin.source_bytes)
    refs = {}
    for key, digest in [('PyTorch_Code_Module', pin.module_sha256),
                        ('PyTorch_Code_Functional', pin.functional_sha256)]:
        refs[key] = {'sha256': digest, 'bytes': len(verified_bytes(key, digest))}

    start, stop = pin.device_range
    device = source[start:stop]
    # Matmul needs exactly the original TILE_SIZE definition and its LF.
    # ReLU's NUM_STREAMS belongs exclusively to the excluded host wrapper.
    preamble = source[111:132] if pin.operation == 'matmul' else b'typedef long long int64_t;\n'
    unit = preamble + device + b'\n'
    metadata = {
        'id': archive_id, 'dataset': DATASET, 'revision': REVISION,
        'config': 'default', 'split': 'level_1', 'row_idx': pin.index, **identity,
        'row_api': _ROWS.format(pin.index), 'source_url': _BLOB + 'level_1.parquet',
        'provenance_url': _BLOB + 'README.md', 'source_field': 'CUDA_Code',
        'source_sha256': pin.source_sha256, 'source_bytes': len(source), 'references': refs,
        'device_byte_range': [start, stop], 'device_sha256': _sha(device),
        'device_bytes': len(device), 'compilation_unit_sha256': _sha(unit),
        'compilation_unit_bytes': len(unit), 'operation': pin.operation,
        'name_expression': pin.name_expression,
    }
    return ReviewedKernel(pin.operation, pin.name_expression, unit.decode('ascii'), metadata)
