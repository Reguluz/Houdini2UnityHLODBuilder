"""Versioned, bounded HLOD mesh exchange. Input indices preserve point identity.

Output packing merges exact P/N/UV records only. Unity expands their corners before
its native tangent calculation, then merges P/N/UV/T records; mirrored tangent
frames are therefore never averaged by an intermediate storage optimization.
"""
import json
import hashlib
import os
from pathlib import Path, PureWindowsPath
import struct
import numpy as np

MAGIC = b'MFHLOD01'
HEADER = struct.Struct('<8sIIII')
MAX_VERTICES = 16_000_000
MAX_INDICES = 96_000_000
FIELDS = {'positions': ('x', 'y', 'z'), 'normals': ('x', 'y', 'z'), 'uv': ('x', 'y'), 'tangents': ('x', 'y', 'z', 'w')}


def _matrix(values, names):
    array = np.asarray(values)
    if array.dtype.names:
        result = np.column_stack([array[k] for k in names]).astype('<f4')
    elif array.dtype == object:
        result = np.asarray([[v[k] for k in names] for v in values], dtype='<f4')
    else:
        result = np.asarray(values, dtype='<f4')
    if result.ndim != 2 or result.shape[1] != len(names) or not np.isfinite(result).all():
        raise ValueError('Invalid or non-finite mesh attributes')
    return result


def _arrays(part):
    columns = [_matrix(part[k], FIELDS[k]) for k in ('positions', 'normals', 'uv')]
    tangent = part.get('tangents')
    flags = int(tangent is not None and len(tangent) > 0)
    if flags:
        columns.append(_matrix(tangent, FIELDS['tangents']))
    count = len(columns[0])
    indices = np.asarray(part['triangles'])
    if not 0 < count <= MAX_VERTICES or any(len(c) != count for c in columns):
        raise ValueError('Invalid mesh vertex count')
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or not 0 < len(indices) <= MAX_INDICES or len(indices) % 3:
        raise ValueError('Expected nonempty triangle indices')
    if indices.min() < 0 or indices.max() >= count:
        raise ValueError('Triangle index out of range')
    return np.ascontiguousarray(np.column_stack(columns), dtype='<f4'), indices.astype('<u4'), flags


def _part(vertices, indices, flags):
    result = {'material': 0, 'unit': 0, 'triangles': indices}
    offset = 0
    for name in ('positions', 'normals', 'uv') + (('tangents',) if flags else ()):
        names = FIELDS[name]
        dtype = np.dtype([(k, '<f4') for k in names])
        result[name] = np.ascontiguousarray(vertices[:, offset:offset + len(names)]).view(dtype).reshape(-1)
        offset += len(names)
    return result


def read_mesh(path):
    path = Path(path)
    with path.open('rb') as stream:
        raw = stream.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError('Truncated HLOD mesh header')
        magic, count, index_count, flags, reserved = HEADER.unpack(raw)
        if magic != MAGIC or flags not in (0, 1) or reserved or not 0 < count <= MAX_VERTICES or not 0 < index_count <= MAX_INDICES or index_count % 3:
            raise ValueError('Invalid HLOD mesh header')
        width = 12 if flags else 8
        expected = HEADER.size + count * width * 4 + index_count * 4
        if os.fstat(stream.fileno()).st_size != expected:
            raise ValueError('HLOD mesh size does not match its header')
        vertices = np.fromfile(stream, dtype='<f4', count=count * width).reshape(count, width)
        indices = np.fromfile(stream, dtype='<u4', count=index_count)
    if not np.isfinite(vertices).all() or indices.max() >= count:
        raise ValueError('Invalid mesh attributes or triangle index')
    return _part(vertices, indices, flags)


def write_mesh(path, part):
    vertices, indices, flags = _arrays(part)
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(HEADER.pack(MAGIC, len(vertices), len(indices), flags, 0))
        vertices.tofile(stream)
        indices.tofile(stream)
    os.replace(temporary, path)
    return {'vertexCount': len(vertices), 'triangleCount': len(indices) // 3}


def compact_output(part):
    vertices, indices, flags = _arrays(part)
    # Never use this for source input: distinct source point identities must survive
    # even when their attributes happen to match exactly.
    corners = np.ascontiguousarray(vertices[indices])
    keys = corners.view(np.dtype((np.void, corners.dtype.itemsize * corners.shape[1]))).reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first)
    remap = np.empty(len(order), dtype='<u4')
    remap[order] = np.arange(len(order), dtype='<u4')
    result = _part(corners[first[order]], remap[inverse], flags)
    result.update(material=part.get('material', 0), unit=part.get('unit', 0))
    return result


def _local_file(folder, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise ValueError('Expected a relative HLOD mesh path')
    rel = Path(relative)
    if rel.is_absolute() or PureWindowsPath(relative).drive or '..' in rel.parts:
        raise ValueError('HLOD mesh path leaves the task folder')
    root = Path(folder).resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or target == root or not target.is_file():
        raise ValueError('Missing mesh or path outside task folder')
    return target


def input_files(job, folder):
    result = []
    for part in job.get('parts', []):
        name = part.get('meshFile')
        if name:
            if any(part.get(k) is not None and len(part[k]) > 0 for k in ('positions', 'normals', 'uv', 'triangles')):
                raise ValueError('Ambiguous inline and binary input geometry')
            result.append(_local_file(folder, name))
    return sorted(set(result))


def load_inputs(job, folder):
    for part in job.get('parts', []):
        name = part.get('meshFile')
        if not name:
            continue
        data = read_mesh(_local_file(folder, name))
        # IDs and declared path remain metadata; arrays are compact numpy storage.
        for k in ('positions', 'normals', 'uv', 'triangles', 'tangents'):
            if k in data:
                part[k] = data[k]
    return job


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def _receipt(prefix):
    path = Path(str(prefix) + 'geometry.json')
    # Legacy JSON can be very large. A new receipt always starts with meshFormat,
    # so do not decode the old vertex arrays merely to discover its file list.
    with path.open('r', encoding='utf-8-sig') as stream:
        head = stream.read(128)
        if not head.lstrip().startswith('{"meshFormat":'):
            return path, None
        if path.stat().st_size > 65536:
            raise ValueError('Oversized HLOD mesh receipt')
        text = head + stream.read()
    receipt = json.loads(text)
    if receipt.get('meshFormat') != 1:
        raise ValueError('Unsupported HLOD mesh receipt version')
    name = receipt.get('meshFile')
    expected = Path(str(prefix) + 'geometry.hlmesh').name
    digest = receipt.get('sha256')
    if name != expected or not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Unexpected HLOD page mesh filename or digest')
    return path, receipt


def page_files(prefix):
    path, receipt = _receipt(prefix)
    # Listing is also used to invalidate incomplete caches. Absence is checked
    # by the caller or read_page; do not turn a recoverable missing payload into
    # an exception before the step scheduler can rebuild it.
    return [path] if receipt is None else [path, path.parent / receipt['meshFile']]


def read_page(prefix):
    path, receipt = _receipt(prefix)
    if receipt is None:
        result = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(result.get('part'), dict):
            raise ValueError('Missing legacy page geometry')
        return result
    binary = _local_file(path.parent, receipt['meshFile'])
    if _digest(binary) != receipt['sha256']:
        raise ValueError('HLOD mesh payload does not match its receipt')
    part = read_mesh(binary)
    if receipt.get('vertexCount') != len(part['positions']) or receipt.get('triangleCount') != len(part['triangles']) // 3:
        raise ValueError('Mesh receipt counts do not match binary payload')
    return dict(receipt, part=part)


def write_page(prefix, part, warning, resolution):
    path = Path(str(prefix) + 'geometry.hlmesh')
    packed = compact_output(part)
    counts = write_mesh(path, packed)
    receipt = {'meshFormat': 1, 'meshFile': path.name, 'warning': bool(warning), 'resolution': int(resolution), 'sha256': _digest(path), **counts}
    json_path = Path(str(prefix) + 'geometry.json')
    temporary = json_path.with_name(json_path.name + '.tmp')
    temporary.write_text(json.dumps(receipt, allow_nan=False), encoding='utf-8')
    os.replace(temporary, json_path)
    return receipt
