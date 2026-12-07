#!/usr/bin/env python3
"""Small PCD reader/writer that preserves scalar provenance fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


TYPE_MAP = {
    ('F', 4): '<f4', ('F', 8): '<f8',
    ('I', 1): '<i1', ('I', 2): '<i2', ('I', 4): '<i4', ('I', 8): '<i8',
    ('U', 1): '<u1', ('U', 2): '<u2', ('U', 4): '<u4', ('U', 8): '<u8',
}
REVERSE_TYPE_MAP = {
    'f': 'F', 'i': 'I', 'u': 'U',
}


@dataclass(frozen=True)
class PcdHeader:
    path: Path
    fields: tuple[str, ...]
    sizes: tuple[int, ...]
    types: tuple[str, ...]
    counts: tuple[int, ...]
    points: int
    width: int
    height: int
    data: str
    data_offset: int
    dtype: np.dtype


def read_header(path: str | Path) -> PcdHeader:
    path = Path(path).expanduser().resolve()
    values: dict[str, list[str]] = {}
    with path.open('rb') as stream:
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f'{path}: missing DATA line')
            try:
                line = raw.decode('ascii').strip()
            except UnicodeDecodeError as error:
                raise ValueError(f'{path}: binary data started before DATA line') from error
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            values[parts[0].upper()] = parts[1:]
            if parts[0].upper() == 'DATA':
                data_offset = stream.tell()
                break

    fields = tuple(values['FIELDS'])
    sizes = tuple(int(v) for v in values['SIZE'])
    types = tuple(v.upper() for v in values['TYPE'])
    counts = tuple(int(v) for v in values.get('COUNT', ['1'] * len(fields)))
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise ValueError(f'{path}: inconsistent FIELDS/SIZE/TYPE/COUNT')
    dtype_fields = []
    for name, size, value_type, count in zip(fields, sizes, types, counts):
        key = (value_type, size)
        if key not in TYPE_MAP:
            raise ValueError(f'{path}: unsupported PCD scalar type {key}')
        scalar = np.dtype(TYPE_MAP[key])
        dtype_fields.append((name, scalar) if count == 1 else (name, scalar, (count,)))
    dtype = np.dtype(dtype_fields, align=False)
    points = int(values.get('POINTS', values['WIDTH'])[0])
    width = int(values['WIDTH'][0])
    height = int(values.get('HEIGHT', ['1'])[0])
    data = values['DATA'][0].lower()
    return PcdHeader(
        path, fields, sizes, types, counts, points, width, height,
        data, data_offset, dtype)


def read_pcd(path: str | Path, mmap: bool = True) -> tuple[PcdHeader, np.ndarray]:
    header = read_header(path)
    if header.data == 'binary':
        if mmap:
            points = np.memmap(
                header.path, dtype=header.dtype, mode='r',
                offset=header.data_offset, shape=(header.points,))
        else:
            with header.path.open('rb') as stream:
                stream.seek(header.data_offset)
                points = np.fromfile(stream, dtype=header.dtype, count=header.points)
        return header, points
    if header.data == 'ascii':
        with header.path.open('rb') as stream:
            stream.seek(header.data_offset)
            matrix = np.loadtxt(stream)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        output = np.empty(matrix.shape[0], dtype=header.dtype)
        column = 0
        for name, count in zip(header.fields, header.counts):
            output[name] = matrix[:, column] if count == 1 else matrix[:, column:column + count]
            column += count
        return header, output
    raise ValueError(f'{header.path}: DATA {header.data!r} is unsupported')


def xyz(points: np.ndarray) -> np.ndarray:
    for field in ('x', 'y', 'z'):
        if field not in points.dtype.names:
            raise ValueError(f'point cloud is missing {field!r}')
    return np.column_stack((points['x'], points['y'], points['z'])).astype(
        np.float64, copy=False)


def make_structured(columns: dict[str, np.ndarray]) -> np.ndarray:
    if not columns:
        raise ValueError('at least one PCD column is required')
    length = len(next(iter(columns.values())))
    dtype = []
    for name, value in columns.items():
        array = np.asarray(value)
        if len(array) != length or array.ndim != 1:
            raise ValueError(f'column {name!r} must be a one-dimensional array of length {length}')
        dtype.append((name, array.dtype.newbyteorder('<')))
    output = np.empty(length, dtype=dtype)
    for name, value in columns.items():
        output[name] = value
    return output


def _pcd_type(dtype: np.dtype) -> tuple[int, str]:
    dtype = np.dtype(dtype)
    if dtype.subdtype is not None:
        dtype, _ = dtype.subdtype
    if dtype.kind not in REVERSE_TYPE_MAP:
        raise ValueError(f'unsupported PCD dtype: {dtype}')
    return dtype.itemsize, REVERSE_TYPE_MAP[dtype.kind]


def write_pcd(path: str | Path, points: np.ndarray, *, binary: bool = True) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points)
    if points.dtype.names is None:
        raise ValueError('write_pcd requires a structured numpy array')
    fields = list(points.dtype.names)
    sizes, types, counts = [], [], []
    normalized_dtype = []
    for name in fields:
        field_dtype = points.dtype.fields[name][0]
        count = int(np.prod(field_dtype.shape)) if field_dtype.shape else 1
        scalar = field_dtype.base if field_dtype.shape else field_dtype
        size, pcd_type = _pcd_type(scalar)
        sizes.append(size)
        types.append(pcd_type)
        counts.append(count)
        normalized_dtype.append(
            (name, scalar.newbyteorder('<')) if count == 1
            else (name, scalar.newbyteorder('<'), field_dtype.shape))
    packed = np.empty(len(points), dtype=np.dtype(normalized_dtype, align=False))
    for name in fields:
        packed[name] = points[name]
    header = '\n'.join([
        '# .PCD v0.7 - Point Cloud Data file format',
        'VERSION 0.7',
        'FIELDS ' + ' '.join(fields),
        'SIZE ' + ' '.join(str(v) for v in sizes),
        'TYPE ' + ' '.join(types),
        'COUNT ' + ' '.join(str(v) for v in counts),
        f'WIDTH {len(points)}',
        'HEIGHT 1',
        'VIEWPOINT 0 0 0 1 0 0 0',
        f'POINTS {len(points)}',
        'DATA binary' if binary else 'DATA ascii',
        '',
    ]).encode('ascii')
    with path.open('wb') as stream:
        stream.write(header)
        if binary:
            packed.tofile(stream)
        else:
            matrix = np.column_stack([packed[name] for name in fields])
            np.savetxt(stream, matrix, fmt='%.9g')
    return path


class StreamingPcdWriter:
    """Append fixed-dtype binary point records while deferring the PCD header."""

    def __init__(self, path: str | Path, dtype: np.dtype):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype, align=False)
        self.temporary = self.path.with_suffix(self.path.suffix + '.records.tmp')
        self.stream = self.temporary.open('wb')
        self.count = 0

    def append(self, points: np.ndarray):
        packed = np.asarray(points, dtype=self.dtype)
        packed.tofile(self.stream)
        self.count += len(packed)

    def close(self) -> Path:
        if self.stream.closed:
            return self.path
        self.stream.close()
        empty = np.empty(0, dtype=self.dtype)
        # Build a valid header through write_pcd and then append records.
        write_pcd(self.path, empty)
        with self.path.open('ab') as output, self.temporary.open('rb') as source:
            while True:
                block = source.read(16 * 1024 * 1024)
                if not block:
                    break
                output.write(block)
        # Replace the two zero counts in the generated header without changing
        # arbitrary byte offsets by rewriting the complete file once.
        header = read_header(self.path)
        with self.path.open('rb') as source:
            source.seek(header.data_offset)
            data = source.read()
        fields = list(self.dtype.names)
        sizes, types, counts = [], [], []
        for name in fields:
            value = self.dtype.fields[name][0]
            count = int(np.prod(value.shape)) if value.shape else 1
            scalar = value.base if value.shape else value
            size, kind = _pcd_type(scalar)
            sizes.append(size); types.append(kind); counts.append(count)
        text = '\n'.join([
            '# .PCD v0.7 - Point Cloud Data file format', 'VERSION 0.7',
            'FIELDS ' + ' '.join(fields),
            'SIZE ' + ' '.join(map(str, sizes)),
            'TYPE ' + ' '.join(types),
            'COUNT ' + ' '.join(map(str, counts)),
            f'WIDTH {self.count}', 'HEIGHT 1',
            'VIEWPOINT 0 0 0 1 0 0 0', f'POINTS {self.count}',
            'DATA binary', '',
        ]).encode('ascii')
        with self.path.open('wb') as output:
            output.write(text)
            output.write(data)
        self.temporary.unlink()
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self.stream.close()

