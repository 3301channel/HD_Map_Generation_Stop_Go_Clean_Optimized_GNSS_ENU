"""Durable, exclusively locked, binding-checked per-pair candidate prefix.

The caller binds *all* parameters, the final schedule, source hashes and input
hashes in ``binding``. Indices are consecutive from zero. Each acknowledged
append has been fsync'ed. Only a final line without a newline is recoverable;
any malformed/checksum-invalid complete line fails closed, including the last.
``read_only=True`` validates and exposes a prefix without changing its source.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import uuid

import numpy as np

SCHEMA = 'stop_go_candidate_journal_v2_exact'


class CandidateJournalError(RuntimeError):
    pass


def _json_safe(value):
    """Human-readable summary normalization; never used to restore computation."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def exact_json(value):
    """Lossless numerical codec adapted from the original checkpoint launcher.

    Unlike summary JSON, preserve NumPy dtypes, tuple/path types and nonfinite
    float bits. Object/structured arrays are rejected rather than losing dtype
    fields. A mapping containing the reserved tag is escaped as a mapping.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields is not None or value.dtype.itemsize <= 0:
            raise TypeError('checkpoint arrays require plain non-object dtypes')
        return {'__checkpoint_type__': 'numpy.ndarray', 'dtype': value.dtype.str,
                'shape': list(value.shape),
                'base64_c_order': base64.b64encode(value.tobytes(order='C')).decode('ascii')}
    if isinstance(value, np.generic):
        if value.dtype.hasobject or value.dtype.fields is not None or value.dtype.itemsize <= 0:
            raise TypeError('checkpoint scalars require plain non-object dtypes')
        return {'__checkpoint_type__': 'numpy.scalar', 'dtype': value.dtype.str,
                'base64': base64.b64encode(value.tobytes()).decode('ascii')}
    if isinstance(value, Path):
        return {'__checkpoint_type__': 'path', 'value': str(value)}
    if isinstance(value, argparse.Namespace):
        return exact_json(vars(value))
    if isinstance(value, tuple):
        return {'__checkpoint_type__': 'tuple', 'items': [exact_json(v) for v in value]}
    if isinstance(value, list):
        return [exact_json(v) for v in value]
    if isinstance(value, dict):
        if '__checkpoint_type__' in value or not all(isinstance(key, str) for key in value):
            return {'__checkpoint_type__': 'mapping',
                    'items': [[exact_json(key), exact_json(item)] for key, item in value.items()]}
        return {key: exact_json(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return {'__checkpoint_type__': 'python.float64',
                'base64': base64.b64encode(struct.pack('>d', value)).decode('ascii')}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError('unsupported checkpoint value: '+type(value).__name__)


def restore_exact(value):
    """Decode checked tags without pickle or coercing numerical dtypes."""
    def require(condition, message):
        if not condition:
            raise CandidateJournalError('invalid exact checkpoint payload: '+message)
    if isinstance(value, list):
        return [restore_exact(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get('__checkpoint_type__')
    if kind is None:
        return {key: restore_exact(item) for key, item in value.items()}
    if kind in ('numpy.ndarray', 'numpy.scalar'):
        expected = ({'__checkpoint_type__', 'dtype', 'shape', 'base64_c_order'}
                    if kind == 'numpy.ndarray' else {'__checkpoint_type__', 'dtype', 'base64'})
        require(set(value) == expected, 'NumPy fields')
        dtype = np.dtype(value['dtype'])
        require(not dtype.hasobject and dtype.fields is None and dtype.itemsize > 0 and
                dtype.str == value['dtype'], 'noncanonical or unsafe dtype')
        raw = base64.b64decode(value['base64_c_order' if kind == 'numpy.ndarray' else 'base64'], validate=True)
        if kind == 'numpy.scalar':
            require(len(raw) == dtype.itemsize, 'scalar byte length')
            return np.frombuffer(raw, dtype=dtype)[0]
        shape = value['shape']
        require(isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape), 'array shape')
        require(math.prod(shape)*dtype.itemsize == len(raw), 'array byte length')
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if kind == 'python.float64':
        require(set(value) == {'__checkpoint_type__', 'base64'}, 'float fields')
        raw = base64.b64decode(value['base64'], validate=True)
        require(len(raw) == 8, 'float byte length')
        number = struct.unpack('>d', raw)[0]
        require(not math.isfinite(number), 'finite float must not use nonfinite tag')
        return number
    if kind == 'path':
        require(set(value) == {'__checkpoint_type__', 'value'} and isinstance(value['value'], str), 'path fields')
        return Path(value['value'])
    if kind == 'tuple':
        require(set(value) == {'__checkpoint_type__', 'items'} and isinstance(value['items'], list), 'tuple fields')
        return tuple(restore_exact(item) for item in value['items'])
    if kind == 'mapping':
        require(set(value) == {'__checkpoint_type__', 'items'} and isinstance(value['items'], list), 'mapping fields')
        result = {}
        for item in value['items']:
            require(isinstance(item, list) and len(item) == 2, 'mapping entry')
            key, content = (restore_exact(v) for v in item)
            require(key not in result, 'duplicate mapping key')
            result[key] = content
        return result
    raise CandidateJournalError('unknown exact checkpoint tag: '+str(kind))


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _hash(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key {key!r}')
        result[key] = value
    return result


def _decode(data):
    def invalid_constant(value):
        raise ValueError(f'nonfinite JSON constant {value}')
    return json.loads(data, object_pairs_hook=_unique_pairs, parse_constant=invalid_constant)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending_', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class CandidateJournal:
    """Use as ``with CandidateJournal(path, binding, resume=...) as journal``.

    ``iter_cached()`` yields independently decoded ``(index, row)`` values.
    ``count`` is the complete prefix length; ``recovery`` reports any discarded
    or observed torn tail. Read-only mode requires resume and an existing lock
    file, takes the same exclusive nonblocking lock, and cannot append.
    """
    def __init__(self, path, binding, resume=False, read_only=False):
        if not isinstance(binding, dict) or not binding:
            raise CandidateJournalError('journal binding must be a nonempty dictionary')
        if read_only and not resume:
            raise CandidateJournalError('read_only journal requires resume=True')
        self.path = Path(path)
        self.binding = _decode(_encode(exact_json(binding)))
        self.binding_sha256 = _hash(self.binding)
        self.resume, self.read_only = bool(resume), bool(read_only)
        self._lock = self._stream = None
        self._active = self._failed = False
        self.count = 0
        self._last_hash = self.binding_sha256
        self.recovery = {'tail_bytes': 0, 'tail_sha256': None, 'tail_removed': False,
                         'valid_records': 0, 'backup': None, 'audit': None}

    def __enter__(self):
        if self._active or self._lock is not None:
            raise CandidateJournalError('journal context is already open')
        try:
            if self.resume:
                if not self.path.is_dir():
                    raise CandidateJournalError(f'missing journal directory: {self.path}')
                for name in ('lock', 'metadata.json', 'candidates.jsonl'):
                    if not (self.path/name).is_file() or (self.path/name).is_symlink():
                        raise CandidateJournalError(f'missing or unsafe journal file: {name}')
                self._lock = (self.path/'lock').open('rb')
            else:
                if self.path.exists() and (not self.path.is_dir() or any(self.path.iterdir())):
                    raise CandidateJournalError(f'new journal directory must be empty: {self.path}')
                self.path.mkdir(parents=True, exist_ok=True)
                self._lock = (self.path/'lock').open('xb')
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise CandidateJournalError(f'candidate journal is locked: {self.path}') from error
            if self.resume:
                self._validate_metadata()
            else:
                with (self.path/'candidates.jsonl').open('xb') as stream:
                    stream.flush(); os.fsync(stream.fileno())
                _atomic_write(self.path/'metadata.json', _encode({
                    'schema': SCHEMA, 'binding': self.binding,
                    'binding_sha256': self.binding_sha256})+b'\n')
                _sync_directory(self.path.parent)
            self._stream = (self.path/'candidates.jsonl').open('rb' if self.read_only else 'r+b', buffering=0)
            self._scan_prefix()
            self._failed = False
            self._active = True
            return self
        except CandidateJournalError:
            self.close()
            raise
        except Exception as error:
            self.close()
            raise CandidateJournalError(f'cannot open journal {self.path}: {error}') from error

    def _validate_metadata(self):
        try:
            data = _decode((self.path/'metadata.json').read_bytes())
            if set(data) != {'schema', 'binding', 'binding_sha256'} or data['schema'] != SCHEMA:
                raise ValueError('unsupported metadata schema')
            if _hash(data['binding']) != data['binding_sha256']:
                raise ValueError('binding checksum mismatch')
            if data['binding_sha256'] != self.binding_sha256 or _encode(data['binding']) != _encode(self.binding):
                raise ValueError('binding mismatch: parameters/schedule/source/input must be unchanged')
        except Exception as error:
            raise CandidateJournalError(f'invalid journal metadata: {error}') from error

    @staticmethod
    def _checked_record(data, index, previous):
        try:
            value = _decode(data)
            if set(value) != {'index', 'row', 'previous_sha256', 'sha256'}:
                raise ValueError('unexpected record fields')
            if type(value['index']) is not int or value['index'] != index:
                raise ValueError('duplicate, missing or nonconsecutive index')
            if value['previous_sha256'] != previous:
                raise ValueError('broken checksum chain')
            payload = {key: value[key] for key in ('index', 'row', 'previous_sha256')}
            if _hash(payload) != value['sha256']:
                raise ValueError('record checksum mismatch')
            restore_exact(value['row'])  # validate tags before accepting the prefix
            return value
        except Exception as error:
            raise CandidateJournalError(f'invalid complete journal record {index}: {error}') from error

    def _scan_prefix(self):
        self.count, self._last_hash = 0, self.binding_sha256
        self._stream.seek(0)
        while True:
            offset = self._stream.tell()
            line = self._stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                self.recovery.update(tail_bytes=len(line), tail_sha256=hashlib.sha256(line).hexdigest(),
                                     valid_records=self.count)
                if not self.read_only:
                    stem = 'tail_recovery_'+uuid.uuid4().hex
                    backup, audit = self.path/(stem+'.bin'), self.path/(stem+'.json')
                    self.recovery.update(backup=backup.name, audit=audit.name)
                    _atomic_write(backup, line)
                    _atomic_write(audit, _encode(self.recovery)+b'\n')
                    self._stream.truncate(offset)
                    os.fsync(self._stream.fileno())
                    self.recovery['tail_removed'] = True
                    _atomic_write(audit, _encode(self.recovery)+b'\n')
                break
            record = self._checked_record(line, self.count, self._last_hash)
            self.count += 1
            self._last_hash = record['sha256']
        self.recovery['valid_records'] = self.count
        self._stream.seek(0, os.SEEK_END)

    def _require_open(self):
        if not self._active or self._stream is None:
            raise CandidateJournalError('journal is not open')

    def append(self, index, row):
        self._require_open()
        if self.read_only:
            raise CandidateJournalError('cannot append to a read-only journal')
        if self._failed:
            raise CandidateJournalError('journal append previously failed; close and validate before continuing')
        if type(index) is not int or index != self.count:
            raise CandidateJournalError(f'expected next journal index {self.count}, got {index!r}')
        payload = {'index': index, 'row': exact_json(row), 'previous_sha256': self._last_hash}
        digest = _hash(payload)
        encoded = _encode(dict(payload, sha256=digest))+b'\n'
        try:
            remaining = memoryview(encoded)
            while remaining:
                written = self._stream.write(remaining)
                if not written:
                    raise OSError('short journal write')
                remaining = remaining[written:]
            os.fsync(self._stream.fileno())
        except Exception as error:
            self._failed = True
            raise CandidateJournalError(f'candidate journal append failed: {error}') from error
        self.count += 1
        self._last_hash = digest

    def iter_cached(self):
        self._require_open()
        count, previous = self.count, self.binding_sha256
        with (self.path/'candidates.jsonl').open('rb') as stream:
            for index in range(count):
                self._require_open()
                line = stream.readline()
                if not line.endswith(b'\n'):
                    raise CandidateJournalError('journal prefix changed after validation')
                record = self._checked_record(line, index, previous)
                previous = record['sha256']
                yield index, restore_exact(record['row'])

    def __len__(self):
        return self.count

    def close(self):
        self._active = False
        try:
            if self._stream is not None:
                self._stream.close()
        finally:
            self._stream = None
            if self._lock is not None:
                self._lock.close()  # releases flock; never unlink its inode
                self._lock = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
