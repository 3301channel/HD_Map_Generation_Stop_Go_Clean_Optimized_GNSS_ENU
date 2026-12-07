"""Removal-only projection of exact pair journals; graph acceptance is never cached.

The preparation command reads each source journal once under its existing
exclusive lock. A newly checksummed package retains every surviving attempt,
including failed/ambiguous attempts. Runtime merges retries with the ordinary
recovery implementation and runs normal graph/final validation afterwards.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from candidate_journal import (CandidateJournal, CandidateJournalError, SCHEMA as JOURNAL_SCHEMA,
                               _decode, _encode, _hash, _atomic_write, exact_json, restore_exact)
from validation_provenance import checked_digest, digest, source_identity, valid_digest

SCHEMA = 'stop_go_removal_candidate_cache_v1'
PROJECT = Path(__file__).resolve().parents[2]
# These fields locate evidence or control execution, never change measurement gates.
RUNTIME_ARGUMENTS = {
    'output_dir', 'candidate_checkpoint_dir', 'resume_candidate_checkpoint',
    'migrated_candidate_cache', 'migrated_candidate_cache_sha256',
    'session', '_station_manifest_sha256', 'capture_segments', 'capture_segments_sha256',
    '_capture_segments_binding', 'cache_size', 'registration_workers',
}


def _require(condition, message):
    if not condition:
        raise ValueError('candidate cache migration: ' + message)


def _read(path, expected=None):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    _require(expected is None or (valid_digest(expected) and sha == expected),
             'checksum mismatch: ' + str(path))
    return _decode(raw), {'path': str(path), 'sha256': sha}


def _write(path, value):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.exists(), 'refusing to replace output: ' + str(path))
    _atomic_write(path, _encode(value) + b'\n')
    return {'path': str(path), 'sha256': digest(path)}


def _normal(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, (list, tuple)):
        return [_normal(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _normal(item) for key, item in value.items()}
    return value


def source_map(project):
    project = Path(project).resolve()
    files = []
    for folder, suffixes in [('tools', {'.py', '.cu', '.so'}), ('runtime', {'.py', '.so'})]:
        files.extend(p for p in (project / folder).rglob('*') if p.is_file() and p.suffix in suffixes
                     and 'tests' not in p.parts and '__pycache__' not in p.parts)
    return {str(p.relative_to(project)): digest(p) for p in sorted(files)}


def _policy(path, current_project):
    policy, binding = _read(path)
    _require(policy.get('schema_version') == 1 and
             isinstance(policy.get('current_source_sha256'), dict) and
             bool(policy['current_source_sha256']), 'missing pinned compatibility source map')
    _require(source_map(current_project) == policy['current_source_sha256'],
             'current sources differ from pinned compatibility policy')
    approved = policy.get('approved_legacy_source_sets', [])
    _require(isinstance(approved, list) and all(isinstance(item, dict) and
             isinstance(item.get('name'), str) and isinstance(item.get('source_sha256'), dict)
             and bool(item['source_sha256']) for item in approved), 'invalid approved legacy source sets')
    return policy, binding


def _approved_sources(sources, policy):
    _require(isinstance(sources, dict) and bool(sources) and
             all(valid_digest(sha) and not Path(name).is_absolute() and '..' not in Path(name).parts
                 for name, sha in sources.items()), 'invalid complete journal source map')
    if sources == policy['current_source_sha256']:
        return 'exact_current_sources'
    for approved in policy['approved_legacy_source_sets']:
        if sources == approved['source_sha256']:
            return approved['name']
    raise ValueError('candidate cache migration: journal sources are not an approved complete source set')


def _archive_sources(build, sources, policy, current_project, bindings):
    """Verify historical bytes in the immutable backup, not an upgraded checkout."""
    archive = None
    if sources == policy['current_source_sha256']:
        archive = Path(current_project).resolve()
    else:
        for approved in policy['approved_legacy_source_sets']:
            if sources == approved['source_sha256']:
                value = approved.get('archived_source_project')
                _require(isinstance(value, str) and Path(value).is_absolute(),
                         'approved legacy sources require an archived source project')
                archive = Path(value).resolve()
                break
    _require(archive is not None and source_map(archive) == sources,
             'archived original sources differ from complete journal source binding')
    hashes = dict(sources)
    hashes.update({'tools/' + name: sha for name, sha in build['source_sha256'].items()})
    for name, expected in hashes.items():
        file = (archive / name).resolve()
        _require(file.is_relative_to(archive), 'unsafe archived source path')
        bindings[str(file)] = checked_digest(file, expected, 'archived original build source')
    return str(archive)


class BufferedJournal:
    """Read-only, exclusive locked, single-pass exact journal validator.

    Unlike CandidateJournal.__enter__, this does not scan an unbuffered file
    and then scan it again. Complete malformed lines always fail closed. Torn
    tails are reported and ignored, never truncated or repaired in the source.
    """
    def __init__(self, path, expected_binding_sha256=None):
        self.path = Path(path).resolve()
        self.expected = expected_binding_sha256
        self.lock = self.stream = None
        self.receipt = None

    def __enter__(self):
        try:
            for name in ('lock', 'metadata.json', 'candidates.jsonl'):
                path = self.path / name
                _require(path.is_file() and not path.is_symlink(), 'missing/unsafe journal file: ' + str(path))
            self.lock = (self.path / 'lock').open('rb')
            try:
                fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('candidate cache migration: source journal is locked: ' + str(self.path)) from error
            metadata, self.metadata_binding = _read(self.path / 'metadata.json')
            _require(set(metadata) == {'schema', 'binding', 'binding_sha256'} and
                     metadata['schema'] == JOURNAL_SCHEMA and
                     metadata['binding_sha256'] == _hash(metadata['binding']), 'invalid journal metadata binding')
            _require(self.expected is None or self.expected == metadata['binding_sha256'],
                     'journal binding differs from expected package binding')
            self.encoded_binding = metadata['binding']
            self.binding = restore_exact(metadata['binding'])
            self.binding_sha256 = metadata['binding_sha256']
            self.stream = (self.path / 'candidates.jsonl').open('rb', buffering=8 * 1024 * 1024)
            self.stat = os.fstat(self.stream.fileno())
            return self
        except BaseException:
            self.close()
            raise

    def __iter__(self):
        _require(self.stream is not None and self.stream.tell() == 0 and self.receipt is None,
                 'journal must be read exactly once')
        sha = hashlib.sha256()
        count, previous, tail = 0, self.binding_sha256, b''
        for line in self.stream:
            sha.update(line)
            if not line.endswith(b'\n'):
                tail = line
                break
            record = CandidateJournal._checked_record(line, count, previous)
            previous = record['sha256']
            yield count, restore_exact(record['row'])
            count += 1
        after = os.fstat(self.stream.fileno())
        _require((self.stat.st_dev, self.stat.st_ino, self.stat.st_size, self.stat.st_mtime_ns) ==
                 (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
                 'source journal changed during locked read')
        checked_digest(self.metadata_binding['path'], self.metadata_binding['sha256'], 'journal metadata')
        self.receipt = dict(path=str(self.path), metadata_sha256=self.metadata_binding['sha256'],
            records_sha256=sha.hexdigest(), binding_sha256=self.binding_sha256, records=count,
            last_record_sha256=previous, torn_tail_bytes=len(tail),
            torn_tail_sha256=hashlib.sha256(tail).hexdigest() if tail else None)

    def close(self):
        if self.stream is not None:
            self.stream.close(); self.stream = None
        if self.lock is not None:
            self.lock.close(); self.lock = None

    def __exit__(self, *unused):
        self.close()


def _canonical_station(station, manifest):
    item = copy.deepcopy(station)
    for container, key in [(item, 'cloud'), (item.get('visibility', {}), 'manifest')]:
        if key in container:
            value = Path(container[key])
            container[key] = str((value if value.is_absolute() else manifest.parent / value).resolve())
    return item


def _order(manifest):
    names = [item['station_id'] for item in manifest['stations']]
    order = manifest.get('station_order') or names
    _require(len(names) == len(set(names)) and len(order) == len(names) and set(order) == set(names),
             'station order must contain every station exactly once')
    return order


def _label(row):
    return row['session'] + '/' + row['station_id']


def _station_evidence(station, bindings):
    """Validate raw arrays without constructing the five expensive ray KD trees."""
    from visibility_evidence import SCHEMA as RAW_SCHEMA, DEFAULT_FRAMES, object_sha256
    cloud = Path(station['cloud'])
    bindings[str(cloud)] = checked_digest(cloud, station['cloud_sha256'], 'retained station geometry')
    reference = station.get('visibility')
    _require(isinstance(reference, dict) and valid_digest(reference.get('sha256')),
             'retained station is missing raw visibility')
    raw, binding = _read(reference['manifest'], reference['sha256'])
    bindings[binding['path']] = binding['sha256']
    identity = {key: station[key] for key in ('session', 'station_id', 'physical_station_id')}
    provenance = station['source_provenance']
    _require(raw.get('schema') == RAW_SCHEMA and raw.get('identity') == identity and
             raw.get('geometry_sha256') == station['cloud_sha256'] and
             raw.get('source_provenance_sha256') == object_sha256(provenance) and
             raw.get('bag_content_sha256') == provenance['bag_content_sha256'],
             'raw sidecar identity/geometry/source differs')
    frames = raw.get('frames', [])
    _require(raw.get('frame_count') == DEFAULT_FRAMES and len(frames) == DEFAULT_FRAMES,
             'raw visibility requires all five frames')
    window = raw.get('receipt_window_ns')
    interval = raw.get('selected_receipt_interval_ns', [])
    limits = raw.get('range_filter_m', [])
    _require(type(window) is int and window > 0 and len(interval) == 2 and
             all(type(v) is int for v in interval) and interval[0] <= interval[1] and
             len(limits) == 2 and np.isfinite(limits).all() and 0 <= limits[0] < limits[1],
             'invalid raw visibility interval/range')
    receipts, windows, hashes, paths = [], [], [], set()
    for frame in frames:
        path = (Path(binding['path']).parent / frame['file']).resolve()
        _require(path.is_relative_to(Path(binding['path']).parent) and path not in paths,
                 'unsafe/duplicate raw frame path')
        paths.add(path)
        bindings[str(path)] = checked_digest(path, frame.get('sha256'), 'retained raw frame')
        receipt = frame.get('receipt_ns')
        _require(type(receipt) is int and interval[0] <= receipt <= interval[1] and
                 frame.get('receipt_window') == (receipt - interval[0]) // window and
                 frame.get('raw_frame_digest') in provenance['pointcloud_frame_sha256'] and
                 valid_digest(frame.get('serialized_payload_sha256')) and
                 isinstance(raw.get('frame_id'), str) and bool(raw['frame_id']) and
                 frame.get('frame_id') == raw['frame_id'] and type(frame.get('header_stamp_ns')) is int,
                 'raw frame provenance/receipt identity differs')
        points = np.load(path, allow_pickle=False, mmap_mode='r')
        _require(points.dtype.kind == 'f' and points.ndim == 2 and points.shape[1] == 3 and
                 np.isfinite(points).all() and len(points) == frame.get('valid_xyz_points'),
                 'invalid raw frame XYZ/count')
        distances = np.linalg.norm(points, axis=1)
        _require(not np.any((distances <= 1e-6) | (distances < limits[0]) | (distances > limits[1])),
                 'raw frame range differs')
        receipts.append(receipt); windows.append(frame['receipt_window']); hashes.append(frame['raw_frame_digest'])
    _require(receipts == sorted(set(receipts)) and len(set(windows)) == len(frames) and
             len(set(hashes)) == len(frames), 'raw frames must have distinct ordered receipts/windows/content')


def _source_import(build, build_path, bindings):
    _require(build.get('status') == 'failed' and build.get('stage') == 'registration',
             'source build must be a failed registration build')
    _require(not build.get('motion_priors') and not build.get('road_network') and
             not build.get('parameters', {}).get('motion_priors') and
             not build.get('parameters', {}).get('road_network'),
             'motion-prior/road-network subset migration is not supported')
    _require(valid_digest(build.get('import_report_sha256')), 'build lacks import SHA256')
    imported, import_binding = _read(build['import_report'], build['import_report_sha256'])
    _require(imported.get('status') == 'complete' and not imported.get('failures'), 'source import is incomplete')
    bindings[import_binding['path']] = import_binding['sha256']
    capture_ref = imported.get('capture_manifest')
    _require(isinstance(capture_ref, dict) and valid_digest(capture_ref.get('sha256')),
             'source import lacks bound capture manifest')
    capture, capture_binding = _read(capture_ref['path'], capture_ref['sha256'])
    bindings[capture_binding['path']] = capture_binding['sha256']
    stations, manifests, labels = [], [], []
    seen_names, seen_identity, seen_bags, seen_physical = set(), set(), set(), set()
    seen_content, seen_cloud = set(), set()
    for item in imported.get('sessions', []):
        name, path = item['session'], Path(item['manifest']).resolve()
        _require(name not in seen_names, 'duplicate source session')
        seen_names.add(name)
        expected = build.get('source_manifest_sha256', {}).get(str(path))
        _require(valid_digest(expected), 'build lacks station manifest SHA256')
        manifest, bound = _read(path, expected)
        bindings[bound['path']] = bound['sha256']
        _require(manifest.get('session') == name, 'session identity differs')
        canonical = {s['station_id']: _canonical_station(s, path) for s in manifest['stations']}
        order = _order(manifest)
        _require(item.get('stations') == len(order), 'session station count differs')
        for station_id in order:
            station = dict(canonical[station_id], session=name)
            identity = source_identity(station)
            key = identity['bag'], identity['bag_hash'], identity['cloud_hash']
            _require(key not in seen_identity and identity['bag'] not in seen_bags and
                     station['physical_station_id'] not in seen_physical and
                     identity['bag_hash'] not in seen_content and identity['cloud_hash'] not in seen_cloud,
                     'ambiguous duplicate bag/content/cloud or physical identity')
            seen_identity.add(key); seen_bags.add(identity['bag']); seen_physical.add(station['physical_station_id'])
            seen_content.add(identity['bag_hash']); seen_cloud.add(identity['cloud_hash'])
            stations.append(station); labels.append(_label(station))
        manifests.append((name, path, manifest))
    _require(bool(stations) and len(labels) == len(set(labels)), 'empty/duplicate source stations')
    station_map = dict(zip(labels, stations))
    for collection, kind in [(imported.get('bags', []), 'import'), (capture.get('bags', []), 'capture')]:
        _require(len(collection) == len(stations) and len({_label(r) for r in collection}) == len(stations),
                 kind + ' bag coverage differs')
        for row in collection:
            _require(_label(row) in station_map, kind + ' contains unknown station')
            station = station_map[_label(row)]
            _require(str(Path(row['bag']).resolve()) == station['source_provenance']['bag'] and
                     row.get('physical_station_id') == station['physical_station_id'], kind + ' bag identity differs')
            if kind == 'import':
                _require(row.get('source_provenance') == station['source_provenance'] and
                         row.get('processing', {}).get('source_provenance') == station['source_provenance'],
                         'import bag content provenance differs')
    return imported, import_binding, capture, capture_binding, stations, manifests


def _validate_journal_binding(binding, stations, manifests, build, policy, original=None):
    _require(binding.get('schema_version') == 1, 'unsupported journal binding')
    source_set = _approved_sources(binding.get('source_sha256'), policy)
    sources = binding['source_sha256']
    old_hashes = build.get('source_sha256', {})
    _require(bool(old_hashes) and 'stop_go/register_stations.py' in old_hashes,
             'source build lacks numerical source hashes')
    for key, value in old_hashes.items():
        if Path(key).suffix in {'.py', '.cu', '.so'}:
            _require(sources.get('tools/' + key) == value, 'build and journal source maps disagree: ' + key)
    parameters = binding.get('parameters')
    _require(isinstance(parameters, dict) and type(parameters.get('random_seed')) is int,
             'journal lacks explicit numerical parameters/seed')
    expected_sessions = [[name, str(path)] for name, path, unused in manifests]
    _require(parameters.get('session') == expected_sessions and
             parameters.get('_station_manifest_sha256') == build['source_manifest_sha256'],
             'journal session/manifest binding differs from source build')
    for key, value in build.get('parameters', {}).items():
        if key in parameters and key not in {'output_dir'}:
            _require(parameters[key] == value, 'build and journal parameters disagree: ' + key)
    identities = binding.get('station_identities', [])
    _require(len(identities) == len(stations), 'journal station identity count differs')
    files = binding.get('input_files_sha256', {})
    for index, (identity, station) in enumerate(zip(identities, stations)):
        record = _canonical_station(identity.get('record', {}), Path(station['cloud']).parent / 'unused')
        expected = {key: value for key, value in station.items() if key != 'session'}
        _require(identity.get('index') == index and identity.get('label') == _label(station) and
                 identity.get('cloud') == station['cloud'] and record == expected,
                 'journal station bag/content/cloud identity differs')
        _require(files.get(station['cloud']) == station['cloud_sha256'] and
                 files.get(station.get('visibility', {}).get('manifest')) == station.get('visibility', {}).get('sha256'),
                 'journal input geometry/raw binding differs')
    for name, path, unused in manifests:
        _require(files.get(str(path)) == build['source_manifest_sha256'][str(path)],
                 'journal input manifest binding differs')
    _require(set(files) == {str(path) for name, path, unused in manifests} |
             {s['cloud'] for s in stations} | {s['visibility']['manifest'] for s in stations},
             'journal has missing or unexpected input bindings')
    if original is not None:
        _require({k: v for k, v in binding.items() if k != 'schedule'} ==
                 {k: v for k, v in original.items() if k != 'schedule'},
                 'repair journal differs from base source/input/parameter/environment binding')
    return source_set


def _validate_scheduled_row(binding, index, row, stations):
    from joint_registration import pair_random_seed
    schedule = binding.get('schedule')
    _require(isinstance(schedule, list) and index < len(schedule), 'journal record exceeds schedule')
    item = schedule[index]
    target, source = item.get('target'), item.get('source')
    _require(type(target) is int and type(source) is int and 0 <= target < source < len(stations),
             'journal pair direction/indices invalid')
    task = item.get('task', {})
    seed = pair_random_seed(binding['parameters']['random_seed'], _label(stations[target]), _label(stations[source]))
    _require(task.get('target') == stations[target]['cloud'] and task.get('source') == stations[source]['cloud'] and
             type(task.get('seed')) is int and task['seed'] == seed and
             isinstance(row, dict) and set(row) == {'target', 'source', 'kind', 'target_label', 'source_label', 'metrics'} and
             row['target'] == target and row['source'] == source and row['kind'] == item.get('kind') and
             row['target_label'] == _label(stations[target]) and row['source_label'] == _label(stations[source]) and
             isinstance(row['metrics'], dict) and type(row['metrics'].get('pair_random_seed')) is int and
             row['metrics']['pair_random_seed'] == seed, 'journal pair identity/direction/seed differs from schedule')
    return item


class _PackageWriter:
    def __init__(self, path, binding):
        self.path = path
        path.mkdir()
        (path / 'lock').touch(exist_ok=False)
        self.binding = exact_json(binding)
        self.previous = _hash(self.binding)
        self.count = 0
        self.sha = hashlib.sha256()
        self.stream = (path / 'candidates.jsonl').open('xb', buffering=8 * 1024 * 1024)

    def append(self, row):
        payload = dict(index=self.count, row=exact_json(row), previous_sha256=self.previous)
        self.previous = _hash(payload)
        line = _encode(dict(payload, sha256=self.previous)) + b'\n'
        self.stream.write(line); self.sha.update(line); self.count += 1

    def finish(self):
        self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()
        metadata = _write(self.path / 'metadata.json', dict(schema=JOURNAL_SCHEMA, binding=self.binding,
                                                         binding_sha256=_hash(self.binding)))
        return dict(path=str(self.path), metadata_sha256=metadata['sha256'], records_sha256=self.sha.hexdigest(),
                    records=self.count, binding_sha256=_hash(self.binding), last_record_sha256=self.previous)


def _filtered_evidence(output, imported, capture, stations, manifests, retained, bindings, build):
    labels = {_label(stations[i]) for i in retained}
    capture = copy.deepcopy(capture)
    capture['bags'] = [row for row in capture['bags'] if _label(row) in labels]
    capture['sessions'] = {name: sum(row['session'] == name for row in capture['bags'])
                           for name, path, manifest in manifests if any(row['session'] == name for row in capture['bags'])}
    capture['description'] = 'Removal-only cache migration; original retained station labels and capture order'
    capture_binding = _write(output / 'capture_manifest.json', capture)
    projected = copy.deepcopy(imported)
    projected['bags'] = [row for row in projected['bags'] if _label(row) in labels]
    projected['capture_manifest'] = capture_binding
    projected['manifest'] = capture_binding['path']
    projected['sessions'] = []
    projected_manifest_bindings = {}
    for name, path, manifest in manifests:
        kept = [row for row in manifest['stations'] if name + '/' + row['station_id'] in labels]
        if not kept:
            continue
        filtered = copy.deepcopy(manifest)
        filtered['stations'] = [_canonical_station(row, path) for row in kept]
        filtered['station_order'] = [sid for sid in _order(manifest) if name + '/' + sid in labels]
        manifest_binding = _write(output / 'sessions' / name / 'station_clouds.json', filtered)
        projected_manifest_bindings[manifest_binding['path']] = manifest_binding['sha256']
        projected['sessions'].append(dict(session=name, manifest=manifest_binding['path'], stations=len(kept)))
    for key in ('expected_stations', 'completed_stations', 'successful_stations'):
        if key in projected:
            projected[key] = len(retained)
    import_binding = _write(output / 'import_report.json', projected)
    anchors_binding = config_binding = None
    gnss = build.get('gnss')
    if gnss:
        _require(valid_digest(gnss.get('config_sha256')) and valid_digest(gnss.get('anchors_sha256')),
                 'GNSS config/anchors lack source binding')
        config, original_config = _read(gnss['config'], gnss['config_sha256'])
        anchors, original_anchors = _read(gnss['anchors'], gnss['anchors_sha256'])
        for value in (original_config, original_anchors):
            bindings[value['path']] = value['sha256']
        _require(anchors.get('import_report_sha256') == build['import_report_sha256'] and
                 anchors.get('import_report') == build['import_report'] and
                 anchors.get('config_sha256') == gnss['config_sha256'], 'GNSS anchors bind different original evidence')
        _require(len(anchors.get('stations', [])) == len(stations) and
                 {_label(row) for row in anchors['stations']} == {_label(s) for s in stations},
                 'GNSS anchor station coverage differs')
        station_map = {_label(s): s for s in stations}
        for row in anchors['stations']:
            station = station_map[_label(row)]
            _require(row.get('source_provenance') == station['source_provenance'] and
                     row.get('physical_station_id') == station['physical_station_id'] and
                     str(Path(row['bag']).resolve()) == station['source_provenance']['bag'],
                     'GNSS anchor identity/provenance differs')
        config_path = output / 'gnss_config.json'
        _atomic_write(config_path, Path(original_config['path']).read_bytes())
        config_binding = {'path': str(config_path), 'sha256': digest(config_path)}
        _require(config_binding['sha256'] == original_config['sha256'], 'GNSS config changed while copying')
        anchors = copy.deepcopy(anchors)
        anchors['stations'] = [row for row in anchors['stations'] if _label(row) in labels]
        anchors.update(import_report=import_binding['path'], import_report_sha256=import_binding['sha256'],
                       config_path=config_binding['path'], config_sha256=config_binding['sha256'])
        anchors_binding = _write(output / 'gnss_anchors.json', anchors)
    return dict(filtered_import_report=import_binding, filtered_capture_manifest=capture_binding,
                filtered_gnss_anchors=anchors_binding, filtered_gnss_config=config_binding,
                filtered_capture_segments=None, station_manifest_sha256=projected_manifest_bindings)


def prepare_migration(build_report_path, exclude_bags, output_dir, compatibility_policy_path=None,
                      *, current_project=None):
    """Prepare a unique package only. Does not start registration or map building."""
    current_project = Path(current_project or PROJECT).resolve()
    policy_path = Path(compatibility_policy_path or current_project / 'config/cache_migration_compatibility.json').resolve()
    policy, policy_binding = _policy(policy_path, current_project)
    build, build_binding = _read(build_report_path)
    bindings = {build_binding['path']: build_binding['sha256'], policy_binding['path']: policy_binding['sha256']}
    imported, import_binding, capture, capture_binding, stations, manifests = _source_import(build, build_report_path, bindings)
    excluded = [str(Path(value).expanduser().resolve()) for value in exclude_bags]
    _require(bool(excluded) and len(excluded) == len(set(excluded)), 'exclusions must be explicit and unique')
    bags = [str(Path(station['source_provenance']['bag']).resolve()) for station in stations]
    _require(set(excluded) <= set(bags), 'unknown exclusion bag: ' + ', '.join(sorted(set(excluded) - set(bags))))
    removed = [i for i, bag in enumerate(bags) if bag in excluded]
    retained = [i for i in range(len(stations)) if i not in removed]
    _require(len(retained) >= 2, 'all-station/single-node subsets are not supported')
    _require(0 in retained, 'removing original root node 0 would change the map frame')
    output = Path(output_dir).expanduser().resolve()
    _require(not output.exists(), 'package output directory must be new and unique')
    _require(not output.is_relative_to(Path(build['output']).resolve()), 'package must not modify source output')
    _require(not any(output.is_relative_to(Path(bag)) for bag in bags), 'package must not modify an original bag')
    _require(not output.is_relative_to(current_project), 'package must be outside the current source project')
    for approved in policy['approved_legacy_source_sets']:
        archive = approved.get('archived_source_project')
        _require(not archive or not output.is_relative_to(Path(archive).resolve()),
                 'package must be outside archived source projects')
    output.mkdir(parents=True)
    print(f'cache migration: validating {len(retained)} retained station clouds and raw frames', flush=True)
    for done, i in enumerate(retained, 1):
        _station_evidence(stations[i], bindings)
        if done % 64 == 0 or done == len(retained):
            print(f'cache migration: validated station evidence {done}/{len(retained)}', flush=True)
    evidence = _filtered_evidence(output, imported, capture, stations, manifests, retained, bindings, build)
    checkpoint = Path(build['output']).resolve() / 'registration/candidate_checkpoint'
    failure, failure_binding = _read(Path(build['output']) / 'registration/registration_failure.json')
    bindings[failure_binding['path']] = failure_binding['sha256']
    _require(failure.get('status') == 'failed' and failure.get('station_poses_exported') is False,
             'source failure report is missing or exported accepted station poses')
    selection = failure.get('joint_selection', {})
    _require(selection.get('checkpoint_complete') is True and
             Path(selection.get('candidate_checkpoint', '')).resolve() == checkpoint and
             valid_digest(selection.get('checkpoint_binding_sha256')) and
             type(selection.get('checkpointed_pairs')) is int and
             selection['checkpointed_pairs'] == selection.get('initial_scheduled_pairs', selection['checkpointed_pairs']),
             'source failure report does not bind a complete base journal')
    phases = [dict(path=checkpoint, binding_sha256=selection['checkpoint_binding_sha256'],
                   records=selection['checkpointed_pairs'], plan=None)]
    automatic = selection.get('auto_connectivity')
    if automatic is not None:
        _require(automatic.get('status') == 'search_complete' and
                 automatic.get('quality_thresholds_changed') is False,
                 'source automatic repair must have completed with unchanged quality gates')
        for round_index, item in enumerate(automatic.get('rounds', []), 1):
            plan = item.get('plan', {}).get('pairs', [])
            _require(item.get('round') == round_index and item.get('completed') == len(plan),
                     'source automatic repair round is incomplete')
            if not plan:
                _require(round_index == len(automatic['rounds']), 'empty automatic repair round before final round')
                continue
            bound = item.get('checkpoint', {})
            expected_path = checkpoint / 'auto_connectivity' / ('round_' + str(round_index))
            _require(bound.get('checkpoint_complete') is True and
                     Path(bound.get('candidate_checkpoint', '')).resolve() == expected_path and
                     bound.get('checkpointed_pairs') == len(plan) and
                     valid_digest(bound.get('checkpoint_binding_sha256')),
                     'source failure report does not bind every completed repair journal')
            phases.append(dict(path=expected_path, binding_sha256=bound['checkpoint_binding_sha256'],
                               records=len(plan), plan=plan))
        _require(automatic.get('searches_completed') == sum(p['records'] for p in phases[1:]),
                 'source repair attempt inventory differs')
    auto_path = checkpoint / 'auto_connectivity'
    actual_rounds = set(auto_path.iterdir()) if auto_path.exists() else set()
    _require(actual_rounds == {p['path'] for p in phases[1:]},
             'missing or unexpected completed automatic-repair journal')
    mapping = {old: new for new, old in enumerate(retained)}
    labels = [_label(stations[i]) for i in retained]
    package_binding = dict(schema=SCHEMA, labels=labels,
        old_to_new_node_indices={str(old): new for old, new in mapping.items()},
        source_build_report=build_binding, source_import_report=import_binding,
        compatibility_policy=policy_binding)
    writer = _PackageWriter(output / 'candidate_journal', package_binding)
    receipts, original, keys, surviving, counts = [], None, set(), set(), []
    try:
        for phase, spec in enumerate(phases):
            path = spec['path']
            seen = set(); kept = dropped = 0
            with BufferedJournal(path, spec['binding_sha256']) as journal:
                _require(len(journal.binding.get('schedule', [])) == spec['records'],
                         'journal schedule length differs from completed source failure inventory')
                source_set = _validate_journal_binding(journal.binding, stations, manifests, build, policy, original)
                if original is None:
                    original = journal.binding
                    archived_source_project = _archive_sources(build, original['source_sha256'], policy, current_project, bindings)
                print(f'cache migration: reading phase {phase} ({spec["records"]} exact attempts)', flush=True)
                for ordinal, row in journal:
                    if ordinal and ordinal % 1000 == 0:
                        print(f'cache migration: phase {phase} read={ordinal} retained={kept} incident_removed={dropped}', flush=True)
                    schedule = _validate_scheduled_row(journal.binding, ordinal, row, stations)
                    key = row['target'], row['source']
                    _require(key not in seen, 'duplicate pair within a source journal schedule')
                    seen.add(key)
                    if phase:
                        _require(row['kind'] == 'auto_connectivity' and
                                 type(schedule['task'].get('height_yaw_candidates')) is int and
                                 schedule['task']['height_yaw_candidates'] >= original['parameters']['height_yaw_candidates'],
                                 'invalid automatic-repair search binding')
                    action = 'retry' if key in keys else 'add'
                    if phase:
                        planned = spec['plan'][ordinal]
                        _require((planned.get('target'), planned.get('source')) == key and
                                 planned.get('action') == action and planned.get('height_yaw_candidates') ==
                                 schedule['task']['height_yaw_candidates'],
                                 'source repair plan disagrees with checked schedule or retry chronology')
                    _require(phase or action == 'add', 'duplicate base pair')
                    keys.add(key)
                    if key[0] not in mapping or key[1] not in mapping:
                        dropped += 1
                        continue
                    projected = dict(row, target=mapping[key[0]], source=mapping[key[1]])
                    search = dict(target=projected['target'], source=projected['source'], action=action,
                                  height_yaw_candidates=schedule['task'].get('height_yaw_candidates', original['parameters']['height_yaw_candidates']),
                                  provenance='checked_original_journal_schedule', original_indices=list(key), original_round=phase)
                    writer.append(dict(row=projected, source_phase=phase, source_ordinal=ordinal,
                                       original_indices=list(key), search=search if phase else None))
                    surviving.add(key); kept += 1
                _require(journal.receipt['records'] == len(journal.binding['schedule']),
                         'source journal is incomplete for its bound schedule')
                receipts.append(dict(journal.receipt, compatible_source_set=source_set))
                bindings[journal.metadata_binding['path']] = journal.metadata_binding['sha256']
            counts.append(dict(phase=phase, records=kept + dropped, retained=kept, incident_removed=dropped))
        _require(len(keys) == selection.get('scheduled_pairs'),
                 'source completed unique pair inventory differs from reconstructed journals')
        candidate_journal = writer.finish()
    except BaseException:
        if not writer.stream.closed:
            writer.stream.close()
        raise
    files = {str(p.resolve()): digest(p) for p in output.rglob('*') if p.is_file() and
             p.name not in {'lock', 'candidates.jsonl'}}
    # The huge package stream was already hashed while writing, not reread.
    files[str(output / 'candidate_journal/candidates.jsonl')] = candidate_journal['records_sha256']
    manifest = dict(schema=SCHEMA, operation='remove_explicit_bags_reuse_original_measured_pairs',
        source_build_report=build_binding, source_failure_report=failure_binding, source_import_report=import_binding, source_capture_manifest=capture_binding,
        compatibility_policy=policy_binding, current_source_sha256=policy['current_source_sha256'],
        source_journals=receipts, archived_source_project=archived_source_project, source_files_sha256=bindings, files_sha256=files,
        candidate_journal=candidate_journal, labels=labels,
        old_to_new_node_indices={str(old): new for old, new in mapping.items()},
        removed_stations=[dict(original_index=i, label=_label(stations[i]), bag=bags[i],
                               bag_content_sha256=stations[i]['source_provenance']['bag_content_sha256'],
                               cloud_sha256=stations[i]['cloud_sha256']) for i in removed],
        retained_stations=[stations[i] for i in retained], retained_input_bag_paths=[bags[i] for i in retained],
        registration_parameters=original['parameters'], build_parameters=build['parameters'],
        original_environment=original.get('environment'), registration_environment=original.get('environment'), phase_counts=counts,
        retained_attempts=candidate_journal['records'], retained_pair_count=len(surviving),
        exact_arrays_preserved=True, original_labels_and_physical_ids_preserved=True,
        equivalent_to_fresh_subset_search=False, graph_accepted=False,
        graph_and_final_raw_checks_required=True, **evidence)
    # Last write is the only completion marker. Failed preparations have no manifest.
    return Path(_write(output / 'manifest.json', manifest)['path'])


def verify_cache_migration(manifest_path, expected_sha256=None, current_project=None, verify_inputs=True):
    manifest_path = Path(manifest_path).resolve()
    manifest, binding = _read(manifest_path, expected_sha256)
    _require(manifest.get('schema') == SCHEMA and manifest.get('graph_accepted') is False and
             manifest.get('graph_and_final_raw_checks_required') is True, 'unsupported/incomplete package manifest')
    policy, policy_binding = _policy(manifest['compatibility_policy']['path'], current_project or PROJECT)
    _require(policy_binding == manifest['compatibility_policy'] and
             policy['current_source_sha256'] == manifest['current_source_sha256'], 'compatibility policy changed')
    for path, expected in manifest['files_sha256'].items():
        file = Path(path).resolve()
        _require(file.is_relative_to(manifest_path.parent) and file != manifest_path,
                 'package artifact escapes package directory')
        checked_digest(file, expected, 'cache package artifact')
    if verify_inputs:
        for path, expected in manifest['source_files_sha256'].items():
            checked_digest(path, expected, 'cache migration source evidence')
    source_build, unused = _read(manifest['source_build_report']['path'], manifest['source_build_report']['sha256'])
    original_metadata, unused = _read(Path(manifest['source_journals'][0]['path']) / 'metadata.json',
                                     manifest['source_journals'][0]['metadata_sha256'])
    _require(original_metadata.get('schema') == JOURNAL_SCHEMA and
             _hash(original_metadata['binding']) == original_metadata.get('binding_sha256'),
             'original journal metadata no longer valid')
    original_binding = restore_exact(original_metadata['binding'])
    _approved_sources(original_binding['source_sha256'], policy)
    _require(manifest['build_parameters'] == source_build['parameters'] and
             manifest['registration_parameters'] == original_binding['parameters'] and
             manifest['registration_environment'] == manifest['original_environment'] == original_binding['environment'],
             'package parameters/environment differ from original bound build/journal')
    old_ids = original_binding['station_identities']
    mapping = manifest['old_to_new_node_indices']
    _require(all(isinstance(index, str) and index.isdecimal() and str(int(index)) == index for index in mapping),
             'noncanonical retained index key')
    indices = sorted(int(index) for index in mapping)
    _require(indices and indices[0] == 0 and
             [mapping[str(index)] for index in indices] == list(range(len(indices))) and
             len(indices) == len(manifest['retained_stations']), 'invalid retained index projection')
    for original_index, station in zip(indices, manifest['retained_stations']):
        _require(0 <= original_index < len(old_ids), 'unknown retained original index')
        identity = old_ids[original_index]
        _require(identity['label'] == _label(station) and identity['cloud'] == station['cloud'] and
                 _canonical_station(identity['record'], Path(station['cloud']).parent / 'unused') ==
                 {key: value for key, value in station.items() if key != 'session'},
                 'retained station identity differs from original journal')
    _require(len(manifest['labels']) == len(manifest['retained_stations']) >= 2 and
             manifest['labels'] == [_label(s) for s in manifest['retained_stations']] and
             manifest['retained_input_bag_paths'] == [str(Path(s['source_provenance']['bag']).resolve())
                                                     for s in manifest['retained_stations']],
             'package retained station identities differ')
    for key in ('filtered_import_report', 'filtered_capture_manifest', 'filtered_gnss_anchors', 'filtered_gnss_config'):
        ref = manifest.get(key)
        _require(ref is None or manifest['files_sha256'].get(ref['path']) == ref['sha256'],
                 'unbound filtered artifact: ' + key)
    return manifest


def _runtime_environment():
    import scipy
    import open3d
    return dict(python=sys.version, executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
                open3d=open3d.__version__, open3d_max_threads=(int(open3d.utility.get_max_threads())
                    if callable(getattr(open3d.utility, 'get_max_threads', None)) else None),
                thread_environment={name: os.environ.get(name) for name in
                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})


def _check_runtime(manifest, args, nodes, labels):
    _require(_runtime_environment() == manifest['registration_environment'],
             'numerical runtime/library/thread environment differs from original journal')
    _require(labels == dict(enumerate(manifest['labels'])) and len(nodes) == len(labels),
             'runtime labels/order differs from retained original stations')
    actual, expected = _normal(vars(args)), manifest['registration_parameters']
    # New optional recovery flags may be absent in historical metadata, but
    # cannot activate a second recovery mechanism during migration.
    for key in set(actual) | set(expected):
        if key in RUNTIME_ARGUMENTS:
            continue
        _require(actual.get(key) == expected.get(key), 'numerical registration parameter changed: ' + key)
    sessions = actual.get('session', [])
    _require({str(Path(path).resolve()): digest(path) for name, path in sessions} == manifest['station_manifest_sha256'] and
             actual.get('_station_manifest_sha256') == manifest['station_manifest_sha256'],
             'runtime projected session manifests differ')
    loaded = []
    for session, path in sessions:
        data, unused = _read(path, manifest['station_manifest_sha256'][str(Path(path).resolve())])
        items = {row['station_id']: row for row in data['stations']}
        loaded.extend(dict(_canonical_station(items[sid], Path(path)), session=session) for sid in _order(data))
    _require(loaded == manifest['retained_stations'], 'runtime station geometry/provenance/order differs')
    for index, (node, expected_station) in enumerate(zip(nodes, loaded)):
        _require(node.index == index and str(Path(node.cloud).resolve()) == expected_station['cloud'] and
                 node.physical_station_id == expected_station['physical_station_id'] and
                 node.session == expected_station['session'] and node.station_id == expected_station['station_id'],
                 'runtime node identity differs')
        record = _canonical_station(node.visibility_record, Path(node.manifest_dir) / 'unused')
        _require(record == {k: v for k, v in expected_station.items() if k != 'session'},
                 'runtime node raw visibility/content differs')


def load_migrated_pairs(reg, nodes, labels, args, state, cache):
    """Restore original surviving attempts and merge retries before fresh graph checks."""
    from candidate_recovery import merge_retry
    path = Path(args.migrated_candidate_cache).resolve()
    pin = getattr(args, 'migrated_candidate_cache_sha256', None)
    manifest = verify_cache_migration(path, pin)
    manifest_sha = digest(path)
    _check_runtime(manifest, args, nodes, labels)
    output = Path(args.output_dir).resolve()
    protected = [path.parent, Path(manifest['source_build_report']['path']).parent, PROJECT,
                 Path(manifest['archived_source_project'])]
    protected.extend(Path(bag) for bag in manifest['retained_input_bag_paths'])
    protected.extend(Path(item['bag']) for item in manifest['removed_stations'])
    _require(not any(output.is_relative_to(root.resolve()) for root in protected),
             'registration output must be separate from source bags/projects/results and package')
    rows, attempts = restore_migrated_pairs(reg, nodes, labels, args, manifest)
    def verify():
        verified = verify_cache_migration(path, manifest_sha)
        _check_runtime(verified, args, nodes, labels)
    old_cache_verify = getattr(cache, 'verify_visibility', None)
    def verify_visibility():
        if old_cache_verify is not None:
            old_cache_verify()
        verify()
    cache.verify_visibility = verify_visibility
    old_state_verify = state.get('_visibility_verifier')
    def final_verify():
        if old_state_verify is not None and old_state_verify != old_cache_verify:
            old_state_verify()
        verify_visibility()
    state['_visibility_verifier'] = final_verify
    state['_migrated_cache_verifier'] = verify
    state.setdefault('joint_selection', {}).update(scheduled_pairs=len(rows), cached_pairs=len(rows), additional_searches=0)
    state['joint_selection']['cache_migration'] = dict(manifest=str(path), manifest_sha256=manifest_sha,
        removed_stations=manifest['removed_stations'], phase_counts=manifest['phase_counts'],
        cached_pairs=len(rows), retained_attempts=attempts, exact_arrays_preserved=True,
        equivalent_to_fresh_subset_search=False, graph_accepted=False,
        all_graph_and_final_raw_checks_recomputed=True)
    return rows


def restore_migrated_pairs(reg, nodes, labels, args, manifest):
    """Restore a previously verified package with the exact journal codec."""
    from candidate_recovery import merge_retry
    rows, positions, attempts = [], {}, 0
    journal_spec = manifest['candidate_journal']
    with BufferedJournal(journal_spec['path'], journal_spec['binding_sha256']) as journal:
        _require(journal.binding.get('schema') == SCHEMA and journal.binding.get('labels') == manifest['labels'] and
                 journal.binding.get('old_to_new_node_indices') == manifest['old_to_new_node_indices'] and
                 journal.binding.get('source_build_report') == manifest['source_build_report'],
                 'package journal identity binding differs')
        mapping = {int(old): new for old, new in manifest['old_to_new_node_indices'].items()}
        previous_phase, previous_ordinal = -1, -1
        for ordinal, entry in journal:
            _require(isinstance(entry, dict) and set(entry) ==
                     {'row', 'source_phase', 'source_ordinal', 'original_indices', 'search'}, 'invalid migrated attempt')
            phase, old_ordinal = entry['source_phase'], entry['source_ordinal']
            _require(type(phase) is int and 0 <= phase < len(manifest['source_journals']) and
                     type(old_ordinal) is int and 0 <= old_ordinal < manifest['source_journals'][phase]['records'] and
                     (phase > previous_phase or (phase == previous_phase and old_ordinal > previous_ordinal)),
                     'migrated source chronology differs')
            previous_phase, previous_ordinal = phase, old_ordinal
            row = entry['row']; key = row['target'], row['source']
            original = entry['original_indices']
            _require(len(original) == 2 and all(i in mapping for i in original) and
                     key == tuple(mapping[i] for i in original) and 0 <= key[0] < key[1] < len(nodes) and
                     row['target_label'] == labels[key[0]] and row['source_label'] == labels[key[1]],
                     'migrated pair direction/identity differs')
            from joint_registration import pair_random_seed
            _require(row['metrics'].get('pair_random_seed') == pair_random_seed(
                     manifest['registration_parameters']['random_seed'], labels[key[0]], labels[key[1]]),
                     'migrated pair seed differs')
            if phase:
                _require(entry['search']['action'] == ('retry' if key in positions else 'add'),
                         'migrated retry chronology differs')
            if key in positions:
                _require(phase > 0, 'duplicate migrated base pair')
                previous = rows[positions[key]]
                previous['metrics'] = merge_retry(reg, previous['metrics'], row['metrics'], args, entry['search'])
            else:
                if phase:
                    row['metrics'] = dict(row['metrics'], recovery_search=entry['search'])
                positions[key] = len(rows); rows.append(row)
            attempts += 1
            if attempts % 1000 == 0:
                print(f'cache migration: restored {attempts}/{manifest["retained_attempts"]} exact attempts', flush=True)
        _require(journal.receipt['records_sha256'] == journal_spec['records_sha256'] and
                 attempts == manifest['retained_attempts'] and len(rows) == manifest['retained_pair_count'],
                 'migrated cache count/checksum differs')
    return rows, attempts
