"""Bind validation to frozen build artifacts and detect reused source captures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


class ProvenanceError(ValueError):
    pass


GEOMETRIC_COMPLETE_STATUSES = frozenset({
    'candidate_map_complete',
    'candidate_map_complete_georeference_pending',
    'georeferenced_candidate_map_complete',
})


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def resolve_path(value, parent):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(parent) / path).resolve()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def checked_digest(path, expected, label):
    if not valid_digest(expected):
        raise ProvenanceError(f'{label}: missing SHA256 binding; rebuild/import with the current pipeline')
    actual = digest(path)
    if actual != expected:
        raise ProvenanceError(f'{label}: checksum mismatch: {path}')
    return actual


def read_bound_json(path, expected=None, label='JSON evidence'):
    """Parse exactly the bytes bound to the returned (and optionally checked) hash."""
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        if not valid_digest(expected):
            raise ProvenanceError(f'{label}: missing SHA256 binding')
        if actual != expected:
            raise ProvenanceError(f'{label}: checksum mismatch: {path}')
    return json.loads(raw), actual


def load_stations(manifest_path, expected_digest=None):
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest, _ = read_bound_json(manifest_path, expected_digest, 'station manifest')
    items = manifest.get('stations')
    if not isinstance(items, list) or not items:
        raise ProvenanceError(f'{manifest_path}: no station evidence')
    output = []
    for item in items:
        station = dict(item)
        if 'road_network' in manifest:
            station['_road_network_binding'] = manifest['road_network']
        station['session'] = manifest.get('session', '')
        station['cloud'] = str(resolve_path(station['cloud'], manifest_path.parent))
        checked_digest(station['cloud'], station.get('cloud_sha256'), 'station cloud')
        source_identity(station)
        output.append(station)
    return output


def source_identity(station):
    source = station.get('source_provenance')
    label = f"{station.get('session', '')}/{station.get('station_id', '')}"
    if not isinstance(source, dict) or source.get('schema_version') != 1:
        raise ProvenanceError(f'{label}: missing source_provenance; independent capture cannot be verified')
    bag = source.get('bag')
    files = source.get('storage_files_sha256')
    frames = source.get('pointcloud_frame_sha256')
    if (not isinstance(bag, str) or not bag or not isinstance(files, list) or not files or
            not isinstance(frames, list) or not frames or
            source.get('frame_hash_scope') != 'all_lidar_messages_before_trimming'):
        raise ProvenanceError(f'{label}: incomplete all-frame source identity')
    storage_hashes = [item.get('sha256') for item in files]
    if not all(valid_digest(x) for x in storage_hashes + frames):
        raise ProvenanceError(f'{label}: invalid source checksums')
    bag_hash = source.get('bag_content_sha256')
    if not valid_digest(bag_hash):
        raise ProvenanceError(f'{label}: missing bag content checksum')
    if not valid_digest(station.get('cloud_sha256')):
        raise ProvenanceError(f'{label}: missing station cloud checksum')
    return {'label': label, 'bag': str(Path(bag).expanduser().resolve()),
            'storage': set(storage_hashes), 'frames': set(frames),
            'bag_hash': bag_hash, 'cloud_hash': station['cloud_sha256'],
            'cloud': str(Path(station['cloud']).expanduser().resolve())}


def load_build_evidence(build_report_path, map_path=None):
    path = Path(build_report_path).expanduser().resolve()
    report, report_hash = read_bound_json(path)
    # Geographic association and static-map validation are independent gates.
    # A pending geographic calibration does not invalidate completed geometry;
    # an accepted geographic transform never grants release approval here.
    if report.get('status') not in GEOMETRIC_COMPLETE_STATUSES:
        raise ProvenanceError('build has not completed a candidate map; failed/partial/extraction builds cannot pass validation')
    files = report.get('files') or {}
    map_value = files.get('static_map')
    if not map_value:
        raise ProvenanceError('build report has no static map')
    frozen_map = resolve_path(map_value, path.parent)
    if map_path is not None and Path(map_path).expanduser().resolve() != frozen_map:
        raise ProvenanceError('requested map is not the static map bound to this build report')
    hashes = report.get('files_sha256') or {}
    frozen_hash = checked_digest(frozen_map, hashes.get('static_map'), 'frozen static map')
    # A prior is part of the frozen building evidence, never an initial pose
    # for held-out scans. Check the build's saved copy, not the mutable original.
    prior = report.get('motion_priors')
    frozen_prior = prior_hash = None
    if prior is not None:
        if not isinstance(prior, dict) or not isinstance(prior.get('path'), str) or not prior['path']:
            raise ProvenanceError('invalid frozen motion-prior binding')
        frozen_prior = resolve_path(prior['path'], path.parent)
        prior_hash = checked_digest(frozen_prior, prior.get('sha256'), 'frozen motion priors')
    import_path = resolve_path(report.get('import_report', ''), path.parent)
    if not valid_digest(report.get('import_report_sha256')):
        raise ProvenanceError('build import report: missing SHA256 binding')
    imported, import_hash = read_bound_json(import_path, report['import_report_sha256'], 'build import report')
    if imported.get('status') != 'complete':
        raise ProvenanceError('build import report is incomplete')
    manifests = imported.get('sessions') or []
    expected_manifests = report.get('source_manifest_sha256') or {}
    stations = []
    for item in manifests:
        manifest_path = resolve_path(item['manifest'], import_path.parent)
        expected = expected_manifests.get(str(manifest_path))
        if not valid_digest(expected):
            raise ProvenanceError(f'missing source manifest binding: {manifest_path}; rebuild with the current pipeline')
        stations.extend(load_stations(manifest_path, expected))
    if not stations:
        raise ProvenanceError('no building station evidence')
    network = network_binding = None
    binding = report.get('road_network')
    if binding is not None:
        from road_network import load_network, audit_coverage
        if (not isinstance(binding, dict) or not isinstance(binding.get('path'), str) or
                not binding['path'] or not valid_digest(binding.get('sha256'))):
            raise ProvenanceError('invalid frozen road network binding')
        network_path = resolve_path(binding['path'], path.parent)
        network, network_binding = load_network(network_path, binding.get('sha256'))
        for station in stations:
            declared_binding = station.get('_road_network_binding')
            if declared_binding is not None and (not isinstance(declared_binding, dict) or
                    declared_binding.get('sha256') != network_binding['sha256']):
                raise ProvenanceError('building station manifest declares a different road sampling plan')
        consumed = imported.get('road_network') or {}
        if (consumed.get('sha256') != network_binding['sha256'] or
                resolve_path(consumed.get('path', ''), import_path.parent) != network_path):
            raise ProvenanceError('building import consumed a different road sampling plan')
        declared = audit_coverage(network, stations, 'mapping')
        if not declared['declared_coverage_passed']:
            raise ProvenanceError('frozen building stations do not satisfy their declared road/turn sampling plan')
        coverage_path = resolve_path(report.get('road_coverage_report', ''), path.parent)
        checked_digest(coverage_path, report.get('road_coverage_report_sha256'), 'building road sampling report')
        coverage_bytes = coverage_path.read_bytes()
        if hashlib.sha256(coverage_bytes).hexdigest() != report.get('road_coverage_report_sha256'):
            raise ProvenanceError('building road sampling report changed while reading')
        if json.loads(coverage_bytes) != declared:
            raise ProvenanceError('building road sampling report differs from frozen source assignments')
    elif imported.get('road_network') is not None or any('coverage' in station for station in stations):
        raise ProvenanceError('road assignments exist without a frozen road-network binding')
    return {'build_report': report, 'build_report_path': str(path),
            'build_report_sha256': report_hash, 'map': str(frozen_map),
            'map_sha256': frozen_hash, 'import_report': str(import_path),
            'import_report_sha256': import_hash, 'stations': stations,
            'road_network': network, 'road_network_binding': network_binding,
            'build_motion_priors_path': str(frozen_prior) if frozen_prior is not None else None,
            'build_motion_priors_sha256': prior_hash}


def check_independence(build_stations, heldout_stations, map_path=None):
    if not build_stations or not heldout_stations:
        raise ProvenanceError('both build and held-out sources are required')
    build = [source_identity(item) for item in build_stations]
    heldout = [source_identity(item) for item in heldout_stations]

    def shared_capture_reasons(left, right):
        reasons = []
        if left['bag'] == right['bag']:
            reasons.append('same_bag_path')
        if left['bag_hash'] == right['bag_hash']:
            reasons.append('same_bag_content')
        if left['storage'] & right['storage']:
            reasons.append('shared_storage_file_content')
        if left['frames'] & right['frames']:
            reasons.append('shared_pointcloud_frames')
        if left['cloud_hash'] == right['cloud_hash']:
            reasons.append('identical_station_cloud')
        return reasons

    overlaps = []
    for test in heldout:
        if map_path is not None and test['cloud'] == str(Path(map_path).resolve()):
            overlaps.append({'heldout': test['label'], 'reason': 'heldout_cloud_is_map'})
        for train in build:
            reasons = shared_capture_reasons(test, train)
            if reasons:
                overlaps.append({'heldout': test['label'], 'building': train['label'], 'reasons': reasons})
    # Renaming/repacking a held-out capture or assigning another road/physical
    # label must not manufacture an independent validation observation.
    duplicates = []
    for index, test in enumerate(heldout):
        for earlier in heldout[:index]:
            reasons = shared_capture_reasons(test, earlier)
            if reasons:
                duplicates.append({'heldout': test['label'], 'duplicate_of': earlier['label'],
                                   'reasons': reasons})
    return {'independence_verified': not overlaps and not duplicates, 'overlaps': overlaps,
            'duplicate_validation_captures': duplicates,
            'validation_captures_unique': not duplicates,
            'building_stations': len(build), 'heldout_stations': len(heldout),
            'method': 'canonical paths, storage-content, all pre-trim PointCloud2 frame content and station-cloud SHA256',
            'scope': 'checks build-versus-validation reuse and reuse within validation captures; no shared recorded content does not prove physical or statistical independence of capture routes'}
