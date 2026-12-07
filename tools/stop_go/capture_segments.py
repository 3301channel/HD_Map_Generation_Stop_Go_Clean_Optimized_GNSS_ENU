#!/usr/bin/env python3
"""Conservative capture planning segments; never sessions, laps or proof of motion."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

DEFAULTS = {'minimum_jump_m': 40., 'typical_spacing_multiplier': 4., 'pause_seconds': 300.,
            'same_position_m': 5.}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _key(row):
    key = (row['session'], row['station_id'])
    if any(not isinstance(v, str) or not v for v in key):
        raise ValueError('session and station_id must be nonempty strings')
    return key


def _index(rows):
    result = {}
    for row in rows:
        key = _key(row)
        if key in result:
            raise ValueError('duplicate session/station identity: ' + '/'.join(key))
        result[key] = row
    return result


def _endpoint(key):
    return dict(zip(('session', 'station_id'), key))


def _interval(processing):
    values = [processing.get('first_kept_time_ns'), processing.get('last_kept_time_ns')]
    valid = all(type(v) is int and v >= 0 for v in values) and values[1] >= values[0]
    return values if valid else None


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('missing or invalid ' + name)
    return value


def _source(record):
    return record.get('source_provenance', record.get('processing', {}).get('source_provenance', {})).get('bag_content_sha256')


def _distance(a, b):
    if not a or not b or a.get('eligible') is not True or b.get('eligible') is not True:
        return None
    coords = [a.get(k) for k in ('latitude_deg', 'longitude_deg')] + [b.get(k) for k in ('latitude_deg', 'longitude_deg')]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in coords):
        raise ValueError('eligible GNSS anchor has invalid coordinates')
    if abs(coords[0]) > 90 or abs(coords[2]) > 90 or abs(coords[1]) > 180 or abs(coords[3]) > 180:
        raise ValueError('eligible GNSS coordinates outside geographic range')
    p, l, q, m = map(math.radians, coords)
    h = math.sin((q-p)/2)**2 + math.cos(p)*math.cos(q)*math.sin((m-l)/2)**2
    return 6371008.8 * 2 * math.asin(math.sqrt(min(1., max(0., h))))


def build_segments(import_report, anchors=None, config=None):
    """Pure builder. config supplies loaded station_manifests and path/SHA bindings.

    Import order is authoritative; timestamps audit that order rather than repair it.
    A planning segment is provisional and cannot be interpreted as an acquisition lap.
    """
    config = dict(config or {})
    limits = {k: config.get(k, v) for k, v in DEFAULTS.items()}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError('segment thresholds must be finite positive numbers')
    if import_report.get('status') != 'complete':
        raise ValueError('capture segments require a completed import')
    records = _index(import_report['bags'])
    manifests, bindings = config.get('station_manifests', {}), copy.deepcopy(config.get('bindings', {}))
    manifest_rows = []
    for session, manifest in manifests.items():
        if manifest.get('session') != session:
            raise ValueError('station manifest session mismatch')
        if any(row.get('session', session) != session for row in manifest['stations']):
            raise ValueError('station manifest row session mismatch')
        rows = [dict(row, session=session) for row in manifest['stations']]
        expected = [k[1] for k in records if k[0] == session]
        if [r['station_id'] for r in rows] != expected or manifest.get('station_order', expected) != expected:
            raise ValueError('station manifest order differs from import')
        manifest_rows.extend(rows)
    stations_by_key = _index(manifest_rows)
    if set(stations_by_key) != set(records):
        raise ValueError('station manifests must match every imported station exactly')
    anchor_rows = _index(anchors['stations']) if anchors is not None else {}
    if anchors is not None:
        bound = bindings.get('import_report', {})
        if anchors.get('status') != 'complete' or not bound.get('path') or not bound.get('sha256'):
            raise ValueError('anchors require a completed, bound import')
        if anchors.get('import_report') != bound['path'] or anchors.get('import_report_sha256') != bound['sha256']:
            raise ValueError('stale anchors: import path/SHA mismatch')
        if set(anchor_rows) != set(records):
            raise ValueError('anchors must match every imported station exactly')
    stations, groups = [], defaultdict(list)
    for key, record in records.items():
        manifest = stations_by_key[key]
        processing = record.get('processing', {})
        interval = _interval(processing)
        source_sha = _hash(_source(record), 'source_content_sha256')
        if _source(manifest) != source_sha:
            raise ValueError('station manifest source content mismatch')
        if manifest.get('physical_station_id') != record.get('physical_station_id'):
            raise ValueError('station manifest physical identity mismatch')
        for view in manifest.get('views', []):
            if _interval(view) != interval or view.get('bag') != record.get('bag'):
                raise ValueError('station manifest retained interval/bag mismatch')
        anchor = anchor_rows.get(key)
        if anchor is not None:
            if (anchor.get('processing_sha256') != _digest(processing)
                    or anchor.get('selected_interval_ns') != interval or _source(anchor) != source_sha
                    or anchor.get('bag') != record.get('bag')
                    or anchor.get('physical_station_id') != record.get('physical_station_id')):
                raise ValueError('stale anchors: station processing/source identity mismatch')
            if anchor.get('eligible') is True and (anchor.get('reasons') or anchors.get('datum_confirmed') is not True):
                raise ValueError('eligible anchor contradicts its quality/datum evidence')
        station = {**_endpoint(key), 'physical_station_id': record.get('physical_station_id'),
                   'cloud_sha256': _hash(manifest.get('cloud_sha256'), 'cloud_sha256'),
                   'source_content_sha256': source_sha, 'selected_interval_ns': interval,
                   'time_status': 'valid' if interval else 'evidence_insufficient'}
        if 'physical_id' in record:
            station['physical_id'] = record['physical_id']
        stations.append(station)
        groups[key[0]].append(station)
    boundaries, summaries = [], []
    for session, members in groups.items():
        distances = [_distance(anchor_rows.get(_key(a)), anchor_rows.get(_key(b))) for a, b in zip(members, members[1:])]
        # Suspected jumps cannot inflate the baseline used to detect themselves.
        usable = sorted(d for d in distances if d is not None and 0 < d <= limits['minimum_jump_m'])
        typical = ((usable[(len(usable)-1)//2] + usable[len(usable)//2])/2
                   if len(usable) >= 3 else None)
        threshold = max(limits['minimum_jump_m'], limits['typical_spacing_multiplier']*(typical or 0.))
        number = 1
        members[0]['planning_segment_id'] = f'{session}:segment_{number:04d}'
        for index, (a, b) in enumerate(zip(members, members[1:])):
            reasons, gap, distance = [], None, distances[index]
            ia, ib = a['selected_interval_ns'], b['selected_interval_ns']
            anomaly = ia is None or ib is None
            if not anomaly:
                gap = (ib[0]-ia[1])/1e9
                anomaly = gap < 0
            if anomaly:
                reasons.append('order_anomaly')
                b['time_status'] = 'evidence_insufficient'
            if gap is not None and gap >= limits['pause_seconds']:
                reasons.append('time_pause')
            if distance is None:
                reasons.append('gnss_evidence_insufficient')
            elif distance > threshold:
                reasons.append('gnss_distance_jump')
            else:
                reasons.append('gnss_proximity_does_not_confirm_geometry')
            same_position = distance is not None and distance <= limits['same_position_m']
            if 'time_pause' in reasons and same_position:
                reasons.append('same_position_time_pause_does_not_prove_break')
            suspicious = 'gnss_distance_jump' in reasons or ('time_pause' in reasons and not anomaly and not same_position)
            if suspicious or anomaly or 'time_pause' in reasons:
                number += 1
            b['planning_segment_id'] = f'{session}:segment_{number:04d}'
            boundaries.append({'target': _endpoint(_key(a)), 'source': _endpoint(_key(b)),
                               'status': 'suspected_break' if suspicious and not anomaly else 'evidence_insufficient',
                               'geometry_status': 'unknown', 'reasons': reasons, 'time_gap_s': gap,
                               'gnss_distance_m': distance, 'gnss_jump_threshold_m': threshold})
        summaries.append({'session': session, 'planning_segments': number, 'typical_station_spacing_m': typical})
    return {'schema_version': 1, 'status': 'complete', 'bindings': bindings, 'config': limits,
            'interpretation': 'Planning segments are provisional, not laps or sessions. Geometry confirms spatial connection only, never acquisition history.',
            'spacing_method': 'median of at least three eligible consecutive GNSS distances in (0, minimum_jump_m]; otherwise minimum threshold; jumps are suspected, never confirmed breaks',
            'stations': stations, 'boundaries': boundaries, 'sessions': summaries}


def classify_geometry(report, pair_rows, selected_pairs=None):
    """Return a copy with geometric evidence; no station is removed or renumbered.

    Pair endpoints are {session,station_id} or 'session/station_id'. A confirmation
    needs explicit all_gates_passed and unique on a row, accepted metrics without
    rejections, and selected=True or membership in explicit selected_pairs.
    """
    result = copy.deepcopy(report)
    known = _index(result['stations'])
    def endpoint(value):
        key = _key(value) if isinstance(value, dict) else tuple(value.split('/', 1))
        if key not in known:
            raise ValueError('geometry endpoint is not bound to this import')
        return key
    def pair(a, b):
        key = tuple(sorted((endpoint(a), endpoint(b))))
        if key[0] == key[1]:
            raise ValueError('self geometry edge is invalid')
        return key
    selected = None if selected_pairs is None else {pair(*p) for p in selected_pairs}
    rows = defaultdict(list)
    for row in pair_rows:
        rows[pair(row['target'], row['source'])].append(row)
    links = []
    for key, candidates in rows.items():
        winners = []
        for row in candidates:
            metrics = row.get('metrics', row)
            chosen = row.get('selected') is True if selected is None else key in selected
            if (chosen and row.get('all_gates_passed') is True and row.get('unique') is True
                    and metrics.get('accepted') is True and not metrics.get('rejection_reasons')
                    and not any(v is not True for v in row.get('gates', {}).values())):
                winners.append(row)
        confirmed = len(winners) == 1
        links.append({'target': _endpoint(key[0]), 'source': _endpoint(key[1]),
                      'geometry_status': 'confirmed_connected' if confirmed else 'unknown',
                      'reasons': ['selected_unique_geometry_passed_all_gates'] if confirmed else ['geometry_evidence_insufficient']})
    lookup = {pair(r['target'], r['source']): r for r in links}
    for boundary in result['boundaries']:
        link = lookup.get(pair(boundary['target'], boundary['source']))
        if not link or link['geometry_status'] != 'confirmed_connected':
            continue
        boundary['geometry_status'] = 'confirmed_connected'
        if 'gnss_distance_jump' in boundary['reasons']:
            boundary['reasons'].append('gnss_geometry_evidence_conflict')
        else:
            boundary['status'] = 'confirmed_geometric_connection'
            if 'time_pause' in boundary['reasons']:
                boundary['reasons'].append('time_pause_not_a_geometric_break')
    result['geometry_links'] = links
    return result


def _read(path):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    return json.loads(raw), {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def load_inputs(import_report_path, anchors_path=None):
    """Load current manifests and verify cloud bytes before invoking the pure builder."""
    report, report_binding = _read(import_report_path)
    anchors, anchor_binding = _read(anchors_path) if anchors_path is not None else (None, None)
    manifests, manifest_bindings = {}, []
    for session in report['sessions']:
        name = session['session']
        if name in manifests:
            raise ValueError('duplicate session manifest')
        path = Path(session['manifest'])
        if not path.is_absolute():
            path = Path(report_binding['path']).parent / path
        manifest, binding = _read(path)
        manifests[name] = manifest
        manifest_bindings.append(dict(binding, session=name))
        for station in manifest['stations']:
            cloud = Path(station['cloud'])
            if not cloud.is_absolute():
                cloud = path.parent / cloud
            digest = hashlib.sha256()
            with cloud.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != station.get('cloud_sha256'):
                raise ValueError('station cloud changed since import: ' + str(cloud))
    bindings = {'import_report': report_binding, 'anchors': anchor_binding,
                'station_manifests': manifest_bindings}
    for binding in [report_binding, anchor_binding, *manifest_bindings]:
        if binding and hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest() != binding['sha256']:
            raise ValueError('input changed while loading capture evidence')
    return report, anchors, {'station_manifests': manifests, 'bindings': bindings}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-report', type=Path, required=True)
    parser.add_argument('--anchors', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report, anchors, config = load_inputs(args.import_report, args.anchors)
    result = build_segments(report, anchors, config)
    output = args.output.resolve()
    protected = [v for v in config['bindings'].values() if isinstance(v, dict)] + config['bindings']['station_manifests']
    if output in {Path(v['path']) for v in protected}:
        raise ValueError('output would overwrite a bound input')
    for record in report['bags']:
        if output == Path(record['bag']).resolve() or output.is_relative_to(Path(record['bag']).resolve()):
            raise ValueError('output must be outside source bags')
    for session, manifest in config['station_manifests'].items():
        base = Path(next(v['path'] for v in config['bindings']['station_manifests'] if v['session'] == session)).parent
        if any(output == (base / s['cloud']).resolve() for s in manifest['stations']):
            raise ValueError('output would overwrite an imported cloud')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
