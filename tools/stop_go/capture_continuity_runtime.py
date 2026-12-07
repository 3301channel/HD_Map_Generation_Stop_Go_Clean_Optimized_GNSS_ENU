"""Bind provisional capture segmentation to unchanged registration identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from capture_segments import build_segments, classify_geometry, load_inputs


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _key(row):
    return row['session'], row['station_id']


def prepare(args, nodes, state, output):
    """Verify/recompute annotations before using them to schedule any candidates."""
    path = getattr(args, 'capture_segments', None)
    if path is None:
        return lambda: None
    if args.graph_selection != 'joint':
        raise ValueError('--capture-segments requires --graph-selection joint')
    path = Path(path).resolve()
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    expected = getattr(args, 'capture_segments_sha256', None)
    if expected is not None and digest != expected:
        raise ValueError('capture segments SHA mismatch')
    report = json.loads(content)
    bindings = report['bindings']
    imported, anchors, config = load_inputs(bindings['import_report']['path'],
        bindings['anchors']['path'] if bindings.get('anchors') else None)
    config.update(report['config'])
    # Do not trust edited station labels, intervals or segment assignments.
    if build_segments(imported, anchors, config) != report:
        raise ValueError('capture segments do not match current bound import evidence')
    manifest_bindings = {item['session']: (str(Path(item['path']).resolve()), item['sha256'])
                         for item in bindings['station_manifests']}
    current = {session: (str(Path(manifest).resolve()), sha256(manifest))
               for session, manifest in args.session}
    if manifest_bindings != current:
        raise ValueError('capture segments station manifest set mismatch')
    rows = {_key(row): row for row in report['stations']}
    if len(rows) != len(nodes) or set(rows) != {(n.session, n.station_id) for n in nodes}:
        raise ValueError('capture segments station set mismatch')
    for node in nodes:
        row = rows[(node.session, node.station_id)]
        if (row['physical_station_id'] != node.physical_station_id or
                row['cloud_sha256'] != node.visibility_record.get('cloud_sha256') or
                row['source_content_sha256'] != node.visibility_record.get(
                    'source_provenance', {}).get('bag_content_sha256')):
            raise ValueError('capture segments node identity mismatch')
        node.capture_segment_id = row['planning_segment_id']
    bound = {'path': str(path), 'sha256': digest}
    args._capture_segments_binding = bound
    state['_capture_segments_report'] = report
    state['capture_segments'] = dict(bound, stations=len(nodes),
        planning_segments=sum(s['planning_segments'] for s in report['sessions']),
        suspected_boundaries=sum(b['status'] == 'suspected_break' for b in report['boundaries']),
        original_session_identity_preserved=True, independent_session_votes_added=False)
    inputs = [bound, bindings['import_report'], bindings.get('anchors'), *bindings['station_manifests']]

    def verify():
        for binding in inputs:
            if binding and sha256(binding['path']) != binding['sha256']:
                raise ValueError('capture segment evidence changed during registration: ' + binding['path'])

    state['_capture_segments_verifier'] = verify
    verify()
    write_geometry_report(state, nodes, [], output, final=False)
    return verify


def write_geometry_report(state, nodes, edges, output, *, final):
    """Only caller-validated final edges may confirm geometric connections.

    Final joint selection resolves the chosen local hypothesis under existing
    gates; this is not a proof of global uniqueness or historical driving order.
    Rejected/unfinished searches leave unknowns and retain all stations.
    """
    report = state.get('_capture_segments_report')
    if report is None:
        return
    state['_capture_segments_verifier']()
    by_index = {n.index: {'session': n.session, 'station_id': n.station_id} for n in nodes}
    rows = [{'target': by_index[e.target], 'source': by_index[e.source],
             'metrics': {'accepted': True, 'rejection_reasons': []},
             'selected': True, 'unique': True, 'all_gates_passed': True}
            for e in edges] if final else []
    result = classify_geometry(report, rows)
    result['registration_status'] = 'final_gates_passed' if final else 'not_finally_validated'
    result['selection_scope'] = 'selected joint hypothesis under unchanged gates; no global uniqueness claim'
    path = Path(output) / 'capture_segments_geometry.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    state['capture_segments'].update(geometry_report=str(path), geometry_report_sha256=sha256(path),
                                     registration_status=result['registration_status'])
