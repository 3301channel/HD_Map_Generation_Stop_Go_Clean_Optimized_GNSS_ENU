#!/usr/bin/env python3
"""Resolve one explicitly selected, accepted geographic map for display."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]


def _path(value, parent, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} requires a nonempty path')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else parent / path).resolve()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_display(target, *, loader=None):
    """Never search elsewhere or fall back to an older map on failure."""
    target = Path(target).expanduser().resolve()
    report = None
    report_path = None
    if target.is_dir():
        report_path = target / 'build_report.json'
        if not report_path.is_file():
            raise ValueError(f'{target}: build_report.json is missing; this map is not ready for display')
        report = json.loads(report_path.read_text())
        if not isinstance(report, dict):
            raise ValueError('build_report.json must be an object')
        reference = report.get('georeference')
        if (report.get('status') != 'georeferenced_candidate_map_complete'
                or not isinstance(reference, dict) or reference.get('accepted') is not True
                or reference.get('status') != 'accepted'):
            raise ValueError(f'{target}: geographic association is not complete and accepted '
                             f'(build status={report.get("status")!r}); no other map will be selected')
        georeference_path = _path(reference.get('path'), target, 'build georeference')
        expected = reference.get('sha256')
        if not isinstance(expected, str) or _sha256(georeference_path) != expected:
            raise ValueError('georeference file differs from its build_report SHA256 binding')
    elif target.is_file():
        georeference_path = target
    else:
        raise ValueError(f'{target}: select an existing result directory or georeference.json')

    if loader is None:
        sys.path.insert(0, str(PROJECT / 'tools' / 'stop_go'))
        from gnss_map_marker import load_bound_georeference
        loader = load_bound_georeference
    data = loader(georeference_path)
    # The original loader enforces accepted rigid3d/declared datum/scale=1 and verifies
    # the exact static map, station poses and GNSS anchors before returning.
    bindings = data['bindings']
    paths = {key: _path(bindings[key].get('path'), georeference_path.parent, key)
             for key in ('static_map', 'station_poses', 'anchors')}
    if report is not None:
        expected_paths = {
            'static_map': report.get('files', {}).get('static_map'),
            'station_poses': report.get('station_poses'),
            'anchors': report.get('gnss', {}).get('anchors'),
        }
        for key, path in expected_paths.items():
            if _path(path, report_path.parent, 'build ' + key) != paths[key]:
                raise ValueError(f'georeference {key} does not belong to the selected build')
    return dict(georeference=str(georeference_path), static_map=str(paths['static_map']),
                station_poses=str(paths['station_poses']), anchors=str(paths['anchors']),
                georeference_sha256=_sha256(georeference_path),
                build_report=str(report_path) if report_path else None,
                accepted=True, map_frame='map', display_position='GNSS antenna',
                datum=data.get('datum'), datum_reference_epoch=data.get('datum_reference_epoch'),
                datum_source=data.get('datum_source'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path, help='result directory or explicit georeference.json')
    parser.add_argument('--format', choices=('json', 'nul'), default='json')
    args = parser.parse_args(argv)
    try:
        resolved = resolve_display(args.target)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        parser.exit(2, f'GNSS display refused: {error}\n')
    if args.format == 'nul':
        for key in ('georeference', 'static_map'):
            sys.stdout.buffer.write(resolved[key].encode() + b'\0')
    else:
        print(json.dumps(resolved, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
