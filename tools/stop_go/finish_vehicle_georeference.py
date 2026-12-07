#!/usr/bin/env python3
"""Finish geographic calibration of a completed map without rebuilding clouds."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from build_vehicle_map import attach_georeference, digest, write_json
from validation_provenance import read_bound_json


def validate_build(output):
    path = output / 'build_report.json'
    report, report_hash = read_bound_json(path)
    allowed = {'candidate_map_complete_georeference_pending', 'georeferenced_candidate_map_complete'}
    finished_geometry = report.get('status') in allowed and report.get('stage') == 'complete'
    geographic_failure_only = report.get('status') == 'failed' and report.get('stage') == 'georeference'
    if not (finished_geometry or geographic_failure_only):
        raise ValueError('geometric build must be complete before finishing GNSS calibration')
    maps, _ = read_bound_json(report['map_report'], report['map_report_sha256'])
    if maps.get('quality_passed') is not True or maps.get('status') != 'complete':
        raise ValueError('geometric map quality gates have not passed')
    for key, file in report['files'].items():
        if digest(file) != report['files_sha256'][key]:
            raise ValueError('map file changed after building: ' + key)
    if digest(report['station_poses']) != report['station_poses_sha256']:
        raise ValueError('station poses changed after map fusion')
    read_bound_json(report['gnss']['anchors'], report['gnss']['anchors_sha256'])
    return path, report, report_hash


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir', type=Path)
    p.add_argument('--lever-arm', nargs=3, type=float, required=True,
                   metavar=('X', 'Y', 'Z'), help='measured antenna offset in native LiDAR axes, metres')
    args = p.parse_args(argv)
    try:
        output = args.output_dir.resolve()
        report_path, report, original_hash = validate_build(output)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        attempt = output / 'georeference_attempts' / stamp
        attempt.mkdir(parents=True, exist_ok=False)
        artifact = attempt / 'georeference.json'
        command = [sys.executable, '-B', '-u', str(Path(__file__).with_name('gnss_georeference.py')),
                   '--poses', report['station_poses'], '--anchors', report['gnss']['anchors'],
                   '--map-file', report['files']['static_map'], '--output', str(artifact),
                   '--lever-arm', *map(str, args.lever_arm)]
        with (attempt / 'georeference.log').open('w') as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            raise ValueError(f'geographic calibration was not accepted; see {attempt}')
        # A concurrent/new build cannot be silently overwritten by this command.
        read_bound_json(report_path, original_hash, 'build report during geographic calibration')
        (attempt / 'previous_build_report.json').write_text(report_path.read_text())
        attach_georeference(report, artifact, 0)
        report['stage'] = 'complete'
        report.pop('error', None)
        report['georeference_finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, report)
        print(f'Accepted georeference: {artifact}')
        return 0
    except (ValueError, OSError, KeyError) as error:
        p.exit(1, str(error) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
