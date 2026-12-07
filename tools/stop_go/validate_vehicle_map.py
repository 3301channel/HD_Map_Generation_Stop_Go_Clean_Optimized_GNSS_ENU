#!/usr/bin/env python3
"""Import independent stationary bags and validate a frozen vehicle map's geometry."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from validate_static_map import (evaluate_geometry, geometry_arguments, save_report, validation_status,
                                 check_declared_validation_coverage)
from validation_provenance import check_independence, digest, load_build_evidence, load_stations, read_bound_json


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_report', type=Path)
    parser.add_argument('validation_bag_root', nargs='?', type=Path)
    parser.add_argument('--manifest', type=Path, help='explicit validation bag list instead of a root directory')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--lidar-topic', default='/rslidar_points')
    parser.add_argument('--require-extended-fields', action='store_true')
    for name, default in (('voxel-size', .05), ('minimum-range', 1.5), ('maximum-range', 100.),
                          ('temporal-window', .5), ('minimum-temporal-fraction', .5)):
        parser.add_argument('--' + name, type=float, default=default)
    parser.add_argument('--minimum-temporal-windows', type=int, default=3)
    geometry_arguments(parser)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.validation_bag_root is None) == (args.manifest is None):
        parser.error('provide exactly one validation bag root or --manifest')
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    if any((parent / 'metadata.yaml').is_file() for parent in output.parents):
        parser.error('output must not be inside an input ROS 2 bag')
    output.mkdir(parents=True)
    report = {
        'schema_version': 5, 'status': 'failed', 'stage': 'build_evidence', 'passed': False,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'independence_verified': False, 'heldout_used_for_building': None,
        'geometry_passed': False, 'online_localization_verified': False, 'release_approved': False,
        'tested_map_kind': 'static_map',
        'validation_role': args.validation_role, 'recovery_method': args.recovery_method,
        'global_localization_method': args.global_localization_method,
        'validator_source_sha256': {str(path.relative_to(Path(__file__).resolve().parents[1])): digest(path)
            for path in sorted([*Path(__file__).resolve().parent.glob('*.py'),
                *(Path(__file__).resolve().parents[1] / 'hdmap_common').glob('*.py')])},
        'parameters': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'scope': 'independent stationary scan geometry and local GICP recovery at the supplied validation stations; does not certify unobserved operational areas, moving NDT localization or absolute accuracy',
    }
    try:
        evidence = load_build_evidence(args.build_report)
        references = None
        if args.global_localization_method == 'station-evidence':
            from localization_provenance import load_localization_references
            references, reference_audit = load_localization_references(evidence)
            report['localization_reference_evidence'] = reference_audit
        report.update(build_report=evidence['build_report_path'],
                      build_report_sha256=evidence['build_report_sha256'],
                      build_motion_priors_sha256=evidence['build_motion_priors_sha256'],
                      uses_build_motion_priors=False,
                      map=evidence['map'], map_sha256=evidence['map_sha256'])
        report['stage'] = 'import_validation_bags'
        command = [sys.executable, '-u', str(Path(__file__).with_name('import_vehicle_bags.py'))]
        if args.manifest:
            command.extend(['--manifest', str(args.manifest.expanduser().resolve())])
        else:
            command.append(str(args.validation_bag_root.expanduser().resolve()))
        command.extend(['--output-dir', str(output / 'stations'), '--lidar-topic', args.lidar_topic])
        for name in ('voxel-size', 'minimum-range', 'maximum-range', 'temporal-window',
                     'minimum-temporal-windows', 'minimum-temporal-fraction'):
            command.extend(['--' + name, str(getattr(args, name.replace('-', '_')))])
        if args.require_extended_fields:
            command.append('--require-extended-fields')
        if evidence.get('road_network_binding'):
            command.extend(['--road-network', evidence['road_network_binding']['path']])
        report['import_command'] = command
        save_report(output, report)
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS', '4')
        with (output / 'import.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'validation bag import failed; see {output / "import.log"}')
        import_path = output / 'stations' / 'import_report.json'
        imported, import_hash = read_bound_json(import_path)
        if imported.get('status') != 'complete':
            raise RuntimeError('validation bag import did not finish')
        if evidence.get('road_network_binding'):
            consumed = imported.get('road_network') or {}
            if (consumed.get('sha256') != evidence['road_network_binding']['sha256'] or
                    Path(consumed.get('path', '')).resolve() != Path(evidence['road_network_binding']['path']).resolve()):
                raise ValueError('validation import consumed a different road sampling plan')
        stations = []
        manifests = {}
        for item in imported['sessions']:
            path = Path(item['manifest']).resolve()
            manifests[str(path)] = digest(path)
            stations.extend(load_stations(path, manifests[str(path)]))
        report.update(validation_import_report=str(import_path), validation_import_sha256=import_hash,
                      validation_manifest_sha256=manifests)
        report['stage'] = 'independence'
        independence = check_independence(evidence['stations'], stations, evidence['map'])
        report['independence'] = independence
        if not independence['independence_verified']:
            report['heldout_used_for_building'] = bool(independence['overlaps'])
            if independence['overlaps']:
                raise ValueError('validation data overlaps building captures; use independently acquired bags')
            raise ValueError('validation captures reuse recorded content; copies cannot fill different road sampling items')
        report.update(independence_verified=True, heldout_used_for_building=False, stage='geometry')
        report['stage'] = 'declared_road_coverage'
        preflight = check_declared_validation_coverage(evidence, stations, report)
        if preflight is not None and not preflight['declared_coverage_passed']:
            report['road_coverage'] = preflight
            raise ValueError('declared validation road/turn sampling is incomplete or inconsistent')
        report['stage'] = 'geometry'
        save_report(output, report)
        report.update(evaluate_geometry(evidence['map'], stations, args, reference_stations=references)
                      if references is not None else evaluate_geometry(evidence['map'], stations, args))
        check_declared_validation_coverage(evidence, stations, report,
            accepted_labels={row['station'] for row in report.get('station_results', []) if row['accepted']})
        # Recheck frozen artifacts after the expensive reads, not just at start.
        final_evidence = load_build_evidence(args.build_report)
        if (final_evidence['build_report_sha256'] != evidence['build_report_sha256'] or
                final_evidence['map_sha256'] != evidence['map_sha256']):
            raise ValueError('frozen build changed during validation')
        if references is not None:
            _, final_reference_audit = load_localization_references(final_evidence)
            if final_reference_audit != reference_audit:
                raise ValueError('frozen localization references changed during validation')
        for path, expected in manifests.items():
            load_stations(path, expected)
        read_bound_json(import_path, import_hash, 'validation import report')
        report.update(status=validation_status(report),
                      passed=bool(report['geometry_passed'] and
                          (report.get('road_coverage') or {'declared_coverage_passed': True})['declared_coverage_passed']),
                      stage='complete')
    except Exception as error:
        report.update(status='failed', passed=False, geometry_passed=False,
                      baseline_single_scale_geometry_passed=False, error=str(error))
        print(f'Validation failed at {report["stage"]}: {error}', file=sys.stderr)
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save_report(output, report)
    print(f'{report["status"]}: {output / "validation_report.json"}', flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
