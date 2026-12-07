#!/usr/bin/env python3
"""Offline global scan relocalization against a frozen map and original observations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from global_localization import GlobalScanLocalizer
from local_recovery import json_safe, rigid_pose
from localization_provenance import load_localization_references
from validation_provenance import digest, load_build_evidence


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-report', type=Path, required=True)
    parser.add_argument('--cloud', type=Path, required=True, help='individual stationary scan in its original LiDAR frame')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--height-yaw-candidates', dest='global_height_yaw_candidates', type=int, default=24)
    for name, default in (
            ('coarse-voxel', .4), ('fine-voxel', .15), ('coarse-distance', 1.2),
            ('fine-distance', .4), ('minimum-fitness', .35), ('maximum-rmse', .25),
            ('minimum-observability-ratio', 1e-4), ('maximum-reciprocal-translation', .1),
            ('maximum-reciprocal-rotation', .5)):
        parser.add_argument('--' + name, type=float, default=default)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    scan = args.cloud.expanduser().resolve()
    if output.exists():
        parser.error('output already exists; choose a fresh output directory')
    if not scan.is_file():
        parser.error('query cloud does not exist')
    if any((parent / 'metadata.yaml').is_file() for parent in output.parents):
        parser.error('output must not be inside an input ROS 2 bag')
    output.mkdir(parents=True)
    report = {
        'schema_version': 1, 'status': 'failed', 'accepted': False,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'query_cloud': str(scan), 'query_sha256': digest(scan),
        'uses_query_pose_prior': False, 'uses_independent_pose_truth': False,
        'independent_validation_performed': False, 'online_localization_verified': False,
        'release_approved': False,
        'scope': 'global geometric estimate of one stationary scan; not a moving tracker, local recovery test or independent map acceptance',
        'source_sha256': {str(path.relative_to(Path(__file__).resolve().parents[1])): digest(path)
            for path in sorted([*Path(__file__).resolve().parent.glob('*.py'),
                *(Path(__file__).resolve().parents[1] / 'hdmap_common').glob('*.py')])},
    }
    try:
        evidence = load_build_evidence(args.build_report)
        references, audit = load_localization_references(evidence)
        report.update(build_report=evidence['build_report_path'],
                      build_report_sha256=evidence['build_report_sha256'],
                      map=evidence['map'], map_sha256=evidence['map_sha256'],
                      localization_reference_evidence=audit)
        names = ('coarse_voxel', 'fine_voxel', 'coarse_distance', 'fine_distance',
                 'minimum_fitness', 'maximum_rmse', 'minimum_observability_ratio',
                 'maximum_reciprocal_translation', 'maximum_reciprocal_rotation',
                 'global_height_yaw_candidates')
        options = SimpleNamespace(**{name: getattr(args, name) for name in names})
        report['parameters'] = vars(options)
        localizer = GlobalScanLocalizer(evidence['map'], references, options)
        result = localizer.localize(scan)
        report['estimate'] = json_safe({key: value for key, value in result.items()
                                        if key not in ('information', '_accepted_hypotheses')})
        final_evidence = load_build_evidence(args.build_report)
        _, final_audit = load_localization_references(final_evidence)
        if (final_evidence['build_report_sha256'] != evidence['build_report_sha256'] or
                final_evidence['map_sha256'] != evidence['map_sha256'] or final_audit != audit or
                digest(scan) != report['query_sha256']):
            raise ValueError('frozen map, station references or query changed during localization')
        report['accepted'] = bool(result['accepted'] and not result['rejection_reasons'])
        report['status'] = 'global_geometric_estimate' if report['accepted'] else 'rejected'
        if report['accepted']:
            transform = rigid_pose(result['transform'])
            # Only accepted, fully rechecked results receive a consumable pose.
            (output / 'pose.json').write_text(json.dumps({
                'map_from_scan': transform.tolist(),
                'map_sha256': evidence['map_sha256'], 'query_sha256': report['query_sha256'],
                'online_localization_verified': False}, indent=2, allow_nan=False) + '\n')
    except (KeyError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        report.update(status='failed', accepted=False, error=str(error))
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (output / 'localization_report.json').write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f'{report["status"]}: {output / "localization_report.json"}', flush=True)
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
