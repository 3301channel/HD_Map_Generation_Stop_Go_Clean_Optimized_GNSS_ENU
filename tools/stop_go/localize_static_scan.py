#!/usr/bin/env python3
"""Offline local GICP estimate from an explicit initial pose; not a ROS tracker."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import read_pcd, xyz
from local_recovery import MultiscaleLocalizer, json_safe, rigid_pose


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map', type=Path, required=True)
    p.add_argument('--cloud', type=Path, required=True)
    p.add_argument('--initial-pose', type=Path, required=True,
                   help='JSON containing map_from_scan: proper rigid 4x4 matrix; an approximate pose, not validation truth')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--maximum-correction-translation', type=float, default=3.)
    p.add_argument('--maximum-correction-rotation', type=float, default=15.)
    args = p.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        p.error('output already exists; choose a fresh output directory')
    paths = {key: getattr(args, key).expanduser().resolve() for key in ('map', 'cloud', 'initial_pose')}
    if any(path in output.parents for path in paths.values()):
        p.error('output must not be within an input path')
    for path in paths.values():
        if not path.is_file():
            p.error(f'missing input file: {path}')
    output.mkdir(parents=True)
    report = {'method': 'multiscale_gicp', 'status': 'failed', 'accepted': False,
              'input': {key: str(path) for key, path in paths.items()},
              'input_sha256': {key: sha(path) for key, path in paths.items()},
              'source_sha256': {str(path.relative_to(Path(__file__).resolve().parents[1])): sha(path)
                                for path in sorted([*Path(__file__).resolve().parent.glob('*.py'),
                                    *(Path(__file__).resolve().parents[1]/'hdmap_common').glob('*.py')])},
              'initial_pose_origin': 'user supplied; origin and actual accuracy are not verified',
              'online_localization_verified': False, 'release_approved': False}
    try:
        data = json.loads(paths['initial_pose'].read_text())
        initial = rigid_pose(data['map_from_scan'])
        clouds = {}
        for name in ('map', 'cloud'):
            _, raw = read_pcd(paths[name], mmap=True)
            clouds[name] = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz(raw)))
        localizer = MultiscaleLocalizer(clouds['cloud'], clouds['map'],
            maximum_correction_translation=args.maximum_correction_translation,
            maximum_correction_rotation=args.maximum_correction_rotation)
        report.update(json_safe(localizer.localize(initial)))
        if any(sha(path) != report['input_sha256'][name] for name, path in paths.items()):
            raise ValueError('input changed during localization')
        report['status'] = 'local_geometric_estimate' if report['accepted'] else 'rejected'
    except (KeyError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        report.update(accepted=False, status='failed', error=str(error))
    (output/'localization_report.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
    print(f'{report["status"]}: {output / "localization_report.json"}')
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
