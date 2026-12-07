#!/usr/bin/env python3
"""Estimate the LiDAR-to-pan-axis transform from static target observations."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rz(degrees):
    value = math.radians(degrees)
    return np.asarray([[math.cos(value), -math.sin(value), 0.0],
                       [math.sin(value), math.cos(value), 0.0],
                       [0.0, 0.0, 1.0]])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('targets_csv', type=Path,
                        help='CSV columns: target_id,yaw_deg,x,y,z in LiDAR frame')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-calibration', type=Path, required=True)
    parser.add_argument('--axis-z-from-lidar-m', type=float, default=0.0,
                        help='Known vertical translation from LiDAR origin to pan axis origin')
    parser.add_argument('--maximum-residual-p95-m', type=float, default=0.03)
    args = parser.parse_args()
    with args.targets_csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'target_id', 'yaw_deg', 'x', 'y', 'z'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('invalid target observation CSV')
    target_names = sorted({row['target_id'] for row in rows})
    yaws = {round(float(row['yaw_deg']), 6) for row in rows}
    if len(target_names) < 3 or len(yaws) < 4:
        raise ValueError('pan calibration needs at least 3 targets observed at 4 pan angles')
    target_index = {name: index for index, name in enumerate(target_names)}
    observations = [(target_index[row['target_id']], float(row['yaw_deg']),
                     np.asarray([float(row['x']), float(row['y']), float(row['z'])]))
                    for row in rows]
    # Initial target coordinates use the nominal zero lever arm.
    initial_targets = np.zeros((len(target_names), 3))
    counts = np.zeros(len(target_names))
    for index, yaw, point in observations:
        initial_targets[index] += rz(yaw) @ point
        counts[index] += 1
    initial_targets /= counts[:, None]
    # Variables: mount rotvec, horizontal lever arm, one global point per target.
    x0 = np.r_[np.zeros(3), np.zeros(2), initial_targets.reshape(-1)]

    def residual(value):
        mount = Rotation.from_rotvec(value[:3]).as_matrix()
        translation = np.asarray([value[3], value[4], args.axis_z_from_lidar_m])
        targets = value[5:].reshape(-1, 3)
        pieces = []
        for index, yaw, point in observations:
            predicted = rz(yaw) @ (mount @ point + translation)
            pieces.append(predicted - targets[index])
        # Pan zero defines map x; constrain the otherwise unobservable common yaw.
        pieces.append(np.asarray([value[2] / math.radians(0.05)]))
        return np.concatenate(pieces)

    result = least_squares(residual, x0, loss='soft_l1', f_scale=0.02, max_nfev=500)
    errors = []
    value = result.x
    mount = Rotation.from_rotvec(value[:3]).as_matrix()
    translation = np.asarray([value[3], value[4], args.axis_z_from_lidar_m])
    targets = value[5:].reshape(-1, 3)
    for index, yaw, point in observations:
        errors.append(np.linalg.norm(rz(yaw) @ (mount @ point + translation) - targets[index]))
    matrix = np.eye(4); matrix[:3, :3] = mount; matrix[:3, 3] = translation
    report = {
        'samples': len(rows), 'targets': len(target_names), 'pan_angles': len(yaws),
        'residual_mean_m': float(np.mean(errors)),
        'residual_p95_m': float(np.percentile(errors, 95)),
        'residual_max_m': float(np.max(errors)),
        'optimizer_success': bool(result.success),
        'axis_from_lidar_at_zero_row_major': matrix.reshape(-1).tolist(),
    }
    report['passed'] = bool(
        report['residual_p95_m'] <= args.maximum_residual_p95_m)
    report['maximum_residual_p95_m'] = args.maximum_residual_p95_m
    calibration = json.loads(args.base_calibration.read_text())
    calibration['pan_axis'] = {
        'axis_from_lidar_at_zero_row_major': matrix.reshape(-1).tolist(),
        'residual_p95_m': report['residual_p95_m'],
        'calibrated_utc': datetime.now(timezone.utc).isoformat(),
        'source_measurements': str(args.targets_csv.resolve()),
    }
    calibration['pan_axis_calibration_report'] = report
    angular_ready = bool(
        (calibration.get('intrinsics') or {}).get(
            'angular_correction', {}).get('calibrated_utc'))
    if (calibration.get('range_correction', {}).get('calibrated_utc') and
            angular_ready and report['passed']):
        calibration['status'] = 'hardware_calibrated'
    else:
        calibration['status'] = 'hardware_calibration_incomplete'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
