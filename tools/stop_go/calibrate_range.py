#!/usr/bin/env python3
"""Fit a robust LiDAR range scale and bias from surveyed target distances."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('measurements_csv', type=Path,
                        help='CSV columns: reference_m, measured_m')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-calibration', type=Path)
    parser.add_argument('--sensor-serial', required=True)
    parser.add_argument('--maximum-bias-m', type=float, default=0.03)
    parser.add_argument('--maximum-residual-p95-m', type=float, default=0.05)
    args = parser.parse_args()
    with args.measurements_csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'reference_m', 'measured_m'}
    if len(rows) < 10 or not rows or not required.issubset(rows[0]):
        raise ValueError('range calibration needs at least 10 reference_m/measured_m rows')
    reference = np.asarray([float(row['reference_m']) for row in rows])
    measured = np.asarray([float(row['measured_m']) for row in rows])
    if np.ptp(reference) < 10.0:
        raise ValueError('range references must span at least 10 m to estimate scale')
    result = least_squares(
        lambda value: value[0] * measured + value[1] - reference,
        np.asarray([1.0, 0.0]), loss='soft_l1', f_scale=0.02)
    scale, bias = result.x
    residual = scale * measured + bias - reference
    report = {
        'samples': len(rows), 'reference_min_m': float(np.min(reference)),
        'reference_max_m': float(np.max(reference)),
        'scale': float(scale), 'bias_m': float(bias),
        'residual_mean_m': float(np.mean(residual)),
        'residual_rmse_m': float(np.sqrt(np.mean(residual ** 2))),
        'residual_p95_m': float(np.percentile(np.abs(residual), 95)),
        'residual_max_m': float(np.max(np.abs(residual))),
        'optimizer_success': bool(result.success),
    }
    report['passed'] = bool(
        abs(report['bias_m']) <= args.maximum_bias_m and
        report['residual_p95_m'] <= args.maximum_residual_p95_m)
    report['thresholds'] = {
        'maximum_bias_abs_m': args.maximum_bias_m,
        'maximum_residual_p95_m': args.maximum_residual_p95_m,
    }
    calibration = (json.loads(args.base_calibration.read_text())
                   if args.base_calibration else {'schema_version': 1})
    calibration['sensor_serial'] = args.sensor_serial
    calibration['range_correction'] = {
        'scale': report['scale'], 'bias_m': report['bias_m'],
        'residual_p95_m': report['residual_p95_m'],
        'calibrated_utc': datetime.now(timezone.utc).isoformat(),
        'source_measurements': str(args.measurements_csv.resolve()),
    }
    calibration['range_calibration_report'] = report
    pan_ready = bool((calibration.get('pan_axis') or {}).get('calibrated_utc'))
    angular_ready = bool(
        (calibration.get('intrinsics') or {}).get(
            'angular_correction', {}).get('calibrated_utc'))
    calibration['status'] = (
        'hardware_calibrated'
        if report['passed'] and pan_ready and angular_ready
        else 'hardware_calibration_incomplete')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
