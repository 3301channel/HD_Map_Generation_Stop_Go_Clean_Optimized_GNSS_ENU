#!/usr/bin/env python3
"""Fit global azimuth/elevation corrections from surveyed angular targets."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def fit_axis(measured, reference):
    result = least_squares(
        lambda value: value[0] * measured + value[1] - reference,
        np.asarray([1.0, 0.0]), loss='soft_l1', f_scale=0.02)
    corrected = result.x[0] * measured + result.x[1]
    return result.x, corrected - reference, result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'measurements_csv', type=Path,
        help=('CSV columns: reference_azimuth_deg,reference_elevation_deg,'
              'measured_azimuth_deg,measured_elevation_deg'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-calibration', type=Path, required=True)
    parser.add_argument('--maximum-residual-p95-deg', type=float, default=0.10)
    args = parser.parse_args()
    with args.measurements_csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    fields = {
        'reference_azimuth_deg', 'reference_elevation_deg',
        'measured_azimuth_deg', 'measured_elevation_deg'}
    if len(rows) < 12 or not fields.issubset(rows[0]):
        raise ValueError('angular calibration needs at least 12 complete rows')
    reference_az = np.asarray([float(row['reference_azimuth_deg']) for row in rows])
    reference_el = np.asarray([float(row['reference_elevation_deg']) for row in rows])
    measured_az = np.asarray([float(row['measured_azimuth_deg']) for row in rows])
    measured_el = np.asarray([float(row['measured_elevation_deg']) for row in rows])
    if np.ptp(reference_az) < 80.0 or np.ptp(reference_el) < 12.0:
        raise ValueError('targets must span at least 80 deg azimuth and 12 deg elevation')
    azimuth, az_error, az_result = fit_axis(measured_az, reference_az)
    elevation, el_error, el_result = fit_axis(measured_el, reference_el)
    combined = np.hypot(az_error, el_error)
    residual_p95 = float(np.percentile(combined, 95))
    report = {
        'samples': len(rows),
        'azimuth_scale': float(azimuth[0]),
        'azimuth_bias_deg': float(azimuth[1]),
        'elevation_scale': float(elevation[0]),
        'elevation_bias_deg': float(elevation[1]),
        'azimuth_residual_p95_deg': float(np.percentile(np.abs(az_error), 95)),
        'elevation_residual_p95_deg': float(np.percentile(np.abs(el_error), 95)),
        'residual_p95_deg': residual_p95,
        'residual_max_deg': float(np.max(combined)),
        'optimizer_success': bool(az_result.success and el_result.success),
        'passed': bool(residual_p95 <= args.maximum_residual_p95_deg),
        'maximum_residual_p95_deg': args.maximum_residual_p95_deg,
    }
    calibration = json.loads(args.base_calibration.read_text())
    intrinsics = calibration.setdefault('intrinsics', {})
    intrinsics['angular_correction'] = {
        'azimuth_scale': report['azimuth_scale'],
        'azimuth_bias_deg': report['azimuth_bias_deg'],
        'elevation_scale': report['elevation_scale'],
        'elevation_bias_deg': report['elevation_bias_deg'],
        'residual_p95_deg': residual_p95,
        'calibrated_utc': datetime.now(timezone.utc).isoformat(),
        'source_measurements': str(args.measurements_csv.resolve()),
    }
    calibration['angular_calibration_report'] = report
    range_ready = bool(
        (calibration.get('range_correction') or {}).get('calibrated_utc'))
    pan_ready = bool((calibration.get('pan_axis') or {}).get('calibrated_utc'))
    if range_ready and pan_ready and report['passed']:
        calibration['status'] = 'hardware_calibrated'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
