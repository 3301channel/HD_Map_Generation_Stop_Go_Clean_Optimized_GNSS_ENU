#!/usr/bin/env python3
"""Score pure-LiDAR station poses against isolated CARLA truth."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def assignment(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected SESSION=station_truth.csv')
    name, path = text.split('=', 1)
    return name, Path(path).expanduser().resolve()


def percentile(values, value):
    return float(np.percentile(values, value)) if values else None


def angle_error(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('station_poses', type=Path)
    parser.add_argument('--truth', action='append', type=assignment, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--maximum-horizontal-p95', type=float, default=0.10)
    parser.add_argument('--maximum-yaw-p95-deg', type=float, default=0.50)
    args = parser.parse_args()
    truth = {}
    for session, path in args.truth:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                truth[(session, row['station_id'])] = row
    with args.station_poses.open(newline='') as stream:
        estimates = list(csv.DictReader(stream))
    horizontal = []; vertical = []; yaw_error = []; rows = []
    for estimate in estimates:
        key = (estimate['session'], estimate['station_id'])
        if key not in truth:
            raise ValueError(f'missing truth for {key}')
        expected = truth[key]
        dx = float(estimate['x']) - float(expected['x'])
        dy = float(estimate['y']) - float(expected['y'])
        dz = float(estimate['z']) - float(expected['z'])
        dyaw = math.degrees(angle_error(float(estimate['yaw']), float(expected['yaw'])))
        horizontal.append(math.hypot(dx, dy)); vertical.append(abs(dz)); yaw_error.append(dyaw)
        rows.append({'session': key[0], 'station_id': key[1],
                     'horizontal_error_m': horizontal[-1],
                     'vertical_error_m': vertical[-1], 'yaw_error_deg': dyaw})
    h95 = percentile(horizontal, 95); y95 = percentile(yaw_error, 95)
    report = {
        'method': 'direct comparison; map frame is Run01 first station',
        'truth_used_by_registration': False,
        'stations': len(rows),
        'horizontal_error_m': {
            'mean': float(np.mean(horizontal)), 'p95': h95, 'max': max(horizontal)},
        'vertical_error_m': {
            'mean': float(np.mean(vertical)), 'p95': percentile(vertical, 95),
            'max': max(vertical)},
        'yaw_error_deg': {
            'mean': float(np.mean(yaw_error)), 'p95': y95, 'max': max(yaw_error)},
        'thresholds': {
            'maximum_horizontal_p95_m': args.maximum_horizontal_p95,
            'maximum_yaw_p95_deg': args.maximum_yaw_p95_deg},
        'passed': h95 <= args.maximum_horizontal_p95 and y95 <= args.maximum_yaw_p95_deg,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    with args.output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
