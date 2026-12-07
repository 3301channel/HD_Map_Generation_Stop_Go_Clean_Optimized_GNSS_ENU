#!/usr/bin/env python3
"""Fit map-to-survey control point transforms and report absolute deformation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def umeyama(source, target, with_scale):
    source_mean = source.mean(axis=0); target_mean = target.mean(axis=0)
    left = source - source_mean; right = target - target_mean
    covariance = right.T @ left / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = (np.sum(singular * sign) / np.mean(np.sum(left * left, axis=1))
             if with_scale else 1.0)
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('control_points_csv', type=Path,
                        help='CSV columns: id,map_x,map_y,map_z,survey_x,survey_y,survey_z')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--maximum-residual-p95-m', type=float, default=0.10)
    parser.add_argument('--maximum-residual-max-m', type=float, default=0.20)
    parser.add_argument('--maximum-scale-error-ppm', type=float, default=1000.0)
    args = parser.parse_args()
    with args.control_points_csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    fields = {'id', 'map_x', 'map_y', 'map_z', 'survey_x', 'survey_y', 'survey_z'}
    if len(rows) < 3 or not fields.issubset(rows[0]):
        raise ValueError('at least three 3D control points are required')
    source = np.asarray([[float(row[f'map_{axis}']) for axis in 'xyz'] for row in rows])
    target = np.asarray([[float(row[f'survey_{axis}']) for axis in 'xyz'] for row in rows])
    if np.linalg.matrix_rank(source - source.mean(axis=0)) < 2:
        raise ValueError('control points are collinear')
    scale, rotation, translation = umeyama(source, target, with_scale=False)
    aligned = source @ rotation.T + translation
    residual = np.linalg.norm(aligned - target, axis=1)
    similarity_scale, _, _ = umeyama(source, target, with_scale=True)
    matrix = np.eye(4); matrix[:3, :3] = rotation; matrix[:3, 3] = translation
    report = {
        'control_points': len(rows),
        'rigid_transform_row_major': matrix.reshape(-1).tolist(),
        'yaw_pitch_roll_deg': Rotation.from_matrix(rotation).as_euler(
            'zyx', degrees=True).tolist(),
        'similarity_scale_diagnostic': float(similarity_scale),
        'scale_error_ppm': float((similarity_scale - 1.0) * 1e6),
        'residual_mean_m': float(np.mean(residual)),
        'residual_p95_m': float(np.percentile(residual, 95)),
        'residual_max_m': float(np.max(residual)),
        'points': [{'id': row['id'], 'residual_m': float(value)}
                   for row, value in zip(rows, residual)],
    }
    report['thresholds'] = {
        'maximum_residual_p95_m': args.maximum_residual_p95_m,
        'maximum_residual_max_m': args.maximum_residual_max_m,
        'maximum_scale_error_ppm': args.maximum_scale_error_ppm,
    }
    report['passed'] = bool(
        report['residual_p95_m'] <= args.maximum_residual_p95_m and
        report['residual_max_m'] <= args.maximum_residual_max_m and
        abs(report['scale_error_ppm']) <= args.maximum_scale_error_ppm)
    output = args.output_dir.expanduser().resolve(); output.mkdir(parents=True, exist_ok=False)
    (output / 'control_point_validation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (output / 'map_to_survey_transform.txt').write_text('\n'.join(
        ' '.join(f'{value:.12g}' for value in row) for row in matrix) + '\n')
    (output / 'control_point_validation.md').write_text(
        '# 控制点验收\n\n'
        f'- 控制点：{len(rows)}\n'
        f'- 刚体配准残差P95：{report["residual_p95_m"]:.4f} m\n'
        f'- 最大残差：{report["residual_max_m"]:.4f} m\n'
        f'- 比例尺误差：{report["scale_error_ppm"]:.1f} ppm\n'
        f'- 结论：{"通过" if report["passed"] else "不通过"}\n')
    print(output / 'control_point_validation.json')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
