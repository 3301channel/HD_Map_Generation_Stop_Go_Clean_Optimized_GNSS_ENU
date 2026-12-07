#!/usr/bin/env python3
"""Generate an interlaced stop-go survey network on a closed route.

Run01 owns the regular S stations.  Run02 travels in the opposite direction
through half-spacing B stations and periodically revisits S anchors.  Run03 is
held out at quarter-spacing H stations and is never consumed by map building.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_polyline(path: Path) -> tuple[dict, np.ndarray]:
    data = json.loads(path.read_text())
    points = np.asarray([
        [float(p['x']), float(p['y']), float(p.get('z', 0.0))]
        for p in data.get('path', [])], dtype=np.float64)
    if len(points) < 3:
        raise ValueError('route requires at least three points')
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    points = points[keep]
    if np.linalg.norm(points[0] - points[-1]) > 1e-3:
        points = np.vstack((points, points[0]))
    return data, points


def interpolate_closed(points: np.ndarray, distances: np.ndarray, prefix: str):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    total = float(cumulative[-1])
    stations = []
    for index, raw_distance in enumerate(distances):
        distance = float(raw_distance % total)
        segment = min(np.searchsorted(cumulative, distance, side='right') - 1,
                      len(lengths) - 1)
        ratio = (distance - cumulative[segment]) / lengths[segment]
        point = points[segment] * (1.0 - ratio) + points[segment + 1] * ratio
        tangent = points[segment + 1] - points[segment]
        stations.append({
            'station_id': f'{prefix}{index:03d}',
            'station_family': prefix,
            'distance_along_route_m': distance,
            'x': float(point[0]), 'y': float(point[1]), 'z': float(point[2]),
            'reference_yaw_deg': math.degrees(math.atan2(tangent[1], tangent[0])),
        })
    return stations, total


def angular_overlap(offsets: list[float], fov_deg: float) -> float:
    values = sorted(value % 360.0 for value in offsets)
    gaps = [(values[(i + 1) % len(values)] - values[i]) % 360.0
            for i in range(len(values))]
    worst_gap = max(gaps)
    return max(0.0, (fov_deg - worst_gap) / fov_deg)


def adjacent_distances(order, stations):
    by_id = {item['station_id']: item for item in stations}
    points = np.asarray([[by_id[key]['x'], by_id[key]['y'], by_id[key]['z']]
                         for key in order])
    return np.linalg.norm(np.diff(np.vstack((points, points[0])), axis=0), axis=1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('route', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spacing', type=float, default=8.0)
    parser.add_argument('--tripod-height', type=float, default=1.8)
    parser.add_argument('--view-yaw-offsets', default='0,60,120,180,240,300')
    parser.add_argument('--horizontal-fov', type=float, default=120.0)
    parser.add_argument('--run02-offset-fraction', type=float, default=0.5)
    parser.add_argument('--run02-anchor-interval', type=int, default=5)
    parser.add_argument('--run03-offset-fraction', type=float, default=0.25)
    args = parser.parse_args()
    if args.spacing <= 0.0 or args.tripod_height <= 0.0:
        parser.error('spacing and tripod height must be positive')
    if not 0.0 < args.run02_offset_fraction < 1.0:
        parser.error('run02 offset fraction must be between zero and one')
    if not 0.0 < args.run03_offset_fraction < 1.0:
        parser.error('run03 offset fraction must be between zero and one')
    if args.run02_anchor_interval < 2:
        parser.error('run02 anchor interval must be at least two')
    offsets = [float(v) for v in args.view_yaw_offsets.split(',') if v.strip()]
    if len(offsets) < 3 or len({round(v % 360.0, 6) for v in offsets}) != len(offsets):
        parser.error('view yaw offsets require at least three unique directions')
    overlap = angular_overlap(offsets, args.horizontal_fov)
    if overlap < 0.40:
        parser.error(
            f'adjacent view angular overlap is only {100 * overlap:.1f}%; '
            'use six 60-degree views for a 120-degree LiDAR')

    route_path = args.route.expanduser().resolve()
    route, polyline = load_polyline(route_path)
    total = float(np.sum(np.linalg.norm(np.diff(polyline, axis=0), axis=1)))
    count = max(3, int(math.ceil(total / args.spacing)))
    actual_spacing = total / count
    base_distances = np.arange(count, dtype=np.float64) * actual_spacing
    run01, _ = interpolate_closed(polyline, base_distances, 'S')
    run02_unique, _ = interpolate_closed(
        polyline, base_distances + args.run02_offset_fraction * actual_spacing, 'B')
    heldout, _ = interpolate_closed(
        polyline, base_distances + args.run03_offset_fraction * actual_spacing, 'H')

    # Cross-session S anchors provide measured ties.  The B stations create
    # spatially independent viewpoints instead of repeating Run01 exactly.
    anchor_indices = sorted(set([0, *range(
        args.run02_anchor_interval, count, args.run02_anchor_interval)]))
    anchors = [run01[index] for index in anchor_indices]
    run02_pool = run02_unique + anchors
    reverse_sorted = sorted(
        run02_pool, key=lambda item: item['distance_along_route_m'], reverse=True)
    # S000 is both the map datum and first cross-session anchor.  On a closed
    # route the largest-distance B station is physically adjacent to it.
    run02_order = ['S000'] + [item['station_id'] for item in reverse_sorted
                              if item['station_id'] != 'S000']
    run01_order = [item['station_id'] for item in run01]
    run03_order = [item['station_id'] for item in heldout]
    physical = run01 + run02_unique + heldout
    distances = {
        name: adjacent_distances(order, physical)
        for name, order in (('run01', run01_order), ('run02', run02_order),
                            ('run03', run03_order))
    }
    maximum_step = max(float(np.max(value)) for value in distances.values())
    if maximum_step > 1.6 * actual_spacing:
        raise RuntimeError(
            f'interlaced plan contains a {maximum_step:.2f} m jump; '
            'check anchor ordering')

    output = {
        'schema_version': 2,
        'map': route.get('map'),
        'source_route': str(route_path),
        'source_route_sha256': sha256(route_path),
        'closed': True,
        'route_length_m': total,
        'requested_spacing_m': args.spacing,
        'actual_mean_spacing_m': actual_spacing,
        'tripod_height_m': args.tripod_height,
        'horizontal_fov_deg': args.horizontal_fov,
        'view_yaw_offsets_deg': offsets,
        'adjacent_view_angular_overlap_fraction': overlap,
        'physical_stations': physical,
        'sessions': {
            'run01': {
                'order': run01_order, 'travel_direction': 'forward',
                'role': 'regular mapping stations'},
            'run02': {
                'order': run02_order, 'travel_direction': 'reverse',
                'role': 'half-spacing mapping stations plus shared anchors',
                'offset_fraction': args.run02_offset_fraction,
                'shared_anchor_ids': [item['station_id'] for item in anchors]},
            'run03': {
                'order': run03_order,
                'travel_direction': 'heldout quarter-spacing stations',
                'role': 'heldout geometry validation only',
                'offset_fraction': args.run03_offset_fraction},
        },
        'session_step_distance_m': {
            name: {'minimum': float(np.min(value)),
                   'median': float(np.median(value)),
                   'maximum': float(np.max(value))}
            for name, value in distances.items()},
        'mapping_visibility_note': (
            'physical station coordinates and CARLA truth are collection/validation '
            'metadata only; pure-LiDAR registration does not read them'),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({
        'output': str(args.output.resolve()),
        'run01_stations': len(run01_order),
        'run02_stations': len(run02_order),
        'run02_unique_offset_stations': len(run02_unique),
        'run02_shared_anchors': len(anchors),
        'heldout_stations': len(run03_order),
        'route_length_m': total,
        'actual_mean_spacing_m': actual_spacing,
        'views_per_station': len(offsets),
        'adjacent_view_overlap_fraction': overlap,
        'maximum_session_step_m': maximum_step,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
