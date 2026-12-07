#!/usr/bin/env python3
"""Build temporally stable station panoramas with an intra-station pose graph."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sensor_msgs_py import point_cloud2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import make_structured, write_pcd  # noqa: E402


def aggregate(keys, xyz, intensity, observations, temporal_support=None):
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]; xyz = xyz[order]
    intensity = intensity[order]; observations = observations[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    counts = np.add.reduceat(observations, starts)
    points = np.add.reduceat(xyz * observations[:, None], starts, axis=0) / counts[:, None]
    values = np.add.reduceat(intensity * observations, starts) / counts
    support = (np.maximum.reduceat(np.asarray(temporal_support)[order], starts)
               if temporal_support is not None else np.ones(len(starts)))
    return keys[starts], points, values, counts, support


def pack_keys(keys):
    keys = np.asarray(keys, dtype=np.int64)
    offset = 1 << 20
    shifted = keys + offset
    if np.any(shifted < 0) or np.any(shifted >= (1 << 21)):
        raise ValueError('voxel coordinate exceeds 21-bit temporal support encoding')
    return ((shifted[:, 0].astype(np.uint64) << np.uint64(42)) |
            (shifted[:, 1].astype(np.uint64) << np.uint64(21)) |
            shifted[:, 2].astype(np.uint64))


def temporal_counts(window_keys):
    packed = []
    windows = []
    for window, keys in sorted(window_keys.items()):
        if len(keys):
            value = np.unique(pack_keys(np.concatenate(keys)))
            packed.append(value)
            windows.append(np.full(len(value), window, dtype=np.uint32))
    if not packed:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint16), 0
    pairs = np.empty(sum(map(len, packed)), dtype=[('key', '<u8'), ('window', '<u4')])
    pairs['key'] = np.concatenate(packed)
    pairs['window'] = np.concatenate(windows)
    pairs = np.unique(pairs)
    keys, counts = np.unique(pairs['key'], return_counts=True)
    return keys, counts.astype(np.uint16), len(window_keys)


def load_calibration(path):
    if path is None:
        return (np.eye(4), 1.0, 0.0,
                (1.0, 0.0, 1.0, 0.0), {'status': 'implicit_identity'})
    data = json.loads(path.read_text())
    values = data.get('pan_axis', {}).get('axis_from_lidar_at_zero_row_major')
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError(f'{path}: pan axis calibration must contain a 4x4 matrix')
    transform = np.asarray(values, dtype=np.float64).reshape(4, 4)
    if not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError(f'{path}: invalid pan axis homogeneous transform')
    correction = data.get('range_correction') or {}
    scale = float(correction.get('scale', 1.0))
    bias = float(correction.get('bias_m', 0.0))
    if scale <= 0.0 or not np.isfinite([scale, bias]).all():
        raise ValueError(f'{path}: invalid range correction')
    angular = (data.get('intrinsics') or {}).get('angular_correction') or {}
    angular_values = (
        float(angular.get('azimuth_scale', 1.0)),
        float(angular.get('azimuth_bias_deg', 0.0)),
        float(angular.get('elevation_scale', 1.0)),
        float(angular.get('elevation_bias_deg', 0.0)),
    )
    if (angular_values[0] <= 0.0 or angular_values[2] <= 0.0 or
            not np.isfinite(angular_values).all()):
        raise ValueError(f'{path}: invalid angular correction')
    return transform, scale, bias, angular_values, data


def correct_range(xyz, scale, bias):
    distance = np.linalg.norm(xyz, axis=1)
    corrected = scale * distance + bias
    valid = (distance > 1e-6) & (corrected > 0.0)
    output = xyz[valid] * (corrected[valid] / distance[valid])[:, None]
    return output, valid


def correct_angles(xyz, correction):
    azimuth_scale, azimuth_bias, elevation_scale, elevation_bias = correction
    distance = np.linalg.norm(xyz, axis=1)
    horizontal = np.linalg.norm(xyz[:, :2], axis=1)
    azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    elevation = np.degrees(np.arctan2(xyz[:, 2], horizontal))
    azimuth = np.radians(azimuth_scale * azimuth + azimuth_bias)
    elevation = np.radians(elevation_scale * elevation + elevation_bias)
    radius_xy = distance * np.cos(elevation)
    return np.column_stack((radius_xy * np.cos(azimuth),
                            radius_xy * np.sin(azimuth),
                            distance * np.sin(elevation)))


def read_bag(record, args, range_scale, range_bias, angular_correction):
    bag = Path(record['bag'])
    topic = record['lidar_topic']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=record.get('storage_id', '')),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    if topic not in types:
        raise ValueError(f'{bag}: topic {topic!r} not found; available={sorted(types)}')
    message_type = get_message(types[topic])
    pieces = []
    window_keys = defaultdict(list)
    messages = raw_points = 0
    first_time = None
    while reader.has_next():
        name, serialized, bag_time = reader.read_next()
        if name != topic:
            continue
        if first_time is None:
            first_time = bag_time
        window = int((bag_time - first_time) / max(1, int(args.temporal_window * 1e9)))
        message = deserialize_message(serialized, message_type)
        fields = {field.name for field in message.fields}
        required = ['x', 'y', 'z']
        if not set(required).issubset(fields):
            raise ValueError(f'{bag}: PointCloud2 lacks x/y/z fields')
        names = required + (['intensity'] if 'intensity' in fields else [])
        values = np.asarray(point_cloud2.read_points_numpy(
            message, field_names=names, skip_nans=True))
        if values.dtype.names:
            xyz = np.column_stack([values[name] for name in required]).astype(np.float64)
            intensity = (np.asarray(values['intensity'], dtype=np.float64)
                         if 'intensity' in values.dtype.names else np.zeros(len(xyz)))
        else:
            values = values.reshape(-1, len(names))
            xyz = values[:, :3].astype(np.float64)
            intensity = values[:, 3].astype(np.float64) if len(names) == 4 else np.zeros(len(xyz))
        raw_points += len(xyz); messages += 1
        finite = np.all(np.isfinite(xyz), axis=1)
        xyz = xyz[finite]; intensity = intensity[finite]
        xyz, range_valid = correct_range(xyz, range_scale, range_bias)
        intensity = intensity[range_valid]
        xyz = correct_angles(xyz, angular_correction)
        distance = np.linalg.norm(xyz, axis=1)
        valid = (distance >= args.minimum_range) & (distance <= args.maximum_range)
        xyz = xyz[valid]; intensity = intensity[valid]
        if not len(xyz):
            continue
        fine_keys = np.floor(xyz / args.voxel_size).astype(np.int32)
        piece = aggregate(fine_keys, xyz, intensity, np.ones(len(xyz)))[0:4]
        pieces.append(piece)
        coarse_keys = np.floor(xyz / args.temporal_support_voxel).astype(np.int32)
        window_keys[window].append(np.unique(coarse_keys, axis=0))
    if not pieces:
        raise ValueError(f'{bag}: no usable LiDAR points')
    keys = np.concatenate([item[0] for item in pieces])
    coordinates = np.concatenate([item[1] for item in pieces])
    intensity = np.concatenate([item[2] for item in pieces])
    observations = np.concatenate([item[3] for item in pieces])
    _, coordinates, intensity, observations, _ = aggregate(
        keys, coordinates, intensity, observations)
    support_keys, support_values, windows_observed = temporal_counts(window_keys)
    required_windows = min(args.minimum_temporal_windows, windows_observed)
    point_support_keys = pack_keys(
        np.floor(coordinates / args.temporal_support_voxel).astype(np.int32))
    indices = np.searchsorted(support_keys, point_support_keys)
    found = indices < len(support_keys)
    found[found] &= support_keys[indices[found]] == point_support_keys[found]
    support = np.zeros(len(coordinates), dtype=np.uint16)
    support[found] = support_values[indices[found]]
    keep = support >= required_windows
    return (coordinates[keep], intensity[keep], observations[keep], support[keep],
            messages, raw_points, windows_observed, int(np.count_nonzero(~keep)))


def pan_transform(yaw_deg, axis_from_lidar):
    angle = math.radians(yaw_deg)
    rotation = np.eye(4)
    rotation[:3, :3] = [[math.cos(angle), -math.sin(angle), 0.0],
                        [math.sin(angle), math.cos(angle), 0.0],
                        [0.0, 0.0, 1.0]]
    return rotation @ axis_from_lidar


def apply_transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def cloud(points, voxel):
    value = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    value = value.voxel_down_sample(voxel)
    value.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=max(2.5 * voxel, 0.4), max_nn=50))
    return value


def register_view_pair(target_xyz, source_xyz, args):
    target = cloud(target_xyz, args.view_refinement_voxel)
    source = cloud(source_xyz, args.view_refinement_voxel)
    if min(len(target.points), len(source.points)) < 500:
        raise RuntimeError('view overlap has fewer than 500 downsampled points')
    result = o3d.pipelines.registration.registration_generalized_icp(
        source, target, args.view_refinement_distance, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
    if result.fitness < args.minimum_view_fitness or result.inlier_rmse > args.maximum_view_rmse:
        raise RuntimeError(
            f'intra-station edge rejected: fitness={result.fitness:.3f}, '
            f'rmse={result.inlier_rmse:.3f} m')
    return result.transformation, float(result.fitness), float(result.inlier_rmse)


def matrix_from_vector(value):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(value[3:]).as_matrix()
    matrix[:3, 3] = value[:3]
    return matrix


def optimize_view_graph(views, args):
    if args.no_refine_views or len(views) < 2:
        return [np.eye(4) for _ in views], [], {'enabled': False}
    edges = []
    for target in range(len(views)):
        source = (target + 1) % len(views)
        transform, fitness, rmse = register_view_pair(
            views[target]['xyz'], views[source]['xyz'], args)
        edges.append((target, source, transform, fitness, rmse))

    x0 = np.zeros(6 * (len(views) - 1), dtype=np.float64)

    def unpack(values):
        return [np.eye(4), *[matrix_from_vector(values[i:i + 6])
                            for i in range(0, len(values), 6)]]

    def residual(values):
        poses = unpack(values)
        chunks = []
        for target, source, measured, fitness, rmse in edges:
            predicted = np.linalg.inv(poses[target]) @ poses[source]
            error = np.linalg.inv(measured) @ predicted
            chunks.append(np.r_[error[:3, 3] / 0.10,
                                Rotation.from_matrix(error[:3, :3]).as_rotvec()
                                / math.radians(0.5)])
        # Indexed pan angles and calibrated lever arm are the primary model;
        # GICP only estimates small residual corrections.
        for pose in poses[1:]:
            chunks.append(0.2 * np.r_[pose[:3, 3] / 0.10,
                                      Rotation.from_matrix(pose[:3, :3]).as_rotvec()
                                      / math.radians(0.5)])
        return np.concatenate(chunks)

    result = least_squares(
        residual, x0, loss='soft_l1', f_scale=args.view_robust_loss_scale,
        max_nfev=200)
    poses = unpack(result.x)
    cycle = np.eye(4)
    for _, _, transform, _, _ in edges:
        cycle = cycle @ transform
    closure_translation = float(np.linalg.norm(cycle[:3, 3]))
    closure_rotation = float(np.degrees(
        Rotation.from_matrix(cycle[:3, :3]).magnitude()))
    if (closure_translation > args.maximum_view_closure_translation or
            closure_rotation > args.maximum_view_closure_rotation):
        raise RuntimeError(
            f'intra-station closure failed: {closure_translation:.3f} m, '
            f'{closure_rotation:.3f} deg')
    report_edges = [{
        'target_view': views[target]['view_id'],
        'source_view': views[source]['view_id'],
        'fitness': fitness, 'rmse_m': rmse,
        'matrix_row_major': transform.reshape(-1).tolist(),
    } for target, source, transform, fitness, rmse in edges]
    return poses, report_edges, {
        'enabled': True, 'optimizer_success': bool(result.success),
        'optimizer_cost': float(result.cost),
        'closure_translation_m': closure_translation,
        'closure_rotation_deg': closure_rotation,
    }


def load_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [item['capture_id'] for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{path}: duplicate capture_id')
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('session_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--voxel-size', type=float, default=0.05)
    parser.add_argument('--minimum-range', type=float, default=1.5)
    parser.add_argument('--maximum-range', type=float, default=120.0)
    parser.add_argument('--minimum-views', type=int, default=6)
    parser.add_argument('--temporal-support-voxel', type=float, default=0.10)
    parser.add_argument('--temporal-window', type=float, default=0.5)
    parser.add_argument('--minimum-temporal-windows', type=int, default=2)
    parser.add_argument('--view-refinement-voxel', type=float, default=0.20)
    parser.add_argument('--view-refinement-distance', type=float, default=0.50)
    parser.add_argument('--minimum-view-fitness', type=float, default=0.25)
    parser.add_argument('--maximum-view-rmse', type=float, default=0.30)
    parser.add_argument('--view-robust-loss-scale', type=float, default=0.20)
    parser.add_argument('--maximum-view-closure-translation', type=float, default=0.15)
    parser.add_argument('--maximum-view-closure-rotation', type=float, default=0.50)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--no-refine-views', action='store_true')
    args = parser.parse_args()
    if not 0.0 < args.voxel_size < args.maximum_range:
        parser.error('invalid voxel/range settings')
    session = args.session_dir.expanduser().resolve()
    records = load_records(session / 'captures.jsonl')
    grouped = defaultdict(list)
    station_order = []
    for record in records:
        if record['station_id'] not in grouped:
            station_order.append(record['station_id'])
        grouped[record['station_id']].append(record)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    calibration_path = args.calibration.expanduser().resolve() if args.calibration else None
    (axis_from_lidar, range_scale, range_bias, angular_correction,
     calibration) = load_calibration(calibration_path)
    if calibration_path:
        calibration_sha256 = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        recorded_hashes = {record.get('calibration_sha256') for record in records
                           if record.get('calibration_sha256')}
        if recorded_hashes and recorded_hashes != {calibration_sha256}:
            raise RuntimeError(
                'capture calibration checksum differs from processing calibration; '
                'do not silently reprocess with another calibration')
    else:
        calibration_sha256 = None
    summary = []
    for station_id in station_order:
        records_for_station = sorted(grouped[station_id], key=lambda item: item['view_id'])
        if len(records_for_station) < args.minimum_views:
            raise RuntimeError(
                f'{station_id}: {len(records_for_station)} views, requires {args.minimum_views}')
        views = []
        for record in records_for_station:
            (xyz, intensity, observations, temporal_support, messages, raw_points,
             temporal_windows, temporal_rejected) = read_bag(
                record, args, range_scale, range_bias, angular_correction)
            nominal = pan_transform(float(record['nominal_yaw_offset_deg']), axis_from_lidar)
            views.append({
                'view_id': record['view_id'], 'bag': record['bag'],
                'nominal_yaw_offset_deg': record['nominal_yaw_offset_deg'],
                'xyz': apply_transform(xyz, nominal), 'intensity': intensity,
                'observations': observations, 'temporal_support': temporal_support,
                'messages': messages, 'raw_points': raw_points,
                'temporal_windows': temporal_windows,
                'temporal_rejected_points': temporal_rejected,
                'nominal_matrix_row_major': nominal.reshape(-1).tolist(),
            })
        corrections, graph_edges, graph_report = optimize_view_graph(views, args)
        pieces = []
        view_report = []
        for view, correction in zip(views, corrections):
            coordinates = apply_transform(view['xyz'], correction)
            keys = np.floor(coordinates / args.voxel_size).astype(np.int32)
            pieces.append((keys, coordinates, view['intensity'],
                           view['observations'], view['temporal_support']))
            view_report.append({key: value for key, value in view.items()
                                if key not in {'xyz', 'intensity', 'observations',
                                               'temporal_support'}} | {
                'voxel_points_before_station_merge': len(coordinates),
                'correction_matrix_row_major': correction.reshape(-1).tolist(),
            })
        keys = np.concatenate([item[0] for item in pieces])
        xyz = np.concatenate([item[1] for item in pieces])
        intensity = np.concatenate([item[2] for item in pieces])
        observations = np.concatenate([item[3] for item in pieces])
        temporal_support = np.concatenate([item[4] for item in pieces])
        _, xyz, intensity, observations, temporal_support = aggregate(
            keys, xyz, intensity, observations, temporal_support)
        station_cloud = make_structured({
            'x': xyz[:, 0].astype('<f4'), 'y': xyz[:, 1].astype('<f4'),
            'z': xyz[:, 2].astype('<f4'), 'intensity': intensity.astype('<f4'),
            'observations': np.minimum(observations, 65535).astype('<u2'),
            'temporal_windows': np.minimum(temporal_support, 255).astype('<u1'),
        })
        path = write_pcd(output / f'{station_id}.pcd', station_cloud)
        summary.append({
            'station_id': station_id, 'physical_station_id': station_id,
            'cloud': str(path), 'points': len(station_cloud),
            'views': view_report, 'panorama_edges': graph_edges,
            'panorama_optimization': graph_report,
        })
        print(f'{station_id}: views={len(views)} points={len(station_cloud)} '
              f'closure={graph_report.get("closure_translation_m", 0):.3f} m')
    manifest = {
        'schema_version': 2,
        'session': records[0]['session'] if records else session.name,
        'coordinate_frame': 'station-local pan-axis frame; x follows V00, z is up',
        'uses_imu': False, 'uses_gnss': False, 'uses_vehicle_odometry': False,
        'collection_backend': 'hardware tripod native PointCloud2',
        'voxel_size_m': args.voxel_size,
        'temporal_filter': {
            'support_voxel_m': args.temporal_support_voxel,
            'window_seconds': args.temporal_window,
            'minimum_windows': args.minimum_temporal_windows,
        },
        'calibration_file': str(calibration_path) if calibration_path else None,
        'calibration_sha256': calibration_sha256,
        'calibration_status': calibration.get('status'),
        'environment_condition_sets': sorted({
            json.dumps(record.get('environment') or {}, sort_keys=True)
            for record in records}),
        'station_order': station_order,
        'stations': summary,
    }
    (output / 'station_clouds.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    with (output / 'station_clouds.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'station_id', 'physical_station_id', 'cloud', 'points', 'views',
            'closure_translation_m', 'closure_rotation_deg'])
        writer.writeheader()
        for item in summary:
            graph = item['panorama_optimization']
            writer.writerow({
                'station_id': item['station_id'],
                'physical_station_id': item['physical_station_id'],
                'cloud': item['cloud'], 'points': item['points'],
                'views': len(item['views']),
                'closure_translation_m': graph.get('closure_translation_m', 0.0),
                'closure_rotation_deg': graph.get('closure_rotation_deg', 0.0),
            })
    print(output / 'station_clouds.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
