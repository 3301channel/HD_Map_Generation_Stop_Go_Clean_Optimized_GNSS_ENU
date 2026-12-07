#!/usr/bin/env python3
"""Collect stationary multi-view CARLA LiDAR submaps without a vehicle actor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np

carla_root = os.environ.get('CARLA_ROOT')
if carla_root:
    sys.path.insert(0, str(Path(carla_root) / 'PythonAPI' / 'carla'))
import carla  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import make_structured, write_pcd  # noqa: E402


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rotation_z(degrees):
    value = math.radians(degrees)
    return np.array([[math.cos(value), -math.sin(value), 0.0],
                     [math.sin(value), math.cos(value), 0.0],
                     [0.0, 0.0, 1.0]])


def geodetic_to_ecef(latitude, longitude, altitude):
    semi_major = 6378137.0
    eccentricity_squared = 6.69437999014e-3
    sin_latitude = math.sin(latitude)
    prime_vertical = semi_major / math.sqrt(
        1.0 - eccentricity_squared * sin_latitude * sin_latitude)
    return np.array([
        (prime_vertical + altitude) * math.cos(latitude) * math.cos(longitude),
        (prime_vertical + altitude) * math.cos(latitude) * math.sin(longitude),
        (prime_vertical * (1.0 - eccentricity_squared) + altitude)
        * sin_latitude,
    ])


class CarlaLioFrame:
    """Match the coordinate convention used by the original Run04 gate."""

    def __init__(self, carla_map, latitude, longitude, altitude):
        self.map = carla_map
        self.latitude = math.radians(latitude)
        self.longitude = math.radians(longitude)
        self.altitude = altitude
        self.origin = geodetic_to_ecef(
            self.latitude, self.longitude, self.altitude)
        self.sin_latitude = math.sin(self.latitude)
        self.cos_latitude = math.cos(self.latitude)
        self.sin_longitude = math.sin(self.longitude)
        self.cos_longitude = math.cos(self.longitude)

    def location(self, value):
        geolocation = self.map.transform_to_geolocation(value)
        ecef = geodetic_to_ecef(
            math.radians(geolocation.latitude),
            math.radians(geolocation.longitude), geolocation.altitude)
        dx, dy, dz = ecef - self.origin
        east = -self.sin_longitude * dx + self.cos_longitude * dy
        north = (-self.sin_latitude * self.cos_longitude * dx
                 - self.sin_latitude * self.sin_longitude * dy
                 + self.cos_latitude * dz)
        up = (self.cos_latitude * self.cos_longitude * dx
              + self.cos_latitude * self.sin_longitude * dy
              + self.sin_latitude * dz)
        return np.array([-north, -east, up], dtype=np.float64)

    def pose(self, location, carla_yaw_deg):
        position = self.location(location)
        angle = math.radians(carla_yaw_deg)
        forward = carla.Location(
            x=location.x + math.cos(angle),
            y=location.y + math.sin(angle), z=location.z)
        forward_position = self.location(forward)
        delta = forward_position - position
        yaw = math.atan2(delta[1], delta[0])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation_z(math.degrees(yaw))
        matrix[:3, 3] = position
        return matrix


def aggregate(keys, xyz, intensity, observations):
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]; xyz = xyz[order]
    intensity = intensity[order]; observations = observations[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    count = np.add.reduceat(observations, starts)
    points = np.add.reduceat(xyz * observations[:, None], starts, axis=0) / count[:, None]
    values = np.add.reduceat(intensity * observations, starts) / count
    return keys[starts], points, values, count


def voxelize_pieces(pieces, voxel):
    keys = np.concatenate([p[0] for p in pieces])
    xyz = np.concatenate([p[1] for p in pieces])
    intensity = np.concatenate([p[2] for p in pieces])
    observations = np.concatenate([p[3] for p in pieces])
    return aggregate(keys, xyz, intensity, observations)


def packet_piece(measurement, yaw_offset, minimum_range, maximum_range, voxel):
    values = np.frombuffer(measurement.raw_data, dtype=np.float32).reshape(-1, 4)
    xyz = values[:, :3].astype(np.float64)
    # CARLA is left-handed. Convert each sensor-local packet to ROS right-handed.
    xyz[:, 1] *= -1.0
    xyz = xyz @ rotation_z(yaw_offset).T
    intensity = values[:, 3].astype(np.float64)
    distance = np.linalg.norm(xyz, axis=1)
    valid = np.all(np.isfinite(xyz), axis=1)
    valid &= (distance >= minimum_range) & (distance <= maximum_range)
    xyz = xyz[valid]; intensity = intensity[valid]
    keys = np.floor(xyz / voxel).astype(np.int32)
    return aggregate(keys, xyz, intensity, np.ones(len(xyz), dtype=np.float64))


def drain(measurements):
    while True:
        try:
            measurements.get_nowait()
        except queue.Empty:
            return


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--session', choices=['run01', 'run02', 'run03'], required=True)
    parser.add_argument('--sensor-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--fixed-delta-seconds', type=float, default=0.005)
    parser.add_argument('--realtime-factor', type=float, default=1.0)
    parser.add_argument('--settle-seconds', type=float, default=2.0)
    parser.add_argument(
        '--capture-seconds', type=float,
        help='compatibility option: use one fixed duration instead of adaptive capture')
    parser.add_argument('--minimum-capture-seconds', type=float, default=2.0)
    parser.add_argument('--maximum-capture-seconds', type=float, default=5.0)
    parser.add_argument('--coverage-window-seconds', type=float, default=0.5)
    parser.add_argument('--coverage-growth-threshold', type=float, default=0.01)
    parser.add_argument('--temporal-support-voxel', type=float, default=0.10)
    parser.add_argument('--minimum-temporal-windows', type=int, default=2)
    parser.add_argument('--voxel-size', type=float, default=0.05)
    parser.add_argument('--minimum-range', type=float, default=1.5)
    parser.add_argument('--maximum-range', type=float, default=120.0)
    parser.add_argument('--ground-truth-origin-latitude', type=float,
                        default=0.00043950174547891625)
    parser.add_argument('--ground-truth-origin-longitude', type=float,
                        default=-0.0003744676747276767)
    parser.add_argument('--ground-truth-origin-altitude', type=float,
                        default=2.9997551441192627)
    args = parser.parse_args()
    plan_path = args.plan.expanduser().resolve()
    sensor_path = args.sensor_config.expanduser().resolve()
    plan = json.loads(plan_path.read_text())
    sensor_config = json.loads(sensor_path.read_text())
    station_by_id = {item['station_id']: item for item in plan['physical_stations']}
    station_order = plan['sessions'][args.session]['order']
    yaw_offsets = [float(v) for v in plan['view_yaw_offsets_deg']]
    height = float(plan['tripod_height_m'])
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    client = carla.Client(args.host, args.port); client.set_timeout(15.0)
    world = client.get_world()
    if plan.get('map') and world.get_map().name.rsplit('/', 1)[-1] != plan['map']:
        raise RuntimeError('loaded CARLA map does not match station plan')
    original = world.get_settings()
    lio_frame = CarlaLioFrame(
        world.get_map(), args.ground_truth_origin_latitude,
        args.ground_truth_origin_longitude,
        args.ground_truth_origin_altitude)
    settings = world.get_settings(); settings.synchronous_mode = True
    settings.fixed_delta_seconds = args.fixed_delta_seconds; world.apply_settings(settings)
    measurements = queue.Queue()
    lidar = None
    rows = []
    summaries = []
    # All sessions, including held-out midpoint stations, share the same truth
    # frame. Registration never reads this reference.
    first = station_by_id[plan['sessions']['run01']['order'][0]]
    first_heading = float(first['reference_yaw_deg'])
    first_location = carla.Location(
        x=float(first['x']), y=float(first['y']), z=float(first['z']) + height)
    lio_from_stop_go = lio_frame.pose(first_location, first_heading)
    stop_go_from_lio = np.linalg.inv(lio_from_stop_go)
    try:
        lidar_spec = sensor_config['sensors'][0]
        if not lidar_spec['type'].startswith('sensor.lidar') or len(sensor_config['sensors']) != 1:
            raise ValueError('stop-go sensor config must contain exactly one LiDAR')
        blueprint = world.get_blueprint_library().find(lidar_spec['type'])
        blueprint.set_attribute('role_name', 'tripod')
        blueprint.set_attribute('ros_name', 'lidar')
        for key, value in lidar_spec.get('attributes', {}).items():
            blueprint.set_attribute(str(key), str(value))
        spawn = carla.Transform(carla.Location(
            x=float(first['x']), y=float(first['y']), z=float(first['z']) + height),
            carla.Rotation(yaw=first_heading))
        lidar = world.spawn_actor(blueprint, spawn)
        lidar.listen(measurements.put)
        settle_ticks = max(1, math.ceil(args.settle_seconds / args.fixed_delta_seconds))
        if args.capture_seconds is not None:
            args.minimum_capture_seconds = args.capture_seconds
            args.maximum_capture_seconds = args.capture_seconds
        if args.maximum_capture_seconds < args.minimum_capture_seconds:
            raise ValueError('maximum capture time is smaller than minimum capture time')
        minimum_capture_ticks = max(
            1, math.ceil(args.minimum_capture_seconds / args.fixed_delta_seconds))
        maximum_capture_ticks = max(
            minimum_capture_ticks,
            math.ceil(args.maximum_capture_seconds / args.fixed_delta_seconds))
        coverage_window_ticks = max(
            1, math.ceil(args.coverage_window_seconds / args.fixed_delta_seconds))
        wall_period = args.fixed_delta_seconds / args.realtime_factor
        for order_index, station_id in enumerate(station_order):
            station = station_by_id[station_id]
            direction_offset = 180.0 if args.session == 'run02' else 0.0
            base_yaw = float(station['reference_yaw_deg']) + direction_offset
            station_pieces = []
            view_reports = []
            for view_index, yaw_offset in enumerate(yaw_offsets):
                # A positive ROS pan offset is counter-clockwise. CARLA yaw is
                # left-handed, hence the subtraction here.
                transform = carla.Transform(
                    carla.Location(x=float(station['x']), y=float(station['y']),
                                   z=float(station['z']) + height),
                    carla.Rotation(yaw=base_yaw - yaw_offset))
                lidar.set_transform(transform); drain(measurements)
                for _ in range(settle_ticks):
                    world.tick(); time.sleep(max(0.0, wall_period))
                    drain(measurements)
                pieces = []; packets = raw_points = 0
                support_by_window = []
                current_window = set()
                all_coverage = set()
                previous_coverage = 0
                growth_history = []
                start_time = world.get_snapshot().timestamp.elapsed_seconds
                for capture_index in range(maximum_capture_ticks):
                    frame = world.tick(); time.sleep(max(0.0, wall_period))
                    try:
                        message = measurements.get(timeout=2.0)
                        while message.frame < frame:
                            message = measurements.get(timeout=2.0)
                    except queue.Empty as error:
                        raise RuntimeError(
                            f'{station_id}/V{view_index:02d}: LiDAR callback timed out') from error
                    if message.frame != frame:
                        raise RuntimeError(
                            f'LiDAR/world frame mismatch: {message.frame} != {frame}')
                    piece = packet_piece(message, yaw_offset, args.minimum_range,
                                         args.maximum_range, args.voxel_size)
                    if len(piece[0]):
                        pieces.append(piece); raw_points += len(message)
                        support_keys = np.floor(
                            piece[1] / args.temporal_support_voxel).astype(np.int32)
                        current_window.update(map(tuple, support_keys.tolist()))
                    packets += 1
                    window_complete = (
                        (capture_index + 1) % coverage_window_ticks == 0 or
                        capture_index + 1 == maximum_capture_ticks)
                    if window_complete:
                        support_by_window.append(current_window)
                        all_coverage.update(current_window)
                        growth = ((len(all_coverage) - previous_coverage) /
                                  max(1, len(all_coverage)))
                        growth_history.append(float(growth))
                        previous_coverage = len(all_coverage)
                        current_window = set()
                        if (capture_index + 1 >= minimum_capture_ticks and
                                args.capture_seconds is None and
                                growth <= args.coverage_growth_threshold):
                            break
                end_time = world.get_snapshot().timestamp.elapsed_seconds
                if not pieces:
                    raise RuntimeError(f'{station_id}/V{view_index:02d}: no LiDAR packets')
                merged = voxelize_pieces(pieces, args.voxel_size)
                support_count = {}
                for window_keys in support_by_window:
                    for key in window_keys:
                        support_count[key] = support_count.get(key, 0) + 1
                required_support = min(
                    args.minimum_temporal_windows, len(support_by_window))
                merged_support_keys = np.floor(
                    merged[1] / args.temporal_support_voxel).astype(np.int32)
                keep = np.fromiter(
                    (support_count.get(tuple(key), 0) >= required_support
                     for key in merged_support_keys),
                    dtype=bool, count=len(merged_support_keys))
                temporal_rejected = int(np.count_nonzero(~keep))
                merged = tuple(value[keep] for value in merged)
                station_pieces.append(merged)
                view_reports.append({
                    'view_id': f'V{view_index:02d}', 'yaw_offset_deg': yaw_offset,
                    'packets': packets, 'raw_points': raw_points,
                    'voxel_points': len(merged[0]),
                    'temporal_windows': len(support_by_window),
                    'temporal_rejected_points': temporal_rejected,
                    'coverage_voxels': len(all_coverage),
                    'coverage_growth_history': growth_history,
                    'capture_start_s': start_time, 'capture_end_s': end_time})
            _, xyz, intensity, observations = voxelize_pieces(station_pieces, args.voxel_size)
            cloud = make_structured({
                'x': xyz[:, 0].astype('<f4'), 'y': xyz[:, 1].astype('<f4'),
                'z': xyz[:, 2].astype('<f4'), 'intensity': intensity.astype('<f4'),
                'observations': np.minimum(observations, 65535).astype('<u2')})
            cloud_path = write_pcd(output / f'{station_id}.pcd', cloud)
            summaries.append({
                'station_id': station_id, 'physical_station_id': station_id,
                'cloud': str(cloud_path), 'points': len(cloud), 'views': view_reports,
                'panorama_optimization': {
                    'enabled': False,
                    'reason': 'CARLA actor transform supplies exact indexed pan pose',
                    'closure_translation_m': 0.0,
                    'closure_rotation_deg': 0.0,
                },
            })
            # CARLA truth is isolated in a separate file and never read by the
            # registration/fusion tools.
            station_location = carla.Location(
                x=float(station['x']), y=float(station['y']),
                z=float(station['z']) + height)
            lio_pose = lio_frame.pose(station_location, base_yaw)
            local_pose = stop_go_from_lio @ lio_pose
            position = local_pose[:3, 3]
            truth_yaw = math.atan2(local_pose[1, 0], local_pose[0, 0])
            lio_yaw = math.atan2(lio_pose[1, 0], lio_pose[0, 0])
            rows.append({'station_id': station_id, 'order_index': order_index,
                         'x': position[0], 'y': position[1], 'z': position[2],
                         'roll': 0.0, 'pitch': 0.0, 'yaw': truth_yaw,
                         'lio_x': lio_pose[0, 3], 'lio_y': lio_pose[1, 3],
                         'lio_z': lio_pose[2, 3], 'lio_yaw': lio_yaw})
            print(f'{args.session} {station_id}: views={len(yaw_offsets)} points={len(cloud)}')
    finally:
        if lidar is not None:
            lidar.stop(); lidar.destroy()
        world.apply_settings(original)
    manifest = {
        'schema_version': 2, 'session': args.session,
        'station_order': station_order,
        'coordinate_frame': 'station-local; x follows V00, z is up',
        'uses_imu': False, 'uses_gnss': False, 'uses_vehicle_odometry': False,
        'collection_backend': 'CARLA standalone tripod LiDAR actor',
        'calibration_status': 'CARLA_SIMULATED_IDENTITY',
        'scan_model_limit': (
            'CARLA sensor.lidar.ray_cast finite-FOV rotating ray model; '
            'not a manufacturer non-repetitive semi-solid firing table'),
        'station_plan': str(plan_path), 'station_plan_sha256': digest(plan_path),
        'sensor_config': str(sensor_path), 'sensor_config_sha256': digest(sensor_path),
        'voxel_size_m': args.voxel_size,
        'adaptive_capture': {
            'minimum_seconds': args.minimum_capture_seconds,
            'maximum_seconds': args.maximum_capture_seconds,
            'coverage_window_seconds': args.coverage_window_seconds,
            'coverage_growth_threshold': args.coverage_growth_threshold,
            'temporal_support_voxel_m': args.temporal_support_voxel,
            'minimum_temporal_windows': args.minimum_temporal_windows,
        },
        'stations': summaries,
    }
    (output / 'station_clouds.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    with (output / 'station_truth.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows(rows)
    truth_meta = {
        'source': 'CARLA standalone LiDAR actor transform',
        'used_by_registration': False, 'used_by_fusion': False,
        'map_frame': 'Run01 first station local frame',
        'enu_origin': {
            'latitude': args.ground_truth_origin_latitude,
            'longitude': args.ground_truth_origin_longitude,
            'altitude': args.ground_truth_origin_altitude,
        },
        'release_frame_alignment': {
            'from': 'stop_go_local_map',
            'to': 'carla_lio_internal',
            'matrix_row_major': lio_from_stop_go.reshape(-1).tolist(),
            'used_by_station_registration': False,
            'purpose': 'frame-only transform for the unchanged Run04 NDT gate',
        },
    }
    (output / 'station_truth.metadata.json').write_text(
        json.dumps(truth_meta, indent=2) + '\n')
    print(output / 'station_clouds.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
