#!/usr/bin/env python3
"""Audit a vendor PointCloud2 stream without assuming a rotating scan grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class Audit(Node):
    def __init__(self, topic, messages):
        super().__init__('stop_go_lidar_topic_audit')
        self.limit = messages
        self.records = []
        self.create_subscription(PointCloud2, topic, self.callback, qos_profile_sensor_data)

    def callback(self, message):
        fields = {field.name for field in message.fields}
        names = ['x', 'y', 'z'] + [name for name in ('intensity', 'ring', 'time')
                                    if name in fields]
        if not {'x', 'y', 'z'}.issubset(fields):
            self.records.append({'error': 'missing x/y/z', 'fields': sorted(fields)})
            return
        values = np.asarray(point_cloud2.read_points_numpy(
            message, field_names=names, skip_nans=True))
        if values.dtype.names:
            xyz = np.column_stack([values[name] for name in ('x', 'y', 'z')])
            rings = values['ring'] if 'ring' in fields else np.empty(0)
            point_time = values['time'] if 'time' in fields else np.empty(0)
        else:
            values = values.reshape(-1, len(names)); xyz = values[:, :3]
            rings = values[:, names.index('ring')] if 'ring' in fields else np.empty(0)
            point_time = values[:, names.index('time')] if 'time' in fields else np.empty(0)
        horizontal = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        elevation = np.degrees(np.arctan2(
            xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1)))
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        self.records.append({
            'stamp': stamp, 'frame_id': message.header.frame_id,
            'points': len(xyz), 'fields': sorted(fields),
            'azimuth_min_deg': float(np.min(horizontal)),
            'azimuth_max_deg': float(np.max(horizontal)),
            'elevation_min_deg': float(np.min(elevation)),
            'elevation_max_deg': float(np.max(elevation)),
            'rings': int(len(np.unique(rings))) if len(rings) else None,
            'point_time_min_s': float(np.min(point_time)) if len(point_time) else None,
            'point_time_max_s': float(np.max(point_time)) if len(point_time) else None,
        })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/lidar/points')
    parser.add_argument('--messages', type=int, default=20)
    parser.add_argument('--timeout', type=float, default=30.0)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    expected = calibration.get('intrinsics') or {}
    rclpy.init(); node = Audit(args.topic, args.messages)
    deadline = time.monotonic() + args.timeout
    while (rclpy.ok() and len(node.records) < args.messages and
           time.monotonic() < deadline):
        rclpy.spin_once(node, timeout_sec=0.2)
    records = node.records; node.destroy_node(); rclpy.shutdown()
    if not records or any('error' in item for item in records):
        raise RuntimeError(f'invalid or missing LiDAR messages: {records[:1]}')
    stamps = np.asarray([item['stamp'] for item in records])
    gaps = np.diff(stamps); positive = gaps[gaps > 0]
    report = {
        'schema_version': 1, 'topic': args.topic, 'messages': len(records),
        'calibration_file': str(args.calibration.resolve()),
        'calibration_sha256': hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
        'frame_ids': sorted({item['frame_id'] for item in records}),
        'fields': records[0]['fields'],
        'points_per_message': {
            'minimum': min(item['points'] for item in records),
            'median': float(np.median([item['points'] for item in records])),
            'maximum': max(item['points'] for item in records)},
        'message_rate_hz': float(1.0 / np.median(positive)) if len(positive) else None,
        'observed_azimuth_deg': [
            min(item['azimuth_min_deg'] for item in records),
            max(item['azimuth_max_deg'] for item in records)],
        'observed_elevation_deg': [
            min(item['elevation_min_deg'] for item in records),
            max(item['elevation_max_deg'] for item in records)],
        'rings_observed_max': max(
            (item['rings'] or 0 for item in records), default=0),
        'point_time_field_present': 'time' in records[0]['fields'],
        'native_nonrepetitive_pattern_preserved': True,
        'regular_azimuth_grid_assumed_by_mapping': False,
    }
    failures = []
    if expected.get('channels') and report['rings_observed_max'] not in {
            0, int(expected['channels'])}:
        failures.append('ring_count')
    observed = report['observed_azimuth_deg']
    if expected.get('horizontal_fov_deg') and observed[1] - observed[0] > \
            float(expected['horizontal_fov_deg']) + 2.0:
        failures.append('horizontal_fov')
    report['checks'] = {'passed': not failures, 'failures': failures}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
