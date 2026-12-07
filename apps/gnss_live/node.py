#!/usr/bin/env python3
"""Live RTK antenna position, bounded segmented trail and explicit status.

This is a display application. It does not estimate vehicle heading, publish
TF, change the map, or run LiDAR localization.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools' / 'stop_go'))
from gnss_map_marker import load_bound_georeference
from gnss_georeference import geo_to_map
from gnss_datum import resolve_input_reference
from presentation import AntennaPresentation

TOPICS = {'position': '/gnss/map_marker', 'point': '/gnss/map_point',
          'trail': '/gnss/map_trail', 'text': '/gnss/map_status_text',
          'status': '/gnss/map_status'}
COLORS = {'WAITING': (1., .75, .1), 'FIXED': (.1, .9, .2),
          'FLOAT': (1., .55, .05), 'NO_FIX': (1., .15, .1),
          'INVALID': (1., .15, .1), 'STALE': (.65, .65, .65)}


def valid_topic_name(value):
    # Plain absolute or relative ROS names; substitutions/private names are
    # intentionally not supported by this standalone display launcher.
    return isinstance(value, str) and re.fullmatch(r'/?[A-Za-z_][A-Za-z0-9_]*(?:/[A-Za-z_][A-Za-z0-9_]*)*', value) is not None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--georeference', required=True, type=Path)
    p.add_argument('--input-datum', choices=('WGS84', 'CGCS2000'),
                   help='input coordinate datum; omitted means selected map datum')
    p.add_argument('--input-reference-epoch', type=float, help='input reference epoch, must match map')
    p.add_argument('--fix-topic', default='/gnss/fix')
    p.add_argument('--quality-topic', default='/gnss/quality')
    p.add_argument('--stale-seconds', type=float, default=3.)
    p.add_argument('--maximum-trail-points', type=int, default=10000)
    p.add_argument('--minimum-spacing-m', type=float, default=.2)
    p.add_argument('--jump-threshold-m', type=float, default=20.,
                   help='break a trail segment above this displacement; never move/correct the GNSS position')
    p.add_argument('--trail-hz', type=float, default=2.)
    p.add_argument('--check-only', action='store_true', help='validate settings and bound map, without ROS startup')
    return p


def status_payload(snapshot, published_wall_ns):
    """Small JSON status, independent of bounded but potentially large history."""
    result = {key: snapshot.get(key) for key in (
        'state', 'reason', 'position', 'position_stamp_ns', 'frame_id',
        'last_valid_age_s', 'trajectory_point_count', 'segment_count', 'coordinate_role')}
    result.update(published_wall_ns=published_wall_ns,
                  position_valid=snapshot['state'] == 'FIXED' and snapshot['position'] is not None,
                  trajectory_is_history=True, orientation_available=False)
    quality = snapshot.get('quality') or {}
    result['quality'] = {}
    for key in ('receipt_ns', 'frame_id', 'gga_quality', 'rtk_fixed', 'valid',
                'stale', 'satellites', 'hdop', 'differential_age_s'):
        value = quality.get(key)
        if value is None or type(value) in (str, bool, int):
            result['quality'][key] = value
        elif type(value) is float and math.isfinite(value):
            result['quality'][key] = value
        else:
            result['quality'][key] = None
    return result


def status_text(snapshot):
    quality = snapshot.get('quality') or {}
    age = snapshot.get('last_valid_age_s')
    age_text = 'never' if age is None else f'{age:.1f}s'
    label = 'CURRENT ANTENNA' if snapshot['position'] is not None else 'NO CURRENT POSITION'
    return (f"GNSS {snapshot['state']} | {label}\n"
            f"{snapshot['reason']} | last valid: {age_text}\n"
            f"sat: {quality.get('satellites', '?')}  HDOP: {quality.get('hdop', '?')}\n"
            f"history: {snapshot['trajectory_point_count']} points / {snapshot['segment_count']} segments")


def main(argv=None):
    p = parser()
    args, ros_args = p.parse_known_args(argv)
    try:
        if not math.isfinite(args.trail_hz) or not .1 <= args.trail_hz <= 10:
            raise ValueError('trail-hz must be finite and in 0.1..10')
        if not 2 <= args.maximum_trail_points <= 10000:
            raise ValueError('maximum-trail-points must be in 2..10000')
        if not all(valid_topic_name(v) for v in (args.fix_topic, args.quality_topic)) or args.fix_topic == args.quality_topic:
            raise ValueError('fix and quality topics must be distinct valid plain ROS topic names')
        georeference = load_bound_georeference(args.georeference)
        input_reference = resolve_input_reference(georeference, args.input_datum, args.input_reference_epoch)
        model = AntennaPresentation(lambda llh: geo_to_map(llh, georeference,
                                       input_datum=input_reference['datum'],
                                       input_reference_epoch=input_reference['datum_reference_epoch']),
                                   stale_seconds=args.stale_seconds,
                                   minimum_spacing_m=args.minimum_spacing_m,
                                   maximum_points=args.maximum_trail_points,
                                   jump_threshold_m=args.jump_threshold_m)
    except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
        p.error(str(error))
    if args.check_only:
        if ros_args:
            p.error('unexpected arguments in check-only mode: ' + ' '.join(ros_args))
        print(json.dumps({'status': 'ready', 'georeference': str(args.georeference.resolve()),
                          'frame_id': 'map', 'topics': TOPICS,
                          'datum': georeference['datum'],
                          'datum_reference_epoch': georeference.get('datum_reference_epoch'),
                          'input_reference': input_reference,
                          'maximum_trail_points': args.maximum_trail_points,
                          'stale_seconds': args.stale_seconds, 'ros_started': False}))
        return 0

    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix
    from std_msgs.msg import String
    from geometry_msgs.msg import Point, PointStamped
    from visualization_msgs.msg import Marker

    rclpy.init(args=ros_args)
    node = rclpy.create_node('gnss_live_display')
    node.get_logger().info('Input GNSS reference (no datum conversion): ' + json.dumps(input_reference))
    if node.get_parameter('use_sim_time').value:
        node.destroy_node()
        rclpy.shutdown()
        p.error('live GNSS display requires use_sim_time=false and current host receipt timestamps')
    retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pubs = {key: node.create_publisher(Marker, TOPICS[key], retained)
            for key in ('position', 'trail', 'text')}
    status_pub = node.create_publisher(String, TOPICS['status'], retained)
    point_pub = node.create_publisher(PointStamped, TOPICS['point'], 1)
    last_position_token, last_trail_revision = object(), None
    last_trail_publish, last_status_publish = -math.inf, -math.inf
    last_status_state = None

    def marker_base(namespace, kind):
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = node.get_clock().now().to_msg()
        marker.ns, marker.id = namespace, 0
        marker.type, marker.action = kind, Marker.ADD
        marker.pose.orientation.w = 1.
        return marker

    def render(snapshot, *, force=False):
        nonlocal last_position_token, last_trail_revision, last_trail_publish
        nonlocal last_status_publish, last_status_state
        now = time.monotonic()
        xyz = snapshot['position']
        token = snapshot['position_stamp_ns'] if xyz is not None else None
        if force or token != last_position_token:
            sphere = marker_base('gnss_antenna', Marker.SPHERE)
            if xyz is None:
                sphere.action = Marker.DELETE
            else:
                sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = xyz
                sphere.scale.x = sphere.scale.y = sphere.scale.z = .5
                sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = .1, .9, .2, 1.
                remaining = max(.001, args.stale_seconds - (snapshot['last_valid_age_s'] or 0.))
                sphere.lifetime.sec, sphere.lifetime.nanosec = divmod(int(remaining * 1e9), 1_000_000_000)
                point = PointStamped()
                point.header.frame_id = 'map'
                point.header.stamp.sec, point.header.stamp.nanosec = divmod(token, 1_000_000_000)
                point.point = sphere.pose.position
                point_pub.publish(point)
            pubs['position'].publish(sphere)
            last_position_token = token
        revision = snapshot['trajectory_revision']
        if force or (revision != last_trail_revision and now - last_trail_publish >= 1. / args.trail_hz):
            trail = marker_base('gnss_history', Marker.LINE_LIST)
            trail.scale.x = .12
            trail.color.r, trail.color.g, trail.color.b, trail.color.a = .05, .7, 1., .9
            trail.points = [Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in snapshot['line_list']]
            if not trail.points:
                trail.action = Marker.DELETE
            pubs['trail'].publish(trail)
            last_trail_revision, last_trail_publish = revision, now
        # Status is independent of position callbacks: missing messages must
        # become stale, and WAITING must be visible before the first fix.
        state_token = (snapshot['state'], snapshot['reason'])
        if force or state_token != last_status_state or now - last_status_publish >= .2:
            text = marker_base('gnss_status', Marker.TEXT_VIEW_FACING)
            anchor = xyz or snapshot.get('last_valid_position') or [0., 0., 0.]
            text.pose.position.x, text.pose.position.y = float(anchor[0]), float(anchor[1])
            text.pose.position.z = float(anchor[2]) + 2.
            text.scale.z = .65
            text.color.r, text.color.g, text.color.b = COLORS[snapshot['state']]
            text.color.a = 1.
            text.text = status_text(snapshot)
            text.lifetime.sec = 1
            pubs['text'].publish(text)
            status_pub.publish(String(data=json.dumps(status_payload(snapshot, time.time_ns()), allow_nan=False)))
            last_status_publish, last_status_state = now, state_token

    def fix(message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        render(model.on_fix({'stamp_ns': stamp, 'llh': [message.latitude, message.longitude, message.altitude],
                             'frame_id': message.header.frame_id, 'status': int(message.status.status)},
                            time.monotonic(), time.time_ns()))

    def quality(message):
        try:
            value = json.loads(message.data)
        except (ValueError, TypeError):
            value = None
        render(model.on_quality(value, time.monotonic(), time.time_ns()))

    subscriptions = [node.create_subscription(NavSatFix, args.fix_topic, fix, qos_profile_sensor_data),
                     node.create_subscription(String, args.quality_topic, quality, qos_profile_sensor_data)]
    timer = node.create_timer(.2, lambda: render(model.tick(time.monotonic(), time.time_ns())))
    render(model.snapshot(time.monotonic()), force=True)
    node.get_logger().info('GNSS antenna + segmented history + status; map frame; no heading, TF or LiDAR localization')
    node.get_logger().info('Inputs: ' + args.fix_topic + ' and ' + args.quality_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            for key, namespace in (('position', 'gnss_antenna'), ('trail', 'gnss_history'), ('text', 'gnss_status')):
                message = marker_base(namespace, Marker.SPHERE)
                message.action = Marker.DELETE
                pubs[key].publish(message)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
