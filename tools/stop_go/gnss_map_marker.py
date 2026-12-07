#!/usr/bin/env python3
"""Display an RTK-fixed GNSS antenna in an accepted, georeferenced local map.

Example (after sourcing ROS 2 Humble):
  python3 tools/stop_go/gnss_map_marker.py --georeference OUT/georeference.json

In RViz set Fixed Frame to ``map`` and add Marker ``/gnss/map_marker``.
The sphere is the GNSS antenna, not the vehicle centre or a heading estimate.
``/gnss/map_point`` is an unlatched PointStamped; consumers must enforce age.
File identities are checked at startup; restart this node after changing maps.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import time


class FixedPositionTracker:
    """Join same-receipt fixes/quality without ROS, retaining a bounded history."""

    def __init__(self, stale_seconds=3., maximum_pending=32):
        if not math.isfinite(stale_seconds) or stale_seconds <= 0:
            raise ValueError('stale_seconds must be finite and positive')
        if type(maximum_pending) is not int or not 1 <= maximum_pending <= 1024:
            raise ValueError('maximum_pending must be an integer in 1..1024')
        self.stale_seconds = float(stale_seconds)
        self.maximum_pending = maximum_pending
        self.fixes = OrderedDict()
        self.qualities = OrderedDict()
        self.latest_quality_ns = -1
        self.last_emitted_ns = -1
        self.last_pair_arrival = None
        self.visible = False

    @staticmethod
    def _stamp(value):
        return type(value) is int and value > 0

    def _fresh_stamp(self, stamp, wall_ns):
        # Both publishers use the same host receipt clock. A small future
        # tolerance handles scheduling/rounding, never a remote GNSS epoch.
        return (self._stamp(stamp) and type(wall_ns) is int and
                -100_000_000 <= wall_ns - stamp <= self.stale_seconds * 1e9)

    def _delete(self):
        was_visible = self.visible
        self.visible = False
        self.last_pair_arrival = None
        return {'action': 'delete'} if was_visible else None

    def _prune(self, now):
        for cache in (self.fixes, self.qualities):
            for stamp, (_, arrival) in list(cache.items()):
                if now - arrival >= self.stale_seconds:
                    del cache[stamp]
            while len(cache) > self.maximum_pending:
                cache.popitem(last=False)

    def expire(self, now):
        self._prune(now)
        if self.last_pair_arrival is not None and now - self.last_pair_arrival >= self.stale_seconds:
            return self._delete()
        return None

    def invalidate(self, now, wall_ns):
        """Malformed current quality fails closed, but cannot poison the clock."""
        self._prune(now)
        self.fixes.clear()
        self.qualities.clear()
        self.latest_quality_ns = max(self.latest_quality_ns, int(wall_ns))
        return self._delete()

    def add_fix(self, fix, now, wall_ns):
        self._prune(now)
        stamp = fix.get('stamp_ns') if isinstance(fix, dict) else None
        if not self._fresh_stamp(stamp, wall_ns) or stamp <= self.last_emitted_ns or stamp < self.latest_quality_ns:
            return None
        llh = fix.get('llh')
        valid = (isinstance(llh, (list, tuple)) and len(llh) == 3 and
                 all(type(v) in (int, float) and math.isfinite(v) for v in llh) and
                 -90 <= llh[0] <= 90 and -180 <= llh[1] <= 180 and
                 type(fix.get('status')) is int and fix['status'] >= 0 and
                 isinstance(fix.get('frame_id'), str) and bool(fix['frame_id']))
        if not valid:
            return self.invalidate(now, wall_ns)
        self.fixes[stamp] = (dict(fix), now)
        self._prune(now)
        return self._match(stamp, now, wall_ns)

    def add_quality(self, quality, now, wall_ns):
        self._prune(now)
        stamp = quality.get('receipt_ns') if isinstance(quality, dict) else None
        if not self._fresh_stamp(stamp, wall_ns):
            # Delayed or replayed old status cannot erase a newer fixed point.
            if self._stamp(stamp) and stamp <= self.latest_quality_ns:
                return None
            return self.invalidate(now, wall_ns)
        if stamp < self.latest_quality_ns:
            return None
        self.latest_quality_ns = stamp
        fixed = (type(quality.get('gga_quality')) is int and quality['gga_quality'] == 4 and
                 quality.get('valid') is True and quality.get('rtk_fixed') is True and
                 quality.get('stale') is False and quality.get('checksum_valid') is True and
                 quality.get('syntax_valid') is True and quality.get('driver_accepted') is True)
        if not fixed:
            self.fixes.clear()
            self.qualities.clear()
            return self._delete()
        self.qualities[stamp] = (dict(quality), now)
        self._prune(now)
        return self._match(stamp, now, wall_ns)

    def _match(self, stamp, now, wall_ns):
        if (stamp <= self.last_emitted_ns or stamp < self.latest_quality_ns or
                stamp not in self.fixes or stamp not in self.qualities):
            return None
        fix, fix_arrival = self.fixes[stamp]
        quality, quality_arrival = self.qualities[stamp]
        if (not self._fresh_stamp(stamp, wall_ns) or
                now - min(fix_arrival, quality_arrival) >= self.stale_seconds):
            return None
        if quality.get('frame_id') != fix['frame_id']:
            return self.invalidate(now, wall_ns)
        self.last_emitted_ns = stamp
        self.last_pair_arrival = min(fix_arrival, quality_arrival)
        self.visible = True
        del self.fixes[stamp]
        del self.qualities[stamp]
        return {'action': 'position', 'stamp_ns': stamp, 'llh': list(fix['llh'])}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify_binding(item, parent, label):
    if not isinstance(item, dict) or not isinstance(item.get('path'), str):
        raise ValueError(label + ' requires a file path and SHA256 binding')
    expected = item.get('sha256')
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError(label + ' has an invalid SHA256 binding')
    path = Path(item['path']).expanduser()
    path = (path if path.is_absolute() else parent / path).resolve()
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(label + ' file identity differs: ' + str(path))
    return path


def load_bound_georeference(path):
    """Fail closed on unaccepted transforms, datum ambiguity or moved map bytes."""
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError('georeference must be an object')
    # The georeference module validates its transform and acceptance evidence.
    from gnss_georeference import geo_to_map
    from gnss_datum import SUPPORTED_DATUMS, validate_artifact_datum
    if (data.get('accepted') is not True or data.get('status') != 'accepted' or
            data.get('mode') != 'rigid3d' or data.get('datum') not in SUPPORTED_DATUMS or
            data.get('datum_confirmed') is not True or data.get('lever_arm_confirmed') is not True or
            data.get('height_reference') != 'ellipsoidal' or
            type(data.get('scale')) not in (int, float) or data['scale'] != 1.):
        raise ValueError('online display requires accepted rigid3d WGS84/CGCS2000 georeference')
    validate_artifact_datum(data)
    if data.get('map_frame', 'map') != 'map':
        raise ValueError('georeference map_frame must be map')
    bindings = data.get('bindings') or {}
    if not isinstance(bindings, dict):
        raise ValueError('georeference bindings must be an object')
    _verify_binding(bindings.get('station_poses'), path.parent, 'station poses')
    _verify_binding(bindings.get('static_map'), path.parent, 'static map')
    _verify_binding(bindings.get('anchors'), path.parent, 'GNSS anchors')
    try:
        geo_to_map(data.get('origin_lla'), data)
    except (TypeError, KeyError, IndexError) as error:
        raise ValueError('malformed georeference transform: ' + str(error)) from error
    return data


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--georeference', required=True, type=Path)
    p.add_argument('--input-datum', choices=('WGS84', 'CGCS2000'),
                   help='input coordinate datum; omitted means selected map datum')
    p.add_argument('--input-reference-epoch', type=float, help='input reference epoch, must match map')
    p.add_argument('--fix-topic', default='/gnss/fix')
    p.add_argument('--quality-topic', default='/gnss/quality')
    p.add_argument('--marker-topic', default='/gnss/map_marker')
    p.add_argument('--point-topic', default='/gnss/map_point')
    p.add_argument('--stale-seconds', type=float, default=3.)
    return p


def main(argv=None):
    p = parser()
    args, ros_args = p.parse_known_args(argv)
    try:
        tracker = FixedPositionTracker(args.stale_seconds)
        georeference = load_bound_georeference(args.georeference)
        from gnss_datum import resolve_input_reference
        input_reference = resolve_input_reference(georeference, args.input_datum, args.input_reference_epoch)
    except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
        p.error(str(error))
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix
    from std_msgs.msg import String
    from geometry_msgs.msg import PointStamped
    from visualization_msgs.msg import Marker
    from gnss_georeference import geo_to_map

    rclpy.init(args=ros_args)
    node = Node('gnss_antenna_on_map')
    if node.get_parameter('use_sim_time').value:
        node.destroy_node()
        rclpy.shutdown()
        p.error('online GNSS display requires use_sim_time=false')
    marker_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.TRANSIENT_LOCAL)
    marker_pub = node.create_publisher(Marker, args.marker_topic, marker_qos)
    point_pub = node.create_publisher(PointStamped, args.point_topic, 1)
    subscriptions = []

    def publish(event):
        if event is None:
            return
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.ns = 'gnss_antenna'
        marker.id = 0
        if event['action'] == 'delete':
            marker.header.stamp = node.get_clock().now().to_msg()
            marker.action = Marker.DELETE
            marker_pub.publish(marker)
            return
        try:
            xyz = geo_to_map(event['llh'], georeference, input_datum=input_reference['datum'],
                             input_reference_epoch=input_reference['datum_reference_epoch'])
            xyz = [float(v) for v in xyz]
            if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                raise ValueError('nonfinite map position')
        except (ValueError, TypeError, KeyError) as error:
            node.get_logger().error('GNSS conversion rejected: ' + str(error))
            publish(tracker.invalidate(time.monotonic(), time.time_ns()))
            return
        marker.header.stamp.sec, marker.header.stamp.nanosec = divmod(event['stamp_ns'], 1_000_000_000)
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = xyz
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = .5
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = .1, .9, .2, 1.
        marker.lifetime.sec, marker.lifetime.nanosec = divmod(int(args.stale_seconds * 1e9), 1_000_000_000)
        point = PointStamped()
        point.header = marker.header
        point.point = marker.pose.position
        marker_pub.publish(marker)
        point_pub.publish(point)

    def fix(message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        publish(tracker.add_fix({'stamp_ns': stamp, 'llh': [message.latitude, message.longitude, message.altitude],
                                'frame_id': message.header.frame_id, 'status': int(message.status.status)},
                               time.monotonic(), time.time_ns()))

    def quality(message):
        now, wall = time.monotonic(), time.time_ns()
        try:
            value = json.loads(message.data)
        except ValueError:
            publish(tracker.invalidate(now, wall))
            return
        publish(tracker.add_quality(value, now, wall))

    subscriptions.append(node.create_subscription(NavSatFix, args.fix_topic, fix, qos_profile_sensor_data))
    subscriptions.append(node.create_subscription(String, args.quality_topic, quality, qos_profile_sensor_data))
    timer = node.create_timer(min(.2, args.stale_seconds / 4), lambda: publish(tracker.expire(time.monotonic())))
    publish({'action': 'delete'})
    node.get_logger().info('Displaying RTK-fixed GNSS antenna only; map frame=map; no vehicle heading/centre estimate')
    node.get_logger().info('Input GNSS reference (no datum conversion): ' + json.dumps(input_reference))
    node.get_logger().info('Verified map file: ' + georeference['bindings']['static_map']['path'])
    if georeference.get('lever_arm_accuracy_status') == 'unknown':
        node.get_logger().warning('Antenna offset accuracy is unknown; geographic fit acceptance does not certify centimetre accuracy')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            publish({'action': 'delete'})
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
