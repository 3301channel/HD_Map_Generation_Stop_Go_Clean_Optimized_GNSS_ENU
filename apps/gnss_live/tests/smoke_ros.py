#!/usr/bin/env python3
"""Isolated ROS integration test; synthetic coordinates, no real GNSS input."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(APP.parents[1] / 'tools' / 'stop_go'))
from launcher_fixture import make_display_fixture
from gnss_georeference import enu_to_lla


def main():
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') != '197':
        raise SystemExit('This test requires isolated ROS_DOMAIN_ID=197 and ROS_LOCALHOST_ONLY=1')
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from sensor_msgs.msg import NavSatFix, PointCloud2
    from std_msgs.msg import String
    from geometry_msgs.msg import PointStamped
    from visualization_msgs.msg import Marker

    with tempfile.TemporaryDirectory(prefix='gnss-live-ros-') as directory:
        root = Path(directory)
        fixture = make_display_fixture(root / 'fixture')
        # Fixture helper returns an explicit directory; no fallback to a real map.
        target = root / 'fixture'
        received = {'status': [], 'position': [], 'trail': [], 'text': [], 'point': [], 'map': []}
        rclpy.init()
        node = rclpy.create_node('synthetic_gnss_display_test')
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
        subscriptions = []
        for key, topic, cls in (
                ('status', '/gnss/map_status', String), ('position', '/gnss/map_marker', Marker),
                ('trail', '/gnss/map_trail', Marker), ('text', '/gnss/map_status_text', Marker),
                ('map', '/campus_map', PointCloud2)):
            subscriptions.append(node.create_subscription(cls, topic,
                lambda value, name=key: received[name].append(value), retained))
        subscriptions.append(node.create_subscription(PointStamped, '/gnss/map_point',
                              lambda value: received['point'].append(value), 10))
        fix_pub = node.create_publisher(NavSatFix, '/gnss/fix', 10)
        quality_pub = node.create_publisher(String, '/gnss/quality', 10)
        log = (root / 'session.log').open('w')
        child = subprocess.Popen(['bash', str(APP / 'start.sh'), '--no-rviz',
                                  '--stale-seconds', '0.8', '--trail-hz', '10', str(target)],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

        def spin_until(predicate, timeout=5.):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if child.poll() is not None:
                    raise AssertionError('display exited: ' + (root / 'session.log').read_text())
                rclpy.spin_once(node, timeout_sec=.02)
                if predicate():
                    return
            raise AssertionError('ROS condition timed out: ' + (root / 'session.log').read_text())

        def latest_state():
            return json.loads(received['status'][-1].data)['state'] if received['status'] else None

        def publish_pair(x, *, fixed=True):
            stamp = time.time_ns()
            msg = NavSatFix()
            msg.header.frame_id = 'gnss_antenna'
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
            msg.status.status = 2
            msg.latitude, msg.longitude, msg.altitude = map(float, enu_to_lla([x, 0., 0.], [30., 114., 60.]))
            quality = dict(receipt_ns=stamp, gga_quality=4 if fixed else 5,
                           valid=True, rtk_fixed=fixed, stale=False, checksum_valid=True,
                           syntax_valid=True, driver_accepted=True, frame_id='gnss_antenna',
                           satellites=20, hdop=.7, differential_age_s=.5)
            fix_pub.publish(msg)
            quality_pub.publish(String(data=json.dumps(quality)))
            return stamp

        try:
            spin_until(lambda: latest_state() == 'WAITING' and bool(received['map']), 12.)
            assert received['map'][-1].header.frame_id == 'map'
            spin_until(lambda: fix_pub.get_subscription_count() >= 1 and quality_pub.get_subscription_count() >= 1)
            for x in (0., 1., 2.):
                stamp = publish_pair(x)
                spin_until(lambda: bool(received['point']) and received['point'][-1].header.stamp.sec * 10**9 + received['point'][-1].header.stamp.nanosec == stamp)
            spin_until(lambda: latest_state() == 'FIXED' and bool(received['trail']) and len(received['trail'][-1].points) == 4)
            point = received['point'][-1]
            assert abs(point.point.x-2.) < 1e-5 and point.header.frame_id == 'map'
            old_count = len(received['point'])
            publish_pair(3., fixed=False)
            spin_until(lambda: latest_state() == 'FLOAT' and received['position'][-1].action == Marker.DELETE)
            assert len(received['point']) == old_count
            for x in (10., 11.):
                stamp = publish_pair(x)
                spin_until(lambda: len(received['point']) > old_count and abs(received['point'][-1].point.x-x) < 1e-5)
            spin_until(lambda: bool(received['trail']) and len(received['trail'][-1].points) == 6)
            line = received['trail'][-1]
            assert line.type == Marker.LINE_LIST
            assert all(abs(line.points[i+1].x-line.points[i].x) < 1.01 for i in range(0, len(line.points), 2))
            # A late RViz-equivalent subscriber must receive retained history.
            late = []
            subscriptions.append(node.create_subscription(Marker, '/gnss/map_trail', late.append, retained))
            spin_until(lambda: bool(late))
            assert len(late[-1].points) == 6
            spin_until(lambda: latest_state() == 'STALE' and received['position'][-1].action == Marker.DELETE, 3.)
            assert len(received['trail'][-1].points) == 6
            spin_until(lambda: bool(received['text']) and 'NO CURRENT POSITION' in received['text'][-1].text)
            before = len(received['point'])
            quality_pub.publish(String(data='{bad json'))
            spin_until(lambda: latest_state() == 'INVALID')
            assert len(received['point']) == before
            result = dict(status='passed', synthetic_data=True, isolated_domain=197,
                          map_received=True, valid_position_verified=True,
                          float_removes_position=True, gap_not_bridged=True,
                          transient_local_history_verified=True,
                          stale_removes_position=True, invalid_quality_rejected=True,
                          lidar_localization_started=False)
            print(json.dumps(result), flush=True)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=3)
            log.close()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
