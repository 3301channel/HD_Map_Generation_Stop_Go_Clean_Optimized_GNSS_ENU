#!/usr/bin/env python3
"""Publish a local metre-coordinate PCD as a retained ROS2 PointCloud2 for RViz."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import read_pcd


def xyz_payload(points, maximum_points=2000000):
    if type(maximum_points) is not int or maximum_points <= 0:
        raise ValueError('maximum_points must be positive')
    if not {'x', 'y', 'z'}.issubset(points.dtype.names or ()):
        raise ValueError('PCD lacks XYZ fields')
    stride = max(1, (len(points) + maximum_points - 1) // maximum_points)
    selected = points[::stride]
    xyz = np.column_stack([selected[name] for name in ('x', 'y', 'z')]).astype('<f4')
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if not len(xyz):
        raise ValueError('PCD has no finite displayed points')
    return xyz.tobytes(), len(xyz), stride


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map', type=Path, required=True)
    p.add_argument('--frame', default='map')
    p.add_argument('--topic', default='/campus_map')
    p.add_argument('--maximum-points', type=int, default=2000000,
                   help='limit visualization only; never rewrites the PCD')
    args = p.parse_args(argv)
    _, points = read_pcd(args.map)
    payload, count, stride = xyz_payload(points, args.maximum_points)
    del points
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, PointField
    rclpy.init(args=[])
    node = rclpy.create_node('campus_static_map')
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    publisher = node.create_publisher(PointCloud2, args.topic, qos)
    cloud = PointCloud2()
    cloud.header.frame_id = args.frame
    cloud.header.stamp = node.get_clock().now().to_msg()
    cloud.height = 1
    cloud.width = count
    cloud.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                    for i, name in enumerate(('x', 'y', 'z'))]
    cloud.is_bigendian = False
    cloud.point_step = 12
    cloud.row_step = 12*count
    cloud.is_dense = True
    cloud.data = payload
    publisher.publish(cloud)
    node.get_logger().info(f'Map displayed: {count} points, visualization stride={stride}; PCD unchanged')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
