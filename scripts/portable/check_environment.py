#!/usr/bin/env python3
"""Read-only target-machine dependency/device preflight; no bag/map processing."""
import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('cpu', 'gpu'), required=True)
    args = p.parse_args()
    errors = []
    versions = {}
    host = platform.freedesktop_os_release()
    if host.get('ID') != 'ubuntu' or host.get('VERSION_ID') != '22.04' or platform.machine() != 'x86_64':
        errors.append('Supported target is Ubuntu 22.04 x86_64')
    if sys.version_info[:2] != (3, 10):
        errors.append('Use the project .venv with Python 3.10')
    if os.environ.get('ROS_DISTRO') != 'humble':
        errors.append('Source /opt/ros/humble/setup.bash first')
    if errors:
        print(json.dumps({'status': 'blocked', 'errors': errors}, ensure_ascii=False, indent=2))
        return 1
    for name in ('numpy', 'scipy', 'open3d', 'yaml', 'threadpoolctl', 'rosbag2_py', 'rclpy',
                 'rclpy.serialization', 'rosidl_runtime_py.utilities', 'sensor_msgs.msg',
                 'sensor_msgs_py', 'std_msgs.msg', 'nmea_msgs.msg'):
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, '__version__', 'ROS/system')
        except Exception as e:
            errors.append(f'{name}: {e}')
    expected = {'numpy': '1.21.5', 'scipy': '1.8.0', 'open3d': '0.20.0', 'yaml': '6.0.2'}
    for name, version in expected.items():
        if name in versions and versions[name] != version:
            errors.append(f'{name} version {versions[name]} differs from migration pin {version}')
    if not errors:
        import rosbag2_py
        try:
            readers = set(rosbag2_py.get_registered_readers())
            for storage in ('mcap', 'sqlite3'):
                if storage not in readers:
                    errors.append(f'Missing rosbag2 reader: {storage}')
        except AttributeError:
            from ament_index_python.packages import get_package_prefix
            for package in ('rosbag2_storage_mcap', 'rosbag2_storage_default_plugins'):
                try:
                    get_package_prefix(package)
                except Exception as e:
                    errors.append(str(e))
    if args.backend == 'gpu' and not errors:
        try:
            import open3d as o3d
            if not o3d._build_config.get('BUILD_CUDA_MODULE') or not o3d.core.cuda.is_available():
                raise RuntimeError('Open3D CUDA module/device unavailable')
            sys.path.insert(0, str(ROOT / 'tools/stop_go'))
            from gpu_gicp import PatchedGICP
            from strict_normal_kernel import StrictNormalKernel
            from ray_kernel import RayKernel
            runtime = PatchedGICP(maximum_clouds=1)
            StrictNormalKernel()
            RayKernel()
            runtime.synchronize()
            versions['GPU'] = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'], text=True).strip()
        except Exception as e:
            errors.append(f'GPU runtime: {e}')
    print(json.dumps({'status': 'ready' if not errors else 'blocked', 'backend': args.backend,
                      'versions': versions, 'errors': errors,
                      'scope': 'dependency/loading/device checks only; registration quality not evaluated'},
                     ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
