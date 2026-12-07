#!/usr/bin/env python3
"""Freeze a stop-go candidate in the format consumed by the original Run04 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import make_structured, read_pcd, write_pcd, xyz  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def voxel_downsample(points, intensity, leaf):
    keys = np.floor(points / leaf).astype(np.int32)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    points = points[order]
    intensity = intensity[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    counts = np.diff(np.r_[starts, len(keys)])
    return (np.add.reduceat(points, starts, axis=0) / counts[:, None],
            np.add.reduceat(intensity, starts) / counts)


def basic_cloud(points, intensity):
    return make_structured({
        'x': points[:, 0].astype('<f4'),
        'y': points[:, 1].astype('<f4'),
        'z': points[:, 2].astype('<f4'),
        'intensity': intensity.astype('<f4'),
    })


def load_alignment(path):
    metadata = json.loads(path.read_text())
    item = metadata.get('release_frame_alignment') or {}
    values = item.get('matrix_row_major')
    if item.get('from') != 'stop_go_local_map' or item.get('to') != 'carla_lio_internal':
        raise ValueError(f'{path}: incompatible release frame alignment')
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError(f'{path}: missing 4x4 release frame alignment')
    matrix = np.asarray(values, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError(f'{path}: invalid release frame alignment matrix')
    origin = metadata.get('enu_origin') or {}
    for field in ('latitude', 'longitude', 'altitude'):
        if field not in origin:
            raise ValueError(f'{path}: ENU origin lacks {field}')
    return metadata, matrix, origin


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--run01-manifest', type=Path, required=True)
    parser.add_argument('--run02-manifest', type=Path, required=True)
    parser.add_argument('--alignment-metadata', type=Path)
    parser.add_argument('--local-frame', action='store_true')
    parser.add_argument('--release-root', type=Path, required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--ndt-voxel-size', type=float, default=0.15)
    parser.add_argument('--tile-size', type=float, default=20.0)
    parser.add_argument('--minimum-confidence', type=float, default=0.55)
    parser.add_argument('--minimum-sessions', type=int, default=2)
    parser.add_argument('--minimum-physical-stations', type=int, default=2)
    parser.add_argument('--minimum-viewpoint-baseline', type=float, default=1.0)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--maximum-range-bias', type=float, default=0.03)
    parser.add_argument('--maximum-range-residual-p95', type=float, default=0.05)
    parser.add_argument('--maximum-angular-residual-p95-deg', type=float, default=0.10)
    parser.add_argument('--maximum-pan-residual-p95', type=float, default=0.03)
    args = parser.parse_args()

    candidate = args.candidate.expanduser().resolve()
    source = candidate / 'static_map.pcd'
    report_path = candidate / 'map_report.json'
    registration_path = candidate / 'registration_report.json'
    if bool(args.alignment_metadata) == bool(args.local_frame):
        parser.error('choose exactly one of --alignment-metadata or --local-frame')
    required_paths = [source, report_path, registration_path,
                      args.run01_manifest, args.run02_manifest, args.calibration]
    if args.alignment_metadata:
        required_paths.append(args.alignment_metadata)
    for path in required_paths:
        if not Path(path).expanduser().resolve().is_file():
            raise FileNotFoundError(path)
    registration = json.loads(registration_path.read_text())
    if not registration.get('optimizer_success'):
        raise RuntimeError('station pose graph did not converge successfully')

    if args.alignment_metadata:
        alignment_metadata = args.alignment_metadata.expanduser().resolve()
        _, alignment, origin = load_alignment(alignment_metadata)
        coordinate_convention = 'carla_lio_internal: x=-north, y=-east, z=up'
    else:
        alignment_metadata = None
        alignment = np.eye(4)
        origin = None
        coordinate_convention = (
            'local map: origin=Run01 first station, x=its V00, z=up')
    _, cloud = read_pcd(source, mmap=True)
    required = {
        'x', 'y', 'z', 'intensity', 'confidence', 'session_count',
        'physical_station_count', 'viewpoint_baseline_m'}
    if not required.issubset(cloud.dtype.names):
        raise ValueError(f'{source}: missing fields {sorted(required - set(cloud.dtype.names))}')
    mask = np.asarray(cloud['confidence'] >= args.minimum_confidence)
    mask &= np.asarray(cloud['session_count'] >= args.minimum_sessions)
    mask &= np.asarray(
        cloud['physical_station_count'] >= args.minimum_physical_stations)
    mask &= np.asarray(
        cloud['viewpoint_baseline_m'] >= args.minimum_viewpoint_baseline)
    points = xyz(cloud)[mask]
    intensity = np.asarray(cloud['intensity'][mask], dtype=np.float64)
    if len(points) < 1000:
        raise RuntimeError('fewer than 1000 high-confidence static map points')
    points = points @ alignment[:3, :3].T + alignment[:3, 3]
    points, intensity = voxel_downsample(points, intensity, args.ndt_voxel_size)

    release = args.release_root.expanduser().resolve() / args.version
    release.mkdir(parents=True, exist_ok=False)
    tiles_dir = release / 'tiles'
    tiles_dir.mkdir()
    ndt_path = write_pcd(
        release / f'ndt_map_{args.ndt_voxel_size:.2f}m.pcd',
        basic_cloud(points, intensity))

    tile_keys = np.floor(points[:, :2] / args.tile_size).astype(np.int32)
    tile_records = []
    for key in np.unique(tile_keys, axis=0):
        selected = np.all(tile_keys == key, axis=1)
        tile_path = tiles_dir / f'tile_{int(key[0]):+05d}_{int(key[1]):+05d}.pcd'
        write_pcd(tile_path, basic_cloud(points[selected], intensity[selected]))
        tile_records.append({
            'file': str(tile_path.relative_to(release)),
            'tile_x': int(key[0]), 'tile_y': int(key[1]),
            'points': int(np.count_nonzero(selected)),
        })

    calibration_path = args.calibration.expanduser().resolve()
    calibration = json.loads(calibration_path.read_text())
    range_correction = calibration.get('range_correction') or {}
    pan_axis = calibration.get('pan_axis') or {}
    angular = (calibration.get('intrinsics') or {}).get('angular_correction') or {}
    range_bias = abs(float(range_correction.get('bias_m', float('inf'))))
    range_residual = float(range_correction.get('residual_p95_m', float('inf')))
    pan_residual = float(pan_axis.get('residual_p95_m', float('inf')))
    angular_residual = float(angular.get('residual_p95_deg', float('inf')))
    if range_bias > args.maximum_range_bias:
        raise RuntimeError(f'LiDAR range bias {range_bias:.4f} m exceeds release gate')
    if range_residual > args.maximum_range_residual_p95:
        raise RuntimeError(
            f'LiDAR range calibration P95 {range_residual:.4f} m exceeds release gate')
    if pan_residual > args.maximum_pan_residual_p95:
        raise RuntimeError(
            f'pan-axis calibration P95 {pan_residual:.4f} m exceeds release gate')
    if angular_residual > args.maximum_angular_residual_p95_deg:
        raise RuntimeError(
            f'angular calibration P95 {angular_residual:.4f} deg exceeds release gate')

    run_manifests = [args.run01_manifest.expanduser().resolve(),
                     args.run02_manifest.expanduser().resolve()]
    mapping_runs = []
    for expected, path in zip(('run01', 'run02'), run_manifests):
        manifest = json.loads(path.read_text())
        if manifest.get('session') != expected:
            raise ValueError(f'{path}: expected {expected}')
        backend = manifest.get('collection_backend', 'hardware tripod LiDAR')
        if 'CARLA' not in backend:
            if calibration.get('status', '').startswith('simulation_default'):
                raise RuntimeError(
                    'hardware map release is using the simulation identity calibration; '
                    'run range and pan-axis calibration first')
            if not range_correction.get('calibrated_utc'):
                raise RuntimeError('hardware range calibration timestamp is missing')
            if not pan_axis.get('calibrated_utc'):
                raise RuntimeError('hardware pan-axis calibration timestamp is missing')
            if not angular.get('calibrated_utc'):
                raise RuntimeError('hardware angular calibration timestamp is missing')
        mapping_runs.append({
            'run_name': expected,
            'collection_method': manifest.get('collection_backend', 'tripod stop-go LiDAR'),
            'station_manifest': str(path),
            'station_manifest_sha256': digest(path),
            'stations': len(manifest.get('stations', [])),
            'calibration_status': manifest.get('calibration_status'),
        })
    lineage = {
        'schema_version': 2,
        'mapping_runs': mapping_runs,
        'mapping_method': 'tripod stop-go pure-LiDAR multi-session pose graph',
        'formal_candidate': True,
        'run04_used_for_map_building': False,
        'uses_imu_for_mapping': False,
        'uses_gnss_for_mapping': False,
        'uses_vehicle_odometry_for_mapping': False,
        'carla_truth_used_as_optimization_input': False,
        'carla_truth_used_for_release_frame_alignment_only': bool(
            alignment_metadata),
        'candidate': str(candidate),
        'candidate_checksums_sha256': digest(candidate / 'checksums.sha256'),
        'release_frame_alignment_metadata': (
            str(alignment_metadata) if alignment_metadata else None),
        'release_frame_alignment_metadata_sha256': (
            digest(alignment_metadata) if alignment_metadata else None),
        'lidar_calibration': str(calibration_path),
        'lidar_calibration_sha256': digest(calibration_path),
    }
    (release / 'source_pipeline_manifest.json').write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2) + '\n')
    shutil.copy2(report_path, release / 'source_fusion_summary.json')
    for name in ('station_poses.csv', 'registration_edges.csv',
                 'registration_report.json'):
        path = candidate / name
        if path.is_file():
            shutil.copy2(path, release / name)

    map_origin = {
        'frame_id': 'map',
        'position_m': {'x': 0.0, 'y': 0.0, 'z': 0.0},
        'coordinate_convention': coordinate_convention,
        'geodetic_origin': origin,
        'source_metadata': str(alignment_metadata) if alignment_metadata else None,
    }
    (release / 'map_origin.yaml').write_text(
        yaml.safe_dump(map_origin, allow_unicode=True, sort_keys=False))
    metadata = {
        'schema_version': 2,
        'map_version': args.version,
        'created_by': 'HD_Map_Generation_Stop_Go/tools/stop_go/release_ndt_map.py',
        'mapping_method': 'tripod stop-go pure LiDAR',
        'source_static_map': str(source),
        'source_static_map_sha256': digest(source),
        'frame_id': 'map', 'ndt_map': ndt_path.name,
        'ndt_voxel_size_m': args.ndt_voxel_size,
        'tile_size_m': args.tile_size,
        'minimum_confidence': args.minimum_confidence,
        'minimum_sessions': args.minimum_sessions,
        'minimum_physical_stations': args.minimum_physical_stations,
        'minimum_viewpoint_baseline_m': args.minimum_viewpoint_baseline,
        'calibration_status': calibration.get('status'),
        'calibration_sha256': digest(calibration_path),
        'points': len(points),
        'bounds_m': {'minimum': points.min(axis=0).tolist(),
                     'maximum': points.max(axis=0).tolist()},
        'tiles': tile_records,
        'run04_used_for_map_building': False,
    }
    (release / 'map_metadata.yaml').write_text(
        yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False))
    artifacts = sorted(path for path in release.rglob('*') if path.is_file())
    with (release / 'checksums.sha256').open('w') as stream:
        for path in artifacts:
            if path.name != 'checksums.sha256':
                stream.write(f'{digest(path)}  {path.relative_to(release)}\n')
    print(release)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
