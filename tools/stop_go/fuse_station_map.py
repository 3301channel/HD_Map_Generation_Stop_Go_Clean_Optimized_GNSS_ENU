#!/usr/bin/env python3
"""Fuse optimized station clouds using temporal and spatial provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import make_structured, read_pcd, write_pcd, xyz  # noqa: E402


def read_poses(path, content=None):
    # main passes the exact bytes whose digest is recorded in the report.
    # Reading again after hashing would leave the consumed poses unbound.
    content = path.read_bytes() if content is None else content
    rows = list(csv.DictReader(io.StringIO(content.decode('utf-8'), newline='')))
    required = {'node_id', 'session', 'station_id', 'x', 'y', 'z',
                'roll', 'pitch', 'yaw', 'cloud'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'{path}: invalid station pose table')
    for row in rows:
        row.setdefault('physical_station_id', row['station_id'])
    return rows


def transform(row):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', [
        float(row['roll']), float(row['pitch']), float(row['yaw'])]).as_matrix()
    matrix[:3, 3] = [float(row['x']), float(row['y']), float(row['z'])]
    return matrix


def per_node_voxel(coordinates, intensity, observations, leaf):
    if not len(coordinates):
        return (np.empty((0, 3), dtype=np.int32), np.empty((0, 3)),
                np.empty(0), np.empty(0))
    keys = np.floor(coordinates / leaf).astype(np.int32)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]; coordinates = coordinates[order]
    intensity = intensity[order]; observations = observations[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    total = np.add.reduceat(observations, starts)
    points = np.add.reduceat(coordinates * observations[:, None], starts, axis=0) / total[:, None]
    values = np.add.reduceat(intensity * observations, starts) / total
    return keys[starts], points, values, total


def merge_sources(pieces, args):
    from fusion_support import geometric_fusion
    return geometric_fusion(pieces, args)


def static_cloud(result):
    points = result['points']
    return make_structured({
        'x': points[:, 0].astype('<f4'), 'y': points[:, 1].astype('<f4'),
        'z': points[:, 2].astype('<f4'),
        'intensity': result['intensity'].astype('<f4'),
        'observations': np.minimum(
            result['observations'], np.iinfo(np.uint32).max).astype('<u4'),
        'node_count': np.minimum(result['node_count'], 65535).astype('<u2'),
        'session_count': np.minimum(result['session_count'], 255).astype('<u1'),
        'physical_station_count': np.minimum(
            result['physical_station_count'], 65535).astype('<u2'),
        'viewpoint_baseline_m': result['viewpoint_baseline_m'].astype('<f4'),
        'variance': result['variance'].astype('<f4'),
        'spread_m': result['spread_m'].astype('<f4'),
        'confidence': result['confidence'].astype('<f4'),
        'normal_support_count': np.minimum(result['normal_support_count'], 65535).astype('<u2'),
        'unresolved_nearby_evidence': result['unresolved_nearby_evidence'].astype('<u1'),
        'raw_ray_candidate_count': result['ray_source_candidate_count'].astype('<u2'),
    })


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def measured_voxel_representatives(points, intensity, voxel):
    """Downsample without inventing a centroid between distinct measured layers."""
    keys = np.floor(points / voxel).astype(np.int32)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1))]
    selected = order[starts] if len(order) else np.empty(0, dtype=np.intp)
    return points[selected], intensity[selected]


def fusion_visibility_index(path, expected_sha, rows, pose_sha, registration_dir):
    """Bind raw observations to exactly the geometry and station IDs being fused."""
    audit = {}
    if path is not None:
        path = path.expanduser().resolve()
        raw = path.read_bytes()
        if not expected_sha or hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError('fusion visibility index SHA mismatch')
        data = json.loads(raw)
        audit.update(visibility_index=str(path), visibility_index_sha256=expected_sha)
    else:
        if expected_sha:
            raise ValueError('visibility SHA provided without index')
        report_path = registration_dir / 'registration_report.json'
        if not report_path.exists():
            return {}, {'visibility_evidence_mode': 'unavailable; suspect surfaces cannot be certified'}
        report = json.loads(report_path.read_text())
        manifests = report.get('station_manifest_sha256', {})
        if not manifests:
            return {}, {'visibility_evidence_mode': 'unavailable; suspect surfaces cannot be certified'}
        data = {'schema': 'fusion_surface_visibility_index_v1',
                'station_poses_sha256': pose_sha, 'station_manifests': [], 'stations': []}
        for name, expected in manifests.items():
            manifest_path = Path(name).expanduser().resolve()
            if digest(manifest_path) != expected:
                raise ValueError('registered station manifest changed')
            manifest = json.loads(manifest_path.read_text())
            session = manifest['session']
            data['station_manifests'].append({'session': session, 'path': str(manifest_path), 'sha256': expected})
            by_id = {s['station_id']: s for s in manifest['stations']}
            for row in rows:
                if row['session'] == session:
                    data['stations'].append({'node_id': int(row['node_id']), 'session': session,
                        'station_id': row['station_id'], 'base_dir': str(manifest_path.parent),
                        'station': by_id[row['station_id']]})
        audit.update(visibility_registration_report=str(report_path),
                     visibility_registration_report_sha256=digest(report_path))
    if (data.get('schema') != 'fusion_surface_visibility_index_v1' or
            data.get('station_poses_sha256') != pose_sha):
        raise ValueError('visibility index does not match consumed poses')
    bound = {}
    for reference in data['station_manifests']:
        p = Path(reference['path']).expanduser().resolve()
        if digest(p) != reference['sha256']:
            raise ValueError('fusion visibility source manifest changed')
        manifest = json.loads(p.read_text())
        if manifest['session'] != reference['session']:
            raise ValueError('visibility session mismatch')
        for station in manifest['stations']:
            key = (reference['session'], station['station_id'])
            if key in bound:
                raise ValueError('duplicate visibility station')
            bound[key] = (station, p.parent)
    by_node = {int(r['node_id']): r for r in rows}
    result = {}
    for record in data['stations']:
        node = record['node_id']
        if node not in by_node or node in result:
            raise ValueError('visibility station coverage differs')
        row = by_node[node]
        if (record['session'], record['station_id']) != (row['session'], row['station_id']):
            raise ValueError('visibility node identity mismatch')
        station, base = bound[(row['session'], row['station_id'])]
        if station != record['station'] or base != Path(record['base_dir']).resolve():
            raise ValueError('visibility station record differs from bound manifest')
        if (base / station['cloud']).resolve() != Path(row['cloud']).resolve():
            raise ValueError('visibility geometry path mismatch')
        sidecar = station.get('visibility', {})
        if not sidecar or digest((base / sidecar['manifest']).resolve()) != sidecar.get('sha256'):
            raise ValueError('missing or changed raw visibility sidecar')
        result[node] = {'station_visibility_station': station,
                        'visibility_session': row['session'], 'visibility_base_dir': str(base)}
    if set(result) != set(by_node):
        raise ValueError('visibility index omitted a fused station')
    audit.update(visibility_evidence_mode='bound independent raw frames',
                 visibility_station_count=len(result), visibility_station_manifests=data['station_manifests'])
    return result, audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('station_poses', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--archive-voxel', type=float, default=0.05)
    parser.add_argument('--static-voxel', type=float, default=0.10)
    parser.add_argument('--ndt-point-leaf', type=float, default=0.15)
    parser.add_argument('--maximum-ndt-range', type=float, default=100.0)
    parser.add_argument('--minimum-sessions', type=int, default=2)
    parser.add_argument('--minimum-physical-stations', type=int, default=2)
    parser.add_argument('--minimum-viewpoint-baseline', type=float, default=1.0)
    parser.add_argument('--maximum-static-spread', type=float, default=0.05)
    parser.add_argument('--support-radius', type=float, default=0.12)
    parser.add_argument('--support-normal-angle-deg', type=float, default=30.0)
    parser.add_argument('--conflict-radius', type=float, default=0.30)
    parser.add_argument('--maximum-conflict-fraction', type=float, default=0.05)
    parser.add_argument('--minimum-static-points', type=int, default=500)
    parser.add_argument('--minimum-station-coverage', type=float, default=0.20)
    parser.add_argument('--tile-size', type=float, default=20.0)
    parser.add_argument('--fusion-workers', type=int, default=4,
                        help='parallel source-voting blocks (default: 4; use 1 for serial)')
    parser.add_argument('--normal-workers', type=int, default=4,
                        help='parallel station normal preparation (default: 4; 1 for serial)')
    parser.add_argument('--visibility-index', type=Path,
                        help='SHA-bound station/raw-frame index; otherwise discover registration manifests')
    parser.add_argument('--visibility-index-sha256')
    args = parser.parse_args()
    if args.normal_workers < 1:
        parser.error('--normal-workers must be at least 1')
    if args.fusion_workers < 1:
        parser.error('--fusion-workers must be at least 1')
    for name in ('archive_voxel', 'static_voxel', 'ndt_point_leaf',
                 'maximum_ndt_range', 'maximum_static_spread', 'tile_size', 'support_radius', 'conflict_radius'):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f'--{name.replace("_", "-")} must be finite and positive')
    if (args.minimum_sessions < 1 or args.minimum_physical_stations < 1 or
            not np.isfinite(args.minimum_viewpoint_baseline) or args.minimum_viewpoint_baseline < 0):
        parser.error('invalid provenance thresholds')
    if not 0 < args.support_normal_angle_deg <= 90:
        parser.error('support-normal-angle-deg must be in (0, 90]')
    if args.conflict_radius <= args.support_radius:
        parser.error('conflict-radius must be greater than support-radius')
    if args.minimum_static_points < 1 or not 0 <= args.minimum_station_coverage <= 1:
        parser.error('invalid map coverage thresholds')
    if not 0 <= args.maximum_conflict_fraction <= 1:
        parser.error('maximum-conflict-fraction must be in [0, 1]')
    pose_path = args.station_poses.expanduser().resolve()
    pose_content = pose_path.read_bytes()
    pose_binding = {'station_poses': str(pose_path),
                    'station_poses_sha256': hashlib.sha256(pose_content).hexdigest()}
    rows = read_poses(pose_path, pose_content)
    visibility, visibility_binding = fusion_visibility_index(
        args.visibility_index, args.visibility_index_sha256, rows,
        pose_binding['station_poses_sha256'], pose_path.parent)
    pose_binding.update(visibility_binding)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    args.surface_work_dir = output / 'surface_candidates'
    args.surface_ray_margin = .05
    args.surface_patch_radius = .12
    sessions = {name: index for index, name in enumerate(sorted({r['session'] for r in rows}))}
    physical_ids = {name: index for index, name in enumerate(sorted(
        {r['physical_station_id'] for r in rows}))}
    physical_origin_samples = {name: [] for name in physical_ids}
    for row in rows:
        physical_origin_samples[row['physical_station_id']].append(
            transform(row)[:3, 3])
    physical_origins = {
        name: np.mean(np.asarray(samples), axis=0)
        for name, samples in physical_origin_samples.items()}
    archive_records = []
    static_pieces = []
    node_summary = []
    for row in rows:
        _, source_cloud = read_pcd(row['cloud'], mmap=True)
        local = xyz(source_cloud)
        finite = np.all(np.isfinite(local), axis=1)
        local = local[finite]
        intensity = (np.asarray(source_cloud['intensity'][finite], dtype=np.float64)
                     if 'intensity' in source_cloud.dtype.names else np.zeros(len(local)))
        observations = (np.asarray(source_cloud['observations'][finite], dtype=np.float64)
                        if 'observations' in source_cloud.dtype.names else np.ones(len(local)))
        if not len(local):
            raise ValueError(f"station {row['session']}/{row['station_id']} has no finite points")
        intensity = np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(~np.isfinite(observations)) or np.any(observations <= 0):
            raise ValueError(f"station {row['session']}/{row['station_id']} has invalid observation weights")
        pose = transform(row)
        coordinates = local @ pose[:3, :3].T + pose[:3, 3]
        _, archive_xyz, archive_i, archive_o = per_node_voxel(
            coordinates, intensity, observations, args.archive_voxel)
        archive_records.append(make_structured({
            'x': archive_xyz[:, 0].astype('<f4'), 'y': archive_xyz[:, 1].astype('<f4'),
            'z': archive_xyz[:, 2].astype('<f4'), 'intensity': archive_i.astype('<f4'),
            'observations': np.minimum(archive_o, np.iinfo(np.uint32).max).astype('<u4'),
            'source_node': np.full(len(archive_xyz), int(row['node_id']), dtype='<u2'),
        }))
        core = np.linalg.norm(local, axis=1) <= args.maximum_ndt_range
        # Vote on the station's original surface samples before map-grid
        # quantization; global voxel boundaries must not decide support.
        core_xyz, core_i, core_o = coordinates[core], intensity[core], observations[core]
        static_pieces.append({
            'points': core_xyz, 'intensity': core_i,
            'observations': core_o, 'node_code': int(row['node_id']),
            'session_code': sessions[row['session']],
            'physical_code': physical_ids[row['physical_station_id']],
            # Cross-session repeats of one marked tripod location share one
            # canonical origin; pose drift cannot manufacture extra baseline.
            'origin': physical_origins[row['physical_station_id']],
            # Normal reliability uses rays from this actual acquisition pose.
            'sensor_origin': pose[:3, 3].copy(),
            'rotation': pose[:3, :3].copy(),
            **visibility.get(int(row['node_id']), {}),
        })
        node_summary.append({
            'node_id': int(row['node_id']), 'session': row['session'],
            'station_id': row['station_id'],
            'physical_station_id': row['physical_station_id'],
            'input_points': int(len(source_cloud)),
            'core_range_points': int(np.count_nonzero(core)),
            'archive_points': int(len(archive_xyz)),
        })
        print(f"node={row['node_id']} {row['session']}/{row['station_id']} "
              f"archive={len(archive_xyz)} core={np.count_nonzero(core)}")
    archive = np.concatenate(archive_records)
    archive_path = write_pcd(output / 'archive_map.pcd', archive)
    archive_points = len(archive)
    # The archive is already on disk; only its count enters the report.
    del archive_records, archive
    no_core_points = not any(len(piece['points']) for piece in static_pieces)
    if no_core_points:
        # Preserve the same auditable failure report even when range filtering
        # leaves nothing for geometric voting. Every input node is added to
        # zero-coverage diagnostics below, and the archive remains diagnostic.
        merged = {
            'points': np.empty((0, 3)), 'candidate_voxels': 0, 'kept_voxels': 0,
            'station_coverage': [], 'candidate_tiles': {}, 'surface_conflict_fraction': 0.,
            **{key: 0 for key in ('rejected_sessions', 'rejected_physical_stations',
                                 'rejected_baseline', 'rejected_spread', 'rejected_surface_conflicts')},
        }
    else:
        merged = merge_sources(static_pieces, args)
    # Fusion returns independent selected arrays; source pieces are no longer used.
    del static_pieces
    from fusion_support import route_neighbourhood_diagnostic
    route_diagnostic = route_neighbourhood_diagnostic(rows, merged['points'])
    thresholds = {
        'minimum_sessions': args.minimum_sessions,
        'minimum_distinct_physical_stations': args.minimum_physical_stations,
        'minimum_viewpoint_baseline_m': args.minimum_viewpoint_baseline,
        'maximum_static_spread_m': args.maximum_static_spread,
        'maximum_ndt_source_range_m': args.maximum_ndt_range,
        'support_radius_m': args.support_radius,
        'support_normal_angle_deg': args.support_normal_angle_deg,
        'conflict_radius_m': args.conflict_radius,
        'maximum_conflict_fraction': args.maximum_conflict_fraction,
        'minimum_static_points': args.minimum_static_points,
        'minimum_station_supported_fraction': args.minimum_station_coverage,
    }
    rejection_counts = {key: merged[key] for key in (
        'rejected_sessions', 'rejected_physical_stations', 'rejected_baseline',
        'rejected_spread', 'rejected_surface_conflicts')}
    failures = ['no_points_in_fusion_range'] if no_core_points else []
    if len(merged['points']) < args.minimum_static_points:
        failures.append('minimum_static_points')
    insufficient = [item['node_id'] for item in merged['station_coverage']
                    if item['supported_fraction'] < args.minimum_station_coverage]
    # Include stations with no core-range samples; they must not disappear from
    # coverage assessment just because the geometry helper has no points.
    known_nodes = {item['node_id'] for item in merged['station_coverage']}
    for row in rows:
        node_id = int(row['node_id'])
        if node_id not in known_nodes:
            merged['station_coverage'].append({'node_id': node_id, 'candidate_points': 0,
                'supported_points': 0, 'supported_fraction': 0., 'conflict_fraction': 0.})
            insufficient.append(node_id)
    if insufficient:
        failures.append('insufficient_station_coverage')
    if merged['surface_conflict_fraction'] > args.maximum_conflict_fraction:
        failures.append('surface_conflicts_require_review')
    if failures:
        failure = {
            'schema_version': 3, 'status': 'failed', 'quality_passed': False,
            **pose_binding,
            'error': 'fusion quality checks failed', 'failure_reasons': failures,
            'archive_map_is_diagnostic_only': True,
            'station_nodes': len(rows), 'sessions': len(sessions),
            'static_candidate_voxels': merged['candidate_voxels'],
            'static_kept_voxels': merged['kept_voxels'],
            'rejection_counts': rejection_counts, 'thresholds': thresholds,
            'station_coverage': merged['station_coverage'],
            'insufficient_coverage_nodes': insufficient,
            'quality_tiles': merged['candidate_tiles'],
            'route_neighbourhood_diagnostic': route_diagnostic,
            'surface_conflict_fraction': merged['surface_conflict_fraction'],
            'surface_evidence': merged.get('evidence', {}),
            'limitations': ['Nearby surfaces alone do not prove conflict; raw-ray confirmation requires temporal and independent-source support.',
                            'Coverage is relative to recorded station observations, not a certificate of complete road coverage.'],
            'files': {'archive_map': str(archive_path)},
        }
        (output / 'map_report.json').write_text(
            json.dumps(failure, ensure_ascii=False, indent=2) + '\n')
        print('Fusion quality checks failed: ' + ', '.join(failures), file=sys.stderr)
        print(f'Diagnostics: {output / "map_report.json"}', file=sys.stderr)
        return 1
    static = static_cloud(merged)
    static_path = write_pcd(output / 'static_map.pcd', static)
    static_points = len(static)
    del static
    ndt_points, ndt_intensity = measured_voxel_representatives(
        merged['points'], merged['intensity'], args.ndt_point_leaf)
    ndt = make_structured({
        'x': ndt_points[:, 0].astype('<f4'), 'y': ndt_points[:, 1].astype('<f4'),
        'z': ndt_points[:, 2].astype('<f4'), 'intensity': ndt_intensity.astype('<f4')})
    ndt_path = write_pcd(output / f'ndt_map_{args.ndt_point_leaf:.2f}m.pcd', ndt)
    ndt_count = len(ndt)
    del ndt_points, ndt_intensity, ndt

    tiles = {name: dict(item, points=0) for name, item in merged['candidate_tiles'].items()}
    tile_key = np.floor(merged['points'][:, :2] / args.tile_size).astype(np.int32)
    for key in np.unique(tile_key, axis=0):
        mask = np.all(tile_key == key, axis=1)
        name = f'{int(key[0])},{int(key[1])}'
        tiles.setdefault(name, {'candidate_points': 0, 'supported_points': 0,
                                 'supported_fraction': None, 'conflict_points': 0}).update({
            'points': int(np.count_nonzero(mask)),
            'session_count_p05': float(np.percentile(merged['session_count'][mask], 5)),
            'physical_station_count_p05': float(np.percentile(
                merged['physical_station_count'][mask], 5)),
            'viewpoint_baseline_p05_m': float(np.percentile(
                merged['viewpoint_baseline_m'][mask], 5)),
            'confidence_p05': float(np.percentile(merged['confidence'][mask], 5)),
            'spread_p95_m': float(np.percentile(merged['spread_m'][mask], 95)),
        })
    report = {
        'schema_version': 3,
        **pose_binding,
        'status': 'complete', 'quality_passed': True,
        'method': ('measurement-preserving bilateral point-to-plane support; '
                   'finite-patch raw-ray contradiction verification before voxel reduction'),
        'coordinate_frame': 'local map frame anchored at the first input station',
        'station_nodes': len(rows), 'physical_stations': len(physical_ids),
        'sessions': len(sessions), 'archive_points': archive_points,
        'static_points': static_points, 'ndt_points': ndt_count,
        'static_candidate_voxels': merged['candidate_voxels'],
        'static_kept_voxels': merged['kept_voxels'],
        'static_keep_fraction': merged['supported_points'] / merged['candidate_points'],
        'static_keep_fraction_basis': 'pre-voxel source samples passing geometric support gates',
        'rejection_count_unit': 'pre-voxel source samples; rejection reasons can overlap',
        'rejection_counts': rejection_counts,
        'thresholds': thresholds,
        'station_coverage': merged['station_coverage'],
        'route_neighbourhood_diagnostic': route_diagnostic,
        'surface_conflict_fraction': merged['surface_conflict_fraction'],
        'unknown_normal_candidate_fraction': merged['unknown_normal_candidate_fraction'],
        'surface_evidence': merged['evidence'],
        'confidence_is_calibrated_probability': False,
        'limitations': ['Support and coverage refer to recorded surfaces; unobserved road areas require separate route inspection.',
                       'Occluded or unobserved directions are not free space; unresolved raw-ray evidence is not accuracy acceptance.',
                       'Geometric fusion consistency is not independent localization validation.'],
        'voxel_sizes_m': {
            'archive': args.archive_voxel, 'static': args.static_voxel,
            'ndt_point_leaf': args.ndt_point_leaf},
        'support_decided_before_voxel_reduction': True,
        'static_and_ndt_coordinates': 'selected measured samples; no cross-surface coordinate averaging',
        'nodes': node_summary, 'quality_tiles': tiles,
        'files': {'archive_map': str(archive_path), 'static_map': str(static_path),
                  'ndt_map': str(ndt_path)},
    }
    (output / 'map_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    checksum_paths = [archive_path, static_path, ndt_path, output / 'map_report.json']
    (output / 'checksums.sha256').write_text(''.join(
        f'{digest(path)}  {path.name}\n' for path in checksum_paths))
    print(json.dumps({key: report[key] for key in (
        'station_nodes', 'physical_stations', 'archive_points', 'static_points',
        'ndt_points', 'static_keep_fraction')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
