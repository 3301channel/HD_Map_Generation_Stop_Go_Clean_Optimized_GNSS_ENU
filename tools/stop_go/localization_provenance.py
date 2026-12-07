"""Load original scan origins only from poses bound to a frozen map build.

This authenticates recorded artifact relationships, not surveyed pose accuracy.
A fused cloud must never be treated as a scan from the map coordinate origin.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from validation_provenance import (GEOMETRIC_COMPLETE_STATUSES, ProvenanceError, checked_digest,
                                   resolve_path)


def _identifier(value, description):
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceError(f'{description}: missing nonempty identifier')
    return value


def load_localization_references(evidence):
    """Return station-frame clouds and estimated map_from_station transforms.

    ``evidence`` must come from ``load_build_evidence``. All pose, map-report,
    registration-report and station-cloud bindings are rechecked here. Older
    builds without an explicit pose-table binding are rejected, never upgraded
    by silently trusting a currently available CSV.
    """
    report = evidence['build_report']
    build_path = Path(evidence['build_report_path']).resolve()
    checked_digest(build_path, evidence['build_report_sha256'], 'frozen build report')
    if report.get('status') not in GEOMETRIC_COMPLETE_STATUSES:
        raise ProvenanceError('localization references require a completed candidate map')
    pose_path = resolve_path(report.get('station_poses', ''), build_path.parent)
    pose_sha = checked_digest(pose_path, report.get('station_poses_sha256'),
                              'frozen station poses')
    # Use the bytes we verify below, rather than an unbound second parse.
    pose_bytes = pose_path.read_bytes()
    if hashlib.sha256(pose_bytes).hexdigest() != pose_sha:
        raise ProvenanceError('station poses changed while loading localization references')

    map_report_path = resolve_path(report.get('map_report', ''), build_path.parent)
    map_report_sha = checked_digest(map_report_path, report.get('map_report_sha256'),
                                    'frozen fusion report')
    map_report_bytes = map_report_path.read_bytes()
    if hashlib.sha256(map_report_bytes).hexdigest() != map_report_sha:
        raise ProvenanceError('fusion report changed while loading localization references')
    fusion = json.loads(map_report_bytes)
    if (fusion.get('status') != 'complete' or fusion.get('quality_passed') is not True or
            fusion.get('station_poses_sha256') != pose_sha or
            resolve_path(fusion.get('station_poses', ''), map_report_path.parent) != pose_path):
        raise ProvenanceError('fusion report does not bind the consumed station poses')
    if resolve_path((fusion.get('files') or {}).get('static_map', ''), map_report_path.parent) != Path(evidence['map']).resolve():
        raise ProvenanceError('fusion report static map differs from frozen build')
    checked_digest(evidence['map'], evidence['map_sha256'], 'frozen static map')

    registration_path = resolve_path(report.get('registration_report', ''), build_path.parent)
    registration_sha = checked_digest(registration_path, report.get('registration_report_sha256'),
                                       'frozen registration report')
    registration_bytes = registration_path.read_bytes()
    if hashlib.sha256(registration_bytes).hexdigest() != registration_sha:
        raise ProvenanceError('registration report changed while loading localization references')
    registration = json.loads(registration_bytes)
    stations = evidence['stations']
    if (not stations or registration.get('optimizer_success') is not True or
            registration.get('nodes') != len(stations) or fusion.get('station_nodes') != len(stations)):
        raise ProvenanceError('registration/fusion station counts or success do not match source evidence')

    expected = {}
    for station in stations:
        key = (_identifier(station.get('session'), 'building session'),
               _identifier(station.get('station_id'), 'building station'))
        if key in expected:
            raise ProvenanceError(f'duplicate building station identity: {key}')
        _identifier(station.get('physical_station_id'), f'{key} physical station')
        checked_digest(station['cloud'], station.get('cloud_sha256'), 'building station cloud')
        expected[key] = station
    reader = csv.DictReader(io.StringIO(pose_bytes.decode('utf-8'), newline=''))
    fields = reader.fieldnames or []
    required = {'node_id', 'session', 'station_id', 'physical_station_id', 'cloud',
                'x', 'y', 'z', 'roll', 'pitch', 'yaw'}
    if len(set(fields)) != len(fields) or not required.issubset(fields):
        raise ProvenanceError('station pose CSV has missing or duplicate columns')
    rows = list(reader)
    if len(rows) != len(expected):
        raise ProvenanceError('pose table must contain every building station exactly once')
    references, seen, node_ids = [], set(), set()
    for row in rows:
        key = (row['session'], row['station_id'])
        if key not in expected or key in seen:
            raise ProvenanceError(f'unknown or duplicate station in pose table: {key}')
        seen.add(key)
        station = expected[key]
        physical = _identifier(row['physical_station_id'], f'{key} pose physical station')
        if physical != station['physical_station_id']:
            raise ProvenanceError(f'{key}: pose physical station differs from source evidence')
        cloud = resolve_path(row['cloud'], pose_path.parent)
        if cloud != Path(station['cloud']).resolve():
            raise ProvenanceError(f'{key}: pose cloud differs from frozen station cloud')
        try:
            node_id = int(row['node_id'])
            values = np.array([float(row[name]) for name in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')])
        except (ValueError, TypeError) as error:
            raise ProvenanceError(f'{key}: invalid node id or pose numbers') from error
        if node_id < 0 or node_id in node_ids:
            raise ProvenanceError('pose node IDs must be nonnegative and unique')
        node_ids.add(node_id)
        if not np.isfinite(values).all():
            raise ProvenanceError(f'{key}: nonfinite station pose')
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler('xyz', values[3:]).as_matrix()
        matrix[:3, 3] = values[:3]
        if (not np.isfinite(matrix).all() or
                not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-8) or
                not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-8)):
            raise ProvenanceError(f'{key}: station pose is not a proper rigid transform')
        references.append({'node_id': node_id, 'session': key[0], 'station_id': key[1],
                           'physical_station_id': physical, 'cloud': str(cloud),
                           'cloud_sha256': station['cloud_sha256'], 'map_from_station': matrix})
    if node_ids != set(range(len(rows))):
        raise ProvenanceError('pose node IDs must index every building station exactly once')
    if set(expected) != seen:
        raise ProvenanceError('station poses omit building stations')
    # Detect file modifications during validation/parse. Original scan content
    # is additionally rechecked by load_build_evidence after localization.
    for path, expected_sha, label in (
            (build_path, evidence['build_report_sha256'], 'frozen build report'),
            (pose_path, pose_sha, 'frozen station poses'),
            (map_report_path, map_report_sha, 'frozen fusion report'),
            (registration_path, registration_sha, 'frozen registration report')):
        checked_digest(path, expected_sha, label)
    references.sort(key=lambda item: item['node_id'])
    return references, {
        'method': 'original_station_clouds_and_fusion_consumed_pose_table',
        'stations': len(references),
        'physical_stations': len({item['physical_station_id'] for item in references}),
        'station_poses': str(pose_path), 'station_poses_sha256': pose_sha,
        'map_report': str(map_report_path), 'map_report_sha256': map_report_sha,
        'registration_report': str(registration_path), 'registration_report_sha256': registration_sha,
        'build_report_sha256': evidence['build_report_sha256'],
        'map_sha256': evidence['map_sha256'],
        'clouds_sha256': {f"{item['session']}/{item['station_id']}": item['cloud_sha256']
                          for item in references},
        'uses_independent_pose_truth': False,
        'poses_are_estimated_not_surveyed': True,
        'fused_map_is_not_a_single_origin_scan': True,
    }
