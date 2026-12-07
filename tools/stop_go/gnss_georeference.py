#!/usr/bin/env python3
"""Strict, no-scale GNSS association for an already registered local map.

This module never changes station poses or point clouds.  GNSS coordinates
refer to the positioning antenna phase centre.  Receiver heading/IMU data is
neither accepted nor inferred.  With a declared antenna lever arm, a single
SE(3) transform relates the existing map to a local ENU frame.  Independent
check stations are excluded from fitting, origin selection and outlier removal.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    from .gnss_datum import (WGS84_A, WGS84_F, WGS84_E2, SUPPORTED_DATUMS, _points,
        lla_to_ecef, ecef_to_lla, ecef_to_enu_rotation, lla_to_enu, enu_to_lla,
        datum_metadata, validate_artifact_datum, validate_anchor_datum, resolve_input_reference)
except ImportError:
    from gnss_datum import (WGS84_A, WGS84_F, WGS84_E2, SUPPORTED_DATUMS, _points,
        lla_to_ecef, ecef_to_lla, ecef_to_enu_rotation, lla_to_enu, enu_to_lla,
        datum_metadata, validate_artifact_datum, validate_anchor_datum, resolve_input_reference)


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7) or
            not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-7)):
        raise ValueError('expected a finite proper rigid 4x4 transform (scale is forbidden)')
    return matrix


def transform_points(points, transform):
    transform = rigid_matrix(transform)
    return _points(points, 'points') @ transform[:3, :3].T + transform[:3, 3]


def station_key(row):
    session, station = row.get('session'), row.get('station_id')
    if not isinstance(session, str) or not session or not isinstance(station, str) or not station:
        raise ValueError('station identity requires nonempty session and station_id strings')
    return session, station


def read_pose_csv(path):
    """Read the actual registration CSV convention: radians, extrinsic xyz RPY."""
    result = {}
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'session', 'station_id', 'x', 'y', 'z', 'roll', 'pitch', 'yaw'}
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not required.issubset(reader.fieldnames):
            raise ValueError('station pose CSV has missing/duplicate fields')
        for row in reader:
            key = station_key(row)
            if key in result:
                raise ValueError(f'duplicate station pose: {key}')
            values = np.asarray([float(row[k]) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')])
            if not np.isfinite(values).all():
                raise ValueError(f'nonfinite station pose: {key}')
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler('xyz', values[3:]).as_matrix()
            matrix[:3, 3] = values[:3]
            result[key] = rigid_matrix(matrix)
    if not result:
        raise ValueError('empty station pose CSV')
    return result


def antenna_map_point(map_from_lidar, lever_arm_lidar_m):
    """Antenna = lidar origin + map_from_lidar.rotation @ measured lever arm."""
    lever = _points(lever_arm_lidar_m, 'lever_arm_lidar_m')
    if lever.shape != (3,):
        raise ValueError('lever arm requires one 3D vector in the lidar axes')
    return transform_points(lever, map_from_lidar)


def _geometry(points):
    points = np.asarray(points)
    centred = points - np.mean(points, axis=0)
    spread = np.linalg.svd(centred, compute_uv=False) / math.sqrt(len(points))
    baseline = float(np.max(np.linalg.norm(points[:, None] - points[None, :], axis=-1)))
    return {'baseline_m': baseline, 'principal_spread_m': spread.tolist(),
            'second_to_first_ratio': float(spread[1] / max(spread[0], 1e-15)),
            'noncollinearity_condition': float(spread[0] / max(spread[1], 1e-15)),
            'bbox_min_m': points.min(axis=0).tolist(),
            'bbox_max_m': points.max(axis=0).tolist()}


def _spatial_holdouts(points, count):
    """Deterministic farthest-point selection using MAP positions only."""
    centre = np.median(points, axis=0)
    selected = [int(np.argmax(np.linalg.norm(points - centre, axis=1)))]
    while len(selected) < count:
        distances = np.min(np.linalg.norm(points[:, None] - points[selected][None, :], axis=-1), axis=1)
        distances[selected] = -1
        selected.append(int(np.argmax(distances)))
    return np.asarray(sorted(selected), dtype=int)


def _kabsch(source, target, weights=None):
    weights = np.ones(len(source)) if weights is None else np.asarray(weights)
    weights = weights / weights.sum()
    source_centre = np.sum(source * weights[:, None], axis=0)
    target_centre = np.sum(target * weights[:, None], axis=0)
    u, _, vt = np.linalg.svd((source - source_centre).T @ ((target - target_centre) * weights[:, None]))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = target_centre - rotation @ source_centre
    return result


def _errors(source, target, transform):
    delta = transform_points(source, transform) - target
    return delta, np.linalg.norm(delta[:, :2], axis=1), np.abs(delta[:, 2])


def _robust_rigid(source, target, sigmas, horizontal_gate, vertical_gate, minimum_inliers):
    """RANSAC seed + robust anisotropic refinement, using fit stations only."""
    combinations = math.comb(len(source), 3)
    if combinations <= 512:
        triples = list(itertools.combinations(range(len(source)), 3))
    else:
        rng = np.random.default_rng(610)
        selected = set()
        while len(selected) < 512:
            selected.add(tuple(sorted(rng.choice(len(source), 3, replace=False).tolist())))
        triples = sorted(selected)
    candidates = [_kabsch(source, target)]
    for indices in triples:
        indices = np.asarray(indices)
        for points in (source[indices], target[indices]):
            geometry = _geometry(points)
            if geometry['second_to_first_ratio'] < .02:
                break
        else:
            candidates.append(_kabsch(source[indices], target[indices]))
    best = None
    for transform in candidates:
        _, horizontal, vertical = _errors(source, target, transform)
        mask = (horizontal <= horizontal_gate) & (vertical <= vertical_gate)
        score = (int(mask.sum()), -float(np.median(horizontal[mask] + vertical[mask])) if mask.any() else -math.inf)
        if best is None or score > best[0]:
            best = (score, transform, mask)
    _, transform, mask = best
    if mask.sum() < minimum_inliers:
        raise ValueError('insufficient_rigid_fit_consensus')
    # Fix the robust consensus membership. Check points never enter this solve.
    p, q, sigma = source[mask], target[mask], sigmas[mask]
    centre = np.mean(p, axis=0)
    initial_rotation = transform[:3, :3].copy()
    initial_centre = transform_points(centre, transform)
    def unpack(parameters):
        rotation = Rotation.from_rotvec(parameters[:3]).as_matrix() @ initial_rotation
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = initial_centre + parameters[3:] - rotation @ centre
        return matrix
    def residual(parameters):
        return ((transform_points(p, unpack(parameters)) - q) / sigma).ravel()
    solved = least_squares(residual, np.zeros(6), loss='soft_l1', f_scale=1.0,
                           x_scale='jac', max_nfev=200, ftol=1e-11, xtol=1e-11, gtol=1e-11)
    transform = unpack(solved.x)
    _, horizontal, vertical = _errors(source, target, transform)
    final_inliers = mask & (horizontal <= horizontal_gate) & (vertical <= vertical_gate)
    if not solved.success or final_inliers.sum() < minimum_inliers:
        raise ValueError('rigid_refinement_failed_or_lost_consensus')
    return transform, final_inliers, {'nfev': int(solved.nfev), 'optimality': float(solved.optimality),
                                     'consensus_count': int(final_inliers.sum()), 'seed': 610}


def _statistics(delta):
    horizontal = np.linalg.norm(delta[:, :2], axis=1)
    vertical = np.abs(delta[:, 2])
    return {'count': len(delta), 'horizontal_rmse_m': float(np.sqrt(np.mean(horizontal ** 2))),
            'horizontal_max_m': float(np.max(horizontal)),
            'vertical_rmse_m': float(np.sqrt(np.mean(vertical ** 2))),
            'vertical_max_m': float(np.max(vertical)),
            'xyz_rmse_m': float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))}


def fit_georeference(poses, anchors, *, lever_arm_lidar_m=None, datum=None,
                     datum_confirmed=False, lever_arm_confirmed=False, mode='rigid3d',
                     datum_reference_epoch=None, datum_source=None,
                     lever_arm_source=None, lever_arm_uncertainty_m=None,
                     origin_lla=None, held_out_keys=None, level_rotation=None,
                     minimum_fit_stations=6, minimum_check_stations=3,
                     minimum_baseline_m=10., minimum_second_spread_m=.5,
                     ransac_horizontal_gate_m=1., ransac_vertical_gate_m=1.5,
                     maximum_fit_outlier_fraction=.20,
                     maximum_horizontal_rmse_m=.15, maximum_horizontal_error_m=.5,
                     maximum_vertical_rmse_m=.30, maximum_vertical_error_m=.75):
    """Fit an immutable map's geographic reference; diagnostics survive rejection.

    ``poses`` maps (session, station_id) to map_from_lidar 4x4 matrices.
    ``anchors`` is a list of eligibility-screened station dictionaries, with
    latitude_deg, longitude_deg and ellipsoid_height_m. Missing lever arms are
    NOT silently zeroed. Unconfirmed datum/lever arm never become accepted.

    Horizontal-only association is deliberately deferred: without a measured
    gravity alignment, roll/pitch and vertical translation must not be invented.
    No map-up or zero roll/pitch is fabricated from vehicle heading.
    """
    if mode not in ('rigid3d', 'horizontal'):
        raise ValueError('mode must be rigid3d or horizontal')
    integer_limits = (minimum_fit_stations, minimum_check_stations)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in integer_limits) or minimum_fit_stations < 6 or minimum_check_stations < 3:
        raise ValueError('at least 6 fit and 3 independent check stations are required')
    limits = (minimum_baseline_m, minimum_second_spread_m, ransac_horizontal_gate_m,
              ransac_vertical_gate_m, maximum_horizontal_rmse_m, maximum_horizontal_error_m,
              maximum_vertical_rmse_m, maximum_vertical_error_m)
    if not np.isfinite(limits).all() or min(limits) <= 0 or not 0 <= maximum_fit_outlier_fraction < .5:
        raise ValueError('metric limits must be finite and positive; outlier fraction must be in [0, .5)')
    result = {'schema_version': 1, 'accepted': False, 'status': 'rejected',
              'mode': mode, 'map_frame': 'map', 'geographic_frame': 'enu',
              'datum': datum, 'datum_confirmed': bool(datum_confirmed),
              'ellipsoid': datum, 'height_reference': 'ellipsoidal',
              'datum_reference_epoch': datum_reference_epoch, 'datum_source': datum_source,
              'lever_arm_lidar_m': None if lever_arm_lidar_m is None else np.asarray(lever_arm_lidar_m).tolist(),
              'lever_arm_confirmed': bool(lever_arm_confirmed),
              'lever_arm_source': lever_arm_source,
              'lever_arm_uncertainty_m': lever_arm_uncertainty_m,
              'lever_arm_accuracy_status': ('unknown' if lever_arm_uncertainty_m is None
                                            else 'user_declared_not_independently_verified'),
              'position_reference': 'GNSS positioning antenna phase centre',
              'acceptance_scope': 'georeference_only_not_map_quality',
              'scale': 1.0, 'map_geometry_changed': False,
              'T_enu_from_map': None, 'T_map_from_enu': None,
              'failures': [], 'excluded_stations': [],
              'limits': dict(zip(('minimum_baseline_m', 'minimum_second_spread_m',
                                 'ransac_horizontal_gate_m', 'ransac_vertical_gate_m',
                                 'maximum_horizontal_rmse_m', 'maximum_horizontal_error_m',
                                 'maximum_vertical_rmse_m', 'maximum_vertical_error_m'), map(float, limits))),
              'minimum_fit_stations': minimum_fit_stations, 'minimum_check_stations': minimum_check_stations,
              'maximum_fit_outlier_fraction': float(maximum_fit_outlier_fraction)}
    failures = result['failures']
    if lever_arm_lidar_m is None:
        failures.append('missing_antenna_lever_arm')
        result['status'] = 'pending_calibration'
        return result
    lever = _points(lever_arm_lidar_m, 'lever_arm_lidar_m')
    if lever.shape != (3,):
        raise ValueError('lever arm requires one finite 3-vector in lidar axes')
    if not lever_arm_confirmed:
        failures.append('antenna_lever_arm_unconfirmed')
        result['status'] = 'pending_calibration'
        return result
    if datum_confirmed is not True:
        failures.append('GNSS_datum_unconfirmed')
    try:
        metadata = datum_metadata(datum, datum_reference_epoch, datum_source)
        result.update(metadata)
    except (ValueError, TypeError) as error:
        failures.append(str(error))
        return result
    if mode == 'horizontal':
        failures.append('horizontal_mode_not_implemented_requires_external_gravity_alignment')
        return result
    records, seen = [], set()
    for anchor in anchors:
        validate_anchor_datum(anchor, metadata)
        key = station_key(anchor)
        if key in seen:
            raise ValueError(f'duplicate GNSS station: {key}')
        seen.add(key)
        label = '/'.join(key)
        reason = None
        if anchor.get('eligible') is not True:
            reason = 'GNSS_anchor_not_eligible'
        elif key not in poses:
            reason = 'station_not_in_registered_map'
        if reason:
            result['excluded_stations'].append({'station': label, 'reason': reason})
            continue
        lla = np.asarray([anchor['latitude_deg'], anchor['longitude_deg'],
                          anchor['ellipsoid_height_m']], dtype=np.float64)
        lla_to_ecef(lla, datum)
        horizontal_sigma = float(anchor.get('horizontal_sigma_m', .05))
        vertical_sigma = float(anchor.get('vertical_sigma_m', .15))
        if (not np.isfinite([horizontal_sigma, vertical_sigma]).all() or
                min(horizontal_sigma, vertical_sigma) <= 0):
            raise ValueError(f'uncertainty must be finite and positive: {key}')
        horizontal_sigma = max(horizontal_sigma, .05)
        vertical_sigma = max(vertical_sigma, .15)
        records.append((key, antenna_map_point(poses[key], lever), lla,
                        [horizontal_sigma, horizontal_sigma, vertical_sigma]))
    records.sort(key=lambda item: item[0])
    if len(records) < minimum_fit_stations + minimum_check_stations:
        failures.append('insufficient_eligible_station_count')
        result['eligible_station_count'] = len(records)
        return result
    keys = [record[0] for record in records]
    source = np.asarray([record[1] for record in records])
    llas = np.asarray([record[2] for record in records])
    sigmas = np.asarray([record[3] for record in records])
    if held_out_keys is None:
        check_count = max(minimum_check_stations, math.ceil(len(records) * .2))
        check_count = min(check_count, len(records) - minimum_fit_stations)
        check_indices = _spatial_holdouts(source, check_count)
        result['split_method'] = 'farthest_point_in_map_space_without_GNSS_residuals'
    else:
        provided = [tuple(key) for key in held_out_keys]
        if len(set(provided)) != len(provided) or any(key not in keys for key in provided):
            raise ValueError('holdout station keys must be unique eligible registered stations')
        check_indices = np.asarray([keys.index(key) for key in provided], dtype=int)
        result['split_method'] = 'explicit_independent_check_keys'
    fit_indices = np.asarray([i for i in range(len(records)) if i not in set(check_indices)], dtype=int)
    result['fit_station_keys'] = ['/'.join(keys[i]) for i in fit_indices]
    result['check_station_keys'] = ['/'.join(keys[i]) for i in check_indices]
    if len(fit_indices) < minimum_fit_stations or len(check_indices) < minimum_check_stations:
        failures.append('insufficient_fit_or_independent_check_stations')
        return result
    if origin_lla is None:
        # A training antenna determines the origin. No validation observation
        # (including its height) influences this coordinate reference.
        origin = llas[fit_indices[0]].copy()
        result['origin_source'] = {'station': '/'.join(keys[fit_indices[0]]), 'role': 'fit_only'}
    else:
        origin = _points(origin_lla, 'origin_lla')
        if origin.shape != (3,):
            raise ValueError('origin_lla must be one geodetic coordinate')
        result['origin_source'] = {'role': 'explicit_external_origin_not_fitted'}
    result['origin_lla'] = origin.tolist()
    target = lla_to_enu(llas, origin, datum)
    p, q = source[fit_indices], target[fit_indices]
    result['fit_geometry_map'] = _geometry(p)
    result['fit_geometry_enu'] = _geometry(q)
    for label in ('map', 'enu'):
        geometry = result['fit_geometry_' + label]
        if geometry['baseline_m'] < minimum_baseline_m or geometry['principal_spread_m'][1] < minimum_second_spread_m:
            failures.append('degenerate_' + label + '_fit_geometry')
    if any(failure.startswith('degenerate_') for failure in failures):
        return result
    try:
        transform, inliers, solver = _robust_rigid(p, q, sigmas[fit_indices],
            ransac_horizontal_gate_m, ransac_vertical_gate_m, minimum_fit_stations)
    except ValueError as error:
        failures.append(str(error))
        return result
    result['solver'] = solver
    result['fit_outlier_fraction'] = float(1. - np.mean(inliers))
    result['fit_inlier_station_keys'] = ['/'.join(keys[i]) for i in fit_indices[inliers]]
    result['fit_outlier_station_keys'] = ['/'.join(keys[i]) for i in fit_indices[~inliers]]
    if result['fit_outlier_fraction'] > maximum_fit_outlier_fraction:
        failures.append('excessive_training_outlier_fraction')
    # Re-check consensus geometry: outliers must not manufacture observability.
    for label, points in (('map', p[inliers]), ('enu', q[inliers])):
        geometry = _geometry(points)
        result['inlier_geometry_' + label] = geometry
        if geometry['baseline_m'] < minimum_baseline_m or geometry['principal_spread_m'][1] < minimum_second_spread_m:
            failures.append('degenerate_' + label + '_inlier_geometry')
    delta = transform_points(source, transform) - target
    result['fit_statistics'] = _statistics(delta[fit_indices[inliers]])
    result['check_statistics'] = _statistics(delta[check_indices])
    result['check_geometry_map'] = _geometry(source[check_indices])
    result['check_geometry_enu'] = _geometry(target[check_indices])
    result['anchor_coverage_map'] = _geometry(source)
    result['anchor_coverage_enu'] = _geometry(target)
    result['spatial_acceptance_scope'] = (
        'Absolute error is measured only at independent check antenna stations. '
        'Bounding boxes describe anchor coverage; they are not accuracy guarantees '
        'inside the box or on other roads without check anchors.')
    result['check_outlier_removal'] = False
    for role in ('fit', 'check'):
        stats = result[role + '_statistics']
        for field, limit in (('horizontal_rmse_m', maximum_horizontal_rmse_m),
                             ('horizontal_max_m', maximum_horizontal_error_m),
                             ('vertical_rmse_m', maximum_vertical_rmse_m),
                             ('vertical_max_m', maximum_vertical_error_m)):
            if stats[field] > limit:
                failures.append(role + '_' + field + '_exceeded')
    result['station_residuals'] = [
        {'session': keys[i][0], 'station_id': keys[i][1],
         'role': 'independent_check' if i in check_indices else 'fit',
         'fit_inlier': bool(inliers[list(fit_indices).index(i)]) if i in fit_indices else None,
         'residual_enu_m': delta[i].tolist(),
         'horizontal_error_m': float(np.linalg.norm(delta[i, :2])),
         'vertical_error_m': float(abs(delta[i, 2]))}
        for i in range(len(records))]
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    result['T_enu_from_map'] = transform.tolist()
    result['T_map_from_enu'] = inverse.tolist()
    result['accepted'] = not failures
    result['status'] = 'accepted' if result['accepted'] else 'rejected'
    result['limitations'] = ['Single rigid association cannot repair nonrigid SLAM drift.',
                            'No vehicle attitude is obtained from a GNSS position.',
                            'Georeferencing acceptance is not static-map quality acceptance.',
                            'Lever-arm confirmation means supplied values were intentional, not survey-grade accuracy.',
                            'A constant lever-arm error can be absorbed into the rigid transform; check residuals alone cannot rule it out.',
                            'Approximate or unknown-accuracy lever arms do not support centimetre claims outside checked viewpoints or at the vehicle centre.']
    return result


def geo_to_map(lla, georeference, *, input_datum=None, input_reference_epoch=None):
    """Return same-datum antenna LLA in map; no physical frame transformation.

    Without input metadata, the caller declares LLA to use the artifact datum.
    Explicit different input datum/epoch is rejected, never silently converted.
    """
    if (georeference.get('accepted') is not True or georeference.get('mode') != 'rigid3d' or
            georeference.get('datum') not in SUPPORTED_DATUMS or georeference.get('datum_confirmed') is not True or
            georeference.get('lever_arm_confirmed') is not True or georeference.get('map_frame') != 'map'):
        raise ValueError('live geographic conversion requires accepted, confirmed same-datum rigid3d association')
    metadata = resolve_input_reference(georeference, input_datum, input_reference_epoch)
    transform = rigid_matrix(georeference['T_map_from_enu'])
    forward = rigid_matrix(georeference['T_enu_from_map'])
    if not np.allclose(transform @ forward, np.eye(4), atol=1e-7):
        raise ValueError('georeference transforms are not mutual inverses')
    return transform_points(lla_to_enu(lla, georeference['origin_lla'], metadata['datum']), transform)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': _sha(path)}


def _write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--anchors', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--map-file', type=Path)
    parser.add_argument('--lever-arm', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='explicit confirmed antenna offset in lidar axes, metres')
    parser.add_argument('--maximum-horizontal-rmse', type=float, default=.15)
    parser.add_argument('--maximum-horizontal-error', type=float, default=.5)
    parser.add_argument('--maximum-vertical-rmse', type=float, default=.30)
    parser.add_argument('--maximum-vertical-error', type=float, default=.75)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bindings = {}
    try:
        bindings = {'station_poses': _binding(args.poses), 'anchors': _binding(args.anchors)}
        if args.map_file is not None:
            bindings['static_map'] = _binding(args.map_file)
        data = json.loads(args.anchors.read_text())
        if data.get('schema_version') != 1 or not isinstance(data.get('stations'), list):
            raise ValueError('invalid GNSS anchor schema')
        validate_artifact_datum(data)
        lever_arm = args.lever_arm if args.lever_arm is not None else data.get('lever_arm_lidar_m')
        lever_confirmed = args.lever_arm is not None or data.get('lever_arm_confirmed') is True
        result = fit_georeference(read_pose_csv(args.poses), data['stations'],
            lever_arm_lidar_m=lever_arm, datum=data.get('datum'),
            datum_confirmed=data.get('datum_confirmed') is True,
            datum_reference_epoch=data.get('datum_reference_epoch'), datum_source=data.get('datum_source'),
            lever_arm_confirmed=lever_confirmed,
            lever_arm_source=('explicit_cli_values_accuracy_unspecified' if args.lever_arm is not None
                              else data.get('lever_arm_source')),
            lever_arm_uncertainty_m=(None if args.lever_arm is not None else data.get('lever_arm_uncertainty_m')),
            maximum_horizontal_rmse_m=args.maximum_horizontal_rmse,
            maximum_horizontal_error_m=args.maximum_horizontal_error,
            maximum_vertical_rmse_m=args.maximum_vertical_rmse,
            maximum_vertical_error_m=args.maximum_vertical_error,
            held_out_keys=data.get('held_out_keys'))
        result['lever_arm_provenance'] = {
            'source': 'explicit_cli_override' if args.lever_arm is not None else 'anchors_json',
            'override_applied': args.lever_arm is not None,
            'original_anchors_lever_arm_lidar_m': data.get('lever_arm_lidar_m'),
            'original_anchors_lever_arm_confirmed': data.get('lever_arm_confirmed') is True,
            'original_anchors_lever_arm_source': data.get('lever_arm_source'),
            'original_anchors_lever_arm_uncertainty_m': data.get('lever_arm_uncertainty_m'),
            'convention': 'antenna phase centre minus lidar optical centre in lidar xyz axes; metres'}
        if (_sha(args.poses) != bindings['station_poses']['sha256'] or
                _sha(args.anchors) != bindings['anchors']['sha256'] or
                (args.map_file is not None and _sha(args.map_file) != bindings['static_map']['sha256'])):
            raise ValueError('georeference input changed during fitting')
    except (ValueError, KeyError, TypeError, OSError) as error:
        result = {'schema_version': 1, 'accepted': False, 'status': 'rejected',
                  'failures': [str(error)], 'map_frame': 'map'}
    result['bindings'] = bindings
    result['module_sha256'] = _sha(__file__)
    result['datum_module_sha256'] = _sha(Path(__file__).with_name('gnss_datum.py'))
    _write_json(args.output, result)
    report = {key: result.get(key) for key in ('schema_version', 'accepted', 'status', 'failures',
              'fit_statistics', 'check_statistics', 'fit_outlier_fraction', 'bindings')}
    report['georeference'] = str(args.output.resolve())
    report['georeference_sha256'] = _sha(args.output)
    _write_json(args.output.with_name(args.output.stem + '_report.json'), report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    if result['accepted']:
        return 0
    return 2 if result['status'] == 'pending_calibration' else 1


if __name__ == '__main__':
    raise SystemExit(main())
