"""Frozen GNSS training factors and evaluation of an exported joint solution.

Only ``factors`` and ``initial_T_enu_from_map`` belong in an optimizer.  Check
observations are retained separately for evaluation; they never determine the
initial transform, robust consensus, covariance, or station split.  Evaluation
uses the supplied transform verbatim and never performs another alignment.

This module performs no file writes.  Its caller must verify the reference
artifact's file/SHA bindings before preparation and bind the final exported
pose table and map to the returned evaluation artifact.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    from .gnss_datum import lla_to_ecef, lla_to_enu, validate_anchor_datum, validate_artifact_datum
    from .gnss_georeference import (_geometry, _robust_rigid, _statistics,
                                   antenna_map_point, rigid_matrix, station_key, transform_points)
except ImportError:
    from gnss_datum import lla_to_ecef, lla_to_enu, validate_anchor_datum, validate_artifact_datum
    from gnss_georeference import (_geometry, _robust_rigid, _statistics,
                                  antenna_map_point, rigid_matrix, station_key, transform_points)


CONTEXT_SCHEMA = 'stop_go_gnss_joint_context_v1'
LIMIT_NAMES = (
    'minimum_baseline_m', 'minimum_second_spread_m',
    'ransac_horizontal_gate_m', 'ransac_vertical_gate_m',
    'maximum_horizontal_rmse_m', 'maximum_horizontal_error_m',
    'maximum_vertical_rmse_m', 'maximum_vertical_error_m',
)
OPTIMIZATION_INPUT_FIELDS = (
    'datum', 'datum_reference_epoch', 'origin_lla', 'lever_arm_lidar_m', 'node_order',
    'fit_station_keys', 'fit_inlier_station_keys', 'fit_outlier_station_keys',
    'factors', 'initial_T_enu_from_map', 'limits', 'noise_floor_m',
)


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be finite and positive')
    return float(value)


def _vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(name + ' must be one finite 3-vector')
    return result


def _rigid(value):
    result = rigid_matrix(value)
    # Do not let numpy's relative tolerance admit a scaled or sheared rotation.
    if (not np.allclose(result[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.) or
            not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-7, rtol=0.) or
            not np.isclose(np.linalg.det(result[:3, :3]), 1., atol=1e-7, rtol=0.)):
        raise ValueError('joint GNSS requires a proper rigid transform; scale is forbidden')
    return result


def _pose_table(poses):
    if not isinstance(poses, Mapping) or not poses:
        raise ValueError('poses must be a nonempty insertion-ordered station mapping')
    ordered, labels = {}, {}
    for key, matrix in poses.items():
        if (not isinstance(key, tuple) or len(key) != 2 or
                any(not isinstance(part, str) or not part for part in key)):
            raise ValueError('pose keys must be (session, station_id) string tuples')
        label = '/'.join(key)
        if label in labels:
            raise ValueError('ambiguous slash-delimited station identity: ' + label)
        labels[label] = key
        ordered[key] = _rigid(matrix)
    return ordered, labels


def _labels(value, name):
    if (not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value)
            or len(value) != len(set(value))):
        raise ValueError(name + ' must be a list of unique station labels')
    return list(value)


def _limits(reference):
    raw = reference.get('limits')
    if not isinstance(raw, dict) or any(name not in raw for name in LIMIT_NAMES):
        raise ValueError('reference georeference must contain its complete acceptance limits')
    limits = {name: _positive(raw[name], name) for name in LIMIT_NAMES}
    minimum_fit = reference.get('minimum_fit_stations')
    minimum_check = reference.get('minimum_check_stations')
    if type(minimum_fit) is not int or minimum_fit < 6 or type(minimum_check) is not int or minimum_check < 3:
        raise ValueError('reference requires at least 6 fit and 3 independent check stations')
    outliers = reference.get('maximum_fit_outlier_fraction')
    if (isinstance(outliers, bool) or not isinstance(outliers, (int, float)) or
            not math.isfinite(outliers) or not 0 <= outliers <= .20):
        raise ValueError('reference fit outlier allowance must be in [0, 0.20]')
    return limits, minimum_fit, minimum_check, float(outliers)


def _covariance(anchor, horizontal_sigma_m, vertical_sigma_m):
    floor = np.array([horizontal_sigma_m, horizontal_sigma_m, vertical_sigma_m], dtype=float)
    if 'covariance_enu_m2' in anchor:
        matrix = np.asarray(anchor['covariance_enu_m2'], dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0.)):
            raise ValueError('anchor covariance_enu_m2 must be finite and symmetric 3x3')
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError('anchor covariance_enu_m2 must be positive definite') from error
        # Explicit settings are physical noise floors, not a second weighting.
        # Adding nonnegative diagonal variances preserves positive definiteness.
        return matrix + np.diag(np.maximum(floor ** 2 - np.diag(matrix), 0.))
    horizontal = _positive(anchor.get('horizontal_sigma_m', horizontal_sigma_m), 'horizontal_sigma_m')
    vertical = _positive(anchor.get('vertical_sigma_m', vertical_sigma_m), 'vertical_sigma_m')
    sigma = np.array([max(horizontal, horizontal_sigma_m)] * 2 +
                     [max(vertical, vertical_sigma_m)])
    return np.diag(sigma ** 2)


def _check_geometry(points, limits, label):
    geometry = _geometry(np.asarray(points, dtype=float))
    if (geometry['baseline_m'] < limits['minimum_baseline_m'] or
            geometry['principal_spread_m'][1] < limits['minimum_second_spread_m']):
        raise ValueError('degenerate_' + label + '_geometry')
    return geometry


def _refine_covariances(source, target, covariances, initial):
    """Fit-only refinement, including off-diagonal ENU covariance entries."""
    whiteners = np.linalg.inv(np.linalg.cholesky(covariances))
    centre = np.mean(source, axis=0)
    initial_centre = transform_points(centre, initial)

    def unpack(parameters):
        result = np.eye(4)
        result[:3, :3] = Rotation.from_rotvec(parameters[:3]).as_matrix() @ initial[:3, :3]
        result[:3, 3] = initial_centre + parameters[3:] - result[:3, :3] @ centre
        return result

    def residual(parameters):
        delta = transform_points(source, unpack(parameters)) - target
        return np.einsum('nij,nj->ni', whiteners, delta).ravel()

    solved = least_squares(residual, np.zeros(6), loss='soft_l1', f_scale=1., x_scale='jac',
                           max_nfev=200, ftol=1e-11, xtol=1e-11, gtol=1e-11)
    if not solved.success:
        raise ValueError('fit_only_covariance_initialization_failed')
    return _rigid(unpack(solved.x)), {'nfev': int(solved.nfev), 'optimality': float(solved.optimality)}


def prepare_joint_context(poses, anchors, reference, *, lever_arm_lidar_m,
                          horizontal_sigma_m=.05, vertical_sigma_m=.15):
    """Freeze training/check identities and create GNSS training factors.

    ``poses`` insertion order defines optimizer node indices.  ``anchors`` is
    the complete anchors.json object, including ineligible station records.
    ``reference`` is the accepted georeference whose split, datum, origin and
    acceptance limits will be preserved.  Its old transform is validated but
    never used to initialize the new solve: initialization uses fit data only.

    Returned ``factors`` include only a fit-only robust initial consensus.
    Its membership remains frozen during final evaluation.  An optimizer must
    not receive ``check_observations`` or inspect them to choose its solution.
    """
    ordered, label_to_key = _pose_table(poses)
    horizontal_sigma_m = _positive(horizontal_sigma_m, 'horizontal_sigma_m')
    vertical_sigma_m = _positive(vertical_sigma_m, 'vertical_sigma_m')
    lever = _vector(lever_arm_lidar_m, 'lever_arm_lidar_m')
    if not isinstance(reference, dict) or not isinstance(anchors, dict):
        raise ValueError('reference and anchors must be artifact objects')
    if (reference.get('schema_version') != 1 or reference.get('accepted') is not True or
            reference.get('status') != 'accepted' or reference.get('mode') != 'rigid3d' or
            reference.get('datum_confirmed') is not True or
            reference.get('lever_arm_confirmed') is not True or
            reference.get('height_reference') != 'ellipsoidal' or
            type(reference.get('scale')) not in (int, float) or reference['scale'] != 1.):
        raise ValueError('reference must be an accepted confirmed ellipsoidal rigid3d georeference')
    metadata = validate_artifact_datum(reference)
    if not np.allclose(lever, _vector(reference.get('lever_arm_lidar_m'), 'reference lever arm'),
                       rtol=0., atol=1e-12):
        raise ValueError('joint lever arm differs from the frozen reference calibration')
    forward, inverse = _rigid(reference.get('T_enu_from_map')), _rigid(reference.get('T_map_from_enu'))
    if not np.allclose(forward @ inverse, np.eye(4), atol=1e-7, rtol=0.):
        raise ValueError('reference georeference transforms are not mutual inverses')
    origin = _vector(reference.get('origin_lla'), 'reference origin_lla')
    lla_to_ecef(origin, metadata['datum'])
    limits, minimum_fit, minimum_check, outlier_limit = _limits(reference)
    fit_keys = _labels(reference.get('fit_station_keys'), 'fit_station_keys')
    check_keys = _labels(reference.get('check_station_keys'), 'check_station_keys')
    if set(fit_keys) & set(check_keys):
        raise ValueError('fit and independent check station sets overlap')
    if len(fit_keys) < minimum_fit or len(check_keys) < minimum_check:
        raise ValueError('frozen split has insufficient fit or independent check stations')
    previous_inliers = _labels(reference.get('fit_inlier_station_keys'), 'reference fit inliers')
    previous_outliers = _labels(reference.get('fit_outlier_station_keys'), 'reference fit outliers')
    if (set(previous_inliers) & set(previous_outliers) or
            set(previous_inliers) | set(previous_outliers) != set(fit_keys)):
        raise ValueError('reference fit consensus is not an exact partition of its fit set')
    if len(previous_inliers) < minimum_fit or len(previous_outliers) / len(fit_keys) > outlier_limit:
        raise ValueError('reference fit consensus exceeds its accepted outlier policy')
    reported_fraction = reference.get('fit_outlier_fraction')
    if (isinstance(reported_fraction, bool) or not isinstance(reported_fraction, (int, float)) or
            not math.isfinite(reported_fraction) or
            abs(reported_fraction - len(previous_outliers) / len(fit_keys)) > 1e-12):
        raise ValueError('reference outlier fraction disagrees with its frozen station identities')
    origin_source = _json_copy(reference.get('origin_source') or {})
    if origin_source.get('station') is not None and origin_source['station'] not in set(fit_keys):
        raise ValueError('reference ENU origin must not be selected from a check station')
    if (anchors.get('schema_version') != 1 or anchors.get('status') != 'complete' or
            anchors.get('datum_confirmed') is not True or not isinstance(anchors.get('stations'), list)):
        raise ValueError('anchors must be a completed, datum-confirmed station artifact')
    anchor_metadata = validate_artifact_datum(anchors)
    for field in ('datum', 'datum_reference_epoch', 'ellipsoid', 'ellipsoid_parameters'):
        if anchor_metadata[field] != metadata[field]:
            raise ValueError('anchor and reference ' + field + ' differ')
    if anchors.get('height_reference', 'ellipsoidal') != 'ellipsoidal':
        raise ValueError('GNSS joint factors require ellipsoidal anchor heights')
    by_key = {}
    for anchor in anchors['stations']:
        if not isinstance(anchor, dict):
            raise ValueError('GNSS station records must be objects')
        key = station_key(anchor)
        if key in by_key:
            raise ValueError('duplicate GNSS station: ' + '/'.join(key))
        validate_anchor_datum(anchor, metadata)
        if type(anchor.get('eligible')) is not bool:
            raise ValueError('GNSS station eligibility must be explicit boolean')
        if anchor.get('height_reference', 'ellipsoidal') != 'ellipsoidal':
            raise ValueError('mixed anchor height references are forbidden')
        by_key[key] = anchor
    if set(by_key) != set(ordered):
        raise ValueError('anchor station identities must match the complete pose table exactly')
    eligible_labels = {'/'.join(key) for key, row in by_key.items() if row['eligible']}
    if eligible_labels != set(fit_keys) | set(check_keys):
        raise ValueError('reference fit/check sets must cover exactly the eligible registered anchors')
    indices = {key: index for index, key in enumerate(ordered)}

    def observation(label):
        if label not in label_to_key:
            raise ValueError('frozen GNSS station absent from pose table: ' + label)
        key = label_to_key[label]
        row = by_key[key]
        if row['eligible'] is not True or row.get('reasons') or row.get('datum_confirmed', True) is not True:
            raise ValueError('frozen GNSS station is no longer eligible: ' + label)
        lla = _vector([row.get('latitude_deg'), row.get('longitude_deg'), row.get('ellipsoid_height_m')],
                      'anchor latitude/longitude/ellipsoid height')
        enu = lla_to_enu(lla, origin, metadata['datum'])
        covariance = _covariance(row, horizontal_sigma_m, vertical_sigma_m)
        return {'node': indices[key], 'station_key': list(key), 'label': label,
                'position_enu_m': enu.tolist(), 'lla': lla.tolist(),
                'covariance_enu_m2': covariance.tolist()}

    # Everything through initialization below reads FIT observations only.
    fit = [observation(label) for label in fit_keys]
    source = np.asarray([antenna_map_point(ordered[tuple(row['station_key'])], lever) for row in fit])
    target = np.asarray([row['position_enu_m'] for row in fit])
    covariance = np.asarray([row['covariance_enu_m2'] for row in fit])
    _check_geometry(source, limits, 'fit_map')
    _check_geometry(target, limits, 'fit_enu')
    seed, mask, seed_audit = _robust_rigid(source, target, np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)),
        limits['ransac_horizontal_gate_m'], limits['ransac_vertical_gate_m'], minimum_fit)
    initial, covariance_audit = _refine_covariances(source[mask], target[mask], covariance[mask], seed)
    residuals = transform_points(source, initial) - target
    mask &= ((np.linalg.norm(residuals[:, :2], axis=1) <= limits['ransac_horizontal_gate_m']) &
             (np.abs(residuals[:, 2]) <= limits['ransac_vertical_gate_m']))
    fraction = float(1. - np.mean(mask))
    if mask.sum() < minimum_fit or fraction > outlier_limit + 1e-12:
        raise ValueError('fit-only initialization has insufficient consensus or too many outliers')
    _check_geometry(source[mask], limits, 'fit_inlier_map')
    _check_geometry(target[mask], limits, 'fit_inlier_enu')
    inlier_keys = [label for label, keep in zip(fit_keys, mask) if keep]
    outlier_keys = [label for label, keep in zip(fit_keys, mask) if not keep]
    factors = [{key: row[key] for key in ('node', 'position_enu_m', 'covariance_enu_m2', 'station_key')}
               for row, keep in zip(fit, mask) if keep]

    # Only now read check coordinates.  Their values cannot affect the seed,
    # factor selection, covariance estimates, origin, split, or fit weights.
    check = [observation(label) for label in check_keys]
    context = {
        'schema': CONTEXT_SCHEMA, **metadata, 'datum_confirmed': True,
        'height_reference': 'ellipsoidal', 'origin_lla': origin.tolist(),
        'origin_source': origin_source, 'origin_policy': 'frozen_reference_origin_not_refitted',
        'lever_arm_lidar_m': lever.tolist(), 'lever_arm_confirmed': True,
        'lever_arm_source': reference.get('lever_arm_source'),
        'lever_arm_uncertainty_m': reference.get('lever_arm_uncertainty_m'),
        'node_order': [list(key) for key in ordered],
        'fit_station_keys': fit_keys, 'check_station_keys': check_keys,
        'fit_inlier_station_keys': inlier_keys, 'fit_outlier_station_keys': outlier_keys,
        'reference_fit_inlier_station_keys': previous_inliers,
        'reference_fit_outlier_station_keys': previous_outliers,
        'fit_outlier_fraction': fraction, 'maximum_fit_outlier_fraction': outlier_limit,
        'minimum_fit_stations': minimum_fit, 'minimum_check_stations': minimum_check,
        'limits': limits, 'factors': factors, 'fit_observations': fit, 'check_observations': check,
        'initial_T_enu_from_map': initial.tolist(),
        'noise_floor_m': {'horizontal': horizontal_sigma_m, 'vertical': vertical_sigma_m},
        'initialization': {'method': 'fit_only_robust_consensus_then_covariance_refinement',
            'reference_transform_used': False, 'check_coordinates_used': False,
            'seed_solver': seed_audit, 'covariance_solver': covariance_audit,
            'fit_inlier_statistics': _statistics(residuals[mask]),
            'fit_all_statistics': _statistics(residuals)},
        'reference_bindings': _json_copy(reference.get('bindings') or {}),
        'original_anchors_lever_arm_lidar_m': _json_copy(anchors.get('lever_arm_lidar_m')),
    }
    optimization_input = {key: context[key] for key in OPTIMIZATION_INPUT_FIELDS}
    context['optimization_inputs_sha256'] = _digest(optimization_input)
    return _json_copy(context)


def _validated_observations(context, ordered, labels):
    if not isinstance(context, dict) or context.get('schema') != CONTEXT_SCHEMA:
        raise ValueError('unsupported GNSS joint context')
    if context.get('node_order') != [list(key) for key in ordered]:
        raise ValueError('solution pose identity/order differs from frozen optimizer nodes')
    if context.get('height_reference') != 'ellipsoidal' or context.get('datum_confirmed') is not True:
        raise ValueError('joint context has undeclared datum or unsupported height reference')
    metadata = validate_artifact_datum(context)
    origin = _vector(context.get('origin_lla'), 'frozen origin_lla')
    lla_to_ecef(origin, metadata['datum'])
    fit_keys = _labels(context.get('fit_station_keys'), 'fit_station_keys')
    check_keys = _labels(context.get('check_station_keys'), 'check_station_keys')
    inlier_keys = _labels(context.get('fit_inlier_station_keys'), 'fit inlier keys')
    outlier_keys = _labels(context.get('fit_outlier_station_keys'), 'fit outlier keys')
    if (set(fit_keys) & set(check_keys) or set(inlier_keys) & set(outlier_keys) or
            set(inlier_keys) | set(outlier_keys) != set(fit_keys)):
        raise ValueError('joint context fit/check/consensus identities are inconsistent')
    groups = []
    for field, expected in (('fit_observations', fit_keys), ('check_observations', check_keys)):
        rows = context.get(field)
        if not isinstance(rows, list) or len(rows) != len(expected):
            raise ValueError('frozen ' + field + ' count differs from its station split')
        for row, label in zip(rows, expected):
            if not isinstance(row, dict) or row.get('label') != label or label not in labels:
                raise ValueError('frozen GNSS observation identity mismatch')
            key = labels[label]
            node = row.get('node')
            if (type(node) is not int or not 0 <= node < len(ordered) or
                    context['node_order'][node] != list(key) or row.get('station_key') != list(key)):
                raise ValueError('frozen GNSS observation node identity mismatch')
            position = _vector(row.get('position_enu_m'), 'frozen position_enu_m')
            expected_position = lla_to_enu(_vector(row.get('lla'), 'frozen anchor lla'), origin, metadata['datum'])
            if not np.allclose(position, expected_position, atol=1e-7, rtol=0.):
                raise ValueError('frozen GNSS ENU position does not match datum/origin/LLA')
            _covariance(row, 1e-15, 1e-15)
        groups.append(rows)
    expected_factors = [{key: row[key] for key in ('node', 'position_enu_m', 'covariance_enu_m2', 'station_key')}
                        for row in groups[0] if row['label'] in set(inlier_keys)]
    if context.get('factors') != expected_factors:
        raise ValueError('joint GNSS factors must contain exactly the frozen fit inliers, never checks')
    if any(key not in context for key in OPTIMIZATION_INPUT_FIELDS):
        raise ValueError('joint context is missing frozen optimization inputs')
    if _digest({key: context[key] for key in OPTIMIZATION_INPUT_FIELDS}) != context.get('optimization_inputs_sha256'):
        raise ValueError('frozen GNSS optimization inputs or acceptance limits changed')
    return groups[0], groups[1], fit_keys, check_keys, inlier_keys, outlier_keys


def evaluate_joint_solution(poses, T_enu_from_map, context, *, map_frame='map',
                            solver_success=True, solver_diagnostics=None, bindings=None):
    """Evaluate actual supplied poses/G with no alignment, refit or new split.

    This also accepts poses already exported in ENU with an identity G.  The
    default ROS frame id stays ``map`` for compatibility with existing live
    display tools; coordinate axes are described separately in the artifact.
    ``fit_statistics`` retains the old georeference meaning (frozen fit
    inliers); ``fit_all_statistics`` additionally exposes every training row.
    All check observations always contribute to check acceptance statistics.
    """
    ordered, labels = _pose_table(poses)
    transform = _rigid(T_enu_from_map)
    if not isinstance(map_frame, str) or not map_frame:
        raise ValueError('map_frame must be a nonempty frame identifier')
    if type(solver_success) is not bool:
        raise ValueError('solver_success must be boolean')
    fit, check, fit_keys, check_keys, inlier_keys, outlier_keys = _validated_observations(context, ordered, labels)
    limits, minimum_fit, minimum_check, outlier_limit = _limits(context)
    if len(inlier_keys) < minimum_fit or len(check_keys) < minimum_check:
        raise ValueError('fixed evaluation requires sufficient fit inliers and independent checks')
    lever = _vector(context.get('lever_arm_lidar_m'), 'fixed lever_arm_lidar_m')
    if context.get('lever_arm_confirmed') is not True:
        raise ValueError('fixed joint lever arm is unconfirmed')
    all_rows = fit + check
    source = np.asarray([antenna_map_point(ordered[tuple(row['station_key'])], lever) for row in all_rows])
    target = np.asarray([row['position_enu_m'] for row in all_rows])
    delta = transform_points(source, transform) - target
    fit_delta, check_delta = delta[:len(fit)], delta[len(fit):]
    mask = np.array([key in set(inlier_keys) for key in fit_keys], dtype=bool)
    outlier_fraction = len(outlier_keys) / len(fit_keys)
    failures = [] if solver_success else ['joint_optimizer_failed']
    if outlier_fraction > outlier_limit + 1e-12:
        failures.append('excessive_training_outlier_fraction')
    result = {
        'schema_version': 1, **validate_artifact_datum(context),
        'accepted': False, 'status': 'rejected', 'mode': 'rigid3d',
        'map_frame': map_frame, 'geographic_frame': 'enu', 'datum_confirmed': True,
        'height_reference': 'ellipsoidal', 'origin_lla': context['origin_lla'],
        'origin_source': context['origin_source'], 'origin_policy': context['origin_policy'],
        'lever_arm_lidar_m': lever.tolist(), 'lever_arm_confirmed': True,
        'lever_arm_source': context.get('lever_arm_source'),
        'lever_arm_uncertainty_m': context.get('lever_arm_uncertainty_m'),
        'lever_arm_accuracy_status': ('unknown' if context.get('lever_arm_uncertainty_m') is None
                                      else 'user_declared_not_independently_verified'),
        'position_reference': 'GNSS positioning antenna phase centre', 'scale': 1.,
        'map_geometry_changed': True, 'gnss_used_for_registration': True,
        'acceptance_scope': 'fixed_joint_solution_georeference_not_independent_map_quality',
        'fit_station_keys': fit_keys, 'check_station_keys': check_keys,
        'fit_inlier_station_keys': inlier_keys, 'fit_outlier_station_keys': outlier_keys,
        'fit_outlier_fraction': outlier_fraction, 'maximum_fit_outlier_fraction': outlier_limit,
        'minimum_fit_stations': minimum_fit, 'minimum_check_stations': minimum_check,
        'limits': limits, 'split_method': 'frozen_reference_station_keys',
        'check_outlier_removal': False, 'transform_refitted_for_evaluation': False,
        'fit_statistics': _statistics(fit_delta[mask]),
        'fit_inlier_statistics': _statistics(fit_delta[mask]),
        'fit_all_statistics': _statistics(fit_delta), 'check_statistics': _statistics(check_delta),
        'fit_all_statistics_used_for_acceptance': False,
        'failures': failures,
    }
    for field, points in (
            ('fit_geometry_map', source[:len(fit)]), ('fit_geometry_enu', target[:len(fit)]),
            ('inlier_geometry_map', source[:len(fit)][mask]), ('inlier_geometry_enu', target[:len(fit)][mask])):
        geometry = _geometry(points)
        result[field] = geometry
        if (geometry['baseline_m'] < limits['minimum_baseline_m'] or
                geometry['principal_spread_m'][1] < limits['minimum_second_spread_m']):
            failures.append('degenerate_' + field)
    for role in ('fit', 'check'):
        statistics = result[role + '_statistics']
        for field, threshold in (
                ('horizontal_rmse_m', 'maximum_horizontal_rmse_m'),
                ('horizontal_max_m', 'maximum_horizontal_error_m'),
                ('vertical_rmse_m', 'maximum_vertical_rmse_m'),
                ('vertical_max_m', 'maximum_vertical_error_m')):
            if statistics[field] > limits[threshold]:
                failures.append(role + '_' + field + '_exceeded')
    result.update(check_geometry_map=_geometry(source[len(fit):]),
                  check_geometry_enu=_geometry(target[len(fit):]),
                  anchor_coverage_map=_geometry(source), anchor_coverage_enu=_geometry(target))
    result['station_residuals'] = [
        {'session': row['station_key'][0], 'station_id': row['station_key'][1],
         'role': 'fit' if index < len(fit) else 'independent_check',
         'fit_inlier': bool(mask[index]) if index < len(fit) else None,
         'residual_enu_m': residual.tolist(),
         'horizontal_error_m': float(np.linalg.norm(residual[:2])),
         'vertical_error_m': float(abs(residual[2]))}
        for index, (row, residual) in enumerate(zip(all_rows, delta))]
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    result.update(T_enu_from_map=transform.tolist(), T_map_from_enu=inverse.tolist(),
                  accepted=not failures, status='accepted' if not failures else 'rejected')
    result['coordinate_convention'] = ('ENU coordinates at the frozen ellipsoidal origin'
        if np.allclose(transform, np.eye(4), atol=1e-12, rtol=0.)
        else 'local map coordinates with the supplied fixed map-to-ENU transform')
    result['spatial_acceptance_scope'] = (
        'Errors apply to the frozen independent GNSS check antenna stations. '
        'No additional rigid alignment, check-point removal, or independent survey certification was performed.')
    result['gnss_joint'] = {
        'context_schema': CONTEXT_SCHEMA, 'context_sha256': _digest(context),
        'optimization_inputs_sha256': context['optimization_inputs_sha256'],
        'factor_count': len(context['factors']), 'check_factor_count': 0,
        'fit_consensus_policy': 'frozen_fit_only_initialization_consensus',
        'evaluation_transform_policy': 'exact_supplied_transform_no_refit',
        'solver_success': solver_success, 'solver_diagnostics': solver_diagnostics,
        'initialization': context['initialization'],
        'reference_bindings': context['reference_bindings'],
    }
    if bindings is not None:
        if not isinstance(bindings, dict):
            raise ValueError('export bindings must be a dictionary')
        for name in ('station_poses', 'anchors', 'static_map'):
            binding = bindings.get(name)
            if (not isinstance(binding, dict) or not isinstance(binding.get('path'), str) or not binding['path'] or
                    not isinstance(binding.get('sha256'), str) or len(binding['sha256']) != 64 or
                    any(char not in '0123456789abcdef' for char in binding['sha256'])):
                raise ValueError('export requires a path and SHA256 binding for ' + name)
        result['bindings'] = copy.deepcopy(bindings)
    else:
        result['bindings'] = {}
    result['module_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['datum_module_sha256'] = hashlib.sha256(Path(__file__).with_name('gnss_datum.py').read_bytes()).hexdigest()
    result['limitations'] = [
        'GNSS training residuals are not independent checks.',
        'No additional geographic transform is fitted during this evaluation.',
        'GNSS holdouts may share receiver/systematic errors; an independent survey remains a separate check.',
        'Fixed lever-arm confirmation is not proof of its measurement accuracy.',
        'Acceptance here does not replace the unchanged LiDAR geometry, visibility and fusion gates.',
    ]
    return _json_copy(result)
