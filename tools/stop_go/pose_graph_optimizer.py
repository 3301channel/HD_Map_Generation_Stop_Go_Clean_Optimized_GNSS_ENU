"""Column-scaled SE(3) pose-graph solve, independent of map acceptance.

Information is expressed in the source tangent frame in rotation/translation
order. A single common scale preserves the relative strength of all edges.
Numerical convergence is reported separately from metric edge consistency: a
solver can converge perfectly on an incorrect set of registration hypotheses.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def information_sqrt(information, common_scale=1.0):
    """Symmetric square root without independently normalizing each edge."""
    information = np.asarray(information, dtype=float)
    if information.shape != (6, 6) or not np.isfinite(information).all():
        raise ValueError('pose graph information must be a finite 6 by 6 matrix')
    values, vectors = np.linalg.eigh((information + information.T) * .5)
    if values[0] <= 0 or not np.isfinite(common_scale) or common_scale <= 0:
        raise ValueError('pose graph information must be positive definite with positive common scale')
    values = np.maximum(values, 1e-9) / max(float(common_scale), 1e-9)
    return (vectors * np.sqrt(values)) @ vectors.T


# This bound applies only to numerical drift in derived starting rotations.
# It does not relax the SE(3) checks on measured edges or accepted map poses.
MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR = 1e-4
POSE_GRAPH_EVALUATIONS_PER_ATTEMPT = 400
POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS = 6


def _finite_solver_scalar(value):
    try:
        return float(value) if value is not None and np.isfinite(float(value)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _solve_with_bounded_restart(residual, x0, **options):
    """Bounded continuation with tighter inner solves, unchanged outer gates.

    The first solve uses the caller precision. Only a finite exhausted solve can continue.
    Every continuation retains the same objective, weights and fixed reference;
    tighter LSMR tolerances do not relax nonlinear convergence or map acceptance.
    """
    attempts, stagnant = [], 0
    start = x0
    stop_reason = 'attempt_limit'
    for index in range(POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS):
        solve_options = dict(options)
        if index:
            inner = dict(options.get('tr_options', {}))
            for name in ('atol', 'btol'):
                inner[name] = min(float(inner.get(name, 1e-6)), 1e-10)
            solve_options['tr_options'] = inner
        result = least_squares(residual, start,
            max_nfev=POSE_GRAPH_EVALUATIONS_PER_ATTEMPT, **solve_options)
        cost = _finite_solver_scalar(getattr(result, 'cost', None))
        optimality = _finite_solver_scalar(getattr(result, 'optimality', None))
        finite = (cost is not None and cost >= 0 and optimality is not None and optimality >= 0
                  and np.shape(result.x) == np.shape(x0) and np.isfinite(result.x).all()
                  and getattr(result, 'fun', None) is not None and np.isfinite(result.fun).all())
        increased = False
        if finite and attempts:
            previous = attempts[-1]
            magnitude = max(abs(previous['cost']), abs(cost), np.finfo(float).tiny)
            # Relative allowance accommodates evaluation rounding of soft-L1;
            # it is a continuation guard, never a convergence/accuracy gate.
            increased = cost > previous['cost'] + 1e-6 * magnitude
            cost_improved = previous['cost'] - cost > 1e-8 * magnitude
            gradient_improved = optimality < previous['optimality'] * (1. - 1e-3)
            stagnant = 0 if cost_improved or gradient_improved else stagnant + 1
        if not finite or increased:
            result.success = False
            result.status = -2
            result.message = ('nonfinite solver result' if not finite else
                              'objective increased during fixed-objective continuation')
        attempts.append(dict(attempt=index + 1, success=bool(result.success),
            status=int(getattr(result, 'status', 0)),
            function_evaluations=int(getattr(result, 'nfev', 0)),
            cost=cost, optimality=optimality, message=str(getattr(result, 'message', '')),
            warm_start_from_previous_parameters=index > 0,
            linear_solver_options=dict(solve_options.get('tr_options', {})),
            stagnant_transitions=stagnant))
        if result.success:
            stop_reason = 'solver_converged'; break
        if not finite or increased:
            stop_reason = 'invalid_or_increasing_objective'; break
        if result.status != 0 or result.nfev < POSE_GRAPH_EVALUATIONS_PER_ATTEMPT:
            stop_reason = 'not_evaluation_budget_exhaustion'; break
        if stagnant >= 2:
            stop_reason = 'no_cost_or_optimality_progress'; break
        if index + 1 == POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS:
            break
        start = np.asarray(result.x).copy()
        print(f'pose graph optimizer: bounded continuation {index + 2}/'
              f'{POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS}; cost={cost:.9g}; '
              f'optimality={optimality:.9g}; inner LSMR atol/btol<=1e-10; '
              'nonlinear tolerances unchanged', flush=True)
    total = sum(item['function_evaluations'] for item in attempts)
    if len(attempts) > 1:
        result.nfev = total
    return result, dict(
        method='progress_guarded_fixed_objective_continuation_with_tighter_lsmr',
        maximum_attempts=POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS,
        evaluations_per_attempt=POSE_GRAPH_EVALUATIONS_PER_ATTEMPT,
        maximum_total_function_evaluations=POSE_GRAPH_MAXIMUM_SOLVER_ATTEMPTS * POSE_GRAPH_EVALUATIONS_PER_ATTEMPT,
        total_function_evaluations=total, attempts=attempts, stop_reason=stop_reason,
        retry_performed=len(attempts) > 1,
        residual_weights_and_sparsity_unchanged=True, nonlinear_tolerances_unchanged=True,
        inner_lsmr_tolerances_tightened_on_retry=any(
            attempt['linear_solver_options'].get(name, 1e-6) <
            attempts[0]['linear_solver_options'].get(name, 1e-6)
            for attempt in attempts[1:] for name in ('atol', 'btol')),
        nonlinear_solver_options={name: options.get(name, 1e-8)
                                  for name in ('gtol', 'ftol', 'xtol')},
        original_initial_reference_unchanged=True, solver_internal_state_reused=False,
        success_requires_solver_convergence=True)


def _rigid_rotation(rotation):
    return (np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) and
            np.allclose(np.linalg.det(rotation), 1., atol=1e-5))


def _rotation_errors(rotation):
    return {
        'orthogonality_max_abs': float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
        'determinant': float(np.linalg.det(rotation)),
    }


def _check_transform(matrix, label):
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'pose graph {label} must be a finite 4 by 4 matrix')
    if not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-8):
        raise ValueError(f'pose graph {label} has an invalid homogeneous last row')
    if not _rigid_rotation(matrix[:3, :3]):
        error = _rotation_errors(matrix[:3, :3])
        raise ValueError(f'pose graph {label} must be a rigid SE(3) transform: '
                         f'orthogonality_max_abs={error["orthogonality_max_abs"]:.9g}, '
                         f'determinant={error["determinant"]:.12g}')


def _prepare_initial_poses(poses, repair_initial):
    """Copy and narrowly repair starting rotations; never alter observations."""
    result = poses.copy()
    audit = {
        'scope': 'derived_initial_rotations_only_not_measurement_or_accuracy_validation',
        'method': 'bounded_svd_projection_to_SO3_only_if_original_rigid_check_fails',
        'maximum_singular_value_error': MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR,
        'fixed_node_unchanged': True, 'translations_unchanged': True,
        'measurements_unchanged': True, 'corrected_count': 0, 'corrections': [],
    }
    for index, pose in enumerate(result):
        label = f'initial pose {index}'
        if (not repair_initial or index == 0 or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8)):
            _check_transform(pose, label)
            continue
        rotation = pose[:3, :3]
        if _rigid_rotation(rotation):
            continue
        before = _rotation_errors(rotation)
        left, singular, right = np.linalg.svd(rotation)
        deviation = float(np.max(np.abs(singular - 1.)))
        if before['determinant'] <= 0 or deviation > MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR:
            raise ValueError(f'pose graph {label} rotation is outside the bounded initial-pose repair: '
                             f'singular_value_error={deviation:.9g}, '
                             f'determinant={before["determinant"]:.12g}')
        corrected = left @ right
        # Positive determinant was checked above; never repair a reflection by
        # flipping an SVD axis, or change the starting translation/last row.
        correction = float(np.linalg.norm(corrected - rotation, ord='fro'))
        pose[:3, :3] = corrected
        _check_transform(pose, label)
        audit['corrections'].append(dict(index=index, before=before,
            after=_rotation_errors(corrected), singular_value_error=deviation,
            rotation_correction_frobenius=correction))
    audit['corrected_count'] = len(audit['corrections'])
    return result, audit


def _prepare_graph(initial_poses, edges, *, repair_initial=False):
    poses = np.asarray(initial_poses, dtype=float)
    if len(poses) < 2 or poses.shape != (len(poses), 4, 4):
        raise ValueError('pose graph requires at least two 4 by 4 initial poses')
    if not edges:
        raise ValueError('pose graph has no edges')
    # Validate raw measurements first under the original strict tolerances.
    # An invalid observation must never be hidden by repairing an initial pose.
    measurements = []
    for index, edge in enumerate(edges):
        matrix = np.asarray(edge.transform, dtype=float)
        _check_transform(matrix, f'measurement edge {index} ({edge.target}->{edge.source})')
        measurements.append(matrix)
    measurements = np.asarray(measurements)
    poses, audit = _prepare_initial_poses(poses, repair_initial)
    adjacency = [[] for _ in poses]
    for edge in edges:
        if not (0 <= edge.target < len(poses) and 0 <= edge.source < len(poses)):
            raise ValueError('pose graph edge index is outside the node range')
        if edge.target == edge.source:
            raise ValueError('pose graph cannot contain a self edge')
        adjacency[edge.target].append(edge.source)
        adjacency[edge.source].append(edge.target)
    visited, pending = {0}, [0]
    while pending:
        for neighbour in adjacency[pending.pop()]:
            if neighbour not in visited:
                visited.add(neighbour)
                pending.append(neighbour)
    if len(visited) != len(poses):
        raise ValueError('pose graph is disconnected; poses are not observable from the fixed node')
    return poses, measurements, audit


def _validate(initial_poses, edges):
    """Keep the strict validation-only interface for callers and diagnostics."""
    poses, measurements, _ = _prepare_graph(initial_poses, edges)
    return poses, measurements


def _surface_factors(constraints, count):
    """Validate directional factors; never inflate them into full SE(3) edges."""
    factors = []
    for item in constraints:
        target, source = item['target'], item['source']
        if (isinstance(target, (bool, np.bool_)) or isinstance(source, (bool, np.bool_)) or
                not isinstance(target, (int, np.integer)) or not isinstance(source, (int, np.integer)) or
                not 0 <= target < count or not 0 <= source < count or target == source):
            raise ValueError('surface factor has invalid node indices')
        points = np.asarray(item['source_points'], dtype=float)
        targets = np.asarray(item['target_points'], dtype=float)
        normals = np.asarray(item['target_normals'], dtype=float)
        weights = np.asarray(item['weights'], dtype=float)
        sigma = float(item['sigma_m'])
        if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or
                targets.shape != points.shape or normals.shape != points.shape or
                weights.shape != (len(points),)):
            raise ValueError('surface factor arrays must have matching nonempty N by 3 shapes')
        if (not all(np.isfinite(a).all() for a in (points, targets, normals, weights)) or
                not np.isfinite(sigma) or sigma <= 0 or np.any(weights < 0) or
                np.sum(weights ** 2) > 1. + 1e-6 or
                not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5)):
            raise ValueError('surface factor normals, weights and uncertainty must be finite and valid')
        factors.append((int(target), int(source), points, targets, normals, weights, sigma))
    return factors


def _normalize_surface_factors(factors, initial, edge_sources, roots):
    """Use one typical full edge's directional translation curvature per factor.

    This is conservative empirical balancing, not a common statistical noise
    model: full information sums many correlated points, while surface rows
    have patch-balanced squared weights summing to at most one. Freeze the
    reference frames and curvature at the initial poses; changing the poses
    inside the residual must not change the evidence weights.
    """
    effective_information = roots.transpose(0, 2, 1) @ roots
    source_rotations = initial[edge_sources, :3, :3]
    world_translation_information = (source_rotations @ effective_information[:, 3:, 3:] @
                                     source_rotations.transpose(0, 2, 1))
    normalized, audit = [], []
    reference_sigma_m = .05
    for target, source, points, targets, normals, weights, sigma in factors:
        world_normals = normals @ initial[target, :3, :3].T
        directional = np.einsum('ni,eij,nj->ne', world_normals,
                                world_translation_information, world_normals)
        typical_curvature = np.median(directional, axis=1)
        if not np.isfinite(typical_curvature).all() or np.any(typical_curvature <= 0):
            raise ValueError('surface reference translation curvature must be positive and finite')
        multipliers = np.sqrt(typical_curvature) * (reference_sigma_m / sigma)
        effective_weights = weights * multipliers
        normalized.append((target, source, points, targets, normals, effective_weights))
        audit.append({
            'target': target, 'source': source, 'points': len(points),
            'sigma_m': sigma, 'patch_squared_weight_sum': float(weights @ weights),
            'reference_directional_curvature_min': float(np.min(typical_curvature)),
            'reference_directional_curvature_median': float(np.median(typical_curvature)),
            'reference_directional_curvature_max': float(np.max(typical_curvature)),
            'residual_multiplier_min': float(np.min(multipliers)),
            'residual_multiplier_max': float(np.max(multipliers)),
            # Trace is only the factor's fixed-rotation translation block;
            # it is not graph stiffness and does not include robust weighting.
            'translation_curvature_trace': float(effective_weights @ effective_weights),
        })
    return normalized, {
        'method': 'fixed_initial_world_normal_median_full_edge_translation_curvature',
        'interpretation': 'empirical_information_balancing_not_statistical_fusion',
        'reference_poses': 'initial_poses_fixed_during_optimization',
        'reference_sigma_m': reference_sigma_m,
        'full_edge_information_includes_uncertainty_and_common_scale': True,
        'reference_full_edge_count': len(roots),
        'factors': audit,
    }


GNSS_ROBUST_SIGMA = 2.5
GNSS_MINIMUM_SECOND_SPREAD_M = 1e-6
GNSS_MINIMUM_SECOND_TO_FIRST_RATIO = 1e-6


def _gnss_geometry(points, label):
    """Reject numerical collinearity, not planar three-dimensional surveys."""
    spread = np.linalg.svd(points - np.mean(points, axis=0), compute_uv=False) / math.sqrt(len(points))
    ratio = float(spread[1] / max(float(spread[0]), np.finfo(float).tiny))
    if (spread[1] <= GNSS_MINIMUM_SECOND_SPREAD_M or
            ratio <= GNSS_MINIMUM_SECOND_TO_FIRST_RATIO):
        raise ValueError(f'GNSS {label} positions must contain at least three noncollinear stations')
    return {'principal_spread_m': spread.tolist(), 'second_to_first_ratio': ratio,
            'minimum_second_spread_m': GNSS_MINIMUM_SECOND_SPREAD_M,
            'minimum_second_to_first_ratio': GNSS_MINIMUM_SECOND_TO_FIRST_RATIO}


def _prepare_gnss_factors(constraints, initial, enu_from_map, lever, weight, reference_sigma):
    """Copy supplied training observations; no check/holdout data are accepted.

    The caller owns observation selection and coordinate/datum provenance. A
    factor observes an antenna POSITION, not a full pose or a loop closure.
    Initial map poses and the fixed lever are used only to check observability;
    antenna positions are recomputed from trial poses inside every residual.
    """
    if len(constraints) < 3:
        raise ValueError('GNSS joint optimization requires at least three position factors')
    if enu_from_map is None:
        raise ValueError('GNSS joint optimization requires initial_enu_from_map')
    enu_from_map = np.asarray(enu_from_map, dtype=float).copy()
    _check_transform(enu_from_map, 'initial ENU-from-map transform')
    lever = np.asarray(lever, dtype=float).copy()
    if lever.shape != (3,) or not np.isfinite(lever).all():
        raise ValueError('GNSS lever arm must be a finite three-vector in lidar axes')
    weight, reference_sigma = float(weight), float(reference_sigma)
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError('GNSS weight must be finite and positive')
    if not np.isfinite(reference_sigma) or reference_sigma <= 0:
        raise ValueError('GNSS reference sigma must be finite and positive')
    nodes, positions, covariances, whitening, keys = [], [], [], [], []
    seen_nodes, seen_keys = set(), set()
    for item in constraints:
        if not isinstance(item, dict) or not {'node', 'position_enu_m', 'covariance_enu_m2'} <= item.keys():
            raise ValueError('GNSS factor requires node, position_enu_m and covariance_enu_m2')
        node = item['node']
        if (isinstance(node, (bool, np.bool_)) or not isinstance(node, (int, np.integer)) or
                not 0 <= node < len(initial)):
            raise ValueError('GNSS factor has an invalid node index')
        if node in seen_nodes:
            raise ValueError('GNSS factor has a duplicate node index')
        seen_nodes.add(node)
        position = np.asarray(item['position_enu_m'], dtype=float)
        covariance = np.asarray(item['covariance_enu_m2'], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('GNSS position must be a finite three-vector in ENU metres')
        if covariance.shape != (3, 3) or not np.isfinite(covariance).all():
            raise ValueError('GNSS covariance must be a finite symmetric positive definite 3 by 3 matrix')
        symmetry_scale = max(float(np.max(np.abs(covariance))), np.finfo(float).tiny)
        if np.max(np.abs(covariance - covariance.T)) > 1e-10 * symmetry_scale:
            raise ValueError('GNSS covariance must be symmetric positive definite')
        covariance = (covariance + covariance.T) * .5
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if np.any(eigenvalues <= 0):
            raise ValueError('GNSS covariance must be symmetric positive definite')
        root = (eigenvectors * (1. / np.sqrt(eigenvalues))) @ eigenvectors.T
        if not np.isfinite(root).all():
            raise ValueError('GNSS covariance cannot be whitened with finite precision')
        key = item.get('station_key')
        if key is not None:
            if (not isinstance(key, (list, tuple)) or len(key) != 2 or
                    not all(isinstance(value, str) and value for value in key)):
                raise ValueError('GNSS station_key must contain nonempty session and station strings')
            key = tuple(key)
            if key in seen_keys:
                raise ValueError('GNSS factor has a duplicate station_key')
            seen_keys.add(key)
        nodes.append(int(node)); positions.append(position.copy())
        covariances.append(covariance); whitening.append(root); keys.append(key)
    nodes, positions = np.asarray(nodes, dtype=int), np.asarray(positions)
    antenna_map = np.einsum('nij,j->ni', initial[nodes, :3, :3], lever) + initial[nodes, :3, 3]
    geometry = {'initial_antenna_map': _gnss_geometry(antenna_map, 'initial antenna map'),
                'observed_enu': _gnss_geometry(positions, 'observed ENU')}
    return {'nodes': nodes, 'positions': positions, 'covariances': np.asarray(covariances),
            'whitening': np.asarray(whitening), 'station_keys': keys,
            'initial_enu_from_map': enu_from_map, 'lever': lever,
            'weight': weight, 'reference_sigma_m': reference_sigma, 'geometry': geometry}


def _normalize_gnss_factors(gnss, initial, edge_sources, roots):
    """Freeze an empirical full-edge translation curvature for each GNSS row.

    Let K_e be the translation block of the already normalized/uncertainty-
    weighted LiDAR information, rotated from its source tangent into ENU using
    INITIAL poses and INITIAL ENU-from-map. For each row w of the symmetric
    covariance whitening matrix W, use d=w/||w|| and k=median_e(d' K_e d).
    The residual multiplier is alpha=sqrt(k)*reference_sigma*sqrt(weight).
    Thus a reference-sigma observation has the directional curvature of one
    typical full edge. This is empirical balancing of correlated LiDAR point
    information, NOT a calibrated common statistical noise model. Reference
    frames, whitening, multipliers and robust widths stay frozen in this solve.
    """
    information = roots.transpose(0, 2, 1) @ roots
    rotations = gnss['initial_enu_from_map'][:3, :3] @ initial[edge_sources, :3, :3]
    translation_information = rotations @ information[:, 3:, 3:] @ rotations.transpose(0, 2, 1)
    whitening = gnss['whitening']
    directions = whitening / np.linalg.norm(whitening, axis=2, keepdims=True)
    curvature = np.empty((len(directions), 3))
    # Keep the temporary proportional to 64 factors, rather than materializing
    # every station x three whitening directions x every measured graph edge.
    for start in range(0, len(directions), 64):
        block = directions[start:start + 64]
        directional = np.einsum('nki,eij,nkj->nke', block, translation_information, block)
        curvature[start:start + len(block)] = np.median(directional, axis=2)
    multipliers = np.sqrt(curvature) * gnss['reference_sigma_m'] * math.sqrt(gnss['weight'])
    if (not np.isfinite(curvature).all() or np.any(curvature <= 0) or
            not np.isfinite(multipliers).all() or np.any(multipliers <= 0)):
        raise ValueError('GNSS reference translation curvature and multipliers must be finite and positive')
    gnss['multipliers'] = multipliers
    rows = []
    for index, node in enumerate(gnss['nodes']):
        rows.append({'node': int(node),
                     'station_key': list(gnss['station_keys'][index]) if gnss['station_keys'][index] else None,
                     'covariance_enu_m2': gnss['covariances'][index].tolist(),
                     'symmetric_covariance_whitening': whitening[index].tolist(),
                     'reference_directions_enu': directions[index].tolist(),
                     'reference_directional_curvatures': curvature[index].tolist(),
                     'residual_multipliers': multipliers[index].tolist(),
                     'robust_widths_in_solver_residual_units': (GNSS_ROBUST_SIGMA * multipliers[index]).tolist()})
    return {'method': 'fixed_initial_enu_whitening_direction_median_full_edge_translation_curvature',
            'interpretation': 'empirical_information_balancing_not_calibrated_statistical_fusion',
            'formula': 'alpha=sqrt(median_e(d.T@K_e@d))*reference_sigma_m*sqrt(weight); residual=alpha*(W@error_enu)',
            'reference_poses': 'initial_map_poses_and_initial_enu_from_map_fixed_during_optimization',
            'reference_sigma_m': gnss['reference_sigma_m'], 'weight': gnss['weight'],
            'full_edge_information_includes_uncertainty_and_common_scale': True,
            'reference_full_edge_count': len(roots), 'factors': rows}


def _gnss_soft_l1_loss(gnss_start, multipliers, lidar_scale):
    """Retain LiDAR soft-L1; GNSS transitions at 2.5 whitened sigma per row.

    scipy calls this with z=residual**2/lidar_scale**2, then multiplies the
    cost by lidar_scale**2. For a GNSS row, k=alpha*2.5/lidar_scale and
    h(z)=k**2*rho(z/k**2), so h'=rho'(z/k**2) and
    h''=rho''(z/k**2)/k**2. This is exactly alpha**2 times a soft-L1 cost
    on the covariance-whitened component, with a 2.5-sigma width independent
    of LiDAR's f_scale and of the empirical GNSS weight. It is explicitly
    scalar/component robustification, not a rotationally invariant block loss.
    """
    widths_squared = (np.asarray(multipliers).ravel() * GNSS_ROBUST_SIGMA / lidar_scale) ** 2
    if not np.isfinite(widths_squared).all() or np.any(widths_squared <= 0):
        raise ValueError('GNSS robust widths must be finite and positive')
    def loss(z):
        rho = np.empty((3, len(z)))
        root = np.sqrt(1. + z)
        rho[0] = 2. * (root - 1.)
        rho[1] = 1. / root
        rho[2] = -.5 / (root ** 3)
        scaled = z[gnss_start:] / widths_squared
        root = np.sqrt(1. + scaled)
        # Rationalized form retains small nonzero GNSS costs without the
        # cancellation in sqrt(1+s)-1; its derivatives are the same rho.
        rho[0, gnss_start:] = 2. * z[gnss_start:] / (root + 1.)
        rho[1, gnss_start:] = 1. / root
        rho[2, gnss_start:] = -.5 / (widths_squared * root ** 3)
        return rho
    return loss


def _gnss_errors(poses, enu_from_map, gnss):
    nodes = gnss['nodes']
    antenna_map = np.einsum('nij,j->ni', poses[nodes, :3, :3], gnss['lever']) + poses[nodes, :3, 3]
    return antenna_map @ enu_from_map[:3, :3].T + enu_from_map[:3, 3] - gnss['positions']


def _gnss_summary(poses, enu_from_map, gnss):
    errors = _gnss_errors(poses, enu_from_map, gnss)
    whitened = np.einsum('nij,nj->ni', gnss['whitening'], errors)
    horizontal, vertical = np.linalg.norm(errors[:, :2], axis=1), np.abs(errors[:, 2])
    per_station = []
    for index, node in enumerate(gnss['nodes']):
        per_station.append({'node': int(node),
            'station_key': list(gnss['station_keys'][index]) if gnss['station_keys'][index] else None,
            'observed_antenna_enu_m': gnss['positions'][index].tolist(),
            'predicted_antenna_enu_m': (errors[index] + gnss['positions'][index]).tolist(),
            'error_enu_m': errors[index].tolist(), 'horizontal_error_m': float(horizontal[index]),
            'vertical_abs_error_m': float(vertical[index]),
            'whitened_components': whitened[index].tolist(),
            'mahalanobis_norm': float(np.linalg.norm(whitened[index])),
            'robust_component_weights': (1. / np.sqrt(1. + (whitened[index] / GNSS_ROBUST_SIGMA) ** 2)).tolist()})
    return {'count': len(errors), 'horizontal_rmse_m': float(np.sqrt(np.mean(horizontal ** 2))),
            'horizontal_max_m': float(np.max(horizontal)),
            'vertical_rmse_m': float(np.sqrt(np.mean(vertical ** 2))),
            'vertical_abs_max_m': float(np.max(vertical)),
            'position_rmse_m': float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))),
            'stations': per_station}


def optimize(initial_poses, edges, args, surface_constraints=(), *, gnss_constraints=(),
             initial_enu_from_map=None, gnss_lever_arm_lidar_m=None,
             gnss_weight=1.0, gnss_reference_sigma_m=0.05):
    """Return optimized poses and scipy result; callers must enforce map gates.

    Column scaling is essential because metric information can make rotation
    columns thousands of times stronger than translation columns. Unscaled
    sparse LSMR otherwise stalls despite the small size of a station graph.
    Without GNSS, keep the original objective, parameters, solver and outputs.
    Nonempty GNSS constraints add six ENU-from-map parameters, while the entire
    first map pose stays fixed. A declared fixed lidar-to-antenna lever arm is
    never optimized. Only supplied training position factors enter this solve;
    callers must independently validate held-out GNSS and the resulting map.
    GNSS information balancing is empirical and its scalar robust width is
    2.5 covariance-whitened sigma; see the normalization/loss helpers above.
    A finite budget-exhausted solve may continue on exactly the same objective.
    """
    initial, measurements, initialization_audit = _prepare_graph(
        initial_poses, edges, repair_initial=True)
    count = len(initial)
    # Connectivity is established above from full geometric edges alone.
    # A surface factor observes only n dot (T*x-p); tangential components
    # receive no eigenvalue floor or invented full-pose measurement.
    surfaces = _surface_factors(surface_constraints, count)
    targets = np.asarray([edge.target for edge in edges], dtype=int)
    sources = np.asarray([edge.source for edge in edges], dtype=int)
    measurement_rt = measurements[:, :3, :3].transpose(0, 2, 1)
    common_scale = float(np.median([
        max(float(np.linalg.eigvalsh(edge.information)[-1]), 1e-9) for edge in edges]))
    roots = np.asarray([information_sqrt(edge.information, common_scale) *
                        (.5 if edge.uncertain else 1.) for edge in edges])
    surfaces, surface_weight_audit = _normalize_surface_factors(surfaces, initial, sources, roots)
    x0 = np.column_stack((initial[1:, :3, 3],
                          Rotation.from_matrix(initial[1:, :3, :3]).as_rotvec())).ravel()
    pose_parameters = len(x0)
    gnss_constraints = tuple(gnss_constraints)
    gnss = (_prepare_gnss_factors(gnss_constraints, initial, initial_enu_from_map,
                                 gnss_lever_arm_lidar_m, gnss_weight, gnss_reference_sigma_m)
            if gnss_constraints else None)
    if gnss is not None:
        gnss_weight_audit = _normalize_gnss_factors(gnss, initial, sources, roots)
        enu_initial = gnss['initial_enu_from_map']
        x0 = np.r_[x0, enu_initial[:3, 3], Rotation.from_matrix(enu_initial[:3, :3]).as_rotvec()]

    def unpack(values):
        poses = np.repeat(np.eye(4)[None], count, axis=0)
        poses[0] = initial[0]
        if gnss is not None:
            values = values[:pose_parameters]
        parameters = values.reshape(-1, 6)
        poses[1:, :3, 3] = parameters[:, :3]
        poses[1:, :3, :3] = Rotation.from_rotvec(parameters[:, 3:]).as_matrix()
        return poses

    def unpack_enu(values):
        transform = np.eye(4)
        transform[:3, 3] = values[pose_parameters:pose_parameters + 3]
        transform[:3, :3] = Rotation.from_rotvec(values[pose_parameters + 3:]).as_matrix()
        return transform

    def geometric_residuals(poses):
        target_rt = poses[targets, :3, :3].transpose(0, 2, 1)
        predicted_translation = np.einsum('nij,nj->ni', target_rt,
                                         poses[sources, :3, 3] - poses[targets, :3, 3])
        error_rotation = measurement_rt @ target_rt @ poses[sources, :3, :3]
        error_translation = np.einsum('nij,nj->ni', measurement_rt,
                                     predicted_translation - measurements[:, :3, 3])
        return np.column_stack((Rotation.from_matrix(error_rotation).as_rotvec(),
                                error_translation))

    level_prior = float(args.level_prior_deg)
    scale = float(args.robust_loss_scale)
    if not np.isfinite(level_prior) or level_prior < 0:
        raise ValueError('level prior must be finite and nonnegative')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('robust loss scale must be finite and positive')

    def residual(values):
        poses = unpack(values)
        result = np.einsum('nij,nj->ni', roots, geometric_residuals(poses)).ravel()
        if level_prior > 0:
            angles = Rotation.from_matrix(poses[1:, :3, :3]).as_euler('xyz')[:, :2]
            result = np.concatenate((result, (.1 * angles / math.radians(level_prior)).ravel()))
        if surfaces:
            result = np.concatenate((result, surface_residuals(poses)))
        if gnss is not None:
            errors = _gnss_errors(poses, unpack_enu(values), gnss)
            whitened = np.einsum('nij,nj->ni', gnss['whitening'], errors)
            result = np.concatenate((result, (gnss['multipliers'] * whitened).ravel()))
        return result

    def surface_residuals(poses, weighted=True):
        values = []
        for target, source, points, targets, normals, weights in surfaces:
            rt = poses[target][:3, :3].T
            rotation = rt @ poses[source][:3, :3]
            translation = rt @ (poses[source][:3, 3] - poses[target][:3, 3])
            error = np.sum(normals * (points @ rotation.T + translation - targets), axis=1)
            values.append(error * weights if weighted else error)
        return np.concatenate(values) if values else np.empty(0)

    prior_rows = 2 * (count - 1) if level_prior > 0 else 0
    surface_rows = sum(len(item[2]) for item in surfaces)
    gnss_start = 6 * len(edges) + prior_rows + surface_rows
    gnss_rows = 3 * len(gnss_constraints)
    sparsity = lil_matrix((gnss_start + gnss_rows, len(x0)), dtype=np.int8)
    for index, edge in enumerate(edges):
        for node in (edge.target, edge.source):
            if node:
                sparsity[6 * index:6 * (index + 1), 6 * (node - 1):6 * node] = 1
    for index in range(count - 1):
        if prior_rows:
            sparsity[6 * len(edges) + 2 * index:6 * len(edges) + 2 * index + 2,
                     6 * index:6 * index + 6] = 1
    row = 6 * len(edges) + prior_rows
    for target, source, points, *_ in surfaces:
        for node in (target, source):
            if node:
                sparsity[row:row + len(points), 6 * (node - 1):6 * node] = 1
        row += len(points)

    loss = 'soft_l1'
    if gnss is not None:
        for index, node in enumerate(gnss['nodes']):
            rows = slice(gnss_start + 3 * index, gnss_start + 3 * (index + 1))
            if node:
                sparsity[rows, 6 * (node - 1):6 * node] = 1
            sparsity[rows, pose_parameters:pose_parameters + 6] = 1
        loss = _gnss_soft_l1_loss(gnss_start, gnss['multipliers'], scale)

    result, solver_attempt_audit = _solve_with_bounded_restart(
        residual, x0, loss=loss, f_scale=scale,
        jac_sparsity=sparsity.tocsr(), x_scale='jac', verbose=0,
        tr_options={'atol': 1e-10, 'btol': 1e-10},
        gtol=1e-10, ftol=1e-12, xtol=1e-12)
    poses = unpack(result.x)

    def summarize(matrices):
        errors = geometric_residuals(matrices)
        translations = np.linalg.norm(errors[:, 3:], axis=1)
        rotations = np.degrees(np.linalg.norm(errors[:, :3], axis=1))
        return {'max_translation_m': float(np.max(translations)),
                'max_rotation_deg': float(np.max(rotations)),
                'edges': [{'target': int(edge.target), 'source': int(edge.source),
                           'translation_m': float(translation), 'rotation_deg': float(rotation)}
                          for edge, translation, rotation in zip(edges, translations, rotations)]}

    result.diagnostics = {
        'bounded_solver_restart': solver_attempt_audit,
        'initial_pose_rotation_repair': initialization_audit,
        'method': 'sparse_trf_with_jacobian_column_scaling',
        'precision_policy': 'all_initial_modes_and_support_rounds_use_same_strict_solver_options',
        'map_and_ambiguity_acceptance_thresholds_changed': False,
        'loss': 'scalar_soft_l1', 'common_information_scale': common_scale,
        'numerically_converged': bool(result.success),
        'geometric_accuracy_certified': False,
        'initial_edge_residuals': summarize(initial),
        'final_edge_residuals': summarize(poses),
        'directional_surface_factors': len(surfaces),
        'surface_residual_rows': surface_rows,
        'surface_factors_count_as_full_pose_edges': False,
        'surface_weight_normalization': surface_weight_audit,
        'surface_initial_median_abs_m': (float(np.median(np.abs(surface_residuals(initial, False))))
                                         if surfaces else None),
        'surface_final_median_abs_m': (float(np.median(np.abs(surface_residuals(poses, False))))
                                       if surfaces else None),
    }
    if gnss is not None:
        result.T_enu_from_map = unpack_enu(result.x)
        result.diagnostics['loss'] = 'scalar_soft_l1_with_independent_gnss_widths'
        result.diagnostics['gnss_joint'] = {
            'enabled': True, 'position_factors': len(gnss_constraints), 'residual_rows': gnss_rows,
            'data_scope': 'supplied_training_position_factors_only_caller_owns_fit_check_split',
            'check_observations_consumed': False, 'gnss_factors_count_as_full_pose_edges': False,
            'map_gauge': 'entire_first_node_pose_fixed',
            'fixed_node_unchanged': bool(np.array_equal(poses[0], initial[0])),
            'scale': 1.0, 'lever_arm_lidar_m': gnss['lever'].tolist(), 'lever_arm_optimized': False,
            'initial_T_enu_from_map': gnss['initial_enu_from_map'].tolist(),
            'T_enu_from_map': result.T_enu_from_map.tolist(),
            'initial_geometry': gnss['geometry'], 'weight_normalization': gnss_weight_audit,
            'robust_loss': 'scalar_soft_l1_per_symmetric_covariance_whitened_component',
            'robust_sigma': GNSS_ROBUST_SIGMA, 'robust_width_independent_of_lidar_f_scale': True,
            'initial_residuals': _gnss_summary(initial, gnss['initial_enu_from_map'], gnss),
            'final_residuals': _gnss_summary(poses, result.T_enu_from_map, gnss),
            'absolute_accuracy_certified': False,
        }
    return list(poses), result
