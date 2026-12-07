"""Select a positive GNSS weight using only the original full-pose edge gates.

Every candidate is independently optimized from the same frozen inputs. Only
an explicitly converged, valid candidate that violates an original geometric
edge may trigger the next prescribed weight. Surface training factors remain
in the objective; surface holdouts, GNSS checks and raw-ray validation are not
inputs to this module and must run once after selection in the caller.
"""
from __future__ import annotations

import copy
import math
from numbers import Integral, Real

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .pose_graph_optimizer import _check_transform
else:
    from pose_graph_optimizer import _check_transform


class WeightSelectionError(RuntimeError):
    """No exportable solution; the completed attempts remain available in audit."""

    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = copy.deepcopy(audit)


def weight_schedule(requested_weight, policy='fixed', maximum_attempts=4):
    """Return the entire deterministic, strictly positive schedule in advance."""
    if (isinstance(requested_weight, (bool, np.bool_)) or
            not isinstance(requested_weight, Real) or
            not math.isfinite(float(requested_weight)) or requested_weight <= 0):
        raise ValueError('requested GNSS weight must be finite and positive')
    if policy not in ('fixed', 'geometry-backoff'):
        raise ValueError('GNSS weight policy must be fixed or geometry-backoff')
    if (isinstance(maximum_attempts, (bool, np.bool_)) or
            not isinstance(maximum_attempts, Integral) or not 1 <= maximum_attempts <= 4):
        raise ValueError('maximum GNSS weight attempts must be an integer from 1 through 4')
    count = 1 if policy == 'fixed' else int(maximum_attempts)
    schedule = [float(requested_weight) * (0.5 ** index) for index in range(count)]
    if not all(math.isfinite(value) and value > 0 for value in schedule):
        raise ValueError('GNSS weight schedule underflows; every attempted weight must remain positive')
    return schedule


def _thresholds(args):
    values = {
        'maximum_post_translation_m': float(args.maximum_post_translation),
        'maximum_post_rotation_deg': float(args.maximum_post_rotation),
    }
    if not all(math.isfinite(value) and value >= 0 for value in values.values()):
        raise ValueError('original geometric edge thresholds must be finite and nonnegative')
    return values


def _pose_array(poses, label):
    try:
        values = np.asarray(poses, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(label + ' must contain finite rigid 4 by 4 matrices') from error
    if values.ndim != 3 or values.shape[1:] != (4, 4) or len(values) < 2:
        raise ValueError(label + ' must contain at least two rigid 4 by 4 poses')
    for index, matrix in enumerate(values):
        _check_transform(matrix, f'{label} {index}')
    return values


def audit_original_edges(poses, edges, args):
    """Read every original full-pose edge without modifying any measurement.

    Preserve registration's exact gate convention: E=inv(Z)@inv(T_target)@
    T_source; translation is ||E.t|| and angle is degrees of scipy Rotation's
    magnitude. In particular, do not substitute transposes for matrix inverses
    when a valid measured rotation contains tiny numerical nonorthogonality.
    A threshold is exceeded only by strict >, with no added numeric allowance.
    """
    values = _pose_array(poses, 'edge-audit pose')
    limits = _thresholds(args)
    rows, violations = [], []
    for edge in edges:
        target, source = edge.target, edge.source
        if any(isinstance(node, (bool, np.bool_)) or not isinstance(node, Integral) or
               not 0 <= node < len(values) for node in (target, source)) or target == source:
            raise ValueError('original edge has an invalid target/source node index')
        measurement = np.asarray(edge.transform, dtype=float)
        _check_transform(measurement, 'original measured edge')
        delta = np.linalg.inv(measurement) @ np.linalg.inv(values[target]) @ values[source]
        distance = float(np.linalg.norm(delta[:3, 3]))
        angle = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        if not np.isfinite([distance, angle]).all():
            raise ValueError('nonfinite original edge residual')
        row = {'target': int(target), 'source': int(source),
               'translation_m': distance, 'rotation_deg': angle}
        rows.append(row)
        if distance > limits['maximum_post_translation_m'] or angle > limits['maximum_post_rotation_deg']:
            violations.append(dict(row))
    if not rows:
        raise ValueError('GNSS weight selection requires original geometric edges')
    return {'edges': rows, 'violations': violations, 'passed': not violations,
            'thresholds': limits, 'max_translation_m': max(row['translation_m'] for row in rows),
            'max_rotation_deg': max(row['rotation_deg'] for row in rows),
            'count': len(rows), 'violation_count': len(violations)}


def _integer_diagnostic(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        return None
    return int(value)


def _numerical_failure_reasons(result):
    reasons = []
    success = getattr(result, 'success', None)
    if not isinstance(success, (bool, np.bool_)) or not success:
        reasons.append('joint optimizer did not converge: ' + str(getattr(result, 'message', 'missing success flag')))
    # The scipy result normally supplies all these fields. Inspect every
    # supplied numeric field without making an absent optional diagnostic into
    # an invented finite value. Invalid results are never retryable geometry.
    for name in ('x', 'fun', 'grad', 'cost', 'optimality'):
        value = getattr(result, name, None)
        if value is None:
            continue
        try:
            numeric = np.asarray(value, dtype=float)
            finite = np.isfinite(numeric).all()
        except (TypeError, ValueError):
            finite = False
        if not finite:
            reasons.append('joint optimizer returned nonfinite or invalid ' + name)
        elif name in ('cost', 'optimality') and (numeric.shape != () or float(numeric) < 0):
            reasons.append('joint optimizer returned invalid ' + name)
    return reasons


def _solution_failure_reasons(poses, result, initial):
    reasons = []
    try:
        values = _pose_array(poses, 'optimized pose')
        if values.shape != initial.shape:
            reasons.append('joint optimizer changed the station pose count')
        elif not np.array_equal(values[0], initial[0]):
            reasons.append('joint optimizer changed the fixed original root pose')
    except (TypeError, ValueError) as error:
        reasons.append(str(error))
    try:
        transform = np.asarray(getattr(result, 'T_enu_from_map', None), dtype=float)
        _check_transform(transform, 'optimized ENU-from-map transform')
    except (TypeError, ValueError) as error:
        reasons.append(str(error))
    return reasons


def select_joint_solution(initial_poses, edges, args, *, gnss_constraints,
                          initial_enu_from_map, gnss_lever_arm_lidar_m, requested_weight,
                          weight_policy='fixed', maximum_weight_attempts=4,
                          surface_constraints=(), on_attempt=None, optimizer=None):
    """Return the first converged, valid, original-edge-feasible candidate.

    on_attempt(record, scipy_result, audit_snapshot) is called after recording
    each completed attempt and its selection/stop status. Record/audit copies
    prevent an observer from changing policy state. Solver, invalid-input and
    callback exceptions propagate: they are not evidence permitting a lower
    weight. Returned numerical/pose failures are recorded and raise immediately.
    """
    schedule = weight_schedule(requested_weight, weight_policy, maximum_weight_attempts)
    if on_attempt is not None and not callable(on_attempt):
        raise ValueError('on_attempt must be callable')
    if optimizer is None:
        # Resolve at call time, so callers can instrument the actual solver.
        if __package__:
            from .pose_graph_optimizer import optimize
        else:
            from pose_graph_optimizer import optimize
        optimizer = optimize
    if not callable(optimizer):
        raise ValueError('optimizer must be callable')
    frozen = copy.deepcopy({
        'initial_poses': initial_poses, 'edges': list(edges), 'args': args,
        'gnss_constraints': list(gnss_constraints), 'initial_enu_from_map': initial_enu_from_map,
        'gnss_lever_arm_lidar_m': gnss_lever_arm_lidar_m,
        'surface_constraints': list(surface_constraints),
    })
    initial = _pose_array(frozen['initial_poses'], 'original pose')
    initial_global = np.asarray(frozen['initial_enu_from_map'], dtype=float)
    _check_transform(initial_global, 'initial ENU-from-map transform')
    _thresholds(frozen['args'])
    if not frozen['edges'] or not frozen['gnss_constraints']:
        raise ValueError('GNSS weight selection requires geometric edges and nonempty training position factors')
    audit = {
        'policy': weight_policy, 'requested_gnss_weight': float(requested_weight),
        'schedule': schedule, 'maximum_weight_attempts': int(maximum_weight_attempts),
        'planned_attempt_count': len(schedule), 'attempts': [],
        'selected_gnss_weight': None, 'selected_attempt': None, 'selected': False,
        'selection_rule': 'first_numerically_valid_original_edge_feasible_solution_in_prescribed_order',
        'check_observations_used_for_weight_selection': False,
        'surface_holdouts_used_for_weight_selection': False,
        'raw_ray_validation_used_for_weight_selection': False,
        'surface_training_factors_retained': len(frozen['surface_constraints']),
        'same_original_inputs_for_every_attempt': True, 'warm_start_between_weights': False,
        'geometric_thresholds_changed': False, 'measurements_pruned': False,
        'zero_weight_fallback_allowed': False, 'stop_reason': None,
    }
    for number, weight in enumerate(schedule, 1):
        # Independent copies include args and every evidence array. A rejected
        # optimizer or caller-side diagnostic must not contaminate the baseline
        # for the next weight, or mutate source measurements in the caller.
        trial = copy.deepcopy(frozen)
        optimized, result = optimizer(trial['initial_poses'], trial['edges'], trial['args'],
            surface_constraints=trial['surface_constraints'],
            gnss_constraints=trial['gnss_constraints'],
            initial_enu_from_map=trial['initial_enu_from_map'],
            gnss_lever_arm_lidar_m=trial['gnss_lever_arm_lidar_m'], gnss_weight=weight)
        success = getattr(result, 'success', None)
        record = {
            'attempt': number, 'gnss_weight': weight, 'status': None,
            'numerically_converged': bool(success) if isinstance(success, (bool, np.bool_)) else False,
            'function_evaluations': _integer_diagnostic(getattr(result, 'nfev', None)),
            'optimizer_status': _integer_diagnostic(getattr(result, 'status', None)),
            'optimizer_message': str(getattr(result, 'message', '')),
            'edge_audit': None, 'failure_reasons': [],
        }
        failures = _numerical_failure_reasons(result)
        if failures:
            record.update(status='numerical_failure', failure_reasons=failures)
            audit['stop_reason'] = 'numerical_failure_no_weight_retry'
        else:
            failures = _solution_failure_reasons(optimized, result, initial)
            if failures:
                record.update(status='invalid_solution', failure_reasons=failures)
                audit['stop_reason'] = 'invalid_solution_no_weight_retry'
            else:
                # Audit frozen original measurements/limits, never an optimizer
                # copy it might have changed. Training surfaces are not judged
                # here; their reserved-frame validation is a final caller gate.
                edge_audit = audit_original_edges(optimized, frozen['edges'], frozen['args'])
                record['edge_audit'] = edge_audit
                if edge_audit['passed']:
                    record['status'] = 'selected'
                    audit.update(selected=True, selected_attempt=number,
                                 selected_gnss_weight=weight,
                                 stop_reason='first_original_edge_feasible_solution_selected')
                else:
                    record['status'] = 'geometry_rejected'
                    audit['stop_reason'] = ('all_weight_attempts_exhausted' if number == len(schedule)
                                            else 'continuing_after_original_edge_rejection')
        audit['attempts'].append(record)
        if on_attempt is not None:
            on_attempt(copy.deepcopy(record), result, copy.deepcopy(audit))
        if failures:
            raise WeightSelectionError('; '.join(failures) + '; no GNSS weight retry permitted', audit)
        if audit['selected']:
            return optimized, result, audit
    last = audit['attempts'][-1]['edge_audit']
    first = last['violations'][0]
    raise WeightSelectionError(
        f'GNSS joint result violates original edge {first["target"]}<-{first["source"]}: '
        f'{first["translation_m"]:.6f} m, {first["rotation_deg"]:.6f} deg; '
        f'all weight attempts exhausted ({len(schedule)}); '
        'no threshold relaxed and no edge removed', audit)
