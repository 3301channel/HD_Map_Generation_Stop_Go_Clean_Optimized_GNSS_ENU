"""Conservative model rejection from independent, bidirectional observed rays.

This checks predicted transforms for all unordered station pairs, including
pairs that never produced an accepted registration edge. One bad direction,
one pair, a star sharing one station, or repeated physical station IDs cannot
reject a model. ``accepted`` means only that this check did not refute it; it
does not establish global uniqueness, accuracy, visibility, or map coverage.
"""

from itertools import combinations, product
import hashlib
import json

import numpy as np


def summarize_ray_bounds(evidence):
    """Small bounds of already validated evidence; retain no cloud/tree objects.

    The entire filtered geometry bounds every possible deterministic source
    sample. Target radii come from the actual raw target frames, NEVER from
    filtered source geometry. Unknown evidence implementations get no shortcut.
    The caller remains responsible for its usual end-of-run input SHA checks.
    """
    from ray_consistency import RayEvidence
    from visibility_evidence import TemporalRayEvidence
    if type(evidence) is TemporalRayEvidence:
        frames = evidence._rays
        kind = 'verified_temporal_raw_frames'
    elif type(evidence) is RayEvidence:
        frames = [evidence]
        kind = 'legacy_geometry_ray_evidence'
    else:
        return None
    points = np.asarray(evidence.points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('invalid source geometry for ray bounds')
    if not len(points):
        return None
    if not frames:
        raise ValueError('missing target frames for ray bounds')
    radii = []
    for frame in frames:
        if type(frame) is not RayEvidence:
            return None
        if not np.isfinite(frame.radial_margin) or frame.radial_margin < 0:
            raise ValueError('ray bound requires nonnegative radial margin')
        ranges = np.asarray(frame.ranges, dtype=float)
        if ranges.ndim != 1 or not np.isfinite(ranges).all() or np.any(ranges < 0):
            raise ValueError('invalid raw target ranges for ray bounds')
        radii.append(float(ranges.max()) if len(ranges) else 0.)
    audit = getattr(evidence, 'audit', {})
    return {'schema': 'verified_ray_bounds_v1', 'kind': kind,
            'source_lower': points.min(axis=0).tolist(),
            'source_upper': points.max(axis=0).tolist(),
            'source_points': int(len(points)),
            'target_max_range_m': max(radii), 'target_frame_max_ranges_m': radii,
            'binding': {key: audit[key] for key in ('manifest', 'sha256', 'geometry_sha256',
                        'source_provenance_sha256') if key in audit}}


def _validate_bound_options(options):
    # A mathematical shortcut must not bypass errors otherwise raised by check().
    unknown = set(options) - {'maximum_fraction', 'minimum_support', 'minimum_contradictions'}
    if unknown:
        raise TypeError('unsupported ray options: ' + ', '.join(sorted(unknown)))
    fraction = options.get('maximum_fraction', .05)
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('ray contradiction fraction must be in [0, 1]')
    for name, default in [('minimum_support', 200), ('minimum_contradictions', 20)]:
        value = options.get(name, default)
        if not np.isfinite(value) or value < 1 or int(value) != value:
            raise ValueError('ray evidence counts must be positive integers')


def _world_bound(bound, pose):
    if bound is None:
        return None
    # The legacy pose check tolerates a nearly homogeneous last row. For such
    # matrices inv(Pt) @ Ps need not equal affine world-coordinate reasoning.
    # Keep the original validation tolerance and fall back to explicit rays.
    if not np.array_equal(pose[3], np.array([0., 0., 0., 1.])):
        return None
    required = {'schema', 'source_lower', 'source_upper', 'source_points',
                'target_max_range_m', 'target_frame_max_ranges_m'}
    if not isinstance(bound, dict) or not required <= bound.keys():
        raise ValueError('incomplete ray bound summary')
    lower, upper = np.asarray(bound['source_lower'], dtype=float), np.asarray(bound['source_upper'], dtype=float)
    radii = np.asarray(bound['target_frame_max_ranges_m'], dtype=float)
    radius = float(bound['target_max_range_m'])
    if (bound['schema'] != 'verified_ray_bounds_v1' or lower.shape != (3,) or upper.shape != (3,) or
            not np.isfinite([lower, upper]).all() or np.any(lower > upper) or
            type(bound['source_points']) is not int or bound['source_points'] < 1 or
            radii.ndim != 1 or not len(radii) or not np.isfinite(radii).all() or np.any(radii < 0) or
            not np.isfinite(radius) or radius < 0 or radius != float(radii.max())):
        raise ValueError('invalid ray bound summary')
    corners = np.asarray(list(product(*zip(lower, upper))))
    world = corners @ pose[:3, :3].T + pose[:3, 3]
    # Besides the absolute >= 1 micrometre guard, grow with coordinate scale to
    # cover rounding and matrix-product reassociation. Very large coordinates
    # are deliberately not accelerated. No assumed road distance is used.
    scale = max(1., float(np.max(np.abs(world))), float(np.max(np.abs(pose[:3, 3]))), radius)
    if not np.isfinite(world).all() or scale > 1.e12:
        return None
    padding = 1.e-6 + scale * 1.e-10
    # R is accepted as nearly orthonormal by the original pose validator.
    # Its operator norm makes this bound conservative even before rounding:
    # |R*q| <= ||R||_2 * |q|, rather than assuming perfect norm preservation.
    world_radius = radius * float(np.linalg.norm(pose[:3, :3], ord=2)) + padding
    return {'lower': world.min(axis=0) - padding,
            'upper': world.max(axis=0) + padding,
            'origin': pose[:3, 3].copy(), 'target_radius': world_radius,
            'padding': padding, 'summary': bound}


def _no_contradiction_bound(target, source):
    if target is None or source is None:
        return None
    delta = np.maximum(np.maximum(source['lower'] - target['origin'],
                                  target['origin'] - source['upper']), 0.)
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(distance) or distance <= target['target_radius']:
        return None
    # Every actual source query lies in this box, beyond ALL target returns.
    # Original excess = nearest_return - query_range - nonnegative_margin.
    # Thus no frame can contradict this direction, irrespective of angular
    # support. We claim no support/visibility/coverage measurement here.
    return {'source_aabb_minimum_world_distance_m': distance,
            'target_world_range_upper_bound_m': target['target_radius'],
            'source_padding_m': source['padding'], 'target_padding_m': target['padding']}


def _physical_id(physical_ids, index):
    value = physical_ids.get(index)
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _original_ray_implementation(evidence):
    from ray_consistency import RayEvidence
    from visibility_evidence import TemporalRayEvidence
    return type(evidence) in (RayEvidence, TemporalRayEvidence)


def validate_pose_rays(poses_dict, ray_getter, physical_ids, *, ray_options=None, bounds_getter=None,
                       short_circuit_nonrejected=False):
    """Return a JSON-safe audit; reject only two independent two-way conflicts.

    ``ray_getter(node_index)`` returns a RayEvidence instance and may use an LRU
    cache. At most two returned evidence objects are retained here at a time.
    Each conflicting pair must have two different, known physical station IDs;
    all four endpoint IDs and node indices of the two pairs must be distinct.
    Missing physical IDs cannot manufacture independent evidence. Pair-level
    settings are passed through unchanged to RayEvidence.check().

    Optional bounds_getter supplies summaries made by summarize_ray_bounds
    from hash-verified evidence. A separated box/radius proves only that a
    pair cannot provide TWO-WAY contradiction. Such pairs have no measured
    support/fraction or unknown-coverage counts. Without bounds, the original
    pair loop and audit API are unchanged unless short_circuit_nonrejected is
    explicitly enabled. That option skips reverse measurements only when the
    original forward check did not reject. Its inverse transform is still
    validated with the original empty-source check; unknown implementations
    retain both full checks. Neither shortcut certifies visibility/coverage.
    """
    poses = {}
    for index, value in poses_dict.items():
        matrix = np.asarray(value, dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
                not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-8) or
                not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
            raise ValueError('model poses must be finite rigid SE(3) transforms')
        poses[index] = matrix
    indices = sorted(poses)
    total_pairs = len(indices) * (len(indices) - 1) // 2
    result = {'method': 'independent_bidirectional_observed_ray_contradictions',
              'accepted': True, 'status': 'not_refuted',
              'geometric_accuracy_certified': False,
              'required_independent_pairs': 2, 'total_pairs': total_pairs,
              'checked_pairs': 0, 'checked_directions': 0,
              'unknown_pairs': 0, 'unknown_directions': 0,
              'independence_unknown_pairs': 0, 'all_pairs_checked': True,
              'bidirectional_conflict_count': 0, 'bidirectional_conflicts': [],
              'independent_contradiction_pairs': [],
              'ray_options': dict(ray_options or {})}
    bounds = None
    certificate_hash = hashlib.sha256()
    if type(short_circuit_nonrejected) is not bool:
        raise ValueError('short_circuit_nonrejected must be boolean')
    accelerated = bounds_getter is not None or short_circuit_nonrejected
    if accelerated:
        _validate_bound_options(dict(ray_options or {}))
        from ray_consistency import RayEvidence
        # Calling the unchanged validator with no source points performs its
        # argument/relative-transform checks, but supplies no measured evidence.
        empty = np.empty((0, 3), dtype=float)
        transform_validator = RayEvidence(empty)
        result.update(bounded_pairs=0, bounded_directions=0, assessed_pairs=0,
                      oneway_excluded_pairs=0, oneway_excluded_forward_status_counts={},
                      short_circuit_nonrejected=short_circuit_nonrejected,
                      validation_only_direction_checks=0,
                      all_pairs_assessed=False, coverage_unevaluated_pairs=0,
                      coverage_unevaluated_directions=0,
                      unknown_counts_scope='explicit_ray_queries_only',
                      bounded_pair_certificates=[], bounded_certificate_limit=64,
                      oneway_pair_examples=[], oneway_example_limit=64,
                      bounding_method='full_source_geometry_world_aabb_vs_all_raw_target_ranges',
                      bounds_are_visibility_or_accuracy_evidence=False,
                      oneway_exclusion_proves_only='forward_not_rejected_so_no_bidirectional_veto')
    if bounds_getter is not None:
        # Eager summaries force every station's evidence to be loaded and
        # verified, even if every one of its pairs is mathematically bounded.
        bounds = {index: _world_bound(bounds_getter(index), poses[index]) for index in indices}
        result['station_bounds'] = {str(index): bounds[index]['summary'] if bounds[index] is not None else None
                                   for index in indices}
    usable = []
    for target, source in combinations(indices, 2):
        if accelerated:
            result['assessed_pairs'] += 1
        if bounds is not None:
            forward_bound = _no_contradiction_bound(bounds[target], bounds[source])
            reverse_bound = _no_contradiction_bound(bounds[source], bounds[target])
            if forward_bound is not None or reverse_bound is not None:
                transform = np.linalg.inv(poses[target]) @ poses[source]
                transform_validator.check(empty, transform, **(ray_options or {}))
                transform_validator.check(empty, np.linalg.inv(transform), **(ray_options or {}))
                result['validation_only_direction_checks'] += 2
                certificate = {'target': target, 'source': source,
                               'forward': forward_bound, 'reverse': reverse_bound}
                result['bounded_pairs'] += 1
                result['bounded_directions'] += int(forward_bound is not None) + int(reverse_bound is not None)
                result['coverage_unevaluated_pairs'] += 1
                result['coverage_unevaluated_directions'] += 2
                certificate_hash.update((json.dumps(certificate, sort_keys=True, allow_nan=False) + '\n').encode())
                if len(result['bounded_pair_certificates']) < result['bounded_certificate_limit']:
                    result['bounded_pair_certificates'].append(certificate)
                continue
        target_rays, source_rays = ray_getter(target), ray_getter(source)
        transform = np.linalg.inv(poses[target]) @ poses[source]
        forward = target_rays.check(source_rays.points, transform, **(ray_options or {}))
        inverse = np.linalg.inv(transform)
        if (short_circuit_nonrejected and not forward.get('rejected', False) and
                _original_ray_implementation(target_rays) and _original_ray_implementation(source_rays)):
            source_rays.check(empty, inverse, **(ray_options or {}))
            del target_rays, source_rays
            result['validation_only_direction_checks'] += 1
            result['checked_directions'] += 1
            result['oneway_excluded_pairs'] += 1
            result['coverage_unevaluated_pairs'] += 1
            result['coverage_unevaluated_directions'] += 1
            status = forward.get('status')
            counts = result['oneway_excluded_forward_status_counts']
            counts[status] = counts.get(status, 0) + 1
            unknown = int(status == 'unknown')
            result['unknown_pairs'] += unknown
            result['unknown_directions'] += unknown
            if len(result['oneway_pair_examples']) < result['oneway_example_limit']:
                result['oneway_pair_examples'].append({'target': target, 'source': source,
                    'measured_forward_status': status, 'reverse_measurement': 'not_evaluated',
                    'reverse_transform_validated': True})
            continue
        reverse = source_rays.check(target_rays.points, inverse, **(ray_options or {}))
        del target_rays, source_rays
        result['checked_pairs'] += 1
        result['checked_directions'] += 2
        unknown_count = sum(value.get('status') == 'unknown' for value in (forward, reverse))
        result['unknown_directions'] += unknown_count
        result['unknown_pairs'] += int(unknown_count > 0)
        if not (forward.get('rejected', False) and reverse.get('rejected', False)):
            continue
        target_id, source_id = _physical_id(physical_ids, target), _physical_id(physical_ids, source)
        known_distinct = target_id is not None and source_id is not None and target_id != source_id
        conflict = {'target': target, 'source': source,
                    'target_physical_id': target_id, 'source_physical_id': source_id,
                    'usable_for_independence': known_distinct,
                    'forward': forward, 'reverse': reverse}
        result['bidirectional_conflicts'].append(conflict)
        result['bidirectional_conflict_count'] += 1
        if not known_distinct:
            result['independence_unknown_pairs'] += 1
            continue
        nodes, physical = {target, source}, {target_id, source_id}
        # Compare against every earlier usable conflict, not a greedy matching.
        # E.g. (0,1) must not hide the later independent pair (0,2)+(1,3).
        for previous_nodes, previous_physical, previous_pair in usable:
            if nodes.isdisjoint(previous_nodes) and physical.isdisjoint(previous_physical):
                result.update(accepted=False, status='refuted_by_independent_bidirectional_rays',
                              independent_contradiction_pairs=[list(previous_pair), [target, source]],
                              all_pairs_checked=result['checked_pairs'] == total_pairs)
                if accelerated:
                    result.update(all_pairs_assessed=result['assessed_pairs'] == total_pairs,
                                  bounded_certificates_sha256=certificate_hash.hexdigest())
                return result
        usable.append((nodes, physical, (target, source)))
    if accelerated:
        result.update(all_pairs_checked=result['checked_pairs'] == total_pairs,
                      all_pairs_assessed=result['assessed_pairs'] == total_pairs,
                      bounded_certificates_sha256=certificate_hash.hexdigest())
    return result
