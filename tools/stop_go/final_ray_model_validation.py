"""Final graph traversal with separate source geometry and raw target evidence.

Cached pair algorithms remain in the unchanged original modules. Full source
geometry is retained, preserving sampling even with different target limits.
"""
from itertools import combinations, islice
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import time
import numpy as np
from ray_model_validation import (summarize_ray_bounds, _validate_bound_options,
    _world_bound, _no_contradiction_bound, _physical_id, _original_ray_implementation)

@contextmanager
def _ordered_forward_pairs(indices, poses, bounds, ray_getter, source_points_getter,
                           evidence_type_getter, options, workers):
    """Prefetch only immutable forward queries; reduce in exact original order.

    Raw cache access, source callbacks, confirmations, reverse checks and all
    decisions stay on the caller thread. Bounded pairs launch no queries.
    At most 2*workers queries are resident. Unknown implementations use the
    original serial path. Extra speculative results never enter the audit.
    """
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError('forward_workers must be an integer in [1,16]')
    from ray_consistency import RayEvidence
    from visibility_evidence import TemporalRayEvidence
    pairs = combinations(indices, 2)
    if workers == 1 or source_points_getter is None or evidence_type_getter is None:
        yield ((t,s,None,None) for t,s in pairs)
        return
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='raw-ray')
    pending = []
    def stream():
        while True:
            batch = list(islice(pairs, 2*workers))
            if not batch: return
            pending.clear()
            for target, source in batch:
                evidence, future = None, None
                bounded = bounds is not None and (
                    _no_contradiction_bound(bounds[target], bounds[source]) is not None or
                    _no_contradiction_bound(bounds[source], bounds[target]) is not None)
                if (not bounded and evidence_type_getter(source) in (RayEvidence,TemporalRayEvidence)
                        and evidence_type_getter(target) in (RayEvidence,TemporalRayEvidence)):
                    evidence = ray_getter(target)
                    # A changed/custom runtime implementation cannot inherit a
                    # previously recorded original-type permission.
                    if _original_ray_implementation(evidence):
                        points = source_points_getter(source)
                        transform = np.linalg.inv(poses[target]) @ poses[source]
                        future = pool.submit(evidence.check, points, transform, **options)
                pending.append((target, source, future, evidence))
            for target, source, future, evidence in pending:
                yield target, source, future.result() if future is not None else None, evidence
    try:
        yield stream()
    finally:
        for _,_,future,_ in pending:
            if future is not None: future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def validate_pose_rays(poses_dict, ray_getter, physical_ids, *, ray_options=None, bounds_getter=None,
                       short_circuit_nonrejected=False, source_points_getter=None,
                       evidence_type_getter=None, direction_checker=None, progress_callback=None,
                       forward_workers=1, short_circuit_angular=False):
    """Return a JSON-safe audit; reject only two independent two-way conflicts.

    ``ray_getter(node_index)`` returns a RayEvidence instance and may use an LRU
    cache. Serial traversal retains two active evidence objects; parallel
    prefetch additionally retains at most 2*forward_workers target references
    and forward_workers query temporaries, beyond the cache LRU itself.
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
    if type(short_circuit_angular) is not bool:
        raise ValueError('short_circuit_angular must be boolean')
    if type(forward_workers) is not int or not 1 <= forward_workers <= 16:
        raise ValueError('forward_workers must be an integer in [1,16]')
    if (source_points_getter is None) != (evidence_type_getter is None):
        raise ValueError('source points and verified evidence types must be supplied together')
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
    if direction_checker is not None:
        from final_surface_visibility import EVIDENCE_MODE
        result.update(evidence_mode=EVIDENCE_MODE, surface_confirmation={
            'schema': 'final_surface_confirmation_summary_v1',
            'angular_rejected_directions': 0, 'confirmed_rejected_directions': 0,
            'unconfirmed_angular_directions': 0, 'angular_candidate_points': 0,
            'confirmed_contradictions': 0, 'unconfirmed_conflicts_unknown': 0,
            'unknown_is_validation_pass': False, 'geometric_accuracy_certified': False,
            'examples': [], 'example_limit': 8})
    angular_certificate_hash = hashlib.sha256()
    if short_circuit_angular:
        result.update(angular_oneway_excluded_pairs=0, angular_prechecked_reverse_directions=0,
            angular_oneway_excluded_examples=[], angular_oneway_example_limit=64,
            angular_oneway_exclusion_proves_only='final_reverse_rejection_requires_original_angular_rejection',
            angular_exclusion_is_visibility_or_accuracy_evidence=False,
            surface_confirmation_skipped_directions=0)
        if direction_checker is not None:
            result['surface_confirmation']['angular_rejected_directions_scope'] = 'directions_actually_surface_confirmed'
    last_progress = time.monotonic()
    def progress(force=False):
        nonlocal last_progress
        now = time.monotonic()
        if progress_callback is not None and (force or now-last_progress >= 30.):
            progress_callback(result)
            last_progress = now
    def confirm(report, target_evidence, source_evidence, transform):
        if direction_checker is None or not report.get('rejected', False):
            return report
        value = direction_checker(target_evidence, source_evidence, transform,
                                  angular_report=report, **(ray_options or {}))
        detail = value['surface_confirmation']
        summary = result['surface_confirmation']
        summary['angular_rejected_directions'] += 1
        summary['confirmed_rejected_directions'] += int(value['rejected'])
        summary['unconfirmed_angular_directions'] += int(not value['rejected'])
        summary['angular_candidate_points'] += detail['candidate_point_count']
        summary['confirmed_contradictions'] += detail['confirmed_contradictions']
        summary['unconfirmed_conflicts_unknown'] += detail['unconfirmed_conflicts_unknown']
        if len(summary['examples']) < summary['example_limit']:
            summary['examples'].append({key: detail[key] for key in (
                'original_supported', 'original_contradictions', 'confirmed_contradictions',
                'unconfirmed_conflicts_unknown', 'categories', 'point_evidence_sha256')})
        return value
    bounds = None
    certificate_hash = hashlib.sha256()
    if type(short_circuit_nonrejected) is not bool:
        raise ValueError('short_circuit_nonrejected must be boolean')
    accelerated = bounds_getter is not None or short_circuit_nonrejected or short_circuit_angular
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
    if short_circuit_angular:
        result['unknown_counts_scope'] = 'explicit_final_reports_and_unconfirmed_angular_exclusions'
        result['coverage_unevaluated_directions_scope'] = 'direction_not_measured_or_required_surface_confirmation_not_completed'
    if bounds_getter is not None:
        # Eager summaries force every station's evidence to be loaded and
        # verified, even if every one of its pairs is mathematically bounded.
        bounds = {index: _world_bound(bounds_getter(index), poses[index]) for index in indices}
        result['station_bounds'] = {str(index): bounds[index]['summary'] if bounds[index] is not None else None
                                   for index in indices}
    usable = []
    with _ordered_forward_pairs(indices, poses, bounds, ray_getter, source_points_getter,
                                evidence_type_getter, dict(ray_options or {}), forward_workers) as ordered_pairs:
        for target, source, prepared_forward, prepared_target in ordered_pairs:
            progress()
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
            target_rays = prepared_target if prepared_target is not None else ray_getter(target)
            source_rays = None
            if source_points_getter is not None:
                from ray_consistency import RayEvidence
                from visibility_evidence import TemporalRayEvidence
                source_is_original = evidence_type_getter(source) in (RayEvidence, TemporalRayEvidence)
                separate_source = _original_ray_implementation(target_rays) and source_is_original
            else:
                separate_source = False
            if separate_source:
                source_points = source_points_getter(source)
            else:
                source_rays = ray_getter(source)
                source_points = source_rays.points
            transform = np.linalg.inv(poses[target]) @ poses[source]
            forward = (prepared_forward if prepared_forward is not None else
                       target_rays.check(source_points, transform, **(ray_options or {})))
            inverse = np.linalg.inv(transform)
            reverse_angular = None
            if direction_checker is not None and forward.get('rejected', False):
                if source_rays is None: source_rays = ray_getter(source)
                if (short_circuit_angular and _original_ray_implementation(target_rays)
                        and _original_ray_implementation(source_rays)):
                    reverse_points = source_points_getter(target) if separate_source else target_rays.points
                    reverse_angular = source_rays.check(reverse_points, inverse, **(ray_options or {}))
                    result['angular_prechecked_reverse_directions'] += 1
                    if not reverse_angular.get('rejected', False):
                        # confirm() only evaluates directions already rejected
                        # by the original angular gate. Thus the reverse final
                        # direction cannot reject and this pair cannot veto.
                        # The forward surface verdict remains UNEVALUATED.
                        certificate = {'target': target, 'source': source,
                            'forward_angular_rejected': True,
                            'reverse_angular_rejected': False,
                            'reverse_angular_status': reverse_angular.get('status'),
                            'reverse_supported': reverse_angular.get('supported'),
                            'reverse_contradictions': reverse_angular.get('contradictions'),
                            'surface_confirmation': 'not_evaluated',
                            'geometric_accuracy_certified': False}
                        result['angular_oneway_excluded_pairs'] += 1
                        result['surface_confirmation_skipped_directions'] += 1
                        result['checked_directions'] += 2
                        result['coverage_unevaluated_pairs'] += 1
                        result['coverage_unevaluated_directions'] += 1
                        result['unknown_pairs'] += 1
                        result['unknown_directions'] += 1 + int(reverse_angular.get('status') == 'unknown')
                        angular_certificate_hash.update((json.dumps(certificate, sort_keys=True, allow_nan=False)+'\n').encode())
                        if len(result['angular_oneway_excluded_examples']) < result['angular_oneway_example_limit']:
                            result['angular_oneway_excluded_examples'].append(certificate)
                        del target_rays, source_rays
                        continue
                forward = confirm(forward, target_rays, source_rays, transform)
            source_is_original = separate_source or _original_ray_implementation(source_rays)
            if (short_circuit_nonrejected and not forward.get('rejected', False) and
                    _original_ray_implementation(target_rays) and source_is_original):
                # All original implementations validate SE(3)/options through this
                # same unchanged empty RayEvidence check; no source raw IO is needed.
                transform_validator.check(empty, inverse, **(ray_options or {}))
                del target_rays, source_rays
                result['validation_only_direction_checks'] += 1
                result['checked_directions'] += 1 + int(reverse_angular is not None)
                result['oneway_excluded_pairs'] += 1
                result['coverage_unevaluated_pairs'] += 1
                result['coverage_unevaluated_directions'] += 1
                status = forward.get('status')
                counts = result['oneway_excluded_forward_status_counts']
                counts[status] = counts.get(status, 0) + 1
                unknown = int(status == 'unknown')
                reverse_unconfirmed = int(reverse_angular is not None)
                result['unknown_pairs'] += int(unknown > 0 or reverse_unconfirmed > 0)
                result['unknown_directions'] += unknown + reverse_unconfirmed
                if len(result['oneway_pair_examples']) < result['oneway_example_limit']:
                    result['oneway_pair_examples'].append({'target': target, 'source': source,
                        'measured_forward_status': status, 'reverse_measurement': (
                        'angular_only_surface_not_evaluated' if reverse_angular is not None else 'not_evaluated'),
                        'reverse_transform_validated': True})
                continue
            if source_rays is None: source_rays = ray_getter(source)
            reverse_points = source_points_getter(target) if separate_source else target_rays.points
            reverse = (reverse_angular if reverse_angular is not None else
                       source_rays.check(reverse_points, inverse, **(ray_options or {})))
            reverse = confirm(reverse, source_rays, target_rays, inverse)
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
                    if short_circuit_angular:
                        result['angular_oneway_certificates_sha256'] = angular_certificate_hash.hexdigest()
                    progress(force=True)
                    return result
            usable.append((nodes, physical, (target, source)))
    if accelerated:
        result.update(all_pairs_checked=result['checked_pairs'] == total_pairs,
                      all_pairs_assessed=result['assessed_pairs'] == total_pairs,
                      bounded_certificates_sha256=certificate_hash.hexdigest())
    if short_circuit_angular:
        result['angular_oneway_certificates_sha256'] = angular_certificate_hash.hexdigest()
    progress(force=True)
    return result
