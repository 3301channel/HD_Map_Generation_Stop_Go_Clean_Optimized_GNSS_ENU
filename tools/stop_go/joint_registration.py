"""Collect geometric alternatives before any pose propagation or graph selection."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from validation_backend import ValidationBackendError
import copy
import hashlib
from itertools import combinations
import json
import multiprocessing
from pathlib import Path

import numpy as np


_WORKER_REG = None
_WORKER_CACHE = None
_WORKER_ARGS = None


def pair_random_seed(base_seed, target_label, source_label):
    """Stable across processes, scheduling, cache hits and Python hash seeds."""
    encoded = json.dumps([int(base_seed), str(target_label), str(source_label)],
                         ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big') % 2147483647


def _failure_metrics(task, error):
    return {'accepted': False, 'rejection_reasons': [str(error)],
            'fitness': 0., 'rmse': None, 'reverse_fitness': 0., 'reverse_rmse': None,
            'reciprocal_translation': None, 'reciprocal_rotation_deg': None,
            'information_ratio': None, 'descriptor_similarity': task['similarity'],
            'hypothesis': 'exception', 'exception_type': type(error).__name__,
            'pair_random_seed': task['seed']}


def _evaluate_pair(reg, cache, args, task, *, prepared_candidates=None):
    try:
        # Reset immediately before every pair; neither forked RNG state nor a
        # previous pair's number of hypotheses may change this pair's seed.
        if hasattr(reg, 'o3d'):
            reg.o3d.utility.random.seed(task['seed'])
        pair_args = args
        if 'height_yaw_candidates' in task:
            pair_args = copy.copy(args)
            pair_args.height_yaw_candidates = task['height_yaw_candidates']
        proposal_options = {}
        if hasattr(reg, 'prepare_pair_candidates') and (
                prepared_candidates is not None or int(getattr(args, 'coarse_workers', 0)) > 0):
            proposal_options['pair_seed'] = task['seed']
        if prepared_candidates is not None:
            proposal_options['prepared_candidates'] = prepared_candidates
        metrics = reg.register_pair(cache, Path(task['target']), Path(task['source']), pair_args,
                                    include_global=True,
                                    descriptor_similarity_value=task['similarity'],
                                    motion_prior=task['motion_prior'], **proposal_options)
        metrics['pair_random_seed'] = task['seed']
        return metrics
    except ValidationBackendError:
        raise
    except Exception as error:
        if isinstance(error, getattr(reg, 'PreparedCandidateError', ())):
            raise
        # A failed pair remains an observed failed attempt; process-level
        # failures are similarly recorded by the parent below.
        return _failure_metrics(task, error)


def _initialize_registration_worker(args, cache_size):
    global _WORKER_REG, _WORKER_CACHE, _WORKER_ARGS
    import register_stations as reg
    _WORKER_REG, _WORKER_ARGS = reg, args
    _WORKER_CACHE = reg.CloudCache(args.coarse_voxel, args.fine_voxel, cache_size)
    if hasattr(_WORKER_CACHE, 'configure_validation'):
        _WORKER_CACHE.configure_validation(args)
    bindings = getattr(args, '_station_manifest_sha256', {})
    def verify():
        for path, expected in bindings.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError('worker station manifest differs from parent snapshot')
    verify()
    if getattr(args, 'session', None):
        nodes, _, _ = reg.load_nodes([(name, Path(path)) for name, path in args.session])
        verify()
        _WORKER_CACHE.configure_visibility(nodes, getattr(args, 'visibility_source', 'auto'))
    elif getattr(args, 'visibility_source', 'auto') == 'raw-frames':
        raise ValueError('raw visibility worker requires a station manifest')


def _registration_worker(task):
    return _evaluate_pair(_WORKER_REG, _WORKER_CACHE, _WORKER_ARGS, task)


def collect_pair_metrics(reg, cache, args, tasks):
    """Yield every result in schedule order, with bounded per-process caches.

    Spawn avoids inheriting Open3D/OpenMP state from the parent. A worker cache
    persists across tasks, while the configured cache budget is divided among
    workers (at least two clouds per worker). Pool shutdown joins all workers.
    """
    workers = int(getattr(args, 'registration_workers', 1))
    if workers < 1:
        raise ValueError('registration_workers must be positive')
    if getattr(args, 'backend', 'cpu') == 'gpu' and workers != 1:
        raise ValueError('cuda-f64 validation requires registration_workers=1')
    coarse_workers = int(getattr(args, 'coarse_workers', 0))
    if coarse_workers < 0:
        raise ValueError('coarse_workers must be nonnegative')
    if coarse_workers:
        if getattr(args, 'backend', 'cpu') != 'gpu' or workers != 1:
            raise ValueError('coarse pipeline requires GPU backend and one registration worker')
        from contextlib import closing
        from coarse_pipeline import iter_prepared_candidates
        with closing(iter_prepared_candidates(args, tasks, workers=coarse_workers)) as prepared:
            for task, payload in prepared:
                yield _evaluate_pair(reg, cache, args, task, prepared_candidates=payload)
        return
    if workers == 1:
        for task in tasks:
            yield _evaluate_pair(reg, cache, args, task)
        return
    per_worker_cache = max(2, int(getattr(args, 'cache_size', 12)) // workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_initialize_registration_worker,
                             initargs=(args, per_worker_cache)) as executor:
        futures = []
        for task in tasks:
            try:
                futures.append(executor.submit(_registration_worker, task))
            except Exception as error:
                # An initializer may fail while tasks are still being queued.
                # Keep already-submitted futures observable and record every
                # later unsubmitted pair as a failed attempt as well.
                futures.append(error)
        for task, future in zip(tasks, futures):
            if isinstance(future, Exception):
                yield _failure_metrics(task, future)
                continue
            try:
                yield future.result()
            except Exception as error:
                yield _failure_metrics(task, error)


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def pair_schedule(nodes, by_session, by_physical, descriptors, similarity, args):
    """Bound pair retrieval without treating capture segments as new sessions.

    A masked forward-FoV descriptor can miss an opposite-heading overlap. For
    small sessions, test every cross-session pair. Larger sessions combine
    descriptor retrieval with distributed anchor views, without inventing a
    relation between station indices in different laps. Segment boundaries only
    change proposals; every proposed pair still needs the original geometry gates.
    """
    from retrieval_similarity import DirectedSimilarityCache

    # Each ordered score retains the original reduction order. In particular,
    # the reverse lookup must not reuse a forward score, even for matching FoVs.
    scores = DirectedSimilarityCache(descriptors, similarity)
    pairs = {}

    def add(a, b, kind):
        if a.index == b.index:
            return
        target, source = sorted((a, b), key=lambda node: node.index)
        key = target.index, source.index
        if key not in pairs:
            score = scores(key[0], key[1])
            pairs[key] = (target, source, kind, score)

    def segment(node):
        return getattr(node, 'capture_segment_id', None)

    def segment_groups(values):
        groups = {}
        for node in values:
            groups.setdefault(segment(node), []).append(node)
        return list(groups.values())

    def anchors(values):
        positions = np.unique(np.linspace(0, len(values) - 1,
                              min(len(values), args.bootstrap_top_k)).round().astype(int))
        return [values[i] for i in positions]

    for values in by_session.values():
        groups = segment_groups(values)
        for group in groups:
            for span in range(1, args.local_neighbor_span + 1):
                for a, b in zip(group, group[span:]):
                    add(a, b, 'sequential' if span == 1 else 'local_redundancy')
        for a, b in zip(values, values[1:]):
            if segment(a) != segment(b):
                # A suspected break is still searchable, never a sequential or
                # required edge, and carries no motion or pose assumption.
                add(a, b, 'boundary_probe')
        if args.closed and len(values) > 3 and segment(values[0]) == segment(values[-1]):
            add(values[0], values[-1], 'loop_closure')
        for source in values:
            candidates = [target for target in values if target.index < source.index and
                          segment(target) == segment(source) and
                          abs(target.order_index - source.order_index) >= args.minimum_loop_separation]
            candidates.sort(key=lambda target: scores(target.index, source.index), reverse=True)
            for target in candidates[:args.descriptor_top_k]:
                if scores(target.index, source.index) >= args.descriptor_minimum_similarity:
                    add(target, source, 'descriptor_loop')
        if len(groups) > 1:
            # Every station queries other segments, so short supplemental runs
            # have coverage in both index directions. Order proximity is not a
            # reason to suppress a cross-segment geometric proposal.
            for source in values:
                ranked = sorted((target for target in values if segment(target) != segment(source)),
                                key=lambda target: scores(target.index, source.index), reverse=True)
                for target in ranked[:args.bootstrap_top_k]:
                    add(target, source, 'cross_segment_descriptor')
            group_anchors = [anchors(group) for group in groups]
            for position, source_anchors in enumerate(group_anchors):
                # Sample at most K targets from anchors distributed within each
                # other segment. Do not enumerate all segment pairs: many
                # singleton segments must not turn this into an exhaustive N².
                target_anchors = anchors([node for i, group in enumerate(group_anchors)
                                          if i != position for node in group])
                for source in source_anchors:
                    for target in target_anchors:
                        add(target, source, 'cross_segment_distributed')
    for values in by_physical.values():
        for a, b in combinations(values, 2):
            add(a, b, 'cross_session_anchor')
    for left, right in combinations(by_session.values(), 2):
        if len(left) * len(right) <= args.joint_exhaustive_cross_pairs:
            for a in left:
                for b in right:
                    add(a, b, 'cross_session_global')
            continue
        # Both directions avoid a short session receiving all candidates at one
        # endpoint. The bounded anchor grid does not use a guessed vehicle pose.
        for targets, sources in ((left, right), (right, left)):
            for source in sources:
                ranked = sorted(targets, key=lambda target: scores(
                    target.index, source.index), reverse=True)
                for target in ranked[:args.bootstrap_top_k]:
                    add(target, source, 'cross_session_descriptor')
        for a in anchors(left):
            for b in anchors(right):
                add(a, b, 'cross_session_distributed')
        # Whole-session anchors can miss a short supplemental segment. Retain
        # the old proposals, then give every segment its own distributed views.
        for sources, targets in ((left, right), (right, left)):
            if len(segment_groups(sources)) > 1:
                for group in segment_groups(sources):
                    for source in anchors(group):
                        for target in anchors(targets):
                            add(target, source, 'cross_session_distributed')
    stats = scores.stats()
    print(f'joint retrieval similarity: {stats["evaluations"]} directed evaluations; '
          f'{stats["hits"]} reused; cache={stats["storage_bytes"] / (1024 * 1024):.1f} MiB',
          flush=True)
    return list(pairs.values())


def make_ray_pose_validator(nodes, cache, args):
    """Final raw visibility evidence; cached pair gates are unchanged."""
    from final_ray_model_validation import validate_pose_rays, summarize_ray_bounds
    from final_surface_visibility import final_direction_check
    physical_ids = {node.index: node.physical_station_id for node in nodes}
    clouds = {node.index: node.cloud for node in nodes}
    options = dict(maximum_fraction=getattr(args, 'maximum_ray_contradiction', .05),
                   minimum_support=getattr(args, 'minimum_ray_support', 200),
                   minimum_contradictions=getattr(args, 'minimum_ray_contradictions', 20))
    validation_count = 0
    bound_summaries, source_points, evidence_types = {}, {}, {}
    raw_mode = (getattr(args, 'visibility_source', 'auto') == 'raw-frames' or
                bool(nodes) and all(getattr(node, 'visibility_required', False) for node in nodes))

    def bounds(index):
        if index not in bound_summaries:
            evidence = cache.rays(clouds[index])
            bound_summaries[index] = summarize_ray_bounds(evidence)
            evidence_types[index] = type(evidence)
            # Keep the FULL geometry, never pre-sample with a potentially
            # different target limit. This does not retain five raw frames/trees.
            source_points[index] = np.asarray(evidence.points).view()
            source_points[index].flags.writeable = False
            if len(bound_summaries) % 64 == 0 or len(bound_summaries) == len(nodes):
                print(f'joint ray bounds: verified {len(bound_summaries)}/{len(nodes)} stations', flush=True)
        return bound_summaries[index]

    def progress(result):
        print(f'joint ray progress: {result.get("assessed_pairs", 0)}/{result["total_pairs"]}; '
              f'explicit={result["checked_pairs"]}; bounded={result.get("bounded_pairs", 0)}; '
              f'oneway={result.get("oneway_excluded_pairs", 0)}; '
              f'angular_excluded={result.get("angular_oneway_excluded_pairs", 0)}; '
              f'confirmed_directions={result.get("surface_confirmation", {}).get("confirmed_rejected_directions", 0)}', flush=True)

    def validate(poses):
        nonlocal validation_count
        validation_count += 1
        poses = poses if isinstance(poses, dict) else dict(enumerate(poses))
        output = getattr(args, 'output_dir', None)
        if output is not None:
            folder = Path(output)
            folder.mkdir(parents=True, exist_ok=True)
            # Diagnostic only: do not write the accepted station_poses.csv.
            np.savez(folder / f'diagnostic_checked_pose_model_{validation_count:03d}.npz',
                     node_ids=np.asarray(sorted(poses)), poses=np.asarray([poses[k] for k in sorted(poses)]))
        forward_workers = 1 if getattr(args, 'backend', 'cpu') == 'gpu' else 12
        print(f'joint ray validation {validation_count}: checking optimized pose model; forward_workers={forward_workers}', flush=True)
        result = validate_pose_rays(poses, lambda index: cache.rays(clouds[index]),
                                    physical_ids, ray_options=options, bounds_getter=bounds,
                                    source_points_getter=source_points.__getitem__,
                                    evidence_type_getter=evidence_types.__getitem__,
                                    direction_checker=final_direction_check if raw_mode else None,
                                    short_circuit_nonrejected=True, progress_callback=progress, forward_workers=forward_workers,
                                    short_circuit_angular=True)
        print(f'joint ray validation {validation_count}: {result.get("status")}; '
              f'accepted={result.get("accepted")}; '
              f'explicit_pairs={result.get("checked_pairs")}; '
              f'bounded_pairs={result.get("bounded_pairs", 0)}; '
              f'oneway_pairs={result.get("oneway_excluded_pairs", 0)}', flush=True)
        return result
    return validate


def make_model_refiner(reg, nodes, args, cache=None):
    """Use the unchanged graph optimizer separately for every initial pose mode."""
    refinement_count = 0
    def refine(poses, records):
        nonlocal refinement_count
        refinement_count += 1
        edges = [reg.edge_from_metrics(nodes[record['target']], nodes[record['source']],
                                       record['kind'] + '_joint_model_refinement', True,
                                       record['metrics']) for record in records]
        topology = {}
        try:
            reg.enforce_graph_quality(nodes, edges, args, topology)
        except RuntimeError as error:
            print(f'joint model refinement {refinement_count}: graph rejected; {error}', flush=True)
            return {'accepted': False, 'geometric_rejection': True,
                    'status': 'model_graph_quality_rejected', 'error': str(error),
                    'graph_diagnostics': topology.get('graph_diagnostics')}
        optimized, result = reg.optimize([poses[index] for index in range(len(nodes))], edges, args)
        numerical = reg.optimizer_record(result)
        if not result.success or not all(np.isfinite(pose).all() for pose in optimized):
            print(f'joint model refinement {refinement_count}: optimizer rejected; '
                  f'nfev={numerical["function_evaluations"]}', flush=True)
            return {'accepted': False, 'geometric_rejection': False,
                    'status': 'optimizer_failed', 'optimizer': numerical}
        # The selector independently verifies every original selected edge's
        # post-optimization residual. No edge is removed to rescue a mode.
        residuals = [reg.inverse(edge.transform) @ reg.inverse(optimized[edge.target]) @
                     optimized[edge.source] for edge in edges]
        maximum_translation = max((float(np.linalg.norm(value[:3, 3])) for value in residuals), default=0.)
        maximum_rotation = max((reg.rotation_angle_deg(value) for value in residuals), default=0.)
        status = ('optimized' if maximum_translation <= args.maximum_post_translation and
                  maximum_rotation <= args.maximum_post_rotation else 'post residual rejected')
        print(f'joint model refinement {refinement_count}: {status}; '
              f'nfev={numerical["function_evaluations"]}; '
              f'max residual={maximum_translation:.6f}m/{maximum_rotation:.6f}deg', flush=True)
        return {'accepted': True, 'poses': dict(enumerate(optimized)),
                'optimizer': numerical, 'graph_diagnostics': topology.get('graph_diagnostics'),
                'measurements': len(edges), 'measurements_pruned': False}
    return refine


def make_surface_adjuster(reg, nodes, args, cache):
    """Refine only a mode already unique under the original full-pose edges.

    The selector never uses this callback for mode merging, support votes, graph
    connectivity or ambiguity resolution. It must still validate the returned
    poses against all original measurements and fresh raw-frame visibility.
    """
    adjustment_count = 0
    def adjust(poses, records):
        nonlocal adjustment_count
        adjustment_count += 1
        optimized = [poses[index].copy() for index in range(len(nodes))]
        edges = [reg.edge_from_metrics(nodes[record['target']], nodes[record['source']],
                                       record['kind'] + '_surface_refinement', True,
                                       record['metrics']) for record in records]
        structure_audit = {'enabled': bool(getattr(args, 'stable_structure_constraints', False)),
                           'applied': False}
        if structure_audit['enabled']:
            if cache is None:
                raise ValueError('raw visibility cache required for stable structure refinement')
            from stable_structure_constraints import collect_constraints, validate_constraints
            factors, proposal = collect_constraints(nodes, optimized, cache, args)
            structure_audit['proposal'] = proposal
            if factors:
                before = [pose.copy() for pose in optimized]
                revised, surface_result = reg.optimize(before, edges, args, surface_constraints=factors)
                structure_audit['optimizer'] = reg.optimizer_record(surface_result)
                if not surface_result.success or not all(np.isfinite(pose).all() for pose in revised):
                    return {'accepted': False, 'geometric_rejection': False,
                            'status': 'surface_optimizer_failed', 'surface_refinement': _json_safe(structure_audit)}
                checked = validate_constraints(factors, before, revised, args)
                structure_audit['conditional_validation'] = checked
                original_errors = [reg.inverse(edge.transform) @ reg.inverse(revised[edge.target]) @
                                   revised[edge.source] for edge in edges]
                original_pass = all(np.linalg.norm(error[:3, 3]) <= args.maximum_post_translation and
                                    reg.rotation_angle_deg(error) <= args.maximum_post_rotation
                                    for error in original_errors)
                structure_audit['all_original_measurements_retained_and_passed'] = original_pass
                if checked['passed'] and original_pass:
                    optimized, result = revised, surface_result
                    numerical = reg.optimizer_record(result)
                    structure_audit['applied'] = True
                    adjust.constraint_sets.append({'poses': [pose.copy() for pose in optimized],
                                                   'reference': before, 'factors': factors,
                                                   'audit': structure_audit})
                else:
                    structure_audit['status'] = 'additional_constraints_not_validated_original_mode_retained'
                if getattr(args, 'output_dir', None) is not None:
                    artifact = Path(args.output_dir) / f'surface_model_{adjustment_count}.json'
                    artifact.write_text(json.dumps(_json_safe({
                        'schema_version': 1, 'not_full_pose_edges': True,
                        'labels': {node.index: node.session + '/' + node.station_id for node in nodes},
                        'visibility_evidence': cache.visibility_records,
                        'reference_poses': before, 'proposed_poses': revised,
                        'accepted_poses': optimized, 'poses_are_diagnostic_not_map_export': True,
                        'constraints': factors, 'audit': structure_audit}), indent=2, allow_nan=False) + '\n')
                    structure_audit['artifact'] = str(artifact)
                    structure_audit['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
            print(f'joint surface refinement {adjustment_count}: {len(factors)} directional factors; '
                  f'applied={structure_audit["applied"]}', flush=True)
        return {'accepted': True, 'poses': dict(enumerate(optimized)),
                'surface_refinement': _json_safe(structure_audit),
                'measurements': len(edges), 'measurements_pruned': False}
    adjust.constraint_sets = []
    return adjust


def recovery_pair_results(reg, nodes, cache, motion_priors, labels, args, state):
    """Reuse bound old evidence and evaluate only the explicitly requested pairs."""
    from candidate_recovery import load_recovery, merge_retry
    rows, plans, provenance = load_recovery(args, nodes, labels)
    state['joint_selection']['recovery'] = provenance
    if 'append' in provenance:
        return append_session_pair_results(reg, nodes, cache, motion_priors, labels, args, state, rows, provenance)
    state['joint_selection'].update(
        cached_pairs=len(rows), additional_searches=len(plans),
        scheduled_pairs=len(rows) + sum(item['action'] == 'add' for item in plans))
    positions = {(row['target'], row['source']): index for index, row in enumerate(rows)}
    tasks = []
    for plan in plans:
        target, source = nodes[plan['target']], nodes[plan['source']]
        similarity = reg.descriptor_similarity(cache.descriptor(target.cloud), cache.descriptor(source.cloud))
        tasks.append({'target': str(target.cloud), 'source': str(source.cloud), 'similarity': similarity,
                      'motion_prior': motion_priors.get((labels[target.index], labels[source.index])),
                      'seed': pair_random_seed(getattr(args, 'random_seed', 0),
                                               labels[target.index], labels[source.index]),
                      'height_yaw_candidates': plan['height_yaw_candidates']})
    for position, (plan, metrics) in enumerate(zip(plans, collect_pair_metrics(reg, cache, args, tasks))):
        key = plan['target'], plan['source']
        if key in positions:
            row = rows[positions[key]]
            row['metrics'] = merge_retry(reg, row['metrics'], metrics, args, plan)
        else:
            rows.append({'target': key[0], 'source': key[1], 'kind': 'recovery_explicit',
                         'target_label': labels[key[0]], 'source_label': labels[key[1]],
                         'metrics': dict(metrics, recovery_search=plan)})
        print(f'recovery search {position + 1}/{len(plans)}: '
              f'{labels[key[0]]} <- {labels[key[1]]}: height_yaw_candidates='
              f'{plan["height_yaw_candidates"]}', flush=True)
    return rows


def append_session_pair_results(reg, nodes, cache, motion_priors, labels, args, state, rows, provenance):
    """Keep every cached row; search only unchanged-schedule new-session pairs."""
    from candidate_recovery import verify_append_inputs
    append = provenance['append']
    added = set(append['labels'])
    sessions, physical = {}, {}
    for node in nodes:
        sessions.setdefault(node.session, []).append(node)
        physical.setdefault(node.physical_station_id, []).append(node)
    descriptors = {node.index: cache.descriptor(node.cloud) for node in nodes}
    full_schedule = pair_schedule(nodes, sessions, physical, descriptors, reg.descriptor_similarity, args)
    schedule = [row for row in full_schedule if labels[row[0].index] in added or labels[row[1].index] in added]
    tasks = [{'target': str(target.cloud), 'source': str(source.cloud), 'similarity': similarity,
              'motion_prior': motion_priors.get((labels[target.index], labels[source.index])),
              'seed': pair_random_seed(getattr(args, 'random_seed', 0), labels[target.index], labels[source.index])}
             for target, source, _, similarity in schedule]
    append.update(new_scheduled_pairs=len(schedule),
                  omitted_old_only_schedule_pairs=len(full_schedule)-len(schedule),
                  new_task_plan=[{'target_label': labels[target.index], 'source_label': labels[source.index],
                                  'kind': kind, **task}
                                 for (target, source, kind, _), task in zip(schedule, tasks)])
    state['joint_selection'].update(cached_pairs=len(rows), additional_searches=len(tasks),
                                    scheduled_pairs=len(rows)+len(tasks))
    change = append['graph_only_changes']['stable_structure_constraints']
    state['stable_structure_constraints'] = {'enabled': False, 'applied': False,
        'validation': 'not_run', 'reason': change['reason'], 'explicit_graph_only_change': change}
    print(f'append recovery: retained {len(rows)} cached pairs; scheduling {len(tasks)} new-session pairs; '
          f'stable_structure_constraints True -> False; structure validation not_run; '
          f'reason: {change["reason"]}', flush=True)
    # Preserve the original final raw-input verifier, adding the full parent
    # and append lineage (including excluded original stations) at every later
    # cache.verify_visibility call before any accepted pose export.
    original_verify = cache.verify_visibility
    def verify():
        original_verify()
        verify_append_inputs(provenance)
    cache.verify_visibility = verify
    state['_visibility_verifier'] = verify
    verify_append_inputs(provenance)
    for index, ((target, source, kind, _), metrics) in enumerate(zip(
            schedule, collect_pair_metrics(reg, cache, args, tasks), strict=True), 1):
        rows.append({'target': target.index, 'source': source.index, 'kind': kind,
                     'target_label': labels[target.index], 'source_label': labels[source.index], 'metrics': metrics})
        print(f'append candidates {index}/{len(tasks)}: {labels[target.index]} <- {labels[source.index]}', flush=True)
    if len(rows) != state['joint_selection']['scheduled_pairs']:
        raise ValueError('append candidate collector returned an incomplete result sequence')
    verify()
    return rows


def candidate_components(nodes, records, labels):
    """Describe disconnected evidence without assigning poses or discarding nodes."""
    adjacency = {node.index: set() for node in nodes}
    pairs = {tuple(sorted((record['target'], record['source']))) for record in records}
    for target, source in pairs:
        adjacency[target].add(source)
        adjacency[source].add(target)
    unseen, components = set(adjacency), []
    while unseen:
        seed = min(unseen)
        members, pending = {seed}, [seed]
        while pending:
            for neighbour in adjacency[pending.pop()] - members:
                members.add(neighbour)
                pending.append(neighbour)
        unseen -= members
        components.append({'size': len(members), 'nodes': sorted(members),
                           'stations': [labels[index] for index in sorted(members)],
                           'candidate_pairs': sum(a in members and b in members for a, b in pairs)})
    return components


def collect_and_select(reg, nodes, by_session, by_physical, cache, motion_priors,
                       labels, args, state):
    """Adapter keeps original candidate metrics/information in their own frame."""
    from joint_hypotheses import solve_joint

    records = []
    state['joint_selection'] = {'status': 'collecting',
                                'registration_workers': int(getattr(args, 'registration_workers', 1)),
                                'coarse_workers': int(getattr(args, 'coarse_workers', 0)),
                                'candidate_seed_scheme': ('pair-method-reset-v1'
                                    if int(getattr(args, 'coarse_workers', 0)) > 0 else 'caller-rng-legacy'),
                                'pair_seed_scheme': 'sha256(base_seed,target_label,source_label) modulo 2147483647'}
    if getattr(args, 'graph_upgrade_candidate_cache', None):
        from graph_upgrade_candidate_cache import load_graph_upgrade_pairs
        collected = load_graph_upgrade_pairs(reg, nodes, labels, args, state, cache)
    elif getattr(args, 'incremental_candidate_cache', None):
        from incremental_candidate_cache import collect_incremental_pairs
        collected = collect_incremental_pairs(reg, nodes, by_session, by_physical, cache,
            motion_priors, labels, args, state, collect_pair_metrics)
    elif getattr(args, 'migrated_candidate_cache', None):
        from candidate_cache_migration import load_migrated_pairs
        collected = load_migrated_pairs(reg, nodes, labels, args, state, cache)
    elif getattr(args, 'resume_candidates', None):
        collected = recovery_pair_results(reg, nodes, cache, motion_priors, labels, args, state)
    else:
        descriptors = {}
        print(f'registration descriptors: stations=0/{len(nodes)}', flush=True)
        for position, node in enumerate(nodes, 1):
            descriptors[node.index] = cache.descriptor(node.cloud)
            if position % 32 == 0 or position == len(nodes):
                print(f'registration descriptors: stations={position}/{len(nodes)}', flush=True)
        print('registration retrieval: scheduling geometric candidates', flush=True)
        schedule = pair_schedule(nodes, by_session, by_physical, descriptors,
                                 reg.descriptor_similarity, args)
        state['joint_selection']['scheduled_pairs'] = len(schedule)
        tasks = [{'target': str(target.cloud), 'source': str(source.cloud), 'similarity': similarity,
                  'motion_prior': motion_priors.get((labels[target.index], labels[source.index])),
                  'seed': pair_random_seed(getattr(args, 'random_seed', 0),
                                           labels[target.index], labels[source.index])}
                 for target, source, _, similarity in schedule]
        from checkpoint_collection import collect_checkpointed
        collected = collect_checkpointed(reg, cache, args, nodes, schedule, tasks,
                                         labels, state, collect_pair_metrics)
    pair_results = []
    with closing(collected) if hasattr(collected, 'close') else nullcontext(collected):
        for position, row in enumerate(collected):
            target, source, kind, metrics = nodes[row['target']], nodes[row['source']], row['kind'], row['metrics']
            pair_results.append(row)
            candidates = metrics.get('_accepted_hypotheses', [])
            if not candidates and metrics.get('accepted') and not metrics.get('rejection_reasons'):
                candidates = [metrics]
            for candidate in candidates:
                records.append({'target': target.index, 'source': source.index,
                                'kind': kind, 'metrics': candidate})
            deferred = dict(metrics, accepted=False, selection_status='pending_joint_selection',
                            rejection_reasons=['not_selected_by_joint_graph'])
            state['attempts'].append(reg.attempt_record(target, source, kind, deferred))
            print(f'joint candidates {position + 1}/{state["joint_selection"]["scheduled_pairs"]}: '
                  f'{labels[target.index]} <- {labels[source.index]}: '
                  f'{len(candidates)} geometric alternatives', flush=True)
    if getattr(args, 'graph_upgrade_candidate_cache', None):
        from graph_upgrade_candidate_cache import check_cached_connectivity
        check_cached_connectivity(nodes, pair_results, args, state)
    elif getattr(args, 'auto_connectivity', False):
        from auto_connectivity_runtime import repair_connectivity, accepted_records
        state['joint_selection']['initial_scheduled_pairs'] = state['joint_selection']['scheduled_pairs']
        pair_results = repair_connectivity(reg, nodes, cache, motion_priors, labels, args,
                                           state, pair_results, collect_pair_metrics)
        state['joint_selection']['scheduled_pairs'] = len(pair_results)
        records = accepted_records(pair_results)
    state['joint_selection'].update(status='selecting', geometric_candidates=len(records))
    state['joint_selection']['candidate_components'] = candidate_components(nodes, records, labels)
    output_dir = getattr(args, 'output_dir', None)
    if output_dir is not None:
        audit_path = Path(output_dir) / 'joint_candidates.json'
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit = {'schema_version': 1, 'purpose': 'Development audit of geometry candidates before joint selection; not a map or validation certificate.',
                 'uses_ground_truth': False, 'pair_seed_scheme': state['joint_selection']['pair_seed_scheme'],
                 'random_seed': int(getattr(args, 'random_seed', 0)),
                 'registration_workers': int(getattr(args, 'registration_workers', 1)),
                 'labels': dict(labels), 'parameters': vars(args),
                 'pair_results': pair_results, 'records': records,
                 'candidate_components': state['joint_selection']['candidate_components']}
        if 'recovery' in state['joint_selection']:
            audit['recovery'] = state['joint_selection']['recovery']
        if 'cache_migration' in state['joint_selection']:
            audit['cache_migration'] = state['joint_selection']['cache_migration']
        if 'graph_upgrade_candidate_cache' in state['joint_selection']:
            audit['graph_upgrade_candidate_cache'] = state['joint_selection']['graph_upgrade_candidate_cache']
        if 'incremental_candidate_cache' in state['joint_selection']:
            audit['incremental_candidate_cache'] = state['joint_selection']['incremental_candidate_cache']
        if 'auto_connectivity' in state['joint_selection']:
            audit['auto_connectivity'] = state['joint_selection']['auto_connectivity']
        audit_path.write_text(json.dumps(_json_safe(audit), indent=2, allow_nan=False) + '\n')
        state['joint_selection']['candidate_audit'] = str(audit_path)
        state['joint_selection']['candidate_audit_sha256'] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    try:
        refiner = make_model_refiner(reg, nodes, args)
        adjuster = (make_surface_adjuster(reg, nodes, args, cache)
                    if getattr(args, 'stable_structure_constraints', False) else None)
        if getattr(args, 'ray_consistency', False):
            validator = make_ray_pose_validator(nodes, cache, args)
            state['_ray_pose_validator'] = validator
            poses, selected, diagnostic = solve_joint(nodes, records, args, pose_validator=validator,
                                                       model_refiner=refiner, pose_adjuster=adjuster)
        else:
            poses, selected, diagnostic = solve_joint(nodes, records, args, model_refiner=refiner, pose_adjuster=adjuster)
    except Exception as error:
        state['joint_selection'].update(status='rejected', error=str(error),
                                       diagnostics=getattr(error, 'diagnostics', None))
        raise
    state['joint_selection'].update(diagnostic)
    surface_audit = diagnostic.get('pose_adjustment', {}).get('result', {}).get('surface_refinement')
    if surface_audit is not None:
        state['stable_structure_constraints'] = surface_audit
    if poses is None:
        # Keep the solver's rejection status and all pairs pending. Never turn
        # an ambiguous/unverifiable graph into a successful collection report.
        state['pending'] = {key: {} for key in {(r['target'], r['source']) for r in records}}
        return None, []
    state['joint_selection']['status'] = 'selected'
    if getattr(args, 'stable_structure_constraints', False):
        selected_set = next((item for item in adjuster.constraint_sets
                             if all(np.allclose(a, b, atol=1e-8, rtol=0.)
                                    for a, b in zip(item['poses'], poses))), None)
        if selected_set is not None:
            state['_surface_constraints'] = selected_set['factors']
            state['_surface_reference_poses'] = selected_set['reference']
            state['stable_structure_constraints'] = _json_safe(selected_set['audit'])
        else:
            state['stable_structure_constraints'] = {'enabled': True, 'applied': False,
                'reason': 'selected_mode_has_no_validated_surface_factors'}
    selected_pairs = set()
    edges = []
    for record in selected:
        target, source = nodes[record['target']], nodes[record['source']]
        metrics = dict(record['metrics'], accepted=True, rejection_reasons=[],
                       selection_status='selected_by_joint_graph')
        kind = record['kind'] + '_joint_selected'
        edges.append(reg.edge_from_metrics(target, source, kind, True, metrics))
        state['attempts'].append(reg.attempt_record(target, source, kind, metrics))
        selected_pairs.add((target.index, source.index))
    state['pending'] = {key: {} for key in {(r['target'], r['source']) for r in records} - selected_pairs}
    return poses, edges
