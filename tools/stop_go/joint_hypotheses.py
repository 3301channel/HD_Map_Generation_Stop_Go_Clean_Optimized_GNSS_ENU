"""Bounded joint selection of geometrically accepted station hypotheses.

Capture order proposes trees, never distances or headings. A bounded beam of
geometrically distinct tree-exchange modes is retained; this is a hypothesis
search, not a certificate of exhaustive global uniqueness. Session alignment
requires several independent station pairs. The result is only an initialization and a selected measurement set:
normal pose-graph optimization and all final geometric gates still apply.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque

import numpy as np


def _value(item, name):
    return item[name] if isinstance(item, dict) else getattr(item, name)


def _inverse(transform):
    result = np.eye(4)
    result[:3, :3] = transform[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ transform[:3, 3]
    return result


def _error(left, right):
    delta = _inverse(left) @ right
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.) / 2., -1., 1.)
    return float(np.linalg.norm(delta[:3, 3])), math.degrees(math.acos(cosine))


def _close(left, right, translation, rotation):
    distance, angle = _error(left, right)
    return distance <= translation and angle <= rotation


def _matching(poses, pairs, translation, rotation):
    """One vote per physical station pair, regardless of proposal count."""
    selected = []
    residual = 0.
    inverses = {node: _inverse(pose) for node, pose in poses.items()}
    for pair, candidates in pairs.items():
        if pair[0] not in poses or pair[1] not in poses:
            continue
        prediction = inverses[pair[0]] @ poses[pair[1]]
        compatible = []
        for record in candidates:
            distance, angle = _error(record['_transform'], prediction)
            if distance <= translation and angle <= rotation:
                compatible.append((distance / translation + angle / rotation, record))
        if compatible:
            cost, record = min(compatible, key=lambda item: (item[0], item[1]['_id']))
            selected.append(record)
            residual += cost
    return selected, residual


def _connected_without(records, target, source, excluded_pair):
    adjacency = defaultdict(set)
    for record in records:
        pair = record['_pair']
        if pair == excluded_pair:
            continue
        adjacency[pair[0]].add(pair[1]); adjacency[pair[1]].add(pair[0])
    reached, queue = {target}, deque([target])
    while queue:
        for neighbour in adjacency[queue.popleft()]:
            if neighbour == source:
                return True
            if neighbour not in reached:
                reached.add(neighbour); queue.append(neighbour)
    return False


def _prepare(records, ambiguity_translation, ambiguity_rotation):
    pairs = defaultdict(list)
    for index, original in enumerate(records):
        metrics = original['metrics']
        # Graph-level rejection may coexist with valid _accepted_hypotheses;
        # callers must pass those hypotheses individually, not that wrapper.
        if not metrics.get('accepted', True) or metrics.get('rejection_reasons', []):
            continue
        target, source = int(original['target']), int(original['source'])
        transform = np.asarray(metrics['transform'], dtype=float)
        if (target == source or transform.shape != (4, 4) or
                not np.isfinite(transform).all() or
                not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-7) or
                not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5) or
                np.linalg.det(transform[:3, :3]) < .99999):
            raise ValueError('joint hypotheses require finite rigid transforms and distinct station indices')
        pair = tuple(sorted((target, source)))
        canonical = transform if target == pair[0] else _inverse(transform)
        if any(_close(other['_transform'], canonical, ambiguity_translation,
                      ambiguity_rotation) for other in pairs[pair]):
            continue
        pairs[pair].append(dict(original, _id=index, _pair=pair, _transform=canonical))
    return dict(pairs)


def _candidate_components(indices, pairs):
    """Connected local initialization units; retain every node and its order."""
    allowed = set(indices)
    adjacency = {index: set() for index in indices}
    for a, b in pairs:
        if a in allowed and b in allowed:
            adjacency[a].add(b); adjacency[b].add(a)
    unseen, components = set(indices), []
    for seed in indices:
        if seed not in unseen:
            continue
        reached, pending = {seed}, [seed]
        unseen.remove(seed)
        while pending:
            neighbours = adjacency[pending.pop()] & unseen
            unseen.difference_update(neighbours)
            reached.update(neighbours); pending.extend(neighbours)
        components.append([index for index in indices if index in reached])
    return components


def _translation_bound_data(indices, pairs):
    """Arrays for a support upper bound; alternatives still count once per pair."""
    positions = {node: index for index, node in enumerate(indices)}
    targets, sources, measurements, groups = [], [], [], []
    for pair, records in pairs.items():
        if pair[0] not in positions or pair[1] not in positions:
            continue
        groups.append(len(targets))
        for record in records:
            targets.append(positions[pair[0]])
            sources.append(positions[pair[1]])
            measurements.append(_inverse(record['_transform']))
    return (list(indices), np.asarray(targets, dtype=int), np.asarray(sources, dtype=int),
            np.asarray(measurements), np.asarray(groups, dtype=int))


def _translation_support_upper_bound(poses, data, translation):
    """Never undercount possible matches: ignore rotation and uncertain borders.

    The scalar matcher and this batch perform two 4x4 products followed by a
    three-vector norm. 256 eps times their infinity-norm product, plus 1 nm,
    conservatively covers their rounding-order differences. Overflow or an
    uncertain boundary remains a possible match, never negative evidence.
    """
    indices, targets, sources, measurements, groups = data
    if not len(targets):
        return 0
    values = np.asarray([poses[index] for index in indices])
    inverses = np.asarray([_inverse(value) for value in values])
    norm = lambda value: np.max(np.sum(np.abs(value), axis=2), axis=1)
    with np.errstate(over='ignore', invalid='ignore'):
        predicted = inverses[targets] @ values[sources]
        delta = measurements @ predicted
        distance = np.linalg.norm(delta[:, :3, 3], axis=1)
        envelope = (256 * np.finfo(float).eps * norm(measurements) *
                    norm(inverses[targets]) * norm(values[sources]) + 1e-9)
        possible = ((distance - envelope <= translation) |
                    ~np.isfinite(distance) | ~np.isfinite(envelope))
    return int(np.count_nonzero(np.logical_or.reduceat(possible, groups)))


def _session_models(indices, pairs, budget, translation, rotation, support_bound=False):
    """Bounded tree-exchange proposals; triangle counts rank, never filter."""
    local_pairs = {pair: candidates for pair, candidates in pairs.items()
                   if pair[0] in indices and pair[1] in indices}
    if len(indices) == 1:
        return [{indices[0]: np.eye(4)}], {'status': 'proposed', 'hypotheses': 1,
                                         'evaluated_trees': 1, 'search_limited': False}
    support = {}
    def oriented(pair, target):
        return [record['_transform'] if pair[0] == target else _inverse(record['_transform'])
                for record in local_pairs.get(pair, [])]
    for pair, candidates in local_pairs.items():
        a, b = pair
        for record in candidates:
            witnesses = set()
            for middle in indices:
                if middle in pair:
                    continue
                left = oriented(tuple(sorted((a, middle))), a)
                right = oriented(tuple(sorted((middle, b))), middle)
                if any(_close(record['_transform'], first @ second, translation, rotation)
                       for first in left for second in right):
                    witnesses.add(middle)
            support[record['_id']] = len(witnesses)
    position = {index: order for order, index in enumerate(indices)}
    records = {record['_id']: record for candidates in local_pairs.values() for record in candidates}
    score = lambda pair: max(support[record['_id']] for record in local_pairs[pair])
    orderings = [sorted(local_pairs, key=lambda pair: (abs(position[pair[0]]-position[pair[1]]), pair)),
                 sorted(local_pairs, key=lambda pair: (-score(pair), len(local_pairs[pair]), pair)),
                 sorted(local_pairs, reverse=True)]
    seeds = set()
    for ordering in orderings:
        roots = {index: index for index in indices}
        def find(index):
            while roots[index] != index:
                roots[index] = roots[roots[index]]; index = roots[index]
            return index
        tree_pairs = []
        for pair in ordering:
            a, b = find(pair[0]), find(pair[1])
            if a != b:
                roots[a] = b; tree_pairs.append(pair)
        if len(tree_pairs) != len(indices)-1:
            return [], {'status': 'session_disconnected', 'nodes': indices}
        for reverse in [False, True]:
            tree = [sorted(local_pairs[pair], key=lambda record: (
                    support[record['_id']], float(record['metrics'].get('score', 0.)), -record['_id']),
                    reverse=not reverse)[0]['_id'] for pair in tree_pairs]
            seeds.add(tuple(sorted(tree)))
    visited, expanded, proposals = set(), set(), []
    limited = False
    fully_evaluated = bounded = 0
    limit_kind = None
    bound_data = _translation_bound_data(indices, local_pairs) if support_bound else None
    maximum_proposals = 32 * budget if support_bound else budget
    def evaluate(tree):
        nonlocal limited, fully_evaluated, bounded, limit_kind
        if tree in visited:
            return
        if len(visited) >= maximum_proposals:
            limited = True; limit_kind = 'total_tree_proposals'; return
        visited.add(tree)
        adjacency = defaultdict(list)
        for identifier in tree:
            record = records[identifier]; a, b = record['_pair']; transform = record['_transform']
            adjacency[a].append((b, transform, identifier))
            adjacency[b].append((a, _inverse(transform), identifier))
        poses = {indices[0]: np.eye(4)}; queue = deque([indices[0]])
        while queue:
            current = queue.popleft()
            for neighbour, relative, _ in adjacency[current]:
                if neighbour not in poses:
                    poses[neighbour] = poses[current] @ relative; queue.append(neighbour)
        if support_bound and len(proposals) >= min(32, budget):
            cutoff = sorted(len(item['matches']) for item in proposals)[-min(32, budget)]
            # Beam support can only increase. A strict upper bound below its
            # current last member can never enter/expand this bounded beam.
            # Equal support and all residual/tie comparisons still run fully.
            if _translation_support_upper_bound(poses, bound_data, translation) < cutoff:
                bounded += 1
                return
        if fully_evaluated >= budget:
            limited = True; limit_kind = 'full_tree_scores'; return
        fully_evaluated += 1
        matches, residual = _matching(poses, local_pairs, translation, rotation)
        fingerprint = tuple(sorted(record['_id'] for record in matches))
        existing = next((item for item in proposals if item['fingerprint'] == fingerprint and
                         _equivalent(item['poses'], poses, translation, rotation)), None)
        entry = dict(poses=poses, tree=tree, matches=matches, residual=residual,
                     fingerprint=fingerprint, adjacency=adjacency)
        if existing is None:
            proposals.append(entry)
        elif residual < existing['residual']:
            existing.update(entry)
    for tree in sorted(seeds):
        evaluate(tree)
    beam_width = min(32, budget)
    while not limited:
        ordered = sorted(proposals, key=lambda item: (-len(item['matches']), item['residual'], item['tree']))
        frontier = [item for item in ordered[:beam_width] if item['fingerprint'] not in expanded]
        if not frontier:
            break
        current = frontier[0]; expanded.add(current['fingerprint'])
        matching = {record['_id'] for record in current['matches']}
        for identifier, candidate in records.items():
            if identifier in matching:
                continue
            a, b = candidate['_pair']; queue = deque([(a, [])]); reached = {a}; path = None
            while queue:
                vertex, route = queue.popleft()
                if vertex == b:
                    path = route; break
                for neighbour, _, edge_id in current['adjacency'][vertex]:
                    if neighbour not in reached:
                        reached.add(neighbour); queue.append((neighbour, route+[edge_id]))
            for removed in path or []:
                tree = tuple(sorted((set(current['tree']) - {removed}) | {identifier}))
                evaluate(tree)
                if limited:
                    break
            if limited:
                break
    ordered = sorted(proposals, key=lambda item: (-len(item['matches']), item['residual'], item['tree']))
    retained = ordered[:beam_width]
    report = {'status': 'proposed', 'hypotheses': len(retained), 'evaluated_trees': len(visited),
              'discovered_pose_modes': len(proposals), 'beam_width': beam_width,
              'search_limited': limited, 'not_exhaustive_global_uniqueness_proof': True,
              'triangle_counts_rank_only': True,
              'beam_pruned_model_count': max(0, len(proposals)-len(retained)),
              'beam_limited': len(proposals) > len(retained)}
    if support_bound:
        report.update(evaluated_trees=fully_evaluated,
                      total_considered_trees=len(visited), bounded_trees=bounded,
                      unresolved_considered_trees=len(visited)-fully_evaluated-bounded,
                      maximum_full_tree_scores=budget,
                      maximum_total_tree_proposals=maximum_proposals,
                      limit_kind=limit_kind,
                      support_bound='independent pair translation upper bound; rotation ignored',
                      bounded_trees_cannot_enter_or_expand_current_beam=True)
    if limited:
        report['status'] = 'hypothesis_budget_exceeded'
        return [], report
    return [item['poses'] for item in retained], report


def _equivalent(left, right, translation, rotation):
    return left.keys() == right.keys() and all(
        _close(left[node], right[node], translation, rotation) for node in left)


def _alignment_options(base, addition, links, translation, rotation,
                       minimum_pairs, minimum_old, minimum_new, include_fingerprints=False):
    """Vectorized cross-pair votes; intra-session residuals are invariant here."""
    old, new, measured = [], [], []
    for record in links:
        a, b = record['_pair']; transform = record['_transform']
        if a not in base:
            a, b = b, a; transform = _inverse(transform)
        old.append(a); new.append(b); measured.append(transform)
    measured = np.stack(measured)
    base_poses = np.stack([base[index] for index in old])
    addition_poses = np.stack([addition[index] for index in new])
    inverse_measurements = np.stack([_inverse(value) for value in measured])
    inverse_base = np.stack([_inverse(value) for value in base_poses])
    alignments = base_poses @ measured @ np.stack([_inverse(value) for value in addition_poses])
    left = inverse_measurements @ inverse_base
    groups = defaultdict(list)
    for index, record in enumerate(links):
        groups[record['_pair']].append(index)
    groups = [np.asarray(group, dtype=int) for group in groups.values()]
    options = []
    for start in range(0, len(alignments), 32):
        batch = alignments[start:start+32]
        delta = (left[None, :, :, :] @ batch[:, None, :, :]) @ addition_poses[None, :, :, :]
        distance = np.linalg.norm(delta[:, :, :3, 3], axis=2)
        cosine = np.clip((np.trace(delta[:, :, :3, :3], axis1=2, axis2=3)-1.)/2., -1., 1.)
        angle = np.degrees(np.arccos(cosine))
        cost = distance / translation + angle / rotation
        cost[(distance > translation) | (angle > rotation)] = np.inf
        winners = np.stack([group[np.argmin(cost[:, group], axis=1)] for group in groups], axis=1)
        values = np.take_along_axis(cost, winners, axis=1)
        for row in np.flatnonzero(np.isfinite(values).sum(axis=1) >= minimum_pairs):
            identifiers = winners[row, np.isfinite(values[row])]
            if len({old[index] for index in identifiers}) < minimum_old or len({new[index] for index in identifiers}) < minimum_new:
                continue
            fingerprint = tuple(sorted(links[index]['_id'] for index in identifiers))
            residual = float(values[row, np.isfinite(values[row])].sum())
            alignment = batch[row]
            duplicate = next((index for index, previous in enumerate(options)
                              if previous[0] == fingerprint and all(_close(
                                  previous[1] @ addition[node], alignment @ addition[node],
                                  translation, rotation) for node in addition)), None)
            value = (fingerprint, alignment, residual, len(identifiers))
            if duplicate is None:
                options.append(value)
            elif residual < options[duplicate][2]:
                options[duplicate] = value
    if include_fingerprints:
        return [(value[1], value[2], value[3], value[0]) for value in options]
    return [(value[1], value[2], value[3]) for value in options]


def _connected_model(indices, matches):
    adjacency = {index: set() for index in indices}
    for record in matches:
        a, b = record['_pair']
        adjacency[a].add(b); adjacency[b].add(a)
    reached, pending = {indices[0]}, [indices[0]]
    while pending:
        for neighbour in adjacency[pending.pop()] - reached:
            reached.add(neighbour); pending.append(neighbour)
    return len(reached) == len(indices)


def _check_refined_poses(poses, initial, matches, translation, rotation):
    """A refiner cannot change frame, drop measurements or return invalid SE(3)."""
    if not isinstance(poses, dict) or poses.keys() != initial.keys():
        raise ValueError('refiner must return every original node pose')
    for pose in poses.values():
        pose = np.asarray(pose)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5)):
            raise ValueError('refiner returned a non-finite or non-rigid pose')
    if not np.allclose(poses[0], initial[0], rtol=0., atol=1e-8):
        raise ValueError('refiner changed the fixed first-node coordinate frame')
    violations = []
    for record in matches:
        a, b = record['_pair']
        distance, angle = _error(record['_transform'], _inverse(poses[a]) @ poses[b])
        if distance > translation or angle > rotation:
            violations.append({'candidate_id': record['_id'], 'pair': list(record['_pair']),
                               'translation_m': distance, 'rotation_deg': angle})
    return violations


def _global_tree_initialization(indices, units, unit_sessions, first, pairs, budget,
                                translation, rotation, minimum_cross, minimum_endpoints,
                                split_sessions):
    """A separate bounded proposal search, never an equivalent Cartesian replay."""
    models, search = _session_models(sorted(indices), pairs, budget, translation, rotation,
                                     support_bound=True)
    report = {'method': 'bounded_full_graph_tree_exchange', 'search': search,
              'equivalent_to_cartesian_search': False,
              'not_exhaustive_global_uniqueness_proof': True,
              'all_node_and_session_identities_preserved': True,
              'all_original_candidate_measurements_available': True,
              'subsequent_refinement_and_visibility_gates_unchanged': True,
              'cross_session_requirements': [], 'initial_modes': []}
    if not models:
        report['status'] = search['status']
        return [], [], report
    placed, remaining, requirements = set(units[first]), set(units)-{first}, []
    while remaining:
        _, unit = max((sum((a in placed and b in units[key]) or
                           (b in placed and a in units[key]) for a, b in pairs), key)
                      for key in remaining)
        new = set(units[unit])
        required = (min(minimum_cross, len(placed)*len(new)),
                    min(minimum_endpoints, len(placed)), min(minimum_endpoints, len(new)))
        requirement = dict(session=unit_sessions[unit], pairs=required[0],
                           old_stations=required[1], new_stations=required[2])
        if split_sessions:
            requirement['local_unit'] = unit
        report['cross_session_requirements'].append(requirement)
        if required[0] < 2:
            report['status'] = 'insufficient_cross_session_consensus'
            return [], [], report
        requirements.append((set(placed), new, *required))
        placed.update(new); remaining.remove(unit)
    accepted = []
    for index, poses in enumerate(models):
        matches, residual = _matching(poses, pairs, translation, rotation)
        passed = _connected_model(indices, matches)
        for old, new, required_pairs, required_old, required_new in requirements:
            links = [record['_pair'] for record in matches
                     if (record['_pair'][0] in old and record['_pair'][1] in new) or
                        (record['_pair'][1] in old and record['_pair'][0] in new)]
            old_endpoints = {node for pair in links for node in pair if node in old}
            new_endpoints = {node for pair in links for node in pair if node in new}
            passed = passed and (len(links) >= required_pairs and len(old_endpoints) >= required_old
                                 and len(new_endpoints) >= required_new)
        report['initial_modes'].append({'mode': index, 'support_pairs': len(matches),
                                        'normalized_residual': residual,
                                        'cross_consensus_passed': bool(passed)})
        if passed:
            accepted.append(poses)
    report.update(status='proposed' if accepted else 'insufficient_cross_session_consensus',
                  accepted_initial_modes=len(accepted), rejected_initial_modes=len(models)-len(accepted))
    return accepted, requirements, report


def solve_joint(nodes, pair_records, args, pose_validator=None, model_refiner=None, pose_adjuster=None):
    """Return ``(poses | None, selected_records, diagnostics)``.

    Each input record has integer target/source, kind, and full metrics for ONE
    geometrically accepted hypothesis. Selected records preserve that original
    orientation and metrics, including information matrices. No truth or nominal
    station spacing is read. Failure returns no partial graph or omitted station.

    An optional ``pose_validator(dict[int, 4x4]) -> dict`` must return a boolean
    ``accepted`` plus JSON-safe geometric evidence. It checks the best mode and
    every observed competitor inside the support margin (at most 32 distinct
    pose modes). Only an explicit geometric rejection removes a mode.
    Ray results can be reused only for numerically identical poses. The
    optimized final poses still require the caller's fresh geometric recheck.

    ``model_refiner(poses, selected_records)`` optionally optimizes each retained
    initial mode independently using its actual measurement set. It must return
    accepted:bool, poses and numerical diagnostics. Failed numerical solves are
    unresolved evidence and block selection. Explicit post-residual or graph
    rejection may remove a mode; measurements are never pruned to rescue it.
    ``pose_adjuster`` may add directional evidence only after full-pose support
    has identified one unambiguous mode. It cannot merge modes, add support,
    connect components or resolve ambiguity. Fresh visibility checks follow it.
    """
    translation = float(getattr(args, 'maximum_post_translation', .3))
    rotation = float(getattr(args, 'maximum_post_rotation', 1.5))
    budget = int(getattr(args, 'joint_maximum_hypotheses', getattr(args, 'joint_maximum_models', 4096)))
    minimum_cross = int(getattr(args, 'joint_minimum_cross_pairs', 3))
    minimum_endpoints = int(getattr(args, 'joint_minimum_cross_stations', 2))
    minimum_margin = int(getattr(args, 'joint_minimum_support_margin', 2))
    if min(translation, rotation, budget) <= 0 or minimum_cross < 2 or minimum_endpoints < 2 or minimum_margin < 1:
        raise ValueError('joint limits must be positive; cross-session evidence needs multiple pairs and endpoints')
    indices = [int(_value(node, 'index')) for node in nodes]
    if sorted(indices) != list(range(len(nodes))) or not nodes:
        raise ValueError('joint nodes must have consecutive unique indices starting at zero')
    sessions = defaultdict(list)
    for node in sorted(nodes, key=lambda node: (_value(node, 'session'), _value(node, 'order_index'))):
        sessions[_value(node, 'session')].append(int(_value(node, 'index')))
    pairs = _prepare(pair_records, float(getattr(args, 'ambiguity_translation', .5)),
                     float(getattr(args, 'ambiguity_rotation', 5.)))
    if any(index not in indices for pair in pairs for index in pair):
        raise ValueError('joint candidate refers to an unknown station')
    diagnostic = {'method': 'bounded_joint_geometry_consensus', 'uses_truth': False,
                  'uses_nominal_motion': False, 'station_count': len(nodes),
                  'candidate_pairs': len(pairs), 'candidate_hypotheses': sum(map(len, pairs.values())),
                  'sessions': {}, 'minimum_cross_pairs': minimum_cross,
                  'minimum_cross_stations': minimum_endpoints, 'minimum_support_margin': minimum_margin,
                  'hypothesis_budget': budget,
                  'maximum_trees_per_session': budget, 'maximum_alignment_model_pairs': budget,
                  'local_tree_budget_counts': 'full support scores; bounded proposals counted separately',
                  'maximum_total_tree_proposals_per_local_unit': 32 * budget,
                  'local_translation_support_bound_enabled': True,
                  'alignment_seeds_per_model_pair': 'all accepted cross-pair candidates', 'selection_is_initialization_only': True,
                  'local_proposals_are_bounded_tree_exchange_search': True,
                  'not_exhaustive_global_uniqueness_proof': True}
    components = {session: _candidate_components(station_indices, pairs)
                  for session, station_indices in sessions.items()}
    split_sessions = any(len(values) > 1 for values in components.values())
    units = sessions
    unit_sessions = {session: session for session in sessions}
    local_diagnostics = diagnostic['sessions']
    if split_sessions:
        # A capture session is provenance, not a promise of internal geometric
        # connectivity. Other laps may independently observe both sides of a
        # gap. Split only the initialization units; NEVER relabel input nodes,
        # raw visibility identities, or fusion session votes.
        diagnostic['session_components'] = components
        diagnostic['original_session_identity_preserved'] = True
        global_components = _candidate_components(indices, pairs)
        diagnostic['global_candidate_components'] = global_components
        if len(global_components) != 1:
            # Preserve the original rejection for a genuinely disconnected
            # collection, including unobserved singleton stations.
            failed = next(session for session, values in components.items() if len(values) > 1)
            diagnostic['sessions'][failed] = {'status': 'session_disconnected', 'nodes': sessions[failed]}
            diagnostic['status'] = 'session_disconnected'
            return None, [], diagnostic
        units, unit_sessions = {}, {}
        for session, values in components.items():
            identifiers = []
            for members in values:
                identifier = f'local_unit_{len(units):04d}'
                units[identifier] = members
                unit_sessions[identifier] = session
                identifiers.append(identifier)
            diagnostic['sessions'][session] = {
                'status': 'component_initialization', 'nodes': sessions[session],
                'local_units': identifiers, 'evaluated_trees': 0,
                'maximum_trees_across_components': budget}
        diagnostic['local_units'] = {}
        local_diagnostics = diagnostic['local_units']
        diagnostic['local_unit_sessions'] = unit_sessions
        diagnostic['local_units_supply_independent_session_votes'] = False
    local = {}
    for unit, station_indices in units.items():
        session = unit_sessions[unit]
        remaining_budget = (budget - diagnostic['sessions'][session]['evaluated_trees']
                            if split_sessions else budget)
        if remaining_budget < 1:
            diagnostic.update(status='hypothesis_budget_exceeded', failed_session=session,
                              failed_local_unit=unit)
            return None, [], diagnostic
        local[unit], local_diagnostics[unit] = _session_models(
            station_indices, pairs, remaining_budget, translation, rotation,
            support_bound=True)
        if split_sessions:
            local_diagnostics[unit].update(original_session=session, nodes=station_indices)
            diagnostic['sessions'][session]['evaluated_trees'] += local_diagnostics[unit].get('evaluated_trees', 0)
        if not local[unit]:
            diagnostic['status'] = local_diagnostics[unit]['status']
            return None, [], diagnostic
    first = next(unit for unit, station_indices in units.items() if 0 in station_indices)
    models = local[first]
    # Rebase the first session to node zero even when capture order is unusual.
    models = [{node: _inverse(model[0]) @ pose for node, pose in model.items()} for model in models]
    placed = set(units[first]); remaining = set(units) - {first}
    seed_count = 0
    cross_requirements = []
    alignment_overflow = None
    while remaining:
        options = [(sum(pair[0] in placed and pair[1] in units[unit] or
                        pair[1] in placed and pair[0] in units[unit] for pair in pairs), unit)
                   for unit in remaining]
        _, unit = max(options)
        session = unit_sessions[unit]
        links = [record for pair, records in pairs.items()
                 if (pair[0] in placed and pair[1] in units[unit]) or
                    (pair[1] in placed and pair[0] in units[unit]) for record in records]
        if not links:
            diagnostic['status'] = 'sessions_disconnected'; return None, [], diagnostic
        merged = []
        merged_buckets = defaultdict(list)
        required_cross = min(minimum_cross, len(placed) * len(units[unit]))
        required_old = min(minimum_endpoints, len(placed))
        required_new = min(minimum_endpoints, len(units[unit]))
        requirement = {
            'session': session, 'pairs': required_cross, 'old_stations': required_old,
            'new_stations': required_new}
        if split_sessions:
            requirement['local_unit'] = unit
        diagnostic.setdefault('cross_session_requirements', []).append(requirement)
        cross_requirements.append((set(placed), set(units[unit]), required_cross,
                                   required_old, required_new))
        model_pair_count = len(models) * len(local[unit])
        if required_cross < 2:
            diagnostic.update(status='insufficient_cross_session_consensus',
                              attempted_alignment_model_pairs=model_pair_count)
            return None, [], diagnostic
        if model_pair_count > budget:
            alignment_overflow = {'kind': 'alignment_model_pairs',
                                  'attempted_alignment_model_pairs': model_pair_count,
                                  'placed_nodes': len(placed), 'next_unit_nodes': len(units[unit]),
                                  'complete_global_modes_observed': False}
            break
        for base, addition in itertools.product(models, local[unit]):
            seed_count += len(links)
            options = _alignment_options(base, addition, links, translation, rotation,
                                         required_cross, required_old, required_new, include_fingerprints=True)
            base_matches, base_residual = _matching(base, pairs, translation, rotation)
            added_matches, added_residual = _matching(addition, pairs, translation, rotation)
            for alignment, cross_residual, cross_count, cross_ids in options:
                poses = dict(base)
                poses.update({node: alignment @ pose for node, pose in addition.items()})
                count = len(base_matches) + len(added_matches) + cross_count
                residual = base_residual + added_residual + cross_residual
                fingerprint = tuple(sorted(tuple(record['_id'] for record in base_matches) +
                                           tuple(record['_id'] for record in added_matches) + cross_ids))
                duplicate = next((i for i in merged_buckets[fingerprint]
                                  if _equivalent(merged[i][0], poses, translation, rotation)), None)
                value = (poses, count, residual)
                if duplicate is None:
                    merged_buckets[fingerprint].append(len(merged))
                    merged.append(value)
                    if len(merged) > budget:
                        if len(placed) + len(units[unit]) == len(indices):
                            # These are already complete observed competitors.
                            # A new bounded search cannot silently discard them.
                            diagnostic.update(status='hypothesis_budget_exceeded',
                                evaluated_alignment_seeds=seed_count,
                                global_tree_fallback_not_used='complete_global_modes_already_observed')
                            return None, [], diagnostic
                        alignment_overflow = {'kind': 'merged_partial_models',
                                              'observed_partial_models': len(merged),
                                              'placed_nodes': len(placed),
                                              'next_unit_nodes': len(units[unit]),
                                              'complete_global_modes_observed': False}
                        break
                elif (count, -residual) > (merged[duplicate][1], -merged[duplicate][2]):
                    merged[duplicate] = value
            if alignment_overflow is not None:
                break
        if alignment_overflow is not None:
            break
        if not merged:
            diagnostic.update(status='insufficient_cross_session_consensus',
                              evaluated_alignment_seeds=seed_count, failed_session=session)
            if split_sessions:
                diagnostic['failed_local_unit'] = unit
            return None, [], diagnostic
        models = [entry[0] for entry in merged]
        placed.update(units[unit]); remaining.remove(unit)
    if alignment_overflow is not None:
        models, cross_requirements, fallback = _global_tree_initialization(
            indices, units, unit_sessions, first, pairs, budget, translation, rotation,
            minimum_cross, minimum_endpoints, split_sessions)
        fallback['trigger'] = alignment_overflow
        fallback['cartesian_alignment_seeds_evaluated'] = seed_count
        diagnostic['global_tree_initialization'] = fallback
        diagnostic['cross_session_requirements'] = fallback['cross_session_requirements']
        if not models:
            diagnostic.update(status=fallback['status'], evaluated_alignment_seeds=seed_count)
            return None, [], diagnostic
    solutions = []
    unsupported = []
    refinement = {'enabled': model_refiner is not None, 'required_initial_modes': len(models),
                  'initial_modes_sharing_measurements_refined_independently': True,
                  'measurements_pruned': False, 'checked': [], 'equivalent_modes_merged': 0}
    diagnostic['model_refinement'] = refinement
    # Newly discovered support must constrain the optimized model before it
    # may vote in the consensus. Never drop/replace a measured hypothesis or
    # merge different poses merely because their final support IDs coincide.
    refinement['support_refinement_maximum_rounds'] = 4

    def refine_stable_support(starting_poses, starting_matches, entry):
        current = starting_poses
        measurements = list(starting_matches)
        audit = entry['support_refinement'] = []
        for round_index in range(4):
            refined = model_refiner(
                {node: pose.copy() for node, pose in current.items()},
                [{key: value for key, value in record.items() if not key.startswith('_')}
                 for record in measurements])
            if not isinstance(refined, dict) or type(refined.get('accepted')) is not bool:
                raise ValueError('model refiner must return a dict with boolean accepted')
            record = {'round': round_index + 1, 'optimized_measurements': len(measurements),
                      'accepted': refined['accepted'], 'measurements_pruned': False}
            audit.append(record)
            if not refined['accepted']:
                record['status'] = 'refiner_rejected'
                return refined, measurements
            optimized = {index: np.asarray(pose, dtype=float)
                         for index, pose in refined['poses'].items()}
            violations = _check_refined_poses(optimized, starting_poses, measurements,
                                              translation, rotation)
            if violations:
                record['status'] = 'post_residual_rejected'
                return refined, measurements
            supported, _ = _matching(optimized, pairs, translation, rotation)
            old_by_pair = {item['_pair']: item['_id'] for item in measurements}
            new_by_pair = {item['_pair']: item['_id'] for item in supported}
            changed = [list(pair) for pair, identity in old_by_pair.items()
                       if new_by_pair.get(pair) != identity]
            if changed:
                record.update(status='existing_support_changed', changed_pairs=changed)
                raise ValueError('support refinement cannot remove or replace an existing measured hypothesis')
            added = [item for item in supported if item['_pair'] not in old_by_pair]
            record.update(supported_pairs=len(supported),
                          added_candidate_ids=[item['_id'] for item in added])
            if not added:
                record['status'] = 'stable'
                return refined, measurements
            record['status'] = 'new_support_requires_optimization'
            if round_index == 3:
                raise ValueError('support refinement budget exhausted with unoptimized added measurements')
            measurements, current = supported, optimized
        raise AssertionError('unreachable bounded support refinement')

    for model_index, poses in enumerate(models):
        matches, residual = _matching(poses, pairs, translation, rotation)
        if model_refiner is not None:
            original_ids = [record['_id'] for record in matches]
            entry = {'initial_mode': model_index, 'initial_support_pairs': len(matches),
                     'initial_candidate_ids': original_ids}
            refinement['checked'].append(entry)
            try:
                refined, matches = refine_stable_support(poses, matches, entry)
                if not isinstance(refined, dict) or type(refined.get('accepted')) is not bool:
                    raise ValueError('model refiner must return a dict with boolean accepted')
                entry['refiner'] = {key: value for key, value in refined.items() if key != 'poses'}
                if not refined['accepted']:
                    if refined.get('geometric_rejection') is True:
                        entry['status'] = 'geometrically_rejected'
                        continue
                    diagnostic.update(status='model_refinement_failed', failed_initial_mode=model_index)
                    return None, [], diagnostic
                optimized = {index: np.asarray(pose, dtype=float) for index, pose in refined['poses'].items()}
                violations = _check_refined_poses(optimized, poses, matches, translation, rotation)
            except (RuntimeError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
                diagnostic.update(status='model_refinement_failed', failed_initial_mode=model_index, error=str(error))
                return None, [], diagnostic
            if violations:
                entry.update(status='post_residual_rejected', violations=violations)
                continue
            poses = optimized
            matches, residual = _matching(poses, pairs, translation, rotation)
            if not _connected_model(indices, matches):
                entry['status'] = 'refined_graph_disconnected'
                continue
            cross_passed = True
            for old, new, required_pairs, required_old, required_new in cross_requirements:
                links = [record['_pair'] for record in matches
                         if (record['_pair'][0] in old and record['_pair'][1] in new) or
                            (record['_pair'][1] in old and record['_pair'][0] in new)]
                old_endpoints = {index for pair in links for index in pair if index in old}
                new_endpoints = {index for pair in links for index in pair if index in new}
                if len(links) < required_pairs or len(old_endpoints) < required_old or len(new_endpoints) < required_new:
                    cross_passed = False; break
            if not cross_passed:
                entry['status'] = 'refined_cross_session_consensus_rejected'
                continue
            entry.update(status='refined', support_pairs=len(matches),
                         candidate_ids=[record['_id'] for record in matches], normalized_residual=residual)
        # A hypothesis chosen on an ambiguous bridge is circular evidence: its
        # value defined that disconnected component's pose in the first place.
        unsupported_pairs = [list(record['_pair']) for record in matches
                             if len(pairs[record['_pair']]) > 1 and not _connected_without(
                                 matches, *record['_pair'], record['_pair'])]
        if unsupported_pairs:
            unsupported.extend(unsupported_pairs); continue
        solutions.append((poses, matches, residual))
    diagnostic.update(evaluated_alignment_seeds=seed_count, global_models=len(models),
                      supported_models=len(solutions), unsupported_ambiguous_pairs=sorted(set(map(tuple, unsupported))))
    if not solutions:
        diagnostic['status'] = ('model_refinement_rejected' if model_refiner is not None and not unsupported
                                else 'unsupported_ambiguous_bridge')
        return None, [], diagnostic
    solutions.sort(key=lambda item: (-len(item[1]), item[2]))
    if model_refiner is not None:
        distinct = []
        for item in solutions:
            if any(_equivalent(item[0], previous[0], translation, rotation) for previous in distinct):
                refinement['equivalent_modes_merged'] += 1
            else:
                distinct.append(item)
        solutions = distinct
        refinement['distinct_refined_modes'] = len(solutions)
    best = solutions[0]
    competitors = [item for item in solutions[1:]
                   if not _equivalent(best[0], item[0], translation, rotation)]
    nearby = [best] + [item for item in competitors
                       if len(best[1]) - len(item[1]) < minimum_margin]
    if pose_adjuster is not None:
        adjustment = {'enabled': True, 'original_nearby_modes': len(nearby),
                      'can_resolve_ambiguity': False, 'support_recomputed': False}
        diagnostic['pose_adjustment'] = adjustment
        if len(nearby) != 1:
            adjustment['status'] = 'skipped_original_graph_ambiguity'
        else:
            try:
                adjusted = pose_adjuster({node: pose.copy() for node, pose in best[0].items()},
                    [{key: value for key, value in record.items() if not key.startswith('_')}
                     for record in best[1]])
                if not isinstance(adjusted, dict) or type(adjusted.get('accepted')) is not bool:
                    raise ValueError('pose adjuster must return a dict with boolean accepted')
                adjustment['result'] = {key: value for key, value in adjusted.items() if key != 'poses'}
                if not adjusted['accepted']:
                    diagnostic['status'] = 'pose_adjustment_failed'
                    return None, [], diagnostic
                revised = {index: np.asarray(pose, dtype=float) for index, pose in adjusted['poses'].items()}
                violations = _check_refined_poses(revised, best[0], best[1], translation, rotation)
                if violations:
                    adjustment.update(status='original_measurements_rejected', violations=violations)
                    diagnostic['status'] = 'pose_adjustment_failed'
                    return None, [], diagnostic
            except (RuntimeError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
                diagnostic.update(status='pose_adjustment_failed', error=str(error))
                return None, [], diagnostic
            best = (revised, best[1], best[2])
            nearby = [best]
            adjustment['status'] = 'checked_without_changing_original_support'
    if pose_validator is not None:
        maximum_validations = int(getattr(args, 'joint_maximum_pose_validations', 32))
        if maximum_validations < 1:
            raise ValueError('joint maximum pose validations must be positive')
        fingerprint = lambda item: tuple(sorted(record['_id'] for record in item[1]))
        required = len(nearby)
        evidence = {'enabled': True, 'maximum_models': maximum_validations,
                    'required_pose_models': required,
                    'required_measurement_sets': len({fingerprint(item) for item in nearby}), 'checked': [],
                    'same_constraint_sets_reuse_first_result': False,
                    'pose_cache_absolute_matrix_tolerance': 1e-9,
                    'final_optimized_poses_require_recheck': True}
        diagnostic['pose_validation'] = evidence
        if required > maximum_validations:
            diagnostic.update(status='pose_validation_budget_exceeded',
                              best_support_pairs=len(best[1]))
            return None, [], diagnostic
        outcomes, pose_cache = {}, []
        for index, item in enumerate(nearby):
            signature = fingerprint(item)
            cached = next((result for poses, result in pose_cache
                           if poses.keys() == item[0].keys() and all(
                               np.allclose(poses[node], item[0][node], rtol=0., atol=1e-9)
                               for node in poses)), None)
            if cached is None:
                try:
                    result = pose_validator({node: pose.copy() for node, pose in item[0].items()})
                    if not isinstance(result, dict) or type(result.get('accepted')) is not bool:
                        raise ValueError('pose validator must return a dict with a boolean accepted field')
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                    diagnostic.update(status='pose_validation_failed', error=str(error))
                    return None, [], diagnostic
                pose_cache.append(({node: pose.copy() for node, pose in item[0].items()}, result))
                evidence['checked'].append({'support_pairs': len(item[1]),
                                            'normalized_residual': item[2],
                                            'candidate_ids': list(signature), 'result': result})
            else:
                result = cached
                evidence.setdefault('numerically_identical_pose_cache_hits', 0)
                evidence['numerically_identical_pose_cache_hits'] += 1
            outcomes[id(item)] = result
            if index == 0 and not result['accepted']:
                diagnostic.update(status='best_pose_geometry_rejected',
                                  best_support_pairs=len(best[1]))
                return None, [], diagnostic
        competitors = [item for item in competitors
                       if id(item) not in outcomes or outcomes[id(item)]['accepted']]
        evidence['rejected_pose_models'] = sum(not result['accepted'] for result in outcomes.values())
    next_count = max((len(item[1]) for item in competitors), default=None)
    diagnostic.update(best_support_pairs=len(best[1]), next_distinct_support_pairs=next_count,
                      best_normalized_residual=best[2])
    if next_count is not None and len(best[1]) - next_count < minimum_margin:
        diagnostic['status'] = 'ambiguous_joint_consensus'; return None, [], diagnostic
    selected = [{key: value for key, value in record.items() if not key.startswith('_')}
                for record in best[1]]
    diagnostic.update(status='selected', selected_pairs=[list(record['_pair']) for record in best[1]],
                      rejected_pair_count=len(pairs) - len(best[1]))
    return [best[0][index] for index in indices], selected, diagnostic
