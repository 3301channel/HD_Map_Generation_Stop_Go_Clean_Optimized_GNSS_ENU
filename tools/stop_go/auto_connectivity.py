"""Bounded pair proposals for necessary joint-connectivity deficits.

This module never registers clouds or invents measurements. Its graph is only
an upper bound on geometrically consistent support. The original pair gates,
joint solver, refinement and final visibility checks remain mandatory.
"""
from __future__ import annotations

from collections import defaultdict
from numbers import Integral

from joint_hypotheses import _candidate_components, _prepare, _value


def _integer(value, name, minimum=0, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Integral) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} must be an integer in the permitted range')
    return int(value)


def _pair(a, b, count):
    a = _integer(a, 'target', maximum=count-1)
    b = _integer(b, 'source', maximum=count-1)
    if a == b:
        raise ValueError('pair endpoints must differ')
    return min(a, b), max(a, b)


def _previous_height(metrics, default):
    """Never repeat a known search at the same or smaller proposal budget."""
    value = default
    search = metrics.get('recovery_search', {})
    if isinstance(search, dict) and 'height_yaw_candidates' in search:
        value = max(value, _integer(search['height_yaw_candidates'], 'prior height budget', 1, 128))
    for attempt in metrics.get('recovery_attempts', []):
        if isinstance(attempt, dict):
            value = max(value, _previous_height(attempt, default))
    return value


def plan_connectivity_repairs(nodes, pair_rows, args, *, max_pairs=32,
                              retry_height_yaw_candidates=96, attempted_pairs=(),
                              neighbor_window=2, eligible_nodes=None):
    """Return a deterministic JSON-ready plan, without modifying inputs.

    ``pair_rows`` are complete collected pair rows, including rejected attempts;
    accepted alternatives live in metrics['_accepted_hypotheses']. For audits
    containing multiple rows per pair, all alternatives are retained for graph
    capacity while the retry history is combined. ``attempted_pairs`` excludes
    repairs already run in this automatic campaign, including prior rounds.

    The caller enforces the campaign's total/round limits, runs each plan through
    its original collector, records the search options with the measurement,
    and invokes the unchanged joint solver. Planned edges never count as votes.
    """
    limit = _integer(max_pairs, 'max_pairs')
    retry_height = _integer(retry_height_yaw_candidates, 'retry height budget', 1, 128)
    window = _integer(neighbor_window, 'neighbor_window', 1, 32)
    base_height = _integer(getattr(args, 'height_yaw_candidates', 24), 'height budget', 1, 128)
    retry_height = max(base_height, retry_height)
    minimum_cross = _integer(getattr(args, 'joint_minimum_cross_pairs', 3), 'minimum cross pairs', 2)
    minimum_endpoints = _integer(getattr(args, 'joint_minimum_cross_stations', 2), 'minimum cross stations', 2)
    if not nodes:
        raise ValueError('joint nodes must not be empty')
    indices = [_integer(_value(n, 'index'), 'node index') for n in nodes]
    if sorted(indices) != list(range(len(nodes))):
        raise ValueError('joint nodes must have consecutive unique indices')
    eligible = (None if eligible_nodes is None else
                {_integer(i, 'eligible node', maximum=len(nodes)-1) for i in eligible_nodes})
    sessions = defaultdict(list)
    for node in sorted(nodes, key=lambda n: (_value(n, 'session'), _value(n, 'order_index'))):
        session = _value(node, 'session')
        if not isinstance(session, str) or not session:
            raise ValueError('session must be a nonempty string')
        sessions[session].append(int(_value(node, 'index')))
    history, records = defaultdict(list), []
    for row in pair_rows:
        key = _pair(row['target'], row['source'], len(nodes))
        metrics = row['metrics']
        if not isinstance(metrics, dict):
            raise ValueError('pair metrics must be a dictionary')
        history[key].append(metrics)
        candidates = metrics.get('_accepted_hypotheses', [])
        if not isinstance(candidates, list):
            raise ValueError('accepted hypotheses must be a list')
        if not candidates and metrics.get('accepted') and not metrics.get('rejection_reasons'):
            candidates = [metrics]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError('accepted hypothesis must be a dictionary')
            records.append(dict(row, metrics=candidate))
    pairs = _prepare(records, float(getattr(args, 'ambiguity_translation', .5)),
                     float(getattr(args, 'ambiguity_rotation', 5.)))
    attempted = {_pair(*key, len(nodes)) for key in attempted_pairs}
    components = {name: _candidate_components(members, pairs) for name, members in sessions.items()}
    split = any(len(parts) > 1 for parts in components.values())
    units, unit_sessions = {}, {}
    for session, parts in components.items():
        for members in parts:
            key = f'local_unit_{len(units):04d}' if split else session
            units[key], unit_sessions[key] = set(members), session
    first = next(key for key, members in units.items() if 0 in members)
    placed, remaining = set(units[first]), set(units)-{first}
    requirements, cuts = [], {}
    # Match the solver's greedy joining order, including its deterministic tie.
    while remaining:
        _, unit = max((sum((a in placed and b in units[key]) or
                           (b in placed and a in units[key]) for a, b in pairs), key)
                      for key in remaining)
        new = units[unit]
        links = [pair for pair in pairs if (pair[0] in placed and pair[1] in new)
                 or (pair[1] in placed and pair[0] in new)]
        old_ends = {v for pair in links for v in pair if v in placed}
        new_ends = {v for pair in links for v in pair if v in new}
        required = dict(pairs=min(minimum_cross, len(placed)*len(new)),
                        old_stations=min(minimum_endpoints, len(placed)),
                        new_stations=min(minimum_endpoints, len(new)))
        available = dict(pairs=len(links), old_stations=len(old_ends), new_stations=len(new_ends))
        deficient = required['pairs'] < 2 or any(available[k] < v for k, v in required.items())
        requirement = dict(unit=unit, session=unit_sessions[unit], nodes=sorted(new),
                           required=required, available=available, deficient=deficient,
                           at_least_two_pairs_possible=required['pairs'] >= 2)
        requirements.append(requirement)
        if deficient:
            cuts[unit] = (set(placed), set(new), old_ends, new_ends)
        placed.update(new); remaining.remove(unit)
    report = dict(schema_version=1, status='no_necessary_deficit', pairs=[],
                  requirements=requirements, deficient_units=list(cuts),
                  maximum_pairs=limit, retry_height_yaw_candidates=retry_height,
                  prior_automatic_pairs=len(attempted), thresholds_unchanged=True,
                  station_count=len(nodes), removed_stations=0,
                  proposals_are_measurements=False,
                  capacity_is_only_a_necessary_condition=True,
                  full_joint_and_final_checks_required=True)
    if not cuts:
        return report
    if not limit:
        report['status'] = 'budget_exhausted'
        return report
    trusted = defaultdict(set)
    for (a, b), alternatives in pairs.items():
        if len(alternatives) == 1:
            trusted[a].add(b); trusted[b].add(a)
    nearby = {}
    segment_ids = {int(_value(node, 'index')): (node.get('capture_segment_id')
                   if isinstance(node, dict) else getattr(node, 'capture_segment_id', None))
                   for node in nodes}
    for members in sessions.values():
        capture_groups = defaultdict(list)
        for node in members:
            capture_groups[segment_ids[node]].append(node)
        for group in capture_groups.values():
            for position, node in enumerate(group):
                nearby[node] = {other: abs(offset-position)
                                for offset, other in enumerate(group)
                                if 0 < abs(offset-position) <= window}
    pools = {unit: {} for unit in cuts}
    for unit, (old, new, old_ends, new_ends) in cuts.items():
        if min(minimum_cross, len(old)*len(new)) < 2:
            continue  # More searches cannot create two distinct station pairs.

        def propose(a, b, tier, reason, anchor=None):
            if a == b or not ((a in new and b in old) or (b in new and a in old)):
                return
            if eligible is not None and a not in eligible and b not in eligible:
                return
            key = tuple(sorted((a, b)))
            if key in pairs or key in attempted:
                return
            previous = history.get(key, [])
            prior_height = max((_previous_height(m, base_height) for m in previous), default=base_height)
            if previous and prior_height >= retry_height:
                return
            reasons = sorted({reason for m in previous for reason in m.get('rejection_reasons', [])})
            raw_conflict = any(str(reason).startswith('observed_ray_conflict_') for reason in reasons)
            if raw_conflict:
                tier += 4  # Keep the raw rejection; do not prefer it over new coverage.
            new_node, old_node = (a, b) if a in new else (b, a)
            rank = (tier, new_node in new_ends, old_node in old_ends,
                    nearby.get(a, {}).get(b, window+1), key)
            item = dict(target=key[0], source=key[1], action='retry' if previous else 'add',
                        height_yaw_candidates=retry_height,
                        reason=reason, focus_unit=unit, existing_rejection_reasons=reasons)
            if anchor is not None:
                item['proposal_anchor'] = anchor
            if key not in pools[unit] or rank < pools[unit][key][0]:
                pools[unit][key] = (rank, item)

        for node in sorted(new):
            for anchor in sorted(trusted[node]):
                for neighbour in sorted(trusted[anchor]):
                    propose(node, neighbour, 0, 'unambiguous_accepted_two_hop_neighbor', anchor)
                if anchor in old:
                    for neighbour in nearby[anchor]:
                        propose(node, neighbour, 1, 'accepted_anchor_capture_neighbor', anchor)
            for neighbour in nearby[node]:
                propose(node, neighbour, 2, 'same_session_capture_neighbor')
        for a, b in history:
            propose(a, b, 3, 'previous_rejected_pair_larger_proposal_search')
    ordered = {unit: [value[1] for value in sorted(pool.values(), key=lambda value: value[0])]
               for unit, pool in pools.items()}
    report['eligible_pairs_by_unit'] = {unit: len(items) for unit, items in ordered.items()}
    # Round-robin prevents a large broken unit consuming the entire campaign.
    chosen, cursor = set(), {unit: 0 for unit in ordered}
    while len(report['pairs']) < limit:
        progress = False
        for unit, items in ordered.items():
            while cursor[unit] < len(items):
                item = items[cursor[unit]]; cursor[unit] += 1
                key = item['target'], item['source']
                if key in chosen:
                    continue
                chosen.add(key); report['pairs'].append(item); progress = True
                break
            if len(report['pairs']) == limit:
                break
        if not progress:
            break
    report['status'] = 'planned' if report['pairs'] else 'no_eligible_pairs'
    report['budget_limited'] = len(chosen) < len({key for pool in pools.values() for key in pool})
    return report
