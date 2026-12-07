"""Audit declared directional sampling requirements, never infer road geometry.

Traffic directions are relative to a road's named ``from`` and ``to`` nodes.
They describe the operator's collection plan, not measured LiDAR heading,
actual vehicle travel, traffic legality, geometric coverage or pose priors.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


class RoadNetworkError(ValueError):
    pass


DIRECTIONS = ('forward', 'reverse')
MINIMUM_PHYSICAL_STATIONS = {'mapping': 2, 'validation': 1}


def _object(value, allowed, required, label):
    if not isinstance(value, dict):
        raise RoadNetworkError(f'{label}: expected an object')
    if set(value) - set(allowed):
        raise RoadNetworkError(f'{label}: unknown fields {sorted(set(value) - set(allowed))}')
    if set(required) - set(value):
        raise RoadNetworkError(f'{label}: missing fields {sorted(set(required) - set(value))}')
    return value


def _identifier(value, label):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise RoadNetworkError(f'{label}: use a nonempty ASCII identifier (letters, digits, _, - or .)')
    return value


def _text_fields(item, result, label):
    for key in ('name', 'description'):
        if key in item:
            if not isinstance(item[key], str):
                raise RoadNetworkError(f'{label}.{key}: expected text')
            result[key] = item[key]
    return result


def _directions(value, label):
    if not isinstance(value, list) or not value or any(x not in DIRECTIONS for x in value):
        raise RoadNetworkError(f'{label}: expected a nonempty list of forward/reverse')
    if len(set(value)) != len(value):
        raise RoadNetworkError(f'{label}: duplicate direction')
    return [direction for direction in DIRECTIONS if direction in value]


def _edge(roads, item, label):
    _object(item, {'road_id', 'direction'}, {'road_id', 'direction'}, label)
    road_id = _identifier(item['road_id'], label + '.road_id')
    road = roads.get(road_id)
    if road is None:
        raise RoadNetworkError(f'{label}: unknown road {road_id!r}')
    direction = item['direction']
    if direction not in road['allowed_directions']:
        raise RoadNetworkError(f'{label}: direction {direction!r} is not declared allowed on road {road_id!r}')
    return {'road_id': road_id, 'direction': direction}


def _edge_nodes(roads, edge):
    road = roads[edge['road_id']]
    return ((road['from'], road['to']) if edge['direction'] == 'forward'
            else (road['to'], road['from']))


def validate_network(payload):
    """Validate and normalize a schema-v1 operator-declared road collection plan."""
    _object(payload, {'schema_version', 'junctions', 'roads', 'turns', 'name', 'description'},
            {'schema_version', 'junctions', 'roads'}, 'road network')
    if type(payload['schema_version']) is not int or payload['schema_version'] != 1:
        raise RoadNetworkError('road network: schema_version must be 1')
    junctions = payload['junctions']
    if not isinstance(junctions, list) or not junctions:
        raise RoadNetworkError('road network: junctions must be a nonempty list of identifiers')
    junctions = [_identifier(value, 'junction') for value in junctions]
    if len(set(junctions)) != len(junctions):
        raise RoadNetworkError('road network: duplicate junction identifier')
    items = payload['roads']
    if not isinstance(items, list) or not items:
        raise RoadNetworkError('road network: roads must be a nonempty list')
    roads = {}
    for item in items:
        _object(item, {'id', 'from', 'to', 'traffic', 'allowed_directions',
                       'required_directions', 'name', 'description'},
                {'id', 'from', 'to', 'traffic', 'allowed_directions'}, 'road')
        road_id = _identifier(item['id'], 'road.id')
        if road_id in roads:
            raise RoadNetworkError(f'duplicate road identifier: {road_id}')
        origin, destination = item['from'], item['to']
        if origin not in junctions or destination not in junctions:
            raise RoadNetworkError(f'road {road_id}: unknown from/to junction')
        allowed = _directions(item['allowed_directions'], f'road {road_id}.allowed_directions')
        traffic = item['traffic']
        if traffic not in ('one_way', 'two_way'):
            raise RoadNetworkError(f'road {road_id}: traffic must be one_way or two_way')
        if (traffic == 'one_way' and len(allowed) != 1) or (traffic == 'two_way' and allowed != list(DIRECTIONS)):
            raise RoadNetworkError(f'road {road_id}: allowed_directions inconsistent with traffic')
        required = _directions(item.get('required_directions', allowed),
                               f'road {road_id}.required_directions')
        if not set(required).issubset(allowed):
            raise RoadNetworkError(f'road {road_id}: required direction is not allowed')
        roads[road_id] = _text_fields(item, {
            'id': road_id, 'from': origin, 'to': destination, 'traffic': traffic,
            'allowed_directions': allowed, 'required_directions': required}, f'road {road_id}')
    turns = payload.get('turns', [])
    if not isinstance(turns, list):
        raise RoadNetworkError('road network: turns must be a list')
    normalized_turns, turn_ids, pairs = [], set(), set()
    for item in turns:
        _object(item, {'id', 'from', 'to', 'required', 'name', 'description'},
                {'id', 'from', 'to'}, 'turn')
        turn_id = _identifier(item['id'], 'turn.id')
        if turn_id in turn_ids:
            raise RoadNetworkError(f'duplicate turn identifier: {turn_id}')
        turn_ids.add(turn_id)
        origin = _edge(roads, item['from'], f'turn {turn_id}.from')
        destination = _edge(roads, item['to'], f'turn {turn_id}.to')
        if _edge_nodes(roads, origin)[1] != _edge_nodes(roads, destination)[0]:
            raise RoadNetworkError(f'turn {turn_id}: directed endpoints do not meet at a junction')
        pair = (origin['road_id'], origin['direction'], destination['road_id'], destination['direction'])
        if pair in pairs:
            raise RoadNetworkError(f'turn {turn_id}: duplicate directed turn pair; use distinct road segments for distinct paths')
        pairs.add(pair)
        required = item.get('required', True)
        if type(required) is not bool:
            raise RoadNetworkError(f'turn {turn_id}: required must be boolean')
        normalized_turns.append(_text_fields(item, {
            'id': turn_id, 'from': origin, 'to': destination, 'required': required}, f'turn {turn_id}'))
    return _text_fields(payload, {'schema_version': 1, 'junctions': junctions,
        'roads': list(roads.values()), 'turns': normalized_turns}, 'road network')


def load_network(path, expected_sha=None):
    """Parse exactly the bytes whose checksum is returned or verified."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None:
        if not isinstance(expected_sha, str) or not re.fullmatch('[0-9a-f]{64}', expected_sha):
            raise RoadNetworkError('road network: invalid expected SHA256')
        if actual != expected_sha:
            raise RoadNetworkError('road network: checksum mismatch')
    network = validate_network(json.loads(raw))
    return network, {'path': str(path), 'sha256': actual, 'schema_version': 1,
        'source': 'operator_declared_road_network', 'actual_heading_verified': False,
        'physical_road_coverage_verified': False, 'traffic_rules_verified': False}


def _indices(network):
    return ({road['id']: road for road in network['roads']},
            {turn['id']: turn for turn in network['turns']})


def _assignment(roads, turns, coverage):
    if not isinstance(coverage, dict):
        raise RoadNetworkError('coverage must be exactly {road_id, direction} or {turn_id}')
    if set(coverage) == {'road_id', 'direction'}:
        edge = _edge(roads, coverage, 'coverage')
        entry, exit_node = _edge_nodes(roads, edge)
        return {'kind': 'road', 'key': f"road:{edge['road_id']}:{edge['direction']}",
                **edge, 'entry': entry, 'exit': exit_node}
    if set(coverage) == {'turn_id'}:
        turn_id = _identifier(coverage['turn_id'], 'coverage.turn_id')
        if turn_id not in turns:
            raise RoadNetworkError(f'coverage: unknown turn {turn_id!r}')
        turn = turns[turn_id]
        entry = _edge_nodes(roads, turn['from'])[1]
        exit_node = _edge_nodes(roads, turn['to'])[0]
        return {'kind': 'turn', 'key': 'turn:' + turn_id, 'turn_id': turn_id,
                'from': dict(turn['from']), 'to': dict(turn['to']),
                'entry': entry, 'exit': exit_node}
    raise RoadNetworkError('coverage must be exactly {road_id, direction} or {turn_id}; unknown/combined fields are not allowed')


def validate_assignment(network, coverage):
    """Validate one tag; returning a descriptor does not certify the actual scan."""
    return _assignment(*_indices(validate_network(network)), coverage)


def required_item_keys(network):
    network = validate_network(network)
    return ([f"road:{road['id']}:{direction}" for road in network['roads']
             for direction in road['required_directions']] +
            ['turn:' + turn['id'] for turn in network['turns'] if turn['required']])


def _transition(left, right, turns):
    """Return a reason for an invalid declared transition, otherwise None."""
    if left['key'] == right['key']:
        return None
    if left['kind'] == 'road' and right['kind'] == 'turn':
        return (None if right['from'] == {k: left[k] for k in ('road_id', 'direction')}
                else 'road_does_not_enter_declared_turn')
    if left['kind'] == 'turn' and right['kind'] == 'road':
        return (None if left['to'] == {k: right[k] for k in ('road_id', 'direction')}
                else 'turn_does_not_exit_to_declared_road')
    if left['kind'] == 'turn' and right['kind'] == 'turn':
        return None if left['to'] == right['from'] else 'turns_have_no_shared_directed_connector'
    origin = {k: left[k] for k in ('road_id', 'direction')}
    destination = {k: right[k] for k in ('road_id', 'direction')}
    matches = [t for t in turns.values() if t['from'] == origin and t['to'] == destination]
    if not matches:
        return 'undeclared_directed_turn'
    if matches[0]['required']:
        return 'required_turn_sample_missing_between_roads'
    return None


def audit_coverage(network, records, role, accepted_labels=None):
    """Audit declared item counts and mapping label continuity.

    The order within each session is the supplied manifest order. Validation
    scans may be isolated locations and therefore have no chronology gate.
    ``accepted_labels`` filters counting only, not assignment correctness.
    """
    network = validate_network(network)
    if role not in MINIMUM_PHYSICAL_STATIONS:
        raise RoadNetworkError('coverage role must be mapping or validation')
    if not isinstance(records, list):
        raise RoadNetworkError('coverage records must be a list')
    if accepted_labels is not None and (not isinstance(accepted_labels, (set, frozenset, list, tuple)) or
                                       any(not isinstance(x, str) or not x for x in accepted_labels)):
        raise RoadNetworkError('accepted_labels must be a collection of session/station_id strings')
    accepted = None if accepted_labels is None else set(accepted_labels)
    roads, turns = _indices(network)
    required = set(required_item_keys(network))
    items = {}
    for road in network['roads']:
        for direction in road['allowed_directions']:
            key = f"road:{road['id']}:{direction}"
            items[key] = {'kind': 'road', 'road_id': road['id'], 'direction': direction}
    for turn in network['turns']:
        items['turn:' + turn['id']] = {'kind': 'turn', 'turn_id': turn['id']}
    for key, item in items.items():
        item.update(required=key in required, minimum_physical_stations=MINIMUM_PHYSICAL_STATIONS[role],
                    assigned_station_labels=[], eligible_station_labels=[], physical_station_ids=[])
    invalid, seen, physical = [], set(), defaultdict(set)
    sequences = defaultdict(list)
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            invalid.append({'reason': 'invalid_station_record', 'index': index})
            continue
        session, station_id = record.get('session'), record.get('station_id')
        if (not isinstance(session, str) or not session or not isinstance(station_id, str) or not station_id or
                '/' in session or '/' in station_id):
            invalid.append({'reason': 'invalid_station_identity', 'index': index})
            continue
        label = session + '/' + station_id
        if label in seen:
            invalid.append({'reason': 'duplicate_station_identity', 'station': label})
            continue
        seen.add(label)
        try:
            assignment = _assignment(roads, turns, record.get('coverage'))
        except RoadNetworkError as error:
            invalid.append({'reason': 'invalid_coverage_assignment', 'station': label, 'detail': str(error)})
            sequences[session].append((label, None))
            continue
        sequences[session].append((label, assignment))
        key = assignment['key']
        items[key]['assigned_station_labels'].append(label)
        physical_id = record.get('physical_station_id')
        if not isinstance(physical_id, str) or not physical_id.strip():
            invalid.append({'reason': 'missing_physical_station_identity', 'station': label})
            continue
        if physical_id != physical_id.strip():
            invalid.append({'reason': 'invalid_physical_station_identity', 'station': label,
                            'detail': 'physical_station_id must not have leading or trailing whitespace'})
            continue
        if accepted is None or label in accepted:
            items[key]['eligible_station_labels'].append(label)
            physical[key].add(physical_id)
    if accepted is not None and accepted - seen:
        invalid.append({'reason': 'unknown_accepted_station', 'stations': sorted(accepted - seen)})
    transitions = []
    if role == 'mapping':
        for session, sequence in sequences.items():
            for (left_label, left), (right_label, right) in zip(sequence, sequence[1:]):
                if left is None or right is None or left['key'] == right['key']:
                    continue
                reason = _transition(left, right, turns)
                transition = {'session': session, 'from_station': left_label, 'to_station': right_label,
                              'from_item': left['key'], 'to_item': right['key'], 'passed': reason is None}
                transitions.append(transition)
                if reason:
                    invalid.append({'reason': reason, **transition})
    missing = []
    for key, item in items.items():
        item['physical_station_ids'] = sorted(physical[key])
        item['physical_station_count'] = len(physical[key])
        item['passed'] = not item['required'] or len(physical[key]) >= MINIMUM_PHYSICAL_STATIONS[role]
        if not item['passed']:
            missing.append({'key': key, 'required_physical_stations': MINIMUM_PHYSICAL_STATIONS[role],
                            'observed_physical_stations': len(physical[key]),
                            'missing_physical_stations': MINIMUM_PHYSICAL_STATIONS[role] - len(physical[key])})
    passed = not invalid and not missing
    return {'schema_version': 1, 'role': role, 'passed': passed, 'declared_coverage_passed': passed,
            'minimum_physical_stations_per_required_item': MINIMUM_PHYSICAL_STATIONS[role],
            'required_item_keys': [key for key in items if key in required],
            'missing': missing, 'invalid': invalid, 'per_item_counts': items,
            'mapping_continuity_checked': role == 'mapping', 'transitions': transitions,
            'accepted_filter_applied': accepted is not None,
            'stations_considered': len(records),
            'actual_heading_verified': False, 'physical_road_coverage_verified': False,
            'traffic_rules_verified': False, 'uses_semantics_for_registration': False,
            'normalized_network_sha256': hashlib.sha256(json.dumps(network, sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest(),
            'scope': 'operator-declared directed collection items and sample counts only; not measured road, view or route coverage',
            'limitations': [
                'Labels cannot establish actual LiDAR heading, travel direction or legality of unrecorded transit.',
                'Repeated contiguous road labels cannot distinguish adjacent stops from a new traversal; organize separate passes as separate sessions.',
                'Distinct physical IDs are declarations, not surveyed positions; retained geometry gates and source-independence checks remain necessary.',
                'Presence of samples does not cover an entire road; divide long roads into meaningful collection segments and inspect actual point visibility.',
            ]}
