#!/usr/bin/env python3
"""Create a reviewable subsampling manifest without modifying any ROS 2 bags."""
import argparse
from collections import OrderedDict
from pathlib import Path
import json

from import_vehicle_bags import discover_bags, verify_capture_inputs
from road_network import audit_coverage


def select_records(records, stride, keep, keep_endpoints=True, preserve_turns=True):
    if stride < 1:
        raise ValueError('station stride must be >= 1')
    grouped = OrderedDict()
    available = {f'{r["session"]}/{r["station_id"]}' for r in records}
    missing = set(keep) - available
    if missing:
        raise ValueError(f'unknown --keep stations: {sorted(missing)}; inspect --discover-only inventory')
    for record in records:
        grouped.setdefault(record['session'], []).append(record)
    selected = []
    for session, values in grouped.items():
        for index, record in enumerate(values):
            key = session + '/' + record['station_id']
            coverage = record.get('coverage')
            is_turn = isinstance(coverage, dict) and 'turn_id' in coverage
            # Both ends of each contiguous declared segment keep the evidence
            # immediately before/after a road or turn transition.
            boundary = (index == 0 or index == len(values) - 1 or
                        coverage != values[index - 1].get('coverage') or
                        coverage != values[index + 1].get('coverage'))
            if (index % stride == 0 or key in keep or (keep_endpoints and boundary) or
                    (preserve_turns and is_turn)):
                selected.append({name: record[name] for name in (
                    'bag', 'session', 'station_id', 'physical_station_id', 'lidar_topic',
                    'coverage') if name in record})
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag_root', nargs='?', type=Path)
    parser.add_argument('--manifest', type=Path, help='source manifest instead of directory discovery')
    parser.add_argument('--road-network', type=Path)
    parser.add_argument('--output-manifest', type=Path, required=True)
    parser.add_argument('--station-stride', type=int, default=1)
    parser.add_argument('--keep', action='append', default=[], metavar='SESSION/STATION_ID',
                        help='retain an extra turn/bridge station; repeat for multiple stations')
    parser.add_argument('--keep-endpoints', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--preserve-turns', action=argparse.BooleanOptionalAction, default=True,
                        help='retain every turn-labelled stop (default); disabling does not bypass coverage audit')
    parser.add_argument('--lidar-topic', default='/rslidar_points')
    args = parser.parse_args(argv)
    try:
        if (args.bag_root is None) == (args.manifest is None):
            raise ValueError('provide exactly one of BAG_ROOT or --manifest')
        records, context = discover_bags(args.bag_root, args.manifest, args.lidar_topic,
                                        road_network=args.road_network, with_context=True)
        selected = select_records(records, args.station_stride, args.keep, args.keep_endpoints,
                                  args.preserve_turns)
        output = args.output_manifest.expanduser().resolve()
        if output.exists():
            raise ValueError(f'output already exists: {output}')
        if any((parent / 'metadata.yaml').is_file() for parent in output.parents):
            raise ValueError('manifest must not be written inside an input bag')
        payload = {'schema_version': 1, 'selection': {
            'source_bags': len(records), 'selected_bags': len(selected),
            'station_stride': args.station_stride, 'keep': args.keep,
            'keep_endpoints': args.keep_endpoints, 'preserve_turns': args.preserve_turns,
            'capture_manifest': context['manifest'],
            'note': 'Subsampling is a pilot experiment, not independent validation. Declared coverage does not establish geometric overlap.'},
            'bags': selected}
        passed = True
        if context['network'] is not None:
            payload['road_network'] = context['road_network']['path']
            payload['selection']['road_network'] = context['road_network']
            before = audit_coverage(context['network'], records, 'mapping')
            after = audit_coverage(context['network'], selected, 'mapping')
            payload['selection']['declared_coverage_before'] = before
            payload['selection']['declared_coverage_after'] = after
            passed = before['passed'] and after['passed']
            payload['selection']['status'] = 'declared_coverage_passed' if passed else 'declared_coverage_failed'
        else:
            payload['selection']['status'] = 'legacy_unscoped_trial'
        verify_capture_inputs(context)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        print(f'Selected {len(selected)}/{len(records)} bags: {output}')
        if not passed:
            print('Declared coverage audit failed; inspect selection.declared_coverage_before/after before using this trial.')
        return 0 if passed else 1
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Trial preparation failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
