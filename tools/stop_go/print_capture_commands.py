#!/usr/bin/env python3
"""Print the ordered tripod capture checklist for an acquisition session."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    parser.add_argument('session', choices=['run01', 'run02', 'run03'])
    parser.add_argument('--capture-seconds', type=float, default=5.0)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    stations = {item['station_id']: item for item in plan['physical_stations']}
    order = plan['sessions'][args.session]['order']
    print(f'# {args.session}: {len(order)} physical stations')
    for index, station_id in enumerate(order, 1):
        item = stations[station_id]
        print(f'# {index:03d}/{len(order):03d} {station_id}; '
              f'CARLA reference=({item["x"]:.2f}, {item["y"]:.2f}), '
              f'yaw={item["reference_yaw_deg"]:.1f} deg')
        print(f'./scripts/capture_station.sh {args.session} {station_id} '
              f'{args.capture_seconds:g}')


if __name__ == '__main__':
    main()
