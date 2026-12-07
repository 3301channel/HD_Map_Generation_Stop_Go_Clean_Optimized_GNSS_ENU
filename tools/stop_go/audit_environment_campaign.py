#!/usr/bin/env python3
"""Check that mapping and retest captures contain usable environment provenance."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('session_dirs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-session', action='append', default=['run01', 'run02'])
    parser.add_argument('--minimum-distinct-condition-sets', type=int, default=2)
    args = parser.parse_args()
    rows = []
    for directory in args.session_dirs:
        path = directory / 'captures.jsonl'
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    sessions = Counter(row.get('session') for row in rows)
    condition_sets = {
        tuple((row.get('environment') or {}).get(key, 'unknown')
              for key in ('weather', 'lighting', 'traffic', 'surface'))
        for row in rows}
    unknown = sum('unknown' in values for values in condition_sets)
    failures = []
    for session in set(args.require_session):
        if sessions[session] == 0:
            failures.append(f'missing_{session}')
    if unknown:
        failures.append('unknown_environment_tags')
    if len(condition_sets) < args.minimum_distinct_condition_sets:
        failures.append('insufficient_condition_diversity')
    report = {
        'schema_version': 1, 'captures': len(rows), 'sessions': dict(sessions),
        'condition_sets': [dict(zip(
            ('weather', 'lighting', 'traffic', 'surface'), values))
            for values in sorted(condition_sets)],
        'checks': {'passed': not failures, 'failures': failures},
        'note': ('This gate verifies provenance coverage. It does not replace '
                 'held-out geometry or vehicle NDT validation.'),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
