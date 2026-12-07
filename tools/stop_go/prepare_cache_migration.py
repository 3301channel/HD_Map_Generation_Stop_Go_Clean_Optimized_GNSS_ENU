#!/usr/bin/env python3
"""Prepare a checksummed removal-only cache; never launches registration."""
import argparse
from pathlib import Path

from candidate_cache_migration import prepare_migration
from validation_provenance import digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-report', required=True, type=Path)
    parser.add_argument('--exclude-bag', required=True, action='append', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--compatibility-policy', type=Path)
    args = parser.parse_args(argv)
    path = prepare_migration(args.build_report, args.exclude_bag, args.output_dir, args.compatibility_policy)
    print(str(path), flush=True)
    print('SHA256=' + digest(path), flush=True)
    print('Prepared measured evidence only; graph acceptance and final checks still required.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
