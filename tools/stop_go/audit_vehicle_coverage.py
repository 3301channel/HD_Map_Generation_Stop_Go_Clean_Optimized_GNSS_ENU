#!/usr/bin/env python3
"""Check declared road/direction/turn capture coverage before point-cloud processing.

This metadata-only audit cannot certify actual headings, physical road coverage,
geometric overlap, localization performance, or compliance with traffic rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from import_vehicle_bags import discover_bags, verify_capture_inputs
from road_network import audit_coverage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--road-network', type=Path)
    parser.add_argument('--role', choices=('mapping', 'validation'), default='mapping')
    parser.add_argument('--lidar-topic', default='/rslidar_points')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='new directory for coverage_report.json and discovered inventory')
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    report_path = None
    report = {'schema_version': 1, 'status': 'failed', 'passed': False,
              'declared_coverage_passed': False, 'role': args.role,
              'scope': 'operator-declared sampling metadata only; no point-cloud registration',
              'actual_heading_verified': False, 'physical_road_coverage_verified': False,
              'traffic_rules_verified': False}
    try:
        if any((parent / 'metadata.yaml').is_file() for parent in (output, *output.parents)):
            raise ValueError('output directory must not be inside an input bag')
        output.mkdir(parents=True, exist_ok=False)
        report_path = output / 'coverage_report.json'
        records, context = discover_bags(manifest=args.manifest, lidar_topic=args.lidar_topic,
                                        road_network=args.road_network, with_context=True)
        if context['network'] is None:
            raise ValueError('coverage audit requires manifest road_network or --road-network')
        report.update(audit_coverage(context['network'], records, args.role))
        report.update(capture_manifest=context['manifest'], road_network=context['road_network'],
                      bags=records, status=('declared_coverage_passed' if report['passed']
                                             else 'declared_coverage_failed'))
        verify_capture_inputs(context)
    except (ValueError, OSError, KeyError, TypeError) as error:
        if report_path is None:
            parser.exit(1, f'Coverage audit failed: {error}\n')
        report.update(status='failed', passed=False, declared_coverage_passed=False, error=str(error))
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(report_path)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
