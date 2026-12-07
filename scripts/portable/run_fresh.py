#!/usr/bin/env python3
"""Build selected raw ROS 2 bags afresh, then jointly optimize and fuse in ENU.

Use run_fresh.sh to source ROS 2 Humble and select the project Python environment.
This entry never resumes an old result or imports an old registration cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--backend', required=True, choices=('cpu', 'gpu'),
                        help='explicit registration/validation backend; no automatic fallback')
    result.add_argument('--data-root', required=True, type=Path,
                        help='directory containing the selected run directories and raw bags')
    result.add_argument('--output', required=True, type=Path,
                        help='new parent directory for geometry/ and gnss_joint_enu/; must not exist')
    selection = result.add_mutually_exclusive_group()
    selection.add_argument('--runs', nargs='+', metavar='RUN',
                           help='explicit run names, for example --runs run01 run05_rtk')
    selection.add_argument('--runs-config', type=Path,
                           help='JSON {"runs": [...]} (default: config/migration_runs.json)')
    calibration = result.add_mutually_exclusive_group(required=True)
    calibration.add_argument('--use-recorded-gnss', action='store_true',
                             help='use the bundled measured CGCS2000 calibration for the original recorded dataset')
    calibration.add_argument('--gnss-config', type=Path,
                             help='explicit GNSS configuration for this dataset/mounting; datum and lever arm must be confirmed')
    result.add_argument('--check', action='store_true',
                        help='verify environment, bundle, calibration and bag metadata only; create no output or manifest')
    result.add_argument('--gnss-weight-policy', choices=('fixed', 'geometry-backoff'), default='fixed',
                        help='preserve original fixed-weight default; optional bounded geometry-only backoff')
    return result


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def overlaps(first, second):
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def run(command, environment):
    command = [str(value) for value in command]
    print('+ ' + shlex.join(command), flush=True)
    subprocess.run(command, env=environment, cwd=PROJECT, check=True)


def runtime_environment(args, runs_text, gnss_path):
    environment = os.environ.copy()
    cpus = os.cpu_count() or 1
    environment.update(BACKEND=args.backend, DATA_ROOT=str(args.data_root),
                       PYTHON_EXECUTABLE=sys.executable, RUNS=runs_text,
                       GNSS_CONFIG=str(gnss_path), AUTO_EXCLUDE_FAILED_STATIONS='0',
                       PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    defaults = dict(IMPORT_WORKERS=str(min(4, cpus)),
                    REGISTRATION_WORKERS='1' if args.backend == 'gpu' else str(min(16, cpus)),
                    COARSE_WORKERS='2' if args.backend == 'gpu' else '0',
                    GPU_CACHE_TARGETS='4', AUTO_CONNECTIVITY='1', AUTO_STATIONARY_CROP='1',
                    AUTO_CONNECTIVITY_MAX_PAIRS='64', AUTO_CONNECTIVITY_ROUNDS='2',
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                    NUMEXPR_NUM_THREADS='1', MALLOC_ARENA_MAX='2')
    for key, value in defaults.items():
        environment.setdefault(key, value)
    for key in ('IMPORT_WORKERS', 'REGISTRATION_WORKERS', 'GPU_CACHE_TARGETS',
                'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        require(environment[key].isdigit() and int(environment[key]) > 0, key + ' must be positive')
    require(environment['COARSE_WORKERS'].isdigit(), 'COARSE_WORKERS must be nonnegative')
    require(args.backend == 'gpu' or environment['COARSE_WORKERS'] == '0',
            'CPU mode requires COARSE_WORKERS=0; remove any earlier GPU override')
    require(args.backend == 'cpu' or environment['REGISTRATION_WORKERS'] == '1',
            'GPU mode requires REGISTRATION_WORKERS=1; remove any earlier CPU override')
    for key in ('AUTO_CONNECTIVITY', 'AUTO_STATIONARY_CROP'):
        require(environment[key] in ('0', '1'), key + ' must be 0 or 1')
    return environment, list(defaults) + ['BACKEND', 'DATA_ROOT', 'PYTHON_EXECUTABLE', 'RUNS',
                                        'GNSS_CONFIG', 'AUTO_EXCLUDE_FAILED_STATIONS']


def accepted_georeference(report_path, geometry, expected_gnss):
    report = read_json(report_path)
    require(report.get('stage') == 'complete' and
            report.get('status') == 'georeferenced_candidate_map_complete',
            'Geometry/georeference did not complete with accepted geographic validation; '
            'GNSS joint ENU will not run. Inspect ' + str(report_path))
    require(report.get('gnss', {}).get('config_sha256') == expected_gnss['sha256'],
            'Fresh build consumed a different GNSS configuration than the recorded launch')
    binding = report.get('georeference', {})
    require(binding.get('accepted') is True and binding.get('status') == 'accepted',
            'The fresh build report does not bind an accepted georeference')
    require(isinstance(binding.get('path'), str) and binding['path'],
            'The fresh build report does not specify its actual georeference path')
    geo_path = Path(binding['path']).expanduser().resolve()
    require(geo_path.is_relative_to(geometry), 'Georeference path is outside this fresh geometry build')
    require(digest(geo_path) == binding.get('sha256'), 'Fresh georeference checksum mismatch')
    geo = read_json(geo_path)
    require(geo.get('accepted') is True and geo.get('status') == 'accepted' and
            geo.get('mode') == 'rigid3d' and geo.get('scale') == 1.,
            'Fresh georeference is not an accepted unit-scale rigid 3D association')
    require(geo.get('lever_arm_lidar_m') == expected_gnss['lever_arm_lidar_m'] and
            geo.get('datum') == expected_gnss['datum'],
            'Fresh georeference lever arm differs from the selected measured calibration')
    return geo_path


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        args.data_root = args.data_root.expanduser().resolve()
        requested_output = args.output.expanduser()
        require(not requested_output.is_symlink(), 'Output must not be a symbolic link')
        args.output = requested_output.resolve()
        require(args.data_root.is_dir(), 'Data root does not exist: ' + str(args.data_root))
        require(not args.output.exists(), 'Choose a new, nonexistent output directory: ' + str(args.output))
        for protected in (PROJECT, args.data_root):
            require(not overlaps(args.output, protected), 'Output overlaps project or raw data: ' + str(protected))
        gnss_path = (args.gnss_config or PROJECT / 'config/gnss_measured.json').expanduser().resolve()
        require(not overlaps(args.output, gnss_path), 'Output overlaps the selected GNSS configuration')
        runs_config = (args.runs_config or PROJECT / 'config/migration_runs.json').expanduser().resolve()
        require(not overlaps(args.output, runs_config), 'Output overlaps the run selection configuration')

        # Dependency checks precede imports of numerical and ROS-aware project modules.
        environment = os.environ.copy()
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        run([sys.executable, '-B', PROJECT / 'scripts/portable/verify_bundle.py'], environment)
        run([sys.executable, '-B', PROJECT / 'scripts/portable/check_environment.py',
             '--backend', args.backend], environment)
        sys.path.insert(0, str(PROJECT / 'tools/stop_go'))
        from capture_run_selection import discover_selected_runs, resolve_runs_text
        from gnss_station_anchors import validate_config
        runs_text = resolve_runs_text(runs_config, override=' '.join(args.runs) if args.runs else None)
        require(runs_text is not None, 'Portable runs must be an explicit nonempty list; runs:null is not permitted')
        records, selected = discover_selected_runs(args.data_root, runs_text, lidar_topic='/rslidar_points')
        require(records, 'No indexed LiDAR bags were found for the selected runs')
        counts = Counter(record['session'] for record in records)
        require(all(counts[name] > 0 for name in selected), 'Every selected run must contain at least one indexed LiDAR bag')
        gnss = validate_config(read_json(gnss_path))
        require(gnss['datum_confirmed'] and gnss['lever_arm_confirmed'],
                'GNSS datum and measured LiDAR-to-antenna lever arm must both be confirmed for this dataset')
        environment, recorded_keys = runtime_environment(args, runs_text, gnss_path)
        geometry = args.output / 'geometry'
        joint = args.output / 'gnss_joint_enu'
        launch = dict(schema_version=1, status='checked' if args.check else 'starting',
                      started_utc=datetime.now(timezone.utc).isoformat(), backend=args.backend,
                      data_root=str(args.data_root), selected_runs=selected, indexed_bags=dict(counts),
                      output=str(args.output), geometry_output=str(geometry), joint_enu_output=str(joint),
                      gnss_config=dict(path=str(gnss_path), sha256=digest(gnss_path),
                                       datum=gnss['datum'], lever_arm_lidar_m=gnss['lever_arm_lidar_m'],
                                       recorded_calibration_explicitly_selected=args.use_recorded_gnss),
                      run_selection_source='--runs' if args.runs else str(runs_config),
                      source_snapshot_sha256=digest(PROJECT / 'source_snapshot.json'),
                      environment={key: environment[key] for key in recorded_keys},
                      gnss_weight_policy=args.gnss_weight_policy, old_results_or_cache_reused=False,
                      automatic_failed_station_exclusion=False)
        print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
        if args.check:
            print('Preflight complete: metadata only; no output or manifest created.', flush=True)
            return 0

        # No directories or manifests are created before all the above checks pass.
        args.output.mkdir(parents=True, exist_ok=False)
        launch_path = args.output / 'launch.json'
        def save_launch():
            launch_path.write_text(json.dumps(launch, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        save_launch()
        try:
            run(['bash', PROJECT / 'scripts/build_all_runs.sh', geometry], environment)
            source_report = geometry / 'build_report.json'
            geo_path = accepted_georeference(source_report, geometry, launch['gnss_config'])
            launch.update(status='gnss_joint_running', source_build_report=str(source_report),
                          reference_georeference=str(geo_path))
            save_launch()
            run([sys.executable, '-B', '-u', PROJECT / 'tools/stop_go/build_gnss_joint_map.py',
                 '--source-build-report', source_report, '--reference-georeference', geo_path,
                 '--output-dir', joint, '--lever-arm', *map(str, gnss['lever_arm_lidar_m']),
                 '--gnss-weight-policy', args.gnss_weight_policy], environment)
            final_report = read_json(joint / 'build_report.json')
            require(final_report.get('stage') == 'complete' and
                    final_report.get('status') == 'georeferenced_candidate_map_complete',
                    'GNSS joint process exited without a complete accepted report')
            launch.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
                          final_build_report=str(joint / 'build_report.json'),
                          files=final_report.get('files', {}),
                          map_coordinate_info=final_report.get('map_coordinate_info'))
            save_launch()
        except (Exception, KeyboardInterrupt) as error:
            launch.update(status='failed', error=str(error) or 'interrupted',
                          finished_utc=datetime.now(timezone.utc).isoformat())
            save_launch()
            raise
        print('Fresh GNSS joint ENU candidate map complete: ' + str(joint / 'build_report.json'), flush=True)
        return 0
    except subprocess.CalledProcessError as error:
        print('Fresh build stopped: subprocess exit ' + str(error.returncode), file=sys.stderr, flush=True)
        return error.returncode if error.returncode > 0 else 1
    except (OSError, ValueError, KeyError, TypeError, ImportError, KeyboardInterrupt) as error:
        print('Fresh build stopped: ' + (str(error) or 'interrupted'), file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
