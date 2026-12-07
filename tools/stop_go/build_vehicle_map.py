#!/usr/bin/env python3
"""Build a local candidate map from one stationary ROS 2 bag per vehicle stop."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
from validation_provenance import read_bound_json


def positive_integer(value):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError('must be a positive integer') from error
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bag_root', nargs='?', type=Path,
                   help='recursively scan ROS 2 bag directories; run01/run02 subdirectories are sessions')
    p.add_argument('--manifest', type=Path, help='explicit bag order/session/physical station assignments')
    p.add_argument('--cache-migration', type=Path,
                   help='verified removal-only migration package; reuse its station clouds, GNSS anchors and exact pair rows')
    p.add_argument('--cache-migration-sha256',
                   help='required SHA-256 binding for --cache-migration')
    p.add_argument('--road-network', type=Path,
                   help='optional declared directed road/turn sampling plan; never used as a registration pose prior')
    p.add_argument('--output-dir', type=Path, required=True, help='new, non-existing result directory')
    p.add_argument('--lidar-topic', default='/rslidar_points')
    p.add_argument('--motion-priors', type=Path,
                   help='explicit measured/declared pairwise coarse motion bounds; never inferred from bag names')
    p.add_argument('--gnss-config', type=Path,
                   help='extract fixed GNSS anchors and georeference the unchanged local map after fusion')
    p.add_argument('--auto-capture-segments', action=argparse.BooleanOptionalAction, default=True,
                   help='identify provisional capture breaks and enable cross-segment retrieval (joint graph)')
    p.add_argument('--extract-only', action='store_true', help='also works with a single test bag')
    p.add_argument('--discover-only', action='store_true', help='inventory bags without extracting points')
    p.add_argument('--require-extended-fields', action='store_true',
                   help='reject PointCloud2 messages missing ring, timestamp or feature')
    for name, default in (
            ('voxel-size', .05), ('minimum-range', 1.5), ('maximum-range', 100.),
            ('temporal-support-voxel', .10), ('temporal-window', .5),
            ('minimum-temporal-fraction', .5), ('trim-start', 0.), ('trim-end', 0.),
            ('maximum-duration', 0.),
            ('coarse-voxel', .40), ('fine-voxel', .15),
            ('coarse-max-correspondence', 1.20), ('fine-max-correspondence', .40),
            ('minimum-fitness', .35), ('maximum-rmse', .25),
            ('maximum-reciprocal-translation', .10), ('maximum-reciprocal-rotation', .50),
            ('minimum-information-ratio', 1e-6), ('maximum-post-translation', .30),
            ('minimum-observability-ratio', 1e-4),
            ('ambiguity-translation', .5), ('ambiguity-rotation', 5.), ('ambiguity-score-margin', .05),
            ('maximum-post-rotation', 1.50), ('loop-radius', 20.),
            ('archive-voxel', .05), ('static-voxel', .10), ('ndt-point-leaf', .15),
            ('minimum-viewpoint-baseline', 1.), ('maximum-static-spread', .05),
            ('support-radius', .12), ('support-normal-angle-deg', 30.),
            ('minimum-station-coverage', .2), ('conflict-radius', .30),
            ('maximum-conflict-fraction', .05)):
        p.add_argument('--' + name, type=float, default=default)
    for name, default in (
            ('minimum-temporal-windows', 3), ('minimum-sessions', 1),
            ('minimum-physical-stations', 2), ('descriptor-top-k', 3),
            ('bootstrap-top-k', 5), ('cache-size', 12),
            ('local-neighbor-span', 3), ('minimum-static-points', 500)):
        p.add_argument('--' + name, type=int, default=default)
    from auto_connectivity_runtime import add_arguments
    add_arguments(p)
    p.add_argument('--auto-stationary-crop', action=argparse.BooleanOptionalAction, default=True,
                   help='audit low-persistence bags and use only a proven stable prefix; uncertain cases are not cropped')
    p.add_argument('--graph-selection', choices=['incremental', 'joint'], default='joint')
    p.add_argument('--global-search', choices=['fpfh', 'height-yaw'], default='height-yaw',
                   help='height-yaw adds approximate Z-up geometric proposals, refined in full SE(3)')
    p.add_argument('--ray-consistency', action=argparse.BooleanOptionalAction, default=True,
                   help='reject station registrations contradicting dense measured ray neighborhoods')
    p.add_argument('--stable-structure-constraints', action=argparse.BooleanOptionalAction, default=None,
                   help='conditional directional surface refinement within a connected joint graph')
    p.add_argument('--maximum-structure-pairs', type=int, default=12)
    p.add_argument('--maximum-ray-contradiction', type=float, default=.05)
    p.add_argument('--minimum-ray-support', type=int, default=200)
    p.add_argument('--minimum-ray-contradictions', type=int, default=20)
    p.add_argument('--height-yaw-candidates', type=int, default=24)
    p.add_argument('--joint-exhaustive-cross-pairs', type=int, default=100)
    p.add_argument('--joint-maximum-models', type=int, default=4096)
    p.add_argument('--registration-workers', type=int, default=1)
    p.add_argument('--coarse-workers', type=int, default=0,
                   help='optional CPU proposal producers for GPU registration (0 disables pipeline)')
    p.add_argument('--import-workers', type=positive_integer, default=1,
                   help='parallel stationary-bag import processes, independent of registration workers (default: 1)')
    p.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu',
                   help='cpu baseline or GPU fine normals/GICP/validation backend (default: cpu)')
    p.add_argument('--validation-backend', choices=['cpu', 'cuda-f64'], default=None,
                   help=argparse.SUPPRESS)
    p.add_argument('--gpu-cache-targets', type=positive_integer, default=4,
                   help='maximum cached CUDA validation targets (default: 4); GPU requires one registration worker')
    p.add_argument('--closed', action='store_true',
                   help='add first/last station candidates for each loop; matches still must pass gates')
    return p


def options(args, names):
    result = []
    for name in names.split():
        result.extend(['--' + name, str(getattr(args, name.replace('-', '_')))])
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify_migrated_build_arguments(args, migration):
    """A migration resumes the recorded build; it is not a parameter override."""
    if args.bag_root is not None or args.manifest is None:
        raise ValueError('cache migration requires its exact filtered --manifest')
    if args.extract_only or args.discover_only or args.graph_selection != 'joint':
        raise ValueError('cache migration requires a complete joint map build')
    for argument, field in (('manifest', 'filtered_capture_manifest'),
                            ('gnss_config', 'filtered_gnss_config')):
        value, binding = getattr(args, argument), migration.get(field)
        if bool(value) != bool(binding) or (binding and
                Path(value).resolve() != Path(binding['path']).resolve()):
            raise ValueError(f'cache migration requires its exact filtered --{argument.replace("_", "-")}')
    original = migration['build_parameters']
    source_binding = migration['source_build_report']
    source_build, unused = read_bound_json(source_binding['path'], source_binding['sha256'],
                                           'migration source build report')
    if original != source_build.get('parameters'):
        raise ValueError('migration build parameters differ from the bound source build')
    replaced = {'bag_root', 'manifest', 'output_dir', 'gnss_config',
                'cache_migration', 'cache_migration_sha256'}
    for name, value in vars(args).items():
        if name in replaced:
            continue
        if name not in original:
            raise ValueError(f'original build does not record parameter: {name}')
        current = str(value) if isinstance(value, Path) else value
        if current != original[name]:
            raise ValueError(f'cache migration must preserve original build parameter: {name}')
    output = args.output_dir.expanduser().resolve()
    protected = [Path(args.cache_migration).resolve().parent,
                 Path(migration['source_build_report']['path']).resolve().parent]
    protected.extend(Path(path).resolve() for path in migration['retained_input_bag_paths'])
    if any(output == root or output.is_relative_to(root) for root in protected):
        raise ValueError('migration output must be outside the source results, package and input bags')


def verify_motion_prior_binding(report, registration):
    prior = report.get('motion_priors')
    if prior is None:
        return
    # Check both the current frozen file and what registration actually read;
    # checking only the file misses a modification followed by restoration.
    consumed = registration.get('motion_priors') or {}
    if (digest(prior['path']) != prior['sha256'] or
            consumed.get('sha256') != prior['sha256'] or not consumed.get('enabled')):
        raise ValueError('motion priors changed during building or registration consumed a different file')


def verify_station_pose_binding(report, fusion):
    """Bind original sensor origins to the poses actually consumed by fusion."""
    expected = report.get('station_poses_sha256')
    if (not expected or digest(report['station_poses']) != expected or
            fusion.get('station_poses_sha256') != expected or
            Path(fusion.get('station_poses', '')).resolve() != Path(report['station_poses']).resolve()):
        raise ValueError('station poses changed during building or fusion consumed a different pose table')


def verify_road_network_binding(report, imported):
    binding = report.get('road_network')
    if binding is None:
        if imported.get('road_network') is not None:
            raise ValueError('import consumed a road network absent from the frozen build')
        return
    consumed = imported.get('road_network') or {}
    if (digest(binding['path']) != binding['sha256'] or consumed.get('sha256') != binding['sha256'] or
            Path(consumed.get('path', '')).resolve() != Path(binding['path']).resolve()):
        raise ValueError('road network changed or import consumed a different sampling plan')


def attach_georeference(report, artifact_path, exit_code):
    """A local candidate map is not a verified geographic map until this passes."""
    artifact, artifact_hash = read_bound_json(artifact_path)
    expected = {
        'station_poses': report['station_poses'],
        'static_map': report['files']['static_map'],
        'anchors': report['gnss']['anchors'],
    }
    bindings = artifact.get('bindings', {})
    for name, path in expected.items():
        binding = bindings.get(name, {})
        if (Path(binding.get('path', '')).resolve() != Path(path).resolve() or
                binding.get('sha256') != digest(path)):
            raise ValueError(f'georeference {name} binding differs from this map build')
    if exit_code == 0:
        if artifact.get('accepted') is not True:
            raise ValueError('georeference exited successfully without accepted validation')
        report['status'] = 'georeferenced_candidate_map_complete'
        report['coordinate_frame'] = (f"local map in metres; verified rigid {artifact.get('datum', 'undeclared')} "
                                      'ENU transform in georeference artifact')
    elif exit_code == 2:
        if artifact.get('accepted') is not False or artifact.get('status') != 'pending_calibration':
            raise ValueError('invalid pending georeference result')
        report['status'] = 'candidate_map_complete_georeference_pending'
    else:
        raise ValueError('rejected georeference cannot be reported as complete')
    report['georeference'] = {'path': str(artifact_path), 'sha256': artifact_hash,
                              'accepted': artifact['accepted'], 'status': artifact.get('status')}


def main():
    p = parser()
    args = p.parse_args()
    from auto_connectivity_runtime import validate_arguments
    try:
        validate_arguments(args)
    except ValueError as error:
        p.error(str(error))
    if args.backend == 'gpu':
        if args.validation_backend == 'cpu':
            p.error('--backend gpu requires --validation-backend cuda-f64; omit the diagnostic override')
        args.validation_backend = 'cuda-f64'
    elif args.validation_backend in (None, 'cpu'):
        args.validation_backend = 'cpu'
    else:
        p.error('GPU validation requires --backend gpu')
    if args.backend == 'gpu' and args.registration_workers != 1:
        p.error('--backend gpu requires --registration-workers 1; '
                'multiple registration processes must not each allocate a CUDA cache')
    if args.validation_backend == 'cuda-f64' and args.registration_workers != 1:
        p.error('--validation-backend cuda-f64 requires --registration-workers 1; '
                'multiple registration processes must not each allocate a CUDA cache')
    if args.stable_structure_constraints is None:
        args.stable_structure_constraints = args.graph_selection == 'joint'
    elif args.stable_structure_constraints and args.graph_selection != 'joint':
        p.error('--stable-structure-constraints requires --graph-selection joint')
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            p.error(f'--{name.replace("_", "-")} must be finite')
    migration = None
    if bool(args.cache_migration) != bool(args.cache_migration_sha256):
        p.error('--cache-migration and --cache-migration-sha256 are required together')
    if args.cache_migration:
        from candidate_cache_migration import verify_cache_migration
        try:
            args.cache_migration = args.cache_migration.expanduser().resolve()
            migration = verify_cache_migration(args.cache_migration,
                expected_sha256=args.cache_migration_sha256, current_project=HERE.parents[1])
            verify_migrated_build_arguments(args, migration)
        except (ValueError, OSError, KeyError, TypeError) as error:
            p.error(f'invalid cache migration: {error}')
    if (args.bag_root is None) == (args.manifest is None):
        p.error('provide exactly one of BAG_ROOT or --manifest')
    source = (args.manifest or args.bag_root).expanduser().resolve()
    if not source.exists():
        p.error(f'input does not exist: {source}')
    from import_vehicle_bags import resolve_road_network, discover_bags
    from road_network import audit_coverage
    try:
        network, network_audit = resolve_road_network(args.manifest, args.road_network)
        network_bytes = Path(network_audit['path']).read_bytes() if network_audit else None
        if network_bytes is not None and hashlib.sha256(network_bytes).hexdigest() != network_audit['sha256']:
            raise ValueError('road network changed while freezing its declared sampling rules')
    except (ValueError, OSError, KeyError, TypeError) as error:
        p.error(f'invalid road-network configuration: {error}')
    if not 0 <= args.maximum_ray_contradiction <= 1 or min(args.minimum_ray_support, args.minimum_ray_contradictions) < 1:
        p.error('ray contradiction fraction must be in [0,1] and evidence counts positive')
    if min(args.registration_workers, args.joint_maximum_models, args.joint_exhaustive_cross_pairs) < 1:
        p.error('registration workers and joint search budgets must be positive')
    if args.coarse_workers < 0 or (args.coarse_workers and
            (args.backend != 'gpu' or args.registration_workers != 1 or args.graph_selection != 'joint')):
        p.error('coarse-workers must be nonnegative; pipeline requires GPU, one registration worker and joint graph')
    if (args.auto_capture_segments and args.graph_selection != 'joint'
            and not (args.extract_only or args.discover_only)):
        p.error('--auto-capture-segments requires --graph-selection joint; disable explicitly for legacy incremental mode')
    if not 1 <= args.height_yaw_candidates <= 128:
        p.error('height-yaw-candidates must be between 1 and 128')
    prior_bytes = None
    if args.motion_priors:
        args.motion_priors = args.motion_priors.expanduser().resolve()
        try:
            prior_bytes = args.motion_priors.read_bytes()
            prior_description = json.loads(prior_bytes)
        except (OSError, ValueError) as error:
            p.error(f'cannot read --motion-priors: {error}')
        if not isinstance(prior_description, dict):
            p.error('--motion-priors must contain a JSON object')
        if args.extract_only or args.discover_only:
            p.error('--motion-priors applies only to complete map builds')
    gnss_bytes = None
    if args.gnss_config:
        from gnss_station_anchors import validate_config
        args.gnss_config = args.gnss_config.expanduser().resolve()
        try:
            gnss_bytes = args.gnss_config.read_bytes()
            validate_config(json.loads(gnss_bytes))
        except (ValueError, OSError, TypeError, KeyError) as error:
            p.error(f'invalid --gnss-config: {error}')
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        p.error(f'output already exists; choose a new directory: {output}')
    if any((parent / 'metadata.yaml').is_file() for parent in output.parents):
        p.error('output must not be inside a ROS 2 bag directory')
    # A single scan cannot establish agreement between independent viewpoints.
    if args.minimum_physical_stations < 2 or args.minimum_sessions < 1:
        p.error('candidate fusion requires >= 2 physical stations and >= 1 session')
    if args.minimum_viewpoint_baseline <= 0:
        p.error('--minimum-viewpoint-baseline must be positive')
    output.mkdir(parents=True)
    (output / 'logs').mkdir()
    report = {
        'schema_version': 2,
        'workflow': 'fixed vehicle LiDAR; one stationary bag per stop; no sensor rotation',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'running', 'stage': 'import',
        'input': str(source), 'output': str(output),
        'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'validation_backend': {
            'name': args.validation_backend, 'backend': args.backend,
            'gpu_cache_targets': args.gpu_cache_targets,
            'registration_workers': args.registration_workers,
            'cuda_scope': (['geometric_observability_nearest_neighbors',
                            'raw_frame_ray_masks', 'final_visibility_angular_masks']
                           if args.validation_backend == 'cuda-f64' else []),
            'gpu_registration_stages': ['fine_normal_estimation', 'GICP'] if args.backend == 'gpu' else [],
            'cpu_stages': ['coarse_normal_estimation', 'FPFH', 'coarse_hypothesis_generation', 'FGR', 'RANSAC',
                           'surface_triangle_height_checks'] +
                          ([] if args.backend == 'gpu' else ['normal_estimation', 'GICP']),
        },
        'coordinate_frame': 'first station LiDAR frame; no absolute georeference or measured gravity alignment',
        'uses_imu': False, 'uses_gnss': False, 'uses_vehicle_odometry': False,
        'release_approved': False,
        'independent_validation': 'not_run',
        'online_localization_verified': False,
        'limitations': [
            'All frames in each bag must be stationary; driving between bags is not recorded.',
            'Temporal persistence and multi-station agreement do not remove all parked vehicles or vegetation.',
            'Registration metrics are internal consistency checks, not independent accuracy certification.',
            'Validate map coverage and localization on independent data before vehicle deployment.',
            'No CARLA range, angular or pan-axis calibration is applied to these hardware clouds.',
        ],
        'commands': [],
        'source_sha256': {str(f.relative_to(HERE.parent)): digest(f)
                          for f in sorted([*HERE.glob('*.py'), *HERE.glob('*.cu'),
                                           *HERE.glob('*.so'), *HERE.glob('*.sh'),
                                           *(HERE.parent / 'hdmap_common').glob('*.py')])},
    }
    report_path = output / 'build_report.json'
    if migration is not None:
        report['cache_migration'] = {
            'path': str(args.cache_migration), 'sha256': args.cache_migration_sha256,
            'source_build_report': migration['source_build_report'],
            'filtered_capture_manifest': migration['filtered_capture_manifest'],
            'candidate_journal': migration['candidate_journal'],
            'station_identity_policy': 'retained original labels and physical station IDs',
            'reuse_is_final_validation': False,
        }
        report['stage_reuse'] = {'import': 'verified_cached_station_clouds',
            'gnss_anchors': 'verified_projected_anchors' if migration.get('filtered_gnss_anchors') else 'not_configured',
            'capture_segments': 'not_run', 'registration': 'not_run', 'fusion': 'not_run',
            'georeference': 'not_run'}
        report['validation_stages'] = {'registration': 'not_run', 'fusion': 'not_run',
                                       'georeference': 'not_run'}
        report['execution_environment'] = {name: os.environ.get(name) for name in
            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'MALLOC_ARENA_MAX',
             'CUDA_VISIBLE_DEVICES', 'PYTHONHASHSEED')}
    if gnss_bytes is not None:
        (output / 'inputs').mkdir(exist_ok=True)
        frozen_gnss = (Path(migration['filtered_gnss_config']['path']) if migration is not None
                       else output / 'inputs' / 'gnss_config.json')
        if migration is None:
            frozen_gnss.write_bytes(gnss_bytes)
        report['gnss'] = {'config': str(frozen_gnss), 'config_sha256': digest(frozen_gnss),
                          'original_config': str(args.gnss_config),
                          'scope': 'position-only antenna anchors; rigid geographic transform after geometric map validation'}
        report['gnss_used_for_registration'] = False
    if prior_bytes is not None:
        (output / 'inputs').mkdir(exist_ok=True)
        frozen_prior = output / 'inputs' / 'motion_priors.json'
        frozen_prior.write_bytes(prior_bytes)
        report['motion_priors'] = {
            'original_path': str(args.motion_priors), 'path': str(frozen_prior),
            'sha256': hashlib.sha256(prior_bytes).hexdigest(),
            'source': prior_description.get('source'),
            'description': prior_description.get('description'),
        }
        report['uses_external_motion_priors'] = True
        report['uses_vehicle_odometry'] = prior_description.get('source') == 'wheel_odometry'
        report['uses_gnss'] = prior_description.get('source') == 'rtk'
        report['raw_navigation_topics_processed'] = False
    if network_bytes is not None:
        (output / 'inputs').mkdir(exist_ok=True)
        frozen_network = output / 'inputs' / 'road_network.json'
        frozen_network.write_bytes(network_bytes)
        report['road_network'] = {'path': str(frozen_network), 'sha256': network_audit['sha256'],
                                  'original_path': network_audit['path'],
                                  'scope': 'operator-declared sampling inventory, not geometric coverage or verified traffic rules'}
        report['road_labels_used_for_registration'] = False
        report['semantic_driving_map_generated'] = False

    def run(stage, script, arguments, accepted_exit_codes=(0,)):
        report['stage'] = stage
        command = [sys.executable, '-u', str(HERE / script), *map(str, arguments)]
        report['commands'].append(command)
        write_json(report_path, report)
        print(f'\n[{stage}] {shlex.join(command)}', flush=True)
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS', '4')
        with (output / 'logs' / f'{stage}.log').open('w') as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, env=env) as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    return_code = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise
        if return_code not in accepted_exit_codes:
            raise RuntimeError(f'{stage} failed (exit {return_code}); see {output / "logs" / (stage + ".log")}')
        return return_code

    try:
        if args.backend == 'gpu':
            run('gpu_preflight', 'mapping_backend.py', ['--check-gpu'])
            report['gpu_preflight'] = {'status': 'passed', 'log': str(output / 'logs' / 'gpu_preflight.log')}
        if network is not None:
            report['stage'] = 'road_sampling_preflight'
            records = discover_bags(args.bag_root, args.manifest, args.lidar_topic,
                                    road_network=frozen_network)
            preflight = audit_coverage(network, records, 'mapping')
            report['road_coverage_preflight'] = preflight
            write_json(output / 'road_sampling_preflight.json', preflight)
            write_json(report_path, report)
            if not preflight['declared_coverage_passed'] and not (args.extract_only or args.discover_only):
                raise ValueError('declared road/turn sampling is incomplete or inconsistent; see road_sampling_preflight.json')
        import_args = ([str(source)] if args.bag_root else ['--manifest', str(source)])
        if network is not None:
            import_args.extend(['--road-network', str(frozen_network)])
        import_args += ['--output-dir', output / 'stations', '--lidar-topic', args.lidar_topic,
                        '--auto-stationary-crop' if args.auto_stationary_crop else '--no-auto-stationary-crop']
        import_args += options(args, 'voxel-size minimum-range maximum-range temporal-support-voxel '
                               'temporal-window minimum-temporal-windows minimum-temporal-fraction '
                               'trim-start trim-end maximum-duration import-workers')
        if args.require_extended_fields:
            import_args.append('--require-extended-fields')
        if args.discover_only:
            import_args.append('--discover-only')
        if migration is None:
            run('import', 'import_vehicle_bags.py', import_args)
            import_path = output / 'stations' / 'import_report.json'
            imported, import_hash = read_bound_json(import_path)
        else:
            report['stage'] = 'verified_import_reuse'
            import_path = Path(migration['filtered_import_report']['path'])
            imported, import_hash = read_bound_json(import_path,
                migration['filtered_import_report']['sha256'], 'migrated import report')
        verify_road_network_binding(report, imported)
        report['import_report'] = str(import_path)
        report['import_report_sha256'] = import_hash
        report['source_manifest_sha256'] = {
            s['manifest']: digest(s['manifest']) for s in imported['sessions']}
        if gnss_bytes is not None and not args.discover_only:
            if digest(frozen_gnss) != report['gnss']['config_sha256']:
                raise ValueError('frozen GNSS configuration changed')
            if migration is None:
                run('gnss_anchors', 'gnss_station_anchors.py',
                    ['--import-report', report['import_report'], '--config', frozen_gnss,
                     '--output-dir', output / 'gnss'])
                anchor_path = output / 'gnss' / 'anchors.json'
                anchors, anchor_hash = read_bound_json(anchor_path)
            else:
                report['stage'] = 'verified_gnss_anchor_reuse'
                binding = migration['filtered_gnss_anchors']
                anchor_path = Path(binding['path'])
                anchors, anchor_hash = read_bound_json(anchor_path, binding['sha256'], 'projected GNSS anchors')
            if (Path(anchors.get('import_report', '')).resolve() != Path(report['import_report']).resolve() or
                    anchors.get('import_report_sha256') != import_hash or
                    Path(anchors.get('config_path', '')).resolve() != frozen_gnss.resolve() or
                    anchors.get('config_sha256') != report['gnss']['config_sha256']):
                raise ValueError('GNSS anchors belong to a different point import or configuration')
            report['gnss'].update(anchors=str(anchor_path), anchors_sha256=anchor_hash,
                                   eligible_stations=sum(s.get('eligible') is True for s in anchors['stations']))
            report['uses_gnss'] = True
            report['raw_navigation_topics_processed'] = migration is None
            if migration is not None:
                report['raw_navigation_topics_reused_from_source_build'] = True
            read_bound_json(report['import_report'], import_hash, 'GNSS source import report')
        if args.auto_capture_segments and not args.discover_only:
            segment_path = output / 'capture_segments.json'
            segment_args = ['--import-report', report['import_report'], '--output', segment_path]
            if 'anchors' in report.get('gnss', {}):
                segment_args += ['--anchors', report['gnss']['anchors']]
            run('capture_segments', 'capture_segments.py', segment_args)
            segments, segment_sha = read_bound_json(segment_path)
            if migration is not None:
                report['stage_reuse']['capture_segments'] = 'regenerated_from_filtered_evidence'
            if segments['bindings']['import_report'] != {'path': report['import_report'], 'sha256': import_hash}:
                raise ValueError('capture segments belong to a different import')
            report['capture_segments'] = {'path': str(segment_path), 'sha256': segment_sha,
                'planning_segments': sum(s['planning_segments'] for s in segments['sessions']),
                'suspected_boundaries': sum(b['status'] == 'suspected_break' for b in segments['boundaries'])}
            report['gnss_used_for_candidate_screening'] = bool(segments['bindings'].get('anchors'))
            write_json(report_path, report)
        if args.discover_only or args.extract_only:
            report['status'] = 'inventory_complete' if args.discover_only else 'extraction_complete'
        else:
            sessions = imported['sessions']
            stations = [dict(station, session=session['session']) for session in sessions
                        for station in read_bound_json(session['manifest'],
                            report['source_manifest_sha256'][session['manifest']], 'station manifest')[0]['stations']]
            if network is not None:
                declared_coverage = audit_coverage(network, stations, 'mapping')
                coverage_path = output / 'road_sampling_report.json'
                write_json(coverage_path, declared_coverage)
                report.update(road_coverage=declared_coverage, road_coverage_report=str(coverage_path),
                              road_coverage_report_sha256=digest(coverage_path))
                if not declared_coverage['declared_coverage_passed']:
                    raise ValueError('imported stations do not satisfy the declared road/turn sampling plan')
            node_count = len(stations)
            source_bags = {}
            for station in stations:
                provenance = station.get('source_provenance') or {}
                content = provenance.get('bag_content_sha256')
                if not content:
                    raise ValueError('station input lacks recorded source identity; re-import with this version')
                if content in source_bags:
                    raise ValueError('duplicate bag content cannot provide independent station votes: '
                                     f'{source_bags[content]} and {provenance.get("bag")}')
                source_bags[content] = provenance.get('bag')
            if node_count < 2:
                raise ValueError('building a map requires at least two separate physical stops; '
                                 'use --extract-only for a single calibration/test bag')
            if len(sessions) < args.minimum_sessions:
                raise ValueError('fewer input sessions than --minimum-sessions')
            register_args = ['--output-dir', output / 'registration',
                             '--initialization', 'overlap', '--level-prior-deg', '0',
                             '--require-cross-session-redundancy',
                             '--ray-consistency' if args.ray_consistency else '--no-ray-consistency',
                             '--graph-selection', args.graph_selection, '--global-search', args.global_search,
                             '--visibility-source', 'raw-frames',
                             '--stable-structure-constraints' if args.stable_structure_constraints else '--no-stable-structure-constraints',
                             '--closed' if args.closed else '--no-closed']
            if 'capture_segments' in report:
                register_args += ['--capture-segments', report['capture_segments']['path'],
                                  '--capture-segments-sha256', report['capture_segments']['sha256']]
            for session in sessions:
                register_args.extend(['--session', session['session'] + '=' + session['manifest']])
            register_args += options(args, 'coarse-voxel fine-voxel coarse-max-correspondence '
                                     'fine-max-correspondence minimum-fitness maximum-rmse '
                                     'maximum-reciprocal-translation maximum-reciprocal-rotation '
                                     'minimum-information-ratio maximum-post-translation '
                                     'maximum-post-rotation loop-radius descriptor-top-k bootstrap-top-k cache-size '
                                     'minimum-observability-ratio local-neighbor-span ambiguity-translation '
                                     'ambiguity-rotation ambiguity-score-margin height-yaw-candidates '
                                     'joint-exhaustive-cross-pairs joint-maximum-models registration-workers coarse-workers '
                                     'backend validation-backend gpu-cache-targets '
                                     'maximum-structure-pairs '
                                     'maximum-ray-contradiction minimum-ray-support minimum-ray-contradictions')
            register_args.append('--auto-connectivity' if args.auto_connectivity else '--no-auto-connectivity')
            register_args += options(args, 'auto-connectivity-max-pairs auto-connectivity-rounds')
            if prior_bytes is not None:
                register_args.extend(['--motion-priors', frozen_prior])
            if migration is not None:
                register_args += ['--migrated-candidate-cache', args.cache_migration,
                                  '--migrated-candidate-cache-sha256', args.cache_migration_sha256]
            run('registration', 'register_stations.py', register_args)
            registration = json.loads((output / 'registration' / 'registration_report.json').read_text())
            verify_motion_prior_binding(report, registration)
            if not registration.get('optimizer_success') or registration.get('nodes') != node_count:
                raise RuntimeError('pose graph did not successfully optimize all input stations')
            if migration is not None:
                report['validation_stages']['registration'] = 'passed'
                report['stage_reuse']['registration'] = 'rerun_with_verified_pair_rows'
            report.update(station_poses=str(output / 'registration' / 'station_poses.csv'),
                          station_poses_sha256=digest(output / 'registration' / 'station_poses.csv'))
            fuse_args = [output / 'registration' / 'station_poses.csv', '--output-dir', output / 'maps',
                         '--maximum-ndt-range', args.maximum_range]
            fuse_args += options(args, 'archive-voxel static-voxel ndt-point-leaf minimum-sessions '
                                 'minimum-physical-stations minimum-viewpoint-baseline maximum-static-spread '
                                 'support-radius support-normal-angle-deg minimum-static-points '
                                 'minimum-station-coverage conflict-radius maximum-conflict-fraction')
            run('fusion', 'fuse_station_map.py', fuse_args)
            maps = json.loads((output / 'maps' / 'map_report.json').read_text())
            verify_road_network_binding(report, imported)
            verify_station_pose_binding(report, maps)
            read_bound_json(report['import_report'], import_hash, 'build import report')
            for manifest, expected in report['source_manifest_sha256'].items():
                read_bound_json(manifest, expected, 'station manifest')
            if maps.get('status') != 'complete' or maps.get('quality_passed') is not True:
                raise RuntimeError('fusion did not pass its coverage, support and surface-conflict checks')
            if migration is not None:
                report['validation_stages']['fusion'] = 'passed'
                report['stage_reuse']['fusion'] = 'rerun'
            report.update(status='candidate_map_complete', stations=node_count,
                          sessions=len(sessions), files=maps['files'],
                          files_sha256={key: digest(path) for key, path in maps['files'].items()},
                          station_poses=str(output / 'registration' / 'station_poses.csv'),
                          registration_report=str(output / 'registration' / 'registration_report.json'),
                          registration_report_sha256=digest(output / 'registration' / 'registration_report.json'),
                          map_report_sha256=digest(output / 'maps' / 'map_report.json'),
                          map_report=str(output / 'maps' / 'map_report.json'))
            if gnss_bytes is not None:
                read_bound_json(report['gnss']['anchors'], report['gnss']['anchors_sha256'], 'GNSS anchors')
                geo_path = output / 'georeference.json'
                code = run('georeference', 'gnss_georeference.py',
                    ['--poses', report['station_poses'], '--anchors', report['gnss']['anchors'],
                     '--map-file', maps['files']['static_map'], '--output', geo_path],
                    accepted_exit_codes=(0, 2))
                attach_georeference(report, geo_path, code)
                if migration is not None:
                    report['validation_stages']['georeference'] = 'passed' if code == 0 else 'pending_calibration'
                    report['stage_reuse']['georeference'] = 'rerun'
        report['stage'] = 'complete'
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, report)
        print(f'\n{report["status"]}: {output}\nReport: {report_path}', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        report.update(status='failed', error=str(error) or 'interrupted',
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(report_path, report)
        print(f'\nBuild stopped at {report["stage"]}: {report["error"]}\nReport: {report_path}', file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
