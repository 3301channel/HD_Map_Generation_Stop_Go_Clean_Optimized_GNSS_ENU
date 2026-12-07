#!/usr/bin/env python3
"""Recover a failed incremental graph after an explicitly reviewed source upgrade.

Old measurements and completed upstream artifacts remain bound to their original
producer. A new output reruns graph validation, full fusion and georeferencing.
No point pair is remeasured and no GNSS position is used as a joint graph prior.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import build_incremental_map as common

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCHEMA = 'stop_go_graph_recovery_build_v1'
GEO_PARAMETERS = ('lever_arm', 'maximum_horizontal_rmse', 'maximum_horizontal_error',
                  'maximum_vertical_rmse', 'maximum_vertical_error')
RECOVERY_FLAGS = ('--incremental-candidate-cache', '--incremental-candidate-cache-sha256',
                  '--migrated-candidate-cache', '--migrated-candidate-cache-sha256',
                  '--candidate-checkpoint-dir', '--resume-candidate-checkpoint',
                  '--resume-candidates', '--resume-build-report', '--resume-build-report-sha256',
                  '--resume-failure-report-sha256', '--resume-pair-plan', '--resume-component',
                  '--resume-append-plan', '--resume-append-plan-sha256')


def read(path):
    return json.loads(Path(path).read_text())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failed-build-report', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--compatibility-policy', required=True, type=Path)
    p.add_argument('--resume', action='store_true')
    return p


def failed_inputs(args):
    failed_path = args.failed_build_report.resolve()
    failed = read(failed_path)
    old_state_path = failed_path.parent / 'incremental_state.json'
    old_state = read(old_state_path)
    if failed.get('status') != 'failed' or failed.get('stage') != 'registration':
        raise ValueError('graph recovery requires an incremental registration failure')
    if old_state.get('schema') != 'stop_go_incremental_build_v1':
        raise ValueError('unsupported source incremental state')
    for name in ('import_new', 'merge_import', 'gnss_anchors', 'capture_segments', 'candidate_cache'):
        if old_state['stages'].get(name, {}).get('status') != 'complete':
            raise ValueError('source upstream stage is incomplete: ' + name)
    for name in GEO_PARAMETERS:
        if name not in old_state['request']:
            raise ValueError('source geographic parameter is missing: ' + name)
    return failed, old_state, old_state_path


def validate_output_location(args, failed, old_state):
    common.validate_output_location(SimpleNamespace(output_dir=args.output_dir,
        parent_build_report=Path(failed['parent_build']['path']),
        new_bag_root=Path(old_state['request']['new_bag_root'])))
    policy = read(args.compatibility_policy)
    protected = [args.failed_build_report.resolve().parent, PROJECT,
                 Path(policy['parent_source_project']).resolve()]
    # Includes original GNSS/capture/cache artifacts and any external evidence
    # roots; the new result must not become a child of a reused artifact folder.
    for key in ('import_report',):
        protected.append(Path(failed[key]).resolve().parent)
    protected.extend(Path(failed['gnss'][key]).resolve().parent for key in ('config', 'anchors'))
    protected.append(Path(failed['capture_segments']['path']).resolve().parent)
    output = args.output_dir.resolve()
    if any(output == root or output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError('graph recovery output overlaps source results/project/archive')


def source_bindings():
    files = common.source_files()
    wrapper = PROJECT / 'scripts/build_graph_recovery.sh'
    if wrapper.is_file():
        files.append(wrapper)
    return common.bindings(files)


def prepare_state(args, failed, old_state, old_state_path):
    output = args.output_dir.resolve()
    request = {name: str(value.resolve()) if isinstance(value, Path) else value
               for name, value in vars(args).items() if name != 'resume'}
    request['environment'] = {name: os.environ.get(name) for name in common.THREAD_KEYS}
    if args.resume:
        state = read(output / 'graph_recovery_state.json')
        if state.get('schema') != SCHEMA or state['request'] != request:
            raise ValueError('graph recovery resume parameters/environment changed')
        common.verify_bindings(state['input_bindings'])
        if source_bindings() != state['source_bindings']:
            raise ValueError('graph recovery sources changed since this new build started')
        return state, read(output / 'build_report.json')
    if output.exists():
        raise ValueError('choose a new output, or --resume this exact graph recovery')
    output.mkdir(parents=True)
    parameters = copy.deepcopy(failed['parameters']); parameters['output_dir'] = str(output)
    state = dict(schema=SCHEMA, request=request, stages={},
        input_bindings=common.bindings([args.failed_build_report, old_state_path, args.compatibility_policy]),
        source_bindings=source_bindings(),
        failed_build_report=str(args.failed_build_report.resolve()), failed_state=str(old_state_path),
        geographic_parameters={name: copy.deepcopy(old_state['request'][name]) for name in GEO_PARAMETERS})
    report = dict(schema_version=2, workflow='controlled graph-source upgrade; exact measured pairs; full final validation',
        status='running', stage='graph_upgrade_cache', started_utc=common.utc(), output=str(output),
        input=failed['import_report'], parameters=parameters, commands=[],
        recovered_failed_build=common.bind(args.failed_build_report), recovered_failed_state=common.bind(old_state_path),
        recovered_source_sha256=copy.deepcopy(failed['source_sha256']),
        source_sha256={str(Path(path).relative_to(HERE.parent)): sha for path, sha in state['source_bindings'].items()
                       if Path(path).is_relative_to(HERE.parent)},
        execution_environment=request['environment'], validation_backend=copy.deepcopy(failed.get('validation_backend')),
        uses_imu=False, uses_vehicle_odometry=False, uses_gnss=True, gnss_used_for_registration=False,
        gnss_used_for_candidate_screening=failed.get('gnss_used_for_candidate_screening', False),
        raw_navigation_topics_processed=False, raw_navigation_topics_reused_from_source_build=True,
        release_approved=False, independent_validation='not_run', online_localization_verified=False,
        stage_reuse={}, validation_stages={'registration': 'not_run', 'fusion': 'not_run', 'georeference': 'not_run'},
        graph_recovery={'source_compatibility_policy': common.bind(args.compatibility_policy),
                        'new_pair_measurements_permitted': False, 'automatic_station_exclusion': False},
        limitations=copy.deepcopy(failed.get('limitations', [])))
    for key in ('parent_build', 'incremental_build', 'import_report', 'import_report_sha256',
                'source_manifest_sha256', 'capture_segments', 'gnss', 'incremental_candidate_cache'):
        report[key] = copy.deepcopy(failed[key])
    return state, report


class RecoveryRunner(common.StageRunner):
    def save(self):
        # Never write an incremental_state.json claiming the old producer ran
        # under the new source. This entry owns a distinct state schema/file.
        common.write_json(self.output / 'graph_recovery_state.json', self.state)
        common.write_json(self.output / 'build_report.json', self.report)


def command_arguments(command, script):
    indices = [i for i, token in enumerate(command) if Path(token).name == script]
    if len(indices) != 1:
        raise ValueError('source registration command is ambiguous')
    return list(command[indices[0] + 1:])


def check_manifest_lineage(manifest, args, state, report):
    if (manifest['source_failed_build'] != common.bind(args.failed_build_report) or
            manifest['failed_state'] != common.bind(state['failed_state'])):
        raise ValueError('graph upgrade package belongs to different failed evidence')
    expected = {
        'import_report': {'path': report['import_report'], 'sha256': report['import_report_sha256']},
        'capture_segments': report['capture_segments'],
        'gnss_anchors': {'path': report['gnss']['anchors'], 'sha256': report['gnss']['anchors_sha256']},
        'gnss_config': {'path': report['gnss']['config'], 'sha256': report['gnss']['config_sha256']},
        'datum_reclassification': report['incremental_build']['datum_reclassification'],
    }
    for name, binding in expected.items():
        actual = manifest['upstream_artifacts'][name]
        if actual['path'] != binding['path'] or actual['sha256'] != binding['sha256']:
            raise ValueError('graph recovery upstream identity changed: ' + name)
    if manifest['station_manifest_sha256'] != report['source_manifest_sha256']:
        raise ValueError('graph recovery station manifests changed')
    if manifest['total_pair_count'] != manifest['old_pair_count'] + manifest['new_pair_count']:
        raise ValueError('graph recovery pair inventory is inconsistent')


def execute_pipeline(args, state, report, runner):
    from graph_upgrade_candidate_cache import prepare_graph_upgrade_cache, verify_graph_upgrade_cache
    source = read(args.failed_build_report); old_state = read(state['failed_state'])
    ready = state['stages'].get('graph_upgrade_cache', {}).get('status') == 'complete'
    def cache(work):
        path = Path(prepare_graph_upgrade_cache(args.failed_build_report, work / 'cache', args.compatibility_policy))
        return {'path': str(path)}, [p for p in path.parent.rglob('*') if p.is_file() and not p.name.endswith('.lock')]
    cached = runner.phase('graph_upgrade_cache', [args.failed_build_report, state['failed_state'], args.compatibility_policy], cache)
    manifest = (verify_graph_upgrade_cache(cached['path'], common.build.digest(cached['path']), current_project=PROJECT)
                if ready else read(cached['path']))
    check_manifest_lineage(manifest, args, state, report)
    report['graph_upgrade_candidate_cache'] = common.bind(cached['path'])
    report['reused_upstream_stages'] = copy.deepcopy(manifest['reused_stages'])
    report['stage_reuse'].update({name: 'verified completed source artifact; not rerun in this recovery'
        for name in manifest['reused_stages']})
    report['graph_recovery'].update(old_pair_count=manifest['old_pair_count'],
        new_pair_count=manifest['new_pair_count'], total_pair_count=manifest['total_pair_count'],
        native_checkpoint=copy.deepcopy(manifest['native_checkpoint']))
    imported = read(report['import_report'])

    def registration(work):
        target = work / 'registration'
        command = command_arguments(manifest['registration_command'], 'register_stations.py')
        command = common.replace_arguments(command, {
            '--output-dir': [target], '--graph-upgrade-candidate-cache': [cached['path']],
            '--graph-upgrade-candidate-cache-sha256': [common.build.digest(cached['path'])]}, remove=RECOVERY_FLAGS)
        # Complete measurements are in the upgrade package. Each failed graph
        # attempt gets a new output; no candidate collector/checkpoint resume runs.
        runner.run('registration', 'register_stations.py', command, work)
        path = target / 'registration_report.json'; result = read(path)
        if result.get('optimizer_success') is not True or result.get('nodes') != len(manifest['labels']):
            raise ValueError('recovered graph did not optimize every original station')
        if result.get('station_manifest_sha256') != report['source_manifest_sha256']:
            raise ValueError('registration consumed different station manifests')
        audit = result.get('joint_selection', {}).get('graph_upgrade_candidate_cache', {})
        if (audit.get('total_pair_count') != manifest['total_pair_count'] or
                audit.get('restored_pair_count') != manifest['total_pair_count'] or
                audit.get('new_searches') != 0):
            raise ValueError('registration did not prove exact full-cache reuse with zero new searches')
        poses = target / 'station_poses.csv'
        with poses.open() as stream:
            rows = list(csv.DictReader(stream))
        if ([common.label(row) for row in rows] != manifest['labels'] or
                [int(row['node_id']) for row in rows] != list(range(len(rows))) or
                [row['physical_station_id'] for row in rows] != [row['physical_station_id'] for row in imported['bags']]):
            raise ValueError('recovery changed station order, root or physical identity')
        return {'path': str(path), 'poses': str(poses)}, [path, poses]
    registered = runner.phase('registration', [cached['path'], report['import_report'],
        *report['source_manifest_sha256']], registration)
    report.update(registration_report=registered['path'], registration_report_sha256=common.build.digest(registered['path']),
        station_poses=registered['poses'], station_poses_sha256=common.build.digest(registered['poses']))
    report['validation_stages']['registration'] = 'passed'
    report['stage_reuse']['registration'] = 'all measured pairs reused; graph optimization and every final gate rerun'

    def fusion(work):
        parent = old_state['parent']
        command = common.recorded_arguments(parent, 'fuse_station_map.py')
        if command[0] != parent['station_poses']:
            raise ValueError('original fusion command binds different poses')
        target = work / 'maps'
        command = common.replace_arguments([registered['poses'], *command[1:]], {'--output-dir': [target]})
        runner.run('fusion', 'fuse_station_map.py', command, work)
        path = target / 'map_report.json'; result = read(path)
        common.build.verify_station_pose_binding(report, result)
        if result.get('status') != 'complete' or result.get('quality_passed') is not True:
            raise ValueError('recovered full fusion quality gates failed')
        return {'path': str(path)}, [path, *result['files'].values()]
    fused = runner.phase('fusion', [registered['path'], registered['poses'], *report['source_manifest_sha256']], fusion)
    maps = read(fused['path'])
    report.update(map_report=fused['path'], map_report_sha256=common.build.digest(fused['path']), files=maps['files'],
        files_sha256={name: common.build.digest(path) for name, path in maps['files'].items()},
        stations=len(manifest['labels']), sessions=len(imported['sessions']))
    report['validation_stages']['fusion'] = 'passed'; report['stage_reuse']['fusion'] = 'full fusion rerun'

    def geographic(work):
        values = state['geographic_parameters']; path = work / 'georeference.json'
        command = ['--poses', registered['poses'], '--anchors', report['gnss']['anchors'],
                   '--map-file', maps['files']['static_map'], '--output', path,
                   '--lever-arm', *values['lever_arm']]
        for name in GEO_PARAMETERS[1:]:
            command += ['--' + name.replace('_', '-'), values[name]]
        runner.run('georeference', 'gnss_georeference.py', command, work)
        common.build.attach_georeference(copy.deepcopy(report), path, 0)
        return {'path': str(path)}, [path, work / 'georeference_report.json']
    geo = runner.phase('georeference', [registered['poses'], report['gnss']['anchors'],
        report['gnss']['config'], maps['files']['static_map']], geographic)
    # Fresh registration verified all raw evidence before exporting poses. Recheck
    # the package on completion as well, including when stages were resumed.
    verify_graph_upgrade_cache(cached['path'], common.build.digest(cached['path']), current_project=PROJECT)
    common.verify_bindings(state['input_bindings'])
    if source_bindings() != state['source_bindings']:
        raise ValueError('graph recovery sources changed during execution')
    common.build.attach_georeference(report, geo['path'], 0)
    report['validation_stages']['georeference'] = 'accepted_under_inherited_user_authorized_policy'
    report['stage_reuse']['georeference'] = 'rerun with unchanged source anchors, datum and thresholds'
    report['georeference_acceptance_policy'] = copy.deepcopy(state['geographic_parameters'])
    report.update(stage='complete', finished_utc=common.utc()); report.pop('error', None)
    runner.save()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        failed, old_state, old_state_path = failed_inputs(args)
        validate_output_location(args, failed, old_state)
        output = args.output_dir.resolve(); output.parent.mkdir(parents=True, exist_ok=True)
        with (output.parent / ('.' + output.name + '.graph_recovery.lock')).open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            state, report = prepare_state(args, failed, old_state, old_state_path)
            runner = RecoveryRunner(output, state, report); runner.lock_fd = lock.fileno(); runner.save()
            def interrupted(signum, frame):
                raise KeyboardInterrupt(f'interrupted by signal {signum}')
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                execute_pipeline(args, state, report, runner)
            finally:
                signal.signal(signal.SIGTERM, previous)
        print(f'Graph recovery candidate map complete: {output / "build_report.json"}', flush=True)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError, KeyboardInterrupt) as error:
        if 'runner' in locals():
            runner.report.update(status='failed', error=str(error), finished_utc=common.utc()); runner.save()
        print(f'Graph recovery stopped: {error}', file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
