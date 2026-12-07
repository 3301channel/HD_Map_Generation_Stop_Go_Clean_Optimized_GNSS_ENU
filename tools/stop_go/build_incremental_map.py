#!/usr/bin/env python3
"""Append a new capture session, reuse measured old pairs, and rebuild all final gates.

Completed stages have exact input/output receipts. Interrupted registration keeps
its native pair checkpoint; other interrupted stages restart in a new attempt.
The parent map and its imports are read-only inputs, never output destinations.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import build_vehicle_map as build
from validation_provenance import read_bound_json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCHEMA = 'stop_go_incremental_build_v1'
THREAD_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'PYTHONHASHSEED')
IMPORT_OPTIONS = ('voxel-size minimum-range maximum-range temporal-support-voxel temporal-window '
                  'minimum-temporal-windows minimum-temporal-fraction trim-start trim-end maximum-duration import-workers')


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def bind(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': build.digest(path)}


def bindings(paths):
    return {str(Path(path).resolve()): build.digest(path) for path in paths}


def verify_bindings(values):
    for path, expected in values.items():
        if build.digest(path) != expected:
            raise ValueError('bound file changed: ' + path)


def label(row):
    return row['session'] + '/' + row['station_id']


def source_files():
    return sorted([*HERE.glob('*.py'), *HERE.glob('*.cu'), *HERE.glob('*.so'),
                   *HERE.glob('*.sh'), *(HERE.parent / 'hdmap_common').glob('*.py')])


def parent_inputs(path):
    """Validate completed geometry and freeze parent authority without relabeling it."""
    report, report_sha = read_bound_json(path)
    if report.get('stage') != 'complete' or report.get('status') not in (
            'georeferenced_candidate_map_complete', 'candidate_map_complete_georeference_pending',
            'candidate_map_complete'):
        raise ValueError('parent must be a completed candidate map')
    if report.get('motion_priors') or report.get('road_network'):
        raise ValueError('incremental motion-prior/road-network builds are not supported')
    parameters = report['parameters']
    if parameters.get('graph_selection') != 'joint' or not parameters.get('auto_capture_segments'):
        raise ValueError('incremental build requires joint graph and capture segmentation')
    frozen = {str(Path(path).resolve()): report_sha}
    for key in ('import_report', 'map_report', 'registration_report', 'station_poses'):
        frozen[str(Path(report[key]).resolve())] = report[key + '_sha256']
    frozen.update(report['source_manifest_sha256'])
    for key, value in report['files'].items():
        frozen[str(Path(value).resolve())] = report['files_sha256'][key]
    for key in ('config', 'anchors'):
        frozen[str(Path(report['gnss'][key]).resolve())] = report['gnss'][key + '_sha256']
    imported, unused = read_bound_json(report['import_report'], report['import_report_sha256'])
    if imported.get('status') != 'complete':
        raise ValueError('parent import is incomplete')
    capture = imported['capture_manifest']
    frozen[capture['path']] = capture['sha256']
    verify_bindings(frozen)
    maps = json.loads(Path(report['map_report']).read_text())
    registration = json.loads(Path(report['registration_report']).read_text())
    if maps.get('status') != 'complete' or maps.get('quality_passed') is not True:
        raise ValueError('parent fusion did not pass')
    if registration.get('optimizer_success') is not True or registration.get('nodes') != len(imported['bags']):
        raise ValueError('parent registration did not complete every station')
    if (maps.get('station_poses_sha256') != report['station_poses_sha256'] or
            Path(maps['station_poses']).resolve() != Path(report['station_poses']).resolve()):
        raise ValueError('parent fusion/poses binding differs')
    return report, imported, frozen


def imported_evidence(import_path):
    """Include immutable clouds/raw arrays in each successful import receipt."""
    from candidate_cache_migration import _canonical_station, _order, _station_evidence
    imported, unused = read_bound_json(import_path)
    if imported.get('status') != 'complete':
        raise ValueError('incomplete import')
    evidence = bindings([import_path])
    labels, bag_paths, content_hashes, physical_ids, cloud_hashes = set(), set(), set(), set(), set()
    ordered = []
    for session in imported['sessions']:
        path = Path(session['manifest']).resolve()
        manifest, sha = read_bound_json(path)
        evidence[str(path)] = sha
        rows = {s['station_id']: s for s in manifest['stations']}
        if manifest.get('session') != session['session'] or len(rows) != session['stations']:
            raise ValueError('station manifest session/count differs')
        for sid in _order(manifest):
            station = dict(_canonical_station(rows[sid], path), session=session['session'])
            identity = station['source_provenance']
            values = (label(station), identity['bag'], identity['bag_content_sha256'],
                      station['physical_station_id'], station['cloud_sha256'])
            for seen, value in zip((labels, bag_paths, content_hashes, physical_ids, cloud_hashes), values):
                if value in seen:
                    raise ValueError('duplicate station/bag/content/physical ID/cloud in combined import')
                seen.add(value)
            _station_evidence(station, evidence)
            ordered.append(station)
    if [label(r) for r in imported['bags']] != [label(r) for r in ordered]:
        raise ValueError('import bag order differs from station order')
    for row, station in zip(imported['bags'], ordered):
        if (row['source_provenance'] != station['source_provenance'] or
                row['physical_station_id'] != station['physical_station_id']):
            raise ValueError('import and station provenance differ')
    return imported, evidence


def check_snapshots(imported):
    from import_vehicle_bags import verify_source_unchanged
    for row in imported['bags']:
        verify_source_unchanged(row)


def capture_rows(imported):
    return [{k: row[k] for k in ('bag', 'session', 'station_id', 'physical_station_id', 'lidar_topic')}
            for row in imported['bags']]


def merge_imports(parent, new, output):
    """Reuse absolute manifest paths; do not renumber, rewrite or copy old clouds."""
    old_sessions = {s['session'] for s in parent['sessions']}
    if old_sessions & {s['session'] for s in new['sessions']}:
        raise ValueError('new session must not reuse an existing session name')
    joined = copy.deepcopy(parent)
    joined.update(bags=copy.deepcopy(parent['bags'] + new['bags']),
                  sessions=copy.deepcopy(parent['sessions'] + new['sessions']),
                  status='complete', bag_root=None,
                  discovery_order='parent station sequence unchanged, then appended new sessions')
    for key in ('bag', 'physical_station_id'):
        values = [r[key] for r in joined['bags']]
        if len(values) != len(set(values)):
            raise ValueError('duplicate merged ' + key)
    values = [r['source_provenance']['bag_content_sha256'] for r in joined['bags']]
    if len(values) != len(set(values)):
        raise ValueError('duplicate bag contents cannot create another independent station')
    capture = output / 'capture_manifest.json'
    write_json(capture, {'schema_version': 1, 'bags': capture_rows(joined),
                        'description': 'Append-only capture order; original station labels preserved'})
    joined.update(manifest=str(capture), capture_manifest=bind(capture))
    path = output / 'import_report.json'; write_json(path, joined)
    return path, capture


def recorded_arguments(parent, script):
    matches = []
    expected = parent.get('station_poses' if script == 'register_stations.py' else 'map_report')
    expected_directory = Path(expected).resolve().parent if expected else None
    for command in parent['commands']:
        indices = [i for i, token in enumerate(command) if Path(token).name == script]
        if indices:
            arguments = command[indices[0] + 1:]
            if expected_directory is not None:
                if ('--output-dir' not in arguments or
                        Path(arguments[arguments.index('--output-dir') + 1]).resolve() != expected_directory):
                    continue
            if arguments not in matches:
                matches.append(arguments)
    if len(matches) != 1:
        raise ValueError('expected one authoritative parent command for ' + script)
    return matches[0]


def replace_arguments(arguments, replacements, *, remove=()):
    """Replace declared single-valued flags; preserve all other recorded flags."""
    result = []; index = 0
    while index < len(arguments):
        token = arguments[index]
        if token in replacements or token in remove:
            if index + 1 >= len(arguments):
                raise ValueError('missing recorded flag value: ' + token)
            index += 2
        else:
            result.append(token); index += 1
    for flag, values in replacements.items():
        for value in values:
            result.extend([flag, str(value)])
    return result


class StageRunner:
    def __init__(self, output, state, report, *, execute=None):
        self.output, self.state, self.report = output, state, report
        self.execute = execute or self._execute
        self.lock_fd = None

    def save(self):
        write_json(self.output / 'incremental_state.json', self.state)
        write_json(self.output / 'build_report.json', self.report)

    def _execute(self, command, log):
        with log.open('w') as stream:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, start_new_session=True,
                                  pass_fds=(() if self.lock_fd is None else (self.lock_fd,))) as child:
                try:
                    for line in child.stdout:
                        stream.write(line); stream.flush()
                        print(line, end='', flush=True)
                    return child.wait()
                except BaseException:
                    if child.poll() is None:
                        try:
                            os.killpg(child.pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        child.wait()
                    raise

    def run(self, stage, script, arguments, workspace):
        command = [sys.executable, '-B', '-u', str(HERE / script), *map(str, arguments)]
        invocation = len(self.report.setdefault('stage_logs', {}).get(stage, []))
        log = workspace / f'{stage}_{invocation:03d}.log'
        self.report['commands'].append(command)
        self.report['stage_logs'].setdefault(stage, []).append(str(log))
        self.save()
        print(f'[{stage}] {shlex.join(command)}\nLog: {log}', flush=True)
        code = self.execute(command, log)
        if code != 0:
            raise RuntimeError(f'{stage} failed (exit {code}); see {log}')

    def phase(self, name, inputs, action):
        expected_inputs = bindings(inputs)
        entry = self.state['stages'].get(name)
        if entry:
            if entry['inputs'] != expected_inputs:
                raise ValueError('stage input binding changed: ' + name)
            if entry['status'] == 'complete':
                verify_bindings(entry['outputs'])
                print(f'[{name}] verified completed stage reused', flush=True)
                return entry['result']
        else:
            entry = {'status': 'pending', 'inputs': expected_inputs, 'attempts': []}
            self.state['stages'][name] = entry
        workspace = self.output / 'stages' / name / f'attempt_{len(entry["attempts"]):03d}'
        workspace.mkdir(parents=True, exist_ok=False)
        entry['attempts'].append(str(workspace))
        self.report.update(stage=name, status='running')
        self.report.pop('error', None)
        entry.update(status='running', started_utc=utc()); self.save()
        try:
            result, outputs = action(workspace)
            verify_bindings(expected_inputs)
            # Output dictionaries may include prevalidated large raw-frame hashes.
            output_hashes = outputs if isinstance(outputs, dict) else bindings(outputs)
            entry.update(status='complete', finished_utc=utc(), outputs=output_hashes, result=result)
            self.save()
            return result
        except BaseException as error:
            entry.update(status='failed', error=str(error), finished_utc=utc())
            self.report.update(status='failed', error=str(error), finished_utc=utc())
            self.save(); raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-build-report', required=True, type=Path)
    p.add_argument('--new-bag-root', required=True, type=Path)
    p.add_argument('--new-session', required=True)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--compatibility-policy', required=True, type=Path)
    p.add_argument('--datum-confirmation', required=True, type=Path,
                   help='JSON with confirmed=true, source and statement explicitly authorizing parent/new CGCS2000 classification')
    p.add_argument('--lever-arm', nargs=3, type=float, default=[-2.1, -.32, -.2])
    p.add_argument('--maximum-horizontal-rmse', type=float, default=.30)
    p.add_argument('--maximum-horizontal-error', type=float, default=.50)
    p.add_argument('--maximum-vertical-rmse', type=float, default=.30)
    p.add_argument('--maximum-vertical-error', type=float, default=.75)
    p.add_argument('--resume', action='store_true')
    return p


def validate_output_location(args):
    """Check before even creating the sibling lock, including old external imports."""
    output = args.output_dir.resolve()
    parent_path = args.parent_build_report.resolve()
    parent = json.loads(parent_path.read_text())
    imported = json.loads(Path(parent['import_report']).read_text())
    protected = [parent_path.parent, args.new_bag_root.resolve(), PROJECT]
    protected += [Path(row['bag']).resolve() for row in imported['bags']]
    protected += [Path(s['manifest']).resolve().parent for s in imported['sessions']]
    protected += [Path(parent['import_report']).resolve().parent]
    protected += [Path(p).resolve().parent for p in parent.get('files', {}).values()]
    for key in ('config', 'anchors'):
        if key in parent.get('gnss', {}):
            protected.append(Path(parent['gnss'][key]).resolve().parent)
    if any(output == root or output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError('new output overlaps parent/project/source evidence')
    if any((folder / 'metadata.yaml').is_file() for folder in output.parents):
        raise ValueError('new output must not be inside a ROS bag')


def prepare_state(args):
    from import_vehicle_bags import discover_bags, safe_name
    from gnss_station_anchors import validate_config
    args.new_session = safe_name(args.new_session, 'new session')
    output = args.output_dir.resolve()
    parent_path = args.parent_build_report.resolve()
    bag_root = args.new_bag_root.resolve()
    protected = [parent_path.parent, bag_root, PROJECT]
    if any(output == root or output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError('new output must be separate from parent, project and source bags')
    request = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    request['environment'] = {k: os.environ.get(k) for k in THREAD_KEYS}
    if args.resume:
        state = json.loads((output / 'incremental_state.json').read_text())
        if state.get('schema') != SCHEMA or state['request'] != request:
            raise ValueError('resume arguments/environment differ from frozen request')
        verify_bindings(state['input_bindings']); verify_bindings(state['source_bindings'])
        if bindings(source_files()) != state['source_bindings']:
            raise ValueError('incremental implementation changed since stage receipts were created')
        return state, json.loads((output / 'build_report.json').read_text())
    if output.exists():
        raise ValueError('output already exists; use --resume only for this exact incremental request')
    from incremental_candidate_cache import validate_parent_compatibility
    compatibility = validate_parent_compatibility(parent_path, args.compatibility_policy, current_project=PROJECT)
    parent, imported, frozen = parent_inputs(parent_path)
    protected += [Path(row['bag']).resolve() for row in imported['bags']]
    protected += [Path(path).resolve().parent for path in frozen]
    if any(output == root or output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError('new output overlaps immutable parent evidence')
    if args.new_session in {s['session'] for s in imported['sessions']}:
        raise ValueError('new session already exists in parent')
    confirmation = json.loads(args.datum_confirmation.read_text())
    if (confirmation.get('confirmed') is not True or not confirmation.get('source') or
            not isinstance(confirmation.get('statement'), str) or not confirmation['statement'].strip()):
        raise ValueError('explicit CGCS2000 reclassification confirmation/source/statement required')
    config = json.loads(Path(parent['gnss']['config']).read_text())
    for key in ('ellipsoid', 'ellipsoid_parameters', 'datum_conversion_applied'):
        config.pop(key, None)
    config.update(datum='CGCS2000', datum_reference_epoch=2000.0,
                  datum_source=confirmation['source'], datum_confirmed=True,
                  datum_confirmation=confirmation['statement'], lever_arm_lidar_m=args.lever_arm,
                  lever_arm_confirmed=True, lever_arm_source='user_authorized_incremental_build',
                  lever_arm_uncertainty_m=None)
    config = validate_config(config)
    if any(not __import__('math').isfinite(value) or value <= 0 for value in (
            args.maximum_horizontal_rmse, args.maximum_horizontal_error,
            args.maximum_vertical_rmse, args.maximum_vertical_error)):
        raise ValueError('GNSS thresholds must be finite and positive')
    discovered = discover_bags(bag_root, lidar_topic=parent['parameters']['lidar_topic'])
    if len({row['session'] for row in discovered}) != 1:
        raise ValueError('--new-bag-root must contain exactly one new capture session')
    for row in discovered:
        row.update(session=args.new_session, physical_station_id=args.new_session + '/' + row['station_id'])
        frozen[str(Path(row['bag']) / 'metadata.yaml')] = build.digest(Path(row['bag']) / 'metadata.yaml')
    if {r['bag'] for r in discovered} & {r['bag'] for r in imported['bags']}:
        raise ValueError('new input repeats a parent bag')
    frozen.update(bindings([args.compatibility_policy, args.datum_confirmation]))
    output.mkdir(parents=True)
    inputs = output / 'inputs'
    capture = inputs / 'new_capture_manifest.json'
    write_json(capture, {'schema_version': 1, 'bags': capture_rows({'bags': discovered})})
    config_path = inputs / 'gnss_config.json'; write_json(config_path, config)
    reclassification = inputs / 'datum_reclassification.json'
    write_json(reclassification, dict(parent_build=bind(parent_path),
        original_anchors=bind(parent['gnss']['anchors']), confirmation=confirmation,
        original_datum=json.loads(Path(parent['gnss']['anchors']).read_text())['datum'],
        new_datum='CGCS2000', datum_reference_epoch=2000.0,
        operation='correct declared datum and re-extract raw GNSS; no physical datum transformation',
        new_gnss_config=bind(config_path)))
    frozen.update(bindings([capture, config_path, reclassification]))
    parameters = dict(parent['parameters'], bag_root=None, manifest=None, output_dir=str(output),
                      gnss_config=str(config_path), cache_migration=None, cache_migration_sha256=None)
    state = dict(schema=SCHEMA, request=request, input_bindings=frozen,
                 source_bindings=bindings(source_files()), stages={},
                 new_records=discovered, parent=parent, gnss_config=str(config_path),
                 new_capture_manifest=str(capture), datum_reclassification=str(reclassification))
    report = dict(schema_version=2, workflow='append session; reuse measured old pairs; joint revalidation and full fusion',
        status='running', stage='initialized', started_utc=utc(), output=str(output),
        input=str(bag_root), parameters=parameters, parent_build=bind(parent_path),
        incremental_build={'schema': SCHEMA, 'new_session': args.new_session,
                           'parent_stations': len(imported['bags']), 'new_stations': len(discovered),
                           'datum_reclassification': bind(reclassification),
                           'source_compatibility': compatibility,
                           'parent_sources': parent['source_sha256'], 'geometry_reused_as_final_map': False},
        source_sha256={str(Path(path).relative_to(HERE.parent)): sha for path, sha in state['source_bindings'].items()},
        execution_environment=request['environment'], validation_backend=parent.get('validation_backend'),
        coordinate_frame='parent first station LiDAR frame; global poses are jointly reoptimized',
        uses_imu=False, uses_gnss=True, uses_vehicle_odometry=False, gnss_used_for_registration=False,
        gnss_used_for_candidate_screening=True, raw_navigation_topics_processed=True,
        release_approved=False, independent_validation='not_run', online_localization_verified=False,
        commands=[], stage_reuse={'parent_import': 'immutable clouds and raw visibility reused'},
        validation_stages={'registration': 'not_run', 'fusion': 'not_run', 'georeference': 'not_run'},
        limitations=parent.get('limitations', []) + ['Interrupted fusion restarts the full fusion stage; no block-level resume.'],
        gnss={'config': str(config_path), 'config_sha256': build.digest(config_path),
              'scope': 'CGCS2000 antenna anchors; rigid geographic association after geometric validation'})
    return state, report


def execute_pipeline(args, state, report, runner):
    from import_vehicle_bags import verify_source_unchanged
    parent = state['parent']; output = args.output_dir.resolve()
    parent_import = json.loads(Path(parent['import_report']).read_text())
    check_snapshots(parent_import)
    for row in state['new_records']:
        verify_source_unchanged(row)
    params = argparse.Namespace(**parent['parameters'])

    if params.backend == 'gpu':
        def preflight(work):
            runner.run('gpu_preflight', 'mapping_backend.py', ['--check-gpu'], work)
            return {'passed': True}, [runner.report['stage_logs']['gpu_preflight'][-1]]
        runner.phase('gpu_preflight', [], preflight)

    def import_new(work):
        target = work / 'stations'
        cmd = ['--manifest', state['new_capture_manifest'], '--output-dir', target,
               '--lidar-topic', params.lidar_topic,
               '--auto-stationary-crop' if params.auto_stationary_crop else '--no-auto-stationary-crop']
        cmd += build.options(params, IMPORT_OPTIONS)
        if params.require_extended_fields:
            cmd.append('--require-extended-fields')
        runner.run('import_new', 'import_vehicle_bags.py', cmd, work)
        path = target / 'import_report.json'
        unused, evidence = imported_evidence(path)
        return {'path': str(path)}, evidence
    new = runner.phase('import_new', [state['new_capture_manifest']], import_new)

    def merge(work):
        fresh = json.loads(Path(new['path']).read_text())
        path, capture = merge_imports(parent_import, fresh, work)
        unused, evidence = imported_evidence(path)
        evidence.update(bindings([capture]))
        return {'path': str(path), 'capture': str(capture)}, evidence
    merged = runner.phase('merge_import', [parent['import_report'], new['path']], merge)
    imported = json.loads(Path(merged['path']).read_text()); check_snapshots(imported)
    report.update(import_report=merged['path'], import_report_sha256=build.digest(merged['path']),
                  source_manifest_sha256=bindings([s['manifest'] for s in imported['sessions']]))
    report['parameters']['manifest'] = merged['capture']

    def gnss(work):
        target = work / 'gnss'
        runner.run('gnss_anchors', 'gnss_station_anchors.py',
            ['--import-report', merged['path'], '--config', state['gnss_config'], '--output-dir', target], work)
        path = target / 'anchors.json'; anchors = json.loads(path.read_text())
        if (anchors['import_report_sha256'] != report['import_report_sha256'] or
                anchors['config_sha256'] != report['gnss']['config_sha256'] or
                [label(r) for r in anchors['stations']] != [label(r) for r in imported['bags']]):
            raise ValueError('GNSS anchor binding/order differs from combined import')
        return {'path': str(path)}, [path]
    anchors = runner.phase('gnss_anchors', [merged['path'], state['gnss_config']], gnss)
    anchor_data = json.loads(Path(anchors['path']).read_text())
    report['gnss'].update(anchors=anchors['path'], anchors_sha256=build.digest(anchors['path']),
                          eligible_stations=sum(s['eligible'] for s in anchor_data['stations']))

    def segments(work):
        path = work / 'capture_segments.json'
        runner.run('capture_segments', 'capture_segments.py',
            ['--import-report', merged['path'], '--anchors', anchors['path'], '--output', path], work)
        data = json.loads(path.read_text())
        if data['bindings']['import_report'] != bind(merged['path']):
            raise ValueError('capture segmentation binding differs')
        return {'path': str(path)}, [path]
    segmentation = runner.phase('capture_segments', [merged['path'], anchors['path']], segments)
    report['capture_segments'] = bind(segmentation['path'])

    def cache(work):
        from incremental_candidate_cache import prepare_incremental_cache
        path = prepare_incremental_cache(args.parent_build_report, Path(merged['path']),
                                         work / 'cache', args.compatibility_policy)
        return {'path': str(path)}, [p for p in (work / 'cache').rglob('*')
                                     if p.is_file() and not p.name.endswith('.lock')]
    cached = runner.phase('candidate_cache', [args.parent_build_report, merged['path'], args.compatibility_policy], cache)
    report['incremental_candidate_cache'] = bind(cached['path'])

    def registration(work):
        target = work / 'registration'
        replacements = {'--output-dir': [target],
            '--session': [s['session'] + '=' + s['manifest'] for s in imported['sessions']],
            '--capture-segments': [segmentation['path']],
            '--capture-segments-sha256': [build.digest(segmentation['path'])],
            '--incremental-candidate-cache': [cached['path']],
            '--incremental-candidate-cache-sha256': [build.digest(cached['path'])]}
        cmd = replace_arguments(recorded_arguments(parent, 'register_stations.py'), replacements,
            remove=('--migrated-candidate-cache', '--migrated-candidate-cache-sha256',
                    '--candidate-checkpoint-dir', '--resume-candidate-checkpoint'))
        # Native registration always requires a new output. Its checkpoint reader
        # validates the previous journal and copies verified records into the new one.
        for previous in reversed(state['stages']['registration']['attempts'][:-1]):
            checkpoint = Path(previous) / 'registration' / 'candidate_checkpoint'
            if all((checkpoint / name).is_file() for name in ('metadata.json', 'candidates.jsonl', 'lock')):
                cmd += ['--resume-candidate-checkpoint', str(checkpoint)]
                state['stages']['registration'].setdefault('checkpoint_sources', []).append(
                    bindings([checkpoint / 'metadata.json', checkpoint / 'candidates.jsonl']))
                break
        runner.run('registration', 'register_stations.py', cmd, work)
        path = target / 'registration_report.json'; result = json.loads(path.read_text())
        if result.get('optimizer_success') is not True or result.get('nodes') != len(imported['bags']):
            raise ValueError('joint registration did not optimize every input station')
        if result.get('station_manifest_sha256') != report['source_manifest_sha256']:
            raise ValueError('registration consumed different station manifests')
        poses = target / 'station_poses.csv'
        with poses.open() as stream:
            pose_rows = list(csv.DictReader(stream))
        if ([label(row) for row in pose_rows] != [label(row) for row in imported['bags']] or
                [int(row['node_id']) for row in pose_rows] != list(range(len(imported['bags']))) or
                [row['physical_station_id'] for row in pose_rows] != [row['physical_station_id'] for row in imported['bags']]):
            raise ValueError('registration changed original station order/physical identities')
        return {'path': str(path), 'poses': str(poses)}, [path, poses]
    registered = runner.phase('registration', [merged['path'], segmentation['path'], cached['path'],
        *report['source_manifest_sha256']], registration)
    report.update(station_poses=registered['poses'], station_poses_sha256=build.digest(registered['poses']),
                  registration_report=registered['path'], registration_report_sha256=build.digest(registered['path']))
    report['validation_stages']['registration'] = 'passed'
    report['stage_reuse']['registration'] = 'old pair measurements plus newly measured pairs; all graph gates rerun'

    def fusion(work):
        target = work / 'maps'
        previous = recorded_arguments(parent, 'fuse_station_map.py')
        if previous[0] != parent['station_poses']:
            raise ValueError('parent fusion command does not bind parent station poses')
        cmd = replace_arguments([registered['poses'], *previous[1:]], {'--output-dir': [target]})
        runner.run('fusion', 'fuse_station_map.py', cmd, work)
        path = target / 'map_report.json'; result = json.loads(path.read_text())
        build.verify_station_pose_binding(report, result)
        if result.get('status') != 'complete' or result.get('quality_passed') is not True:
            raise ValueError('full fusion quality gates failed')
        return {'path': str(path)}, [path, *result['files'].values()]
    fused = runner.phase('fusion', [registered['path'], registered['poses'], *report['source_manifest_sha256']], fusion)
    maps = json.loads(Path(fused['path']).read_text())
    report.update(map_report=fused['path'], map_report_sha256=build.digest(fused['path']),
                  files=maps['files'], files_sha256={k: build.digest(v) for k, v in maps['files'].items()},
                  stations=len(imported['bags']), sessions=len(imported['sessions']))
    report['validation_stages']['fusion'] = 'passed'; report['stage_reuse']['fusion'] = 'full_joint_map_rerun'

    def geographic(work):
        path = work / 'georeference.json'
        runner.run('georeference', 'gnss_georeference.py',
            ['--poses', registered['poses'], '--anchors', anchors['path'], '--map-file', maps['files']['static_map'],
             '--output', path, '--lever-arm', *args.lever_arm,
             '--maximum-horizontal-rmse', args.maximum_horizontal_rmse,
             '--maximum-horizontal-error', args.maximum_horizontal_error,
             '--maximum-vertical-rmse', args.maximum_vertical_rmse,
             '--maximum-vertical-error', args.maximum_vertical_error], work)
        build.attach_georeference(copy.deepcopy(report), path, 0)
        return {'path': str(path)}, [path, work / 'georeference_report.json']
    geo = runner.phase('georeference', [registered['poses'], anchors['path'], maps['files']['static_map']], geographic)
    verify_bindings(state['input_bindings']); verify_bindings(state['source_bindings'])
    build.attach_georeference(report, geo['path'], 0)
    datum = anchor_data['datum']
    report['coordinate_frame'] = f'local map in metres; accepted rigid {datum} ENU association in georeference artifact'
    report['validation_stages']['georeference'] = 'accepted_under_user_authorized_policy'
    report['stage_reuse']['georeference'] = 'rerun'
    report['georeference_acceptance_policy'] = dict(maximum_horizontal_rmse_m=args.maximum_horizontal_rmse,
        maximum_horizontal_error_m=args.maximum_horizontal_error, maximum_vertical_rmse_m=args.maximum_vertical_rmse,
        maximum_vertical_error_m=args.maximum_vertical_error, lever_arm_lidar_m=args.lever_arm,
        datum=datum, datum_reference_epoch=2000.0, independent_deployment_validation=False)
    report.update(stage='complete', finished_utc=utc()); report.pop('error', None)
    runner.save()


def main(argv=None):
    args = parser().parse_args(argv)
    # Lock lives beside the new result, allowing identity checks before creating it.
    output = args.output_dir.resolve()
    try:
        validate_output_location(args)
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = output.parent / ('.' + output.name + '.incremental.lock')
        with lock.open('a') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            state, report = prepare_state(args)
            runner = StageRunner(output, state, report); runner.lock_fd = stream.fileno(); runner.save()
            def interrupted(signum, frame):
                raise KeyboardInterrupt(f'interrupted by signal {signum}')
            old = signal.signal(signal.SIGTERM, interrupted)
            try:
                execute_pipeline(args, state, report, runner)
            finally:
                signal.signal(signal.SIGTERM, old)
        print(f'Incremental candidate map complete: {output / "build_report.json"}', flush=True)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError, KeyboardInterrupt) as error:
        if 'runner' in locals():
            runner.report.update(status='failed', error=str(error), finished_utc=utc())
            runner.save()
        print(f'Incremental build stopped: {error}', file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
