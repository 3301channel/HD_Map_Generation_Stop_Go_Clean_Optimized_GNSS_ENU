"""Strictly bound reuse of failed-build pair evidence; never relax quality gates."""
from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np

from validation_provenance import checked_digest, digest, load_stations, read_bound_json, valid_digest, source_identity


RESUME_ARGUMENTS = {'resume_candidates', 'resume_build_report',
                    'resume_build_report_sha256', 'resume_failure_report_sha256',
                    'resume_pair_plan', 'resume_component',
                    'resume_append_plan', 'resume_append_plan_sha256'}
OPERATIONAL_ARGUMENTS = {'output_dir', 'cache_size', 'registration_workers'}
PAIR_WORKER_FUNCTIONS = ('pair_random_seed', '_evaluate_pair', '_initialize_registration_worker',
                         '_registration_worker', 'collect_pair_metrics', 'pair_schedule')


def verify_append_inputs(provenance):
    """Recheck the entire bound parent/append evidence, including excluded stops."""
    for path, expected in provenance['append']['verified_input_files_sha256'].items():
        checked_digest(path, expected, 'append recovery input')


def _append_visibility_bindings(stations, manifest_path, bindings):
    # Bind original raw bytes without allocating every station's five KD trees.
    # The unchanged registration cache still performs full raw-array validation
    # for every current station; even excluded parent stations are hash-checked.
    from visibility_evidence import SCHEMA, DEFAULT_FRAMES, object_sha256
    for station in stations:
        cloud = Path(station['cloud']).resolve()
        bindings[str(cloud)] = checked_digest(cloud, station.get('cloud_sha256'), 'append station cloud')
        reference = station.get('visibility')
        _require(isinstance(reference, dict) and valid_digest(reference.get('sha256')),
                 'append requires bound raw visibility for every original and new station')
        path = Path(reference['manifest'])
        path = (path if path.is_absolute() else manifest_path.parent/path).resolve()
        data, value = read_bound_json(path, reference['sha256'], 'append raw sidecar')
        bindings[str(path)] = value
        identity = {'session': station['session'], 'station_id': station['station_id'],
                    'physical_station_id': station['physical_station_id']}
        _require(data.get('schema') == SCHEMA and data.get('identity') == identity and
                 data.get('geometry_sha256') == station['cloud_sha256'] and
                 data.get('source_provenance_sha256') == object_sha256(station['source_provenance']) and
                 data.get('bag_content_sha256') == station['source_provenance']['bag_content_sha256'],
                 'append raw visibility identity/source differs')
        frames = data.get('frames', [])
        _require(data.get('frame_count') == DEFAULT_FRAMES and len(frames) == DEFAULT_FRAMES,
                 'append raw visibility requires all five frames')
        seen = set()
        for frame in frames:
            file = (path.parent/frame['file']).resolve()
            _require(file.is_relative_to(path.parent) and file not in seen, 'unsafe/duplicate append raw frame')
            seen.add(file)
            bindings[str(file)] = checked_digest(file, frame.get('sha256'), 'append raw frame')


def _load_append_plan(args, build_hash, failure_hash, audit_hash, original_manifests):
    _require(getattr(args, 'resume_component', None) and not getattr(args, 'resume_pair_plan', None),
             'append requires one complete component and forbids arbitrary add/retry plans')
    _require(valid_digest(getattr(args, 'resume_append_plan_sha256', None)), 'append plan requires SHA256 pin')
    path = Path(args.resume_append_plan).resolve()
    plan, plan_hash = read_bound_json(path, args.resume_append_plan_sha256, 'append plan')
    required = {'schema_version', 'operation', 'component_anchor', 'parent', 'append_import',
                'expected_old_station_count', 'expected_cached_pair_count',
                'expected_combined_station_count', 'graph_only_changes'}
    _require(set(plan) == required and plan['schema_version'] == 1 and
             plan['operation'] == 'append_complete_sessions_to_cached_component', 'unsupported append plan')
    _require(plan['component_anchor'] == args.resume_component, 'append component anchor differs')
    _require(plan['parent'] == {'build_report_sha256': build_hash, 'failure_report_sha256': failure_hash,
                               'candidate_audit_sha256': audit_hash}, 'append parent evidence differs')
    for key in ('expected_old_station_count', 'expected_cached_pair_count', 'expected_combined_station_count'):
        _require(type(plan[key]) is int and plan[key] > 0, 'invalid append expected count: '+key)
    source = plan['append_import']
    _require(isinstance(source, dict) and set(source) == {'report', 'sha256', 'sessions'} and
             isinstance(source['report'], str) and Path(source['report']).is_absolute() and
             valid_digest(source['sha256']), 'invalid appended import binding')
    imported, import_hash = read_bound_json(source['report'], source['sha256'], 'appended import report')
    _require(imported.get('status') == 'complete' and imported.get('failures') == [], 'appended import incomplete')
    declarations = source['sessions']
    _require(isinstance(declarations, list) and bool(declarations), 'append must declare complete sessions')
    bindings = {str(path): plan_hash, str(Path(source['report']).resolve()): import_hash}
    sessions, labels, station_map = [], [], {}
    manifest_hashes, physical = {}, set()
    report_sessions = []
    for item in declarations:
        _require(isinstance(item, dict) and set(item) == {'session', 'manifest', 'sha256', 'station_count'},
                 'invalid append session declaration')
        name = item['session']
        _require(isinstance(name, str) and name and '/' not in name and name not in original_manifests and
                 name not in [value[0] for value in sessions], 'append session must be new and unique')
        _require(isinstance(item['manifest'], str) and Path(item['manifest']).is_absolute() and
                 valid_digest(item['sha256']) and type(item['station_count']) is int and item['station_count'] > 0,
                 'invalid append manifest/count binding')
        manifest_path = Path(item['manifest']).resolve()
        manifest, manifest_hash = read_bound_json(manifest_path, item['sha256'], 'appended station manifest')
        _require(manifest.get('session') == name, 'appended manifest session differs')
        order = _station_order(manifest)
        _require(len(order) == item['station_count'], 'appended station count differs')
        stations = load_stations(manifest_path, manifest_hash)
        _append_visibility_bindings(stations, manifest_path, bindings)
        for station in stations:
            label = name+'/'+station['station_id']
            _require(label not in station_map and station['physical_station_id'] not in physical,
                     'duplicate appended label or physical identity')
            station_map[label] = station
            physical.add(station['physical_station_id'])
        labels.extend(name+'/'+station for station in order)
        sessions.append((name, manifest_path))
        manifest_hashes[str(manifest_path)] = manifest_hash
        bindings[str(manifest_path)] = manifest_hash
        report_sessions.append({'session': name, 'manifest': str(manifest_path), 'stations': len(order)})
    _require(imported.get('sessions') == report_sessions, 'append report must contain exactly declared complete sessions')
    count = len(labels)
    _require(all(type(imported.get(key)) is int and imported[key] == count for key in
                 ('expected_stations', 'completed_stations', 'successful_stations')), 'appended import counts incomplete')
    bags = imported.get('bags', [])
    _require(isinstance(bags, list) and len(bags) == count, 'appended import bag coverage incomplete')
    bag_labels = set()
    for bag in bags:
        label = bag.get('session', '')+'/'+bag.get('station_id', '')
        _require(label in station_map and label not in bag_labels, 'appended import bag labels differ')
        station = station_map[label]
        _require(bag.get('physical_station_id') == station['physical_station_id'] and
                 bag.get('source_provenance') == station['source_provenance'] and
                 bag.get('processing', {}).get('source_provenance') == station['source_provenance'],
                 'appended import bag provenance differs from station')
        bag_labels.add(label)
    return plan, {'plan': str(path), 'plan_sha256': plan_hash,
        'import_report': str(Path(source['report']).resolve()), 'import_report_sha256': import_hash,
        'sessions': sessions, 'labels': labels, 'station_map': station_map,
        'manifest_sha256': manifest_hashes, 'verified_input_files_sha256': bindings}


def _append_graph_changes(plan, actual, expected):
    changes = plan['graph_only_changes']
    _require(isinstance(changes, dict) and set(changes) == {'stable_structure_constraints'},
             'append permits only explicit stable-structure disablement')
    change = changes['stable_structure_constraints']
    _require(isinstance(change, dict) and set(change) == {'from', 'to', 'reason'} and
             change['from'] is True and change['to'] is False and
             expected.get('stable_structure_constraints') is True and actual.get('stable_structure_constraints') is False and
             isinstance(change['reason'], str) and bool(change['reason'].strip()),
             'append graph change must explicitly disable stable-structure adjustment')
    return {'stable_structure_constraints': {**change,
            'scope': 'optional post-pair pose adjustment only; not a passed structure validation',
            'pair_numerics_and_schedule_unchanged': True}}


def _normal(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, (tuple, list)):
        return [_normal(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _normal(item) for key, item in value.items()}
    return value


def _require(condition, message):
    if not condition:
        raise ValueError('candidate recovery: ' + message)


def restore_metrics(value):
    """Restore solver matrices, leaving JSON diagnostics/history in JSON form.

    Pair rows wrap their numerical payload in ``metrics``. Accepted hypotheses
    are also solver inputs. Other nested dictionaries (candidate diagnostics,
    ray reports and historical attempts) are serialization-only evidence and
    must not acquire numpy arrays just because a field is named transform.
    """
    if isinstance(value, list):
        return [restore_metrics(item) for item in value]
    if not isinstance(value, dict):
        return value
    output = dict(value)
    for key in ('metrics', '_accepted_hypotheses'):
        if key in output:
            output[key] = restore_metrics(output[key])
    for key, shape in [('transform', (4, 4)), ('information', (6, 6))]:
        if key in output:
            matrix = np.asarray(output[key], dtype=float)
            _require(matrix.shape == shape and np.isfinite(matrix).all(),
                     'invalid cached ' + key)
            output[key] = matrix
    return output


def accepted_candidates(metrics):
    candidates = metrics.get('_accepted_hypotheses', [])
    if not candidates and metrics.get('accepted') and not metrics.get('rejection_reasons'):
        candidates = [metrics]
    return candidates


def merge_retry(reg, previous, current, args, search):
    """Additional search cannot erase earlier quality-passing alternatives."""
    candidates = accepted_candidates(previous) + accepted_candidates(current)
    merged = reg.select_hypotheses(candidates, args) if candidates else dict(current)
    merged['recovery_attempts'] = [previous, dict(current, recovery_search=search)]
    return merged


def _module_ast(path, exclude=()):
    tree = ast.parse(Path(path).read_text())
    tree.body = [item for item in tree.body
                 if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or item.name not in exclude]
    return ast.dump(tree, include_attributes=False)


def _function_asts(path, names):
    tree = ast.parse(Path(path).read_text())
    result = {}
    for name in names:
        matches = [item for item in tree.body
                   if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name]
        _require(len(matches) == 1,
                 f'pair worker source must define exactly one {name}: {path}')
        result[name] = ast.dump(matches[0], include_attributes=False)
    return result


def _registration_entry_point(build):
    """Resolve a bound command without importing or executing any wrapper."""
    commands = build.get('commands', [])
    scripts = [Path(command[2]).resolve() for command in commands
               if len(command) > 2 and Path(command[2]).name == 'register_stations.py']
    wrapped = [command for command in commands
               if len(command) > 2 and Path(command[2]).name == 'registration_checkpoint_launcher.py']
    if not wrapped:
        # Preserve the original direct-command contract, including older builds
        # that predate helper metadata and command_runs.
        _require(len(scripts) == 1, 'old build must bind exactly one registration command')
        return scripts[0], None
    _require(len(scripts) + len(wrapped) == 1, 'old build must bind exactly one registration command')
    command = wrapped[0]
    execution = build.get('registration_execution', {})
    helpers = build.get('execution_helpers_sha256', {})
    _require(isinstance(execution, dict) and isinstance(helpers, dict), 'invalid execution helper binding')
    for key in ('numeric_entry_point', 'checkpoint_launcher', 'resource_adapter'):
        _require(isinstance(execution.get(key), str) and Path(execution[key]).is_absolute(),
                 'missing absolute execution binding: ' + key)
    launcher = Path(execution['checkpoint_launcher']).resolve()
    adapter = Path(execution['resource_adapter']).resolve()
    _require(launcher == Path(command[2]).resolve() and launcher.name == 'registration_checkpoint_launcher.py',
             'checkpoint launcher differs from executed command')
    _require(adapter.name == 'run_registration_resource_stage.py' and adapter.parent == launcher.parent,
             'unsupported resource adapter')
    helper_hashes = {str(path): checked_digest(path, helpers.get(str(path)), 'execution helper')
                     for path in (launcher, adapter)}
    _require(len(command) > 4 and command[3] == '--project' and command.count('--project') == 1 and
             not any(str(value).startswith('--project=') for value in command),
             'checkpoint command requires exactly one explicit --project')
    _require(Path(command[4]).is_absolute(), 'checkpoint project must be absolute')
    project = Path(command[4]).resolve()
    for key in ('registration_source_project', 'source_project'):
        _require(isinstance(build.get(key), str) and Path(build[key]).is_absolute() and
                 Path(build[key]).resolve() == project, 'checkpoint project differs from ' + key)
    entry = Path(execution['numeric_entry_point']).resolve()
    _require(entry == project / 'tools/stop_go/register_stations.py',
             'numeric entry point differs from checkpoint project')
    hashes = build.get('source_sha256', {})
    _require(isinstance(hashes, dict) and bool(hashes) and
             build.get('registration_source_sha256') == {'tools/' + name: value for name, value in hashes.items()},
             'registration source hash paths differ from original source binding')
    runs = [run for run in build.get('command_runs', []) if run.get('stage') == 'registration']
    _require(len(runs) == 1 and runs[0].get('command') == command,
             'registration command history differs from executed checkpoint command')
    for name in ('registration_workers', 'cache_size'):
        option = '--' + name.replace('_', '-')
        _require(command.count(option) == 1 and not any(str(value).startswith(option + '=') for value in command),
                 'checkpoint command requires exactly one ' + option)
        position = command.index(option)
        value = execution.get(name)
        _require(type(value) is int and value > 0 and position + 1 < len(command) and
                 command[position + 1] == str(value) and build.get('parameters', {}).get(name) == value,
                 'resource setting differs between command and report: ' + name)
    return entry, {'kind': 'sha_bound_checkpoint_launcher', 'command': command,
                   'project': str(project), 'numeric_entry_point': str(entry),
                   'execution_helpers_sha256': helper_hashes,
                   'wrapper_executed_by_recovery': False}


def verify_source_binding(build, current_tools):
    entry, execution_binding = _registration_entry_point(build)
    old_tools = entry.parent.parent
    hashes = build.get('source_sha256', {})
    _require(bool(hashes) and 'stop_go/register_stations.py' in hashes,
             'old build lacks source hashes')
    for name, expected in hashes.items():
        path = (old_tools / name).resolve()
        _require(path.is_relative_to(old_tools), 'invalid source path')
        checked_digest(path, expected, 'original build source')
    # Recover pair measurements only. CLI, orchestration, graph selection and
    # pose-graph optimization / directional surface factors may change; every
    # graph decision, surface constraint and optimized pose must be recomputed.
    # Pair registration, proposals and evidence gates
    # remain bound to the original algorithms. The original source tree is
    # verified above even for later-stage modules whose current version differs.
    compatible = ['stop_go/global_candidates.py', 'stop_go/motion_constraints.py',
                  'stop_go/ray_consistency.py', 'stop_go/ray_model_validation.py',
                  'stop_go/visibility_evidence.py',
                  'stop_go/cycle_hypotheses.py', 'hdmap_common/pcd_io.py',
                  'hdmap_common/poses.py']
    for name in compatible:
        _require(name in hashes, 'missing numerical source binding: ' + name)
        checked_digest(current_tools / name, hashes[name], 'current numerical source')
    # Optional accelerator code and its native runtime binding are numerical
    # dependencies too; never reuse GPU measurements after changing them.
    gpu_files = ('validation_backend.py', 'gpu_validation.py', 'gpu_neighbors.py',
                 'ray_kernel.py', 'ray_cuda.cu', 'libray_cuda.so',
                 'mapping_backend.py', 'gpu_gicp.py', 'gpu_runtime_binding.py',
                 'strict_gpu_normals.py', 'strict_normal_kernel.py',
                 'strict_normal_cuda.cu', 'libstrict_normal_cuda.so',
                 'target_fft_cache.py', 'coarse_pipeline.py',
                 'checkpoint_collection.py', 'candidate_journal.py')
    for filename in gpu_files:
        name = 'stop_go/' + filename
        if name in hashes:
            checked_digest(current_tools/name, hashes[name], 'current accelerator source')
    _require(_module_ast(old_tools / 'stop_go/register_stations.py', {'main'}) ==
             _module_ast(current_tools / 'stop_go/register_stations.py', {'main'}),
             'current registration functions differ from cached numerical implementation')
    # joint_registration also contains pair scheduling/execution. Allow changes
    # to its graph stages without allowing cached pair evidence to outlive a
    # changed seed, worker setup, registration call or candidate schedule.
    old_workers = _function_asts(old_tools / 'stop_go/joint_registration.py', PAIR_WORKER_FUNCTIONS)
    current_workers = _function_asts(current_tools / 'stop_go/joint_registration.py', PAIR_WORKER_FUNCTIONS)
    for name in PAIR_WORKER_FUNCTIONS:
        _require(old_workers[name] == current_workers[name],
                 'current pair worker function differs from cached numerical implementation: ' + name)
    selection_hashes = {}
    for name in ['stop_go/joint_hypotheses.py', 'stop_go/joint_registration.py',
                 'stop_go/pose_graph_optimizer.py', 'stop_go/stable_structure_constraints.py']:
        _require(name in hashes, 'missing original selection source binding: ' + name)
        selection_hashes[name] = {'original_sha256': hashes[name],
                                  'current_sha256': digest(current_tools / name)}
    result = {'original_tools': str(old_tools), 'source_sha256': hashes,
            'candidate_numerics_and_quality_gates_unchanged': True,
            'pair_worker_functions_unchanged': True,
            'pair_worker_functions': list(PAIR_WORKER_FUNCTIONS),
            'reuse_scope': 'pair_measurements_only',
            'cached_graph_conclusions_reused': False,
            'recompute_required': ['graph_selection', 'surface_constraint_collection',
                                   'pose_graph_optimization', 'surface_constraint_validation',
                                   'post_optimization_validation'],
            'graph_selection_source_sha256': selection_hashes,
            'graph_selection_implementation_may_differ': True,
            'graph_optimizer_implementation_may_differ': True,
            'graph_surface_constraints_implementation_may_differ': True}
    if execution_binding is not None:
        result['registration_execution_binding'] = execution_binding
    return result


def _station_order(manifest):
    items = manifest.get('stations', [])
    names = [item['station_id'] for item in items]
    order = manifest.get('station_order') or names
    _require(len(names) == len(set(names)) and len(order) == len(names) and set(order) == set(names),
             'manifest station_order must contain every station exactly once')
    return order


def _canonical_station(station, manifest_path):
    item = dict(station)
    cloud = Path(item['cloud']).expanduser()
    item['cloud'] = str((cloud if cloud.is_absolute() else manifest_path.parent / cloud).resolve())
    return item


def project_component(anchor, original_labels, original_manifests, rows, args, labels):
    """Project exactly one complete old evidence component; no arbitrary subset."""
    inverse = {label: index for index, label in original_labels.items()}
    _require(anchor in inverse, 'unknown component anchor')
    adjacency = {index: set() for index in original_labels}
    for row in rows:
        if accepted_candidates(row['metrics']):
            adjacency[row['target']].add(row['source'])
            adjacency[row['source']].add(row['target'])
    selected, pending = {inverse[anchor]}, [inverse[anchor]]
    while pending:
        for neighbour in adjacency[pending.pop()] - selected:
            selected.add(neighbour)
            pending.append(neighbour)
    expected_labels = [original_labels[index] for index in sorted(selected)]
    _require([labels[index] for index in range(len(labels))] == expected_labels,
             'subset must contain the entire selected component in original order')
    selected_labels = set(expected_labels)
    selected_sessions = [name for name in original_manifests
                         if any(label.startswith(name + '/') for label in selected_labels)]
    _require([name for name, _ in args.session] == selected_sessions,
             'component session list/order differs from original')
    derived_hashes = {}
    for name, path in args.session:
        path = Path(path).resolve()
        old_path, original = original_manifests[name]
        subset, subset_hash = read_bound_json(path)
        _require({k: v for k, v in subset.items() if k not in {'stations', 'station_order'}} ==
                 {k: v for k, v in original.items() if k not in {'stations', 'station_order'}},
                 'component manifest metadata differs from bound original')
        expected_items = [_canonical_station(item, old_path) for item in original['stations']
                          if name + '/' + item['station_id'] in selected_labels]
        actual_items = [_canonical_station(item, path) for item in subset.get('stations', [])]
        _require(actual_items == expected_items,
                 'component station content/order differs from bound original')
        _require(_station_order(subset) == [station for station in _station_order(original)
                                           if name + '/' + station in selected_labels],
                 'component station_order differs from original')
        load_stations(path, subset_hash)
        derived_hashes[str(path)] = subset_hash
    mapping = {old: new for new, old in enumerate(sorted(selected))}
    projected = [dict(row, target=mapping[row['target']], source=mapping[row['source']])
                 for row in rows if row['target'] in selected and row['source'] in selected]
    metadata = {'anchor': anchor, 'selection_rule': 'one whole connected component of old accepted geometry',
                'selected_labels': expected_labels,
                'excluded_labels': [original_labels[index] for index in original_labels if index not in selected],
                'old_to_new_node_indices': {str(old): new for old, new in mapping.items()},
                'component_manifest_sha256': derived_hashes,
                'coordinate_frame': expected_labels[0] + ' LiDAR frame; independent local component frame',
                'relative_pose_to_other_components_known': False,
                'complete_original_capture_map': False,
                'original_cached_pairs': len(rows), 'retained_cached_pairs': len(projected)}
    return projected, metadata


def load_recovery(args, nodes, labels, current_tools=None):
    """Return cached rows, explicit additional searches and bound provenance."""
    for name in ['resume_candidates', 'resume_build_report', 'resume_build_report_sha256',
                 'resume_failure_report_sha256']:
        _require(bool(getattr(args, name, None)), 'missing --' + name.replace('_', '-'))
    _require(valid_digest(args.resume_build_report_sha256) and
             valid_digest(args.resume_failure_report_sha256), 'invalid report SHA256 pin')
    candidate_path = Path(args.resume_candidates).resolve()
    build_path = Path(args.resume_build_report).resolve()
    build, build_hash = read_bound_json(build_path, args.resume_build_report_sha256, 'old build report')
    _require(build.get('status') == 'failed' and build.get('stage') == 'registration',
             'only a failed registration build can supply cached candidates')
    old_output = Path(build['output']).resolve()
    _require(candidate_path == old_output / 'registration/joint_candidates.json',
             'candidate audit is not the old build registration artifact')
    _require(Path(args.output_dir).resolve() != old_output / 'registration',
             'recovery must use a new output directory')
    failure_path = old_output / 'registration/registration_failure.json'
    failure, failure_hash = read_bound_json(failure_path, args.resume_failure_report_sha256,
                                           'old registration failure report')
    _require(failure.get('status') == 'failed' and not failure.get('station_poses_exported'),
             'failure artifact must not export accepted poses')
    bound = failure.get('joint_selection', {})
    _require(Path(bound.get('candidate_audit', '')).resolve() == candidate_path,
             'failure report references different candidates')
    _require(valid_digest(bound.get('candidate_audit_sha256')), 'missing candidate SHA256 binding')
    audit, audit_hash = read_bound_json(candidate_path, bound['candidate_audit_sha256'], 'old candidate audit')
    _require(audit.get('schema_version') == 1 and audit.get('uses_ground_truth') is False,
             'unsupported candidate audit schema/source')
    actual = _normal(vars(args))
    expected = audit.get('parameters', {})
    ignored = RESUME_ARGUMENTS | OPERATIONAL_ARGUMENTS
    component = getattr(args, 'resume_component', None)
    append_requested = getattr(args, 'resume_append_plan', None)
    _require(bool(append_requested) == bool(getattr(args, 'resume_append_plan_sha256', None)),
             'append plan path and SHA256 must be supplied together')
    _require(not append_requested or component, 'append requires explicit component projection')
    if not component:
        _require({k: v for k, v in actual.items() if k not in ignored} ==
                 {k: v for k, v in expected.items() if k not in ignored},
                 'registration parameters differ; only output/cache/workers may change')
    imported, import_hash = read_bound_json(build['import_report'], build.get('import_report_sha256'),
                                           'old import report')
    _require(valid_digest(build.get('import_report_sha256')) and imported.get('status') == 'complete',
             'old import is incomplete or lacks a hash')
    sessions = imported.get('sessions', [])
    expected_sessions = [[item['session'], str(Path(item['manifest']).resolve())] for item in sessions]
    _require(expected.get('session') == expected_sessions, 'cached sessions differ from bound import')
    if not component:
        _require(_normal(args.session) == expected_sessions, 'sessions differ from bound import')
    station_map, original_labels, original_manifests = {}, {}, {}
    original_manifest_hashes = {}
    for session in sessions:
        path = Path(session['manifest']).resolve()
        expected_hash = build.get('source_manifest_sha256', {}).get(str(path))
        _require(valid_digest(expected_hash), 'missing session manifest SHA256')
        original, _ = read_bound_json(path, expected_hash, 'original station manifest')
        original_manifest_hashes[str(path)] = expected_hash
        _require(original.get('session') == session['session'], 'original manifest session changed')
        original_manifests[session['session']] = (path, original)
        for station_id in _station_order(original):
            original_labels[len(original_labels)] = session['session'] + '/' + station_id
        for station in load_stations(path, expected_hash):
            label = station['session'] + '/' + station['station_id']
            _require(label not in station_map, 'duplicate station label')
            station_map[label] = station
    _require(audit.get('labels') == {str(k): v for k, v in original_labels.items()},
             'original station labels/order differ from cached evidence')
    append_plan = append_metadata = None
    original_station_count = len(station_map)
    projection_args, projection_labels = args, labels
    if append_requested:
        append_plan, append_metadata = _load_append_plan(args, build_hash, failure_hash, audit_hash, original_manifests)
        old_count = append_plan['expected_old_station_count']
        _require(list(labels) == list(range(len(labels))) and len(labels) == append_plan['expected_combined_station_count'] and
                 len(labels) == old_count + len(append_metadata['labels']) and
                 [labels[i] for i in range(old_count, len(labels))] == append_metadata['labels'],
                 'appended nodes must follow the complete old component in exact import order')
        projection_labels = {i: labels[i] for i in range(old_count)}
        _require(set(projection_labels.values()) <= set(station_map), 'old component contains unknown stations')
        suffix = _normal(append_metadata['sessions'])
        _require(_normal(args.session)[-len(suffix):] == suffix,
                 'appended sessions must be the exact suffix of current sessions')
        projection_args = copy.copy(args)
        projection_args.session = args.session[:-len(suffix)]
        old_identity = [source_identity(value) for value in station_map.values()]
        old_physical = {value['physical_station_id'] for value in station_map.values()}
        for label, station in append_metadata['station_map'].items():
            identity = source_identity(station)
            _require(label not in station_map and station['physical_station_id'] not in old_physical,
                     'appended station collides with original identity')
            _require(all(identity['bag'] != old['bag'] and identity['cloud'] != old['cloud'] and
                         identity['bag_hash'] != old['bag_hash'] and not identity['storage'] & old['storage'] and
                         not identity['frames'] & old['frames'] for old in old_identity),
                     'appended session reuses original capture evidence')
            old_identity.append(identity)
        for name, (path, _) in original_manifests.items():
            stations = [value for value in station_map.values() if value['session'] == name]
            _append_visibility_bindings(stations, path, append_metadata['verified_input_files_sha256'])
        station_map.update(append_metadata['station_map'])
    if not component:
        _require(labels == original_labels, 'station labels/order differ from cached evidence')
    elif not append_requested:
        _require(set(labels.values()) <= set(station_map), 'component contains unknown station')
    for node in nodes:
        station = station_map[labels[node.index]]
        _require(Path(station['cloud']).resolve() == Path(node.cloud).resolve(), 'station cloud path changed')
        _require(station.get('physical_station_id', station['station_id']) == node.physical_station_id,
                 'physical station identity changed')
    source = verify_source_binding(build, Path(current_tools or Path(__file__).resolve().parent.parent))
    rows = audit.get('pair_results', [])
    _require(len(rows) == bound.get('scheduled_pairs'), 'incomplete cached pair collection')
    keys = set()
    original_pair_ordinals = {}
    for ordinal, row in enumerate(rows):
        key = row['target'], row['source']
        _require(key[0] in original_labels and key[1] in original_labels and key[0] < key[1] and key not in keys,
                 'duplicate/invalid cached pair')
        _require(row.get('target_label') == original_labels[key[0]] and row.get('source_label') == original_labels[key[1]],
                 'cached pair labels differ')
        keys.add(key)
        original_pair_ordinals[key] = ordinal
    component_metadata = None
    if component:
        rows, component_metadata = project_component(component, original_labels, original_manifests,
                                                     rows, projection_args, projection_labels)
        ignored = ignored | {'session'}
        runtime_key = '_station_manifest_sha256'
        if append_requested or runtime_key in actual or runtime_key in expected:
            # run_registration inserts these hashes before recovery. A strict
            # component projection necessarily has different manifests, but
            # both runtime maps must still match the separately verified files.
            old_runtime = expected.get(runtime_key)
            new_runtime = actual.get(runtime_key)
            _require(isinstance(old_runtime, dict) and bool(old_runtime) and
                     old_runtime == original_manifest_hashes,
                     'original runtime station manifest SHA256 binding differs')
            current_hashes = dict(component_metadata['component_manifest_sha256'])
            if append_requested:
                current_hashes.update(append_metadata['manifest_sha256'])
            _require(isinstance(new_runtime, dict) and bool(new_runtime) and
                     new_runtime == current_hashes,
                     'component runtime station manifest SHA256 binding differs')
            ignored = ignored | {runtime_key}
            component_metadata['runtime_station_manifest_binding'] = {
                'original': original_manifest_hashes,
                'component': component_metadata['component_manifest_sha256'],
                'verified_after_component_projection': True,
            }
            if append_requested:
                component_metadata['runtime_station_manifest_binding']['combined'] = current_hashes
        if append_requested:
            _require(len(projection_labels) == append_plan['expected_old_station_count'] and
                     len(rows) == append_plan['expected_cached_pair_count'], 'append projected cache counts differ')
            append_metadata['graph_only_changes'] = _append_graph_changes(append_plan, actual, expected)
            ignored = ignored | {'stable_structure_constraints'}
            from joint_registration import pair_random_seed
            _require(audit.get('random_seed') == expected.get('random_seed') and
                     type(expected.get('random_seed')) is int, 'append requires original explicit seed binding')
            for row in rows:
                _require(row['metrics'].get('pair_random_seed') == pair_random_seed(
                    expected['random_seed'], row['target_label'], row['source_label']), 'cached pair seed differs')
        _require({k: v for k, v in actual.items() if k not in ignored} ==
                 {k: v for k, v in expected.items() if k not in ignored},
                 'registration parameters differ; only output/cache/workers may change')
        keys = {(row['target'], row['source']) for row in rows}
    plans, plan_hash = [], None
    if getattr(args, 'resume_pair_plan', None):
        plan, plan_hash = read_bound_json(args.resume_pair_plan)
        _require(set(plan) == {'schema_version', 'pairs'} and plan['schema_version'] == 1,
                 'unsupported explicit pair plan')
        inverse_labels = {value: key for key, value in labels.items()}
        seen = set()
        for item in plan['pairs']:
            _require(set(item) <= {'target', 'source', 'action', 'height_yaw_candidates'},
                     'unknown pair plan field; quality overrides are forbidden')
            _require(item.get('target') in inverse_labels and item.get('source') in inverse_labels,
                     'unknown station in pair plan')
            key = inverse_labels[item['target']], inverse_labels[item['source']]
            _require(key[0] < key[1] and key not in seen, 'plan requires unique canonical target/source pairs')
            action = item.get('action')
            _require((action == 'retry' and key in keys) or (action == 'add' and key not in keys),
                     'retry must exist in cache; add must be a new pair')
            count = item.get('height_yaw_candidates', args.height_yaw_candidates)
            _require(type(count) is int and args.height_yaw_candidates <= count <= 128,
                     'height-yaw search count may only expand, up to 128')
            plans.append(dict(target=key[0], source=key[1], action=action,
                              height_yaw_candidates=count))
            seen.add(key)
    provenance = {'build_report': str(build_path), 'build_report_sha256': build_hash,
                  'failure_report': str(failure_path), 'failure_report_sha256': failure_hash,
                  'candidate_audit': str(candidate_path), 'candidate_audit_sha256': audit_hash,
                  'import_report': build['import_report'], 'import_report_sha256': import_hash,
                  'source_manifest_sha256': build['source_manifest_sha256'],
                  'verified_station_clouds': original_station_count, 'source': source,
                  'pair_plan': str(Path(args.resume_pair_plan).resolve()) if getattr(args, 'resume_pair_plan', None) else None,
                  'pair_plan_sha256': plan_hash, 'searches': plans,
                  'quality_parameters_unchanged': True,
                  'old_accepted_alternatives_retained_on_retry': True}
    if component_metadata is not None:
        provenance['component'] = component_metadata
    if append_requested:
        bindings = append_metadata['verified_input_files_sha256']
        bindings.update({str(build_path): build_hash, str(failure_path): failure_hash,
                         str(candidate_path): audit_hash, str(Path(build['import_report']).resolve()): import_hash})
        bindings.update(original_manifest_hashes)
        bindings.update(component_metadata['component_manifest_sha256'])
        for name, expected_hash in source['source_sha256'].items():
            bindings[str(Path(source['original_tools'])/name)] = expected_hash
        bindings.update(source.get('registration_execution_binding', {}).get('execution_helpers_sha256', {}))
        tools = Path(current_tools or Path(__file__).resolve().parent.parent)
        for path in tools.rglob('*.py'):
            if 'tests' not in path.parts:
                bindings[str(path.resolve())] = digest(path)
        append_metadata.pop('station_map')
        append_metadata['sessions'] = _normal(append_metadata['sessions'])
        append_metadata.update(old_station_count=len(projection_labels), new_station_count=len(append_metadata['labels']),
                               combined_station_count=len(labels), retained_cached_pair_count=len(rows),
                               cached_metrics_rejudged=False, original_failed_pairs_retained=True,
                               new_search_scope='unchanged pair_schedule restricted to pairs touching appended labels',
                               old_old_new_schedule_pairs_not_searched=True,
                               all_graph_and_final_raw_checks_recomputed=True)
        original_indices = {label: index for index, label in original_labels.items()}
        append_metadata['cached_pair_lineage'] = [
            {'original_ordinal': original_pair_ordinals[(original_indices[row['target_label']], original_indices[row['source_label']])],
             'original_indices': [original_indices[row['target_label']], original_indices[row['source_label']]],
             'current_indices': [row['target'], row['source']], 'pair_random_seed': row['metrics']['pair_random_seed']}
            for row in rows]
        provenance['append'] = append_metadata
        verify_append_inputs(provenance)
    return restore_metrics(rows), plans, provenance
