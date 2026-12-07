"""Explicit graph-only source upgrade over immutable exact pair journals.

Historical source identities, policies, stage receipts and journal bindings are
never rewritten. Only the graph implementation and narrowly checked recovery
entry points may change; all measured candidate rows retain their producer.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path

from candidate_cache_migration import (
    PROJECT, BufferedJournal, _canonical_station, _label, _normal, _read, _require,
    _runtime_environment, _validate_journal_binding, _validate_scheduled_row, _write,
    restore_migrated_pairs, source_map,
)
from candidate_journal import SCHEMA as JOURNAL_SCHEMA, _hash, restore_exact
from incremental_candidate_cache import verify_incremental_cache
from validation_provenance import checked_digest, digest

SCHEMA = 'stop_go_graph_upgrade_candidate_cache_v1'
POLICY_SCHEMA = 'stop_go_graph_upgrade_compatibility_v1'
ADAPTERS = {'tools/stop_go/register_stations.py': 'main',
            'tools/stop_go/joint_registration.py': 'collect_and_select',
            'tools/stop_go/joint_hypotheses.py': 'solve_joint'}
EXISTING_CHANGES = {'tools/stop_go/pose_graph_optimizer.py', *ADAPTERS}
NEW_SOURCES = {'tools/stop_go/graph_upgrade_candidate_cache.py',
               'tools/stop_go/build_graph_recovery.py'}
LOCATION_FLAGS = {'output_dir', 'candidate_checkpoint_dir', 'resume_candidate_checkpoint',
                  'graph_upgrade_candidate_cache', 'graph_upgrade_candidate_cache_sha256'}
REUSED_STAGES = ('import_new', 'merge_import', 'gnss_anchors', 'capture_segments', 'candidate_cache')


def _adapter_ast(path, mutable_function):
    tree = ast.parse(Path(path).read_text())
    names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == mutable_function]
    _require(names == [mutable_function], 'recovery adapter must have exactly one mutable entry point')
    tree.body = [node for node in tree.body if not
                 (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == mutable_function)]
    return ast.dump(tree, include_attributes=False)


def _policy(path, current_project):
    policy, binding = _read(path)
    _require(policy.get('schema') == POLICY_SCHEMA, 'unsupported graph-upgrade policy')
    archive = Path(policy.get('parent_source_project', ''))
    _require(archive.is_absolute(), 'graph-upgrade requires an absolute source archive')
    current = Path(current_project).resolve()
    old, new = policy.get('parent_source_sha256'), policy.get('current_source_sha256')
    _require(isinstance(old, dict) and old and source_map(archive) == old,
             'graph-upgrade archived producer sources changed')
    _require(isinstance(new, dict) and new and source_map(current) == new,
             'graph-upgrade current sources differ from approval')
    changed = {name for name in set(old) | set(new) if old.get(name) != new.get(name)}
    approved = policy.get('approved_changed_sources')
    _require(isinstance(approved, dict) and set(approved) == changed and changed,
             'graph-upgrade approval must equal the complete source diff')
    for name in sorted(changed):
        entry = approved[name]
        _require(isinstance(entry, dict) and set(entry) == {'before', 'after', 'reason'} and
                 entry['before'] == old.get(name) and entry['after'] == new.get(name) and
                 isinstance(entry['reason'], str) and entry['reason'].strip(),
                 'graph-upgrade source diff lacks exact before/after approval: ' + name)
        _require(name in new and ((name in old and name in EXISTING_CHANGES) or
                 (name not in old and name in NEW_SOURCES)),
                 'graph-upgrade cannot alter pair measurement or unrelated source: ' + name)
        if name in ADAPTERS:
            _require(_adapter_ast(archive / name, ADAPTERS[name]) ==
                     _adapter_ast(current / name, ADAPTERS[name]),
                     'graph-upgrade adapter altered code outside its entry point: ' + name)
    _require(old.get('tools/stop_go/pose_graph_optimizer.py') != new.get('tools/stop_go/pose_graph_optimizer.py'),
             'graph-upgrade policy requires an explicit graph implementation change')
    return policy, binding


def _merge_bindings(target, values):
    _require(isinstance(values, dict), 'invalid graph-upgrade evidence mapping')
    for path, sha in values.items():
        canonical = str(Path(path).resolve())
        _require(canonical == path and (path not in target or target[path] == sha),
                 'graph-upgrade evidence contains a conflicting/noncanonical binding')
        target[path] = sha


def _verify_bindings(values, already=None):
    already = already or {}
    for path, expected in values.items():
        if path in already:
            _require(already[path] == expected, 'stage receipt conflicts with verified cache evidence')
        else:
            checked_digest(path, expected, 'graph-upgrade frozen evidence')


def _registration_source(build, state):
    stage = state['stages'].get('registration', {})
    _require(stage.get('status') == 'failed' and stage.get('attempts'), 'no failed registration attempt to recover')
    directory = (Path(stage['attempts'][-1]) / 'registration').resolve()
    _require(directory.is_relative_to(Path(build['output']).resolve()), 'failed registration is outside source output')
    commands = []
    for command in build['commands']:
        positions = [i for i, part in enumerate(command) if Path(part).name == 'register_stations.py']
        if len(positions) == 1:
            arguments = command[positions[0]+1:]
            if '--output-dir' in arguments and Path(arguments[arguments.index('--output-dir')+1]).resolve() == directory:
                commands.append(command)
    _require(len(commands) == 1, 'failed registration command is not unique')
    return directory, commands[0]


def _upstream_artifacts(build):
    return dict(import_report=dict(path=build['import_report'], sha256=build['import_report_sha256']),
        capture_segments=build['capture_segments'],
        gnss_anchors=dict(path=build['gnss']['anchors'], sha256=build['gnss']['anchors_sha256']),
        gnss_config=dict(path=build['gnss']['config'], sha256=build['gnss']['config_sha256']),
        datum_reclassification=build['incremental_build']['datum_reclassification'])


def _check_parent_authority(build, state):
    ref = build['parent_build']
    parent, unused = _read(ref['path'], ref['sha256'])
    _require(state.get('parent') == parent and state['input_bindings'].get(ref['path']) == ref['sha256'],
             'failed state parent commands differ from the immutable authoritative parent build')


def _native_metadata(path, expected_binding_sha256):
    metadata, binding = _read(Path(path) / 'metadata.json')
    _require(set(metadata) == {'schema', 'binding', 'binding_sha256'} and
             metadata['schema'] == JOURNAL_SCHEMA and
             metadata['binding_sha256'] == _hash(metadata['binding']) == expected_binding_sha256,
             'native checkpoint metadata binding changed')
    return restore_exact(metadata['binding']), binding


def _check_native_binding(binding, incremental, build, failure, policy, capture):
    imported, unused = _read(build['import_report'], build['import_report_sha256'])
    manifests = [(s['session'], Path(s['manifest']).resolve(), None) for s in imported['sessions']]
    _validate_journal_binding(binding, incremental['stations'], manifests, build,
        dict(current_source_sha256=policy['parent_source_sha256'], approved_legacy_source_sets=[]))
    _require(binding.get('source_sha256') == policy['parent_source_sha256'], 'native checkpoint producer differs')
    parameters = binding['parameters']
    _require(parameters.get('incremental_candidate_cache') == build['incremental_candidate_cache']['path'] and
             parameters.get('incremental_candidate_cache_sha256') == build['incremental_candidate_cache']['sha256'],
             'native checkpoint incremental-cache binding differs')
    _require(parameters.get('capture_segments') == build['capture_segments']['path'] and
             parameters.get('capture_segments_sha256') == build['capture_segments']['sha256'] and
             parameters.get('_capture_segments_binding') == build['capture_segments'],
             'native checkpoint capture segment binding differs')
    _require(binding.get('environment') == incremental['registration_environment'],
             'native checkpoint numerical environment differs from old measurements')
    capture_rows = {_label(row): row for row in capture['stations']}
    for identity in binding['station_identities']:
        _require(identity['capture_segment_id'] == capture_rows[identity['label']]['planning_segment_id'],
                 'native checkpoint capture segment assignment differs')
    _require(failure.get('station_manifest_sha256') == incremental['station_manifest_sha256'] ==
             build['source_manifest_sha256'], 'failure station manifests differ from exact candidates')
    # No numerical parameter may differ between cached old and new pairs. Only
    # already-defined append evidence locations and registration output vary.
    from incremental_candidate_cache import LOCATION_ARGUMENTS
    for key in set(parameters) | set(incremental['registration_parameters']):
        if key not in LOCATION_ARGUMENTS:
            _require(parameters.get(key) == incremental['registration_parameters'].get(key),
                     'native checkpoint numerical parameter differs: ' + key)


def _scan_native(path, binding_sha, stations, old_count, expected_records, expected_receipt=None, collect=False):
    rows, pairs = [], set()
    with BufferedJournal(path, binding_sha) as journal:
        _require(len(journal.binding.get('schedule', [])) == expected_records,
                 'native checkpoint full schedule count differs')
        count = 0
        for ordinal, row in journal:
            item = _validate_scheduled_row(journal.binding, ordinal, row, stations)
            key = row['target'], row['source']
            _require(key not in pairs and (key[0] >= old_count or key[1] >= old_count),
                     'native checkpoint repeats a pair or contains an old-only pair')
            _require(item['task'].get('motion_prior') is None,
                     'graph-only recovery does not support motion-prior measurements')
            pairs.add(key); count += 1
            if collect:
                rows.append(row)
            if count % 1000 == 0:
                print(f'graph-only native checkpoint: verified {count}/{expected_records} exact rows', flush=True)
        receipt = journal.receipt
        _require(count == expected_records and receipt['torn_tail_bytes'] == 0,
                 'graph-only recovery requires a complete untorn native checkpoint')
        if expected_receipt is not None:
            _require(receipt == expected_receipt, 'native checkpoint receipt changed')
    return receipt, rows


def prepare_graph_upgrade_cache(failed_build_report, output_dir, compatibility_policy):
    policy, policy_binding = _policy(compatibility_policy, PROJECT)
    build, build_binding = _read(failed_build_report)
    _require(build.get('status') == 'failed' and build.get('stage') == 'registration' and
             not build.get('gnss_used_for_registration') and not build.get('motion_priors'),
             'graph-only recovery requires a failed geometry-only incremental registration')
    state, state_binding = _read(Path(failed_build_report).parent / 'incremental_state.json')
    _require(state.get('schema') == 'stop_go_incremental_build_v1', 'unsupported failed build state')
    _check_parent_authority(build, state)
    directory, command = _registration_source(build, state)
    failure, failure_binding = _read(directory / 'registration_failure.json')
    _require(failure.get('status') == 'failed' and failure.get('station_poses_exported') is False,
             'graph-only recovery cannot reuse a solved or partially exported registration')
    selection = failure['joint_selection']; checkpoint = selection['new_candidate_checkpoint']
    _require(checkpoint.get('checkpoint_complete') is True and
             Path(checkpoint['candidate_checkpoint']).resolve() == directory / 'candidate_checkpoint',
             'native new-pair checkpoint did not complete in the failed attempt')
    automatic = selection.get('auto_connectivity', {})
    _require(automatic.get('status') == 'search_complete' and automatic.get('searches_completed') == 0 and
             all(round_.get('completed') == 0 and not round_['plan'].get('pairs') for round_ in automatic.get('rounds', [])),
             'graph-only recovery currently requires zero additional automatic measurements')
    incremental_ref = build['incremental_candidate_cache']
    incremental, old = verify_incremental_cache(incremental_ref['path'], incremental_ref['sha256'],
        current_project=policy['parent_source_project'])
    _require(incremental['current_source_sha256'] == policy['parent_source_sha256'] and
             selection['incremental_candidate_cache']['manifest'] == incremental_ref['path'] and
             selection['incremental_candidate_cache']['manifest_sha256'] == incremental_ref['sha256'] and
             build['import_report'] == incremental['combined_import_report']['path'] and
             build['import_report_sha256'] == incremental['combined_import_report']['sha256'],
             'failed build/cache/import lineage differs')
    old_count = incremental['old_pair_count']; new_count = checkpoint['checkpointed_pairs']
    _require(type(new_count) is int and new_count > 0 and selection['cached_pairs'] == old_count and
             selection['additional_searches'] == new_count and
             selection['scheduled_pairs'] == selection['initial_scheduled_pairs'] == old_count + new_count and
             automatic.get('final_pair_count') == old_count + new_count,
             'failed graph pair counts differ from exact old/new journals')
    native_binding, metadata_ref = _native_metadata(checkpoint['candidate_checkpoint'], checkpoint['checkpoint_binding_sha256'])
    capture, capture_ref = _read(build['capture_segments']['path'], build['capture_segments']['sha256'])
    _check_native_binding(native_binding, incremental, build, failure, policy, capture)
    script = next(Path(token).resolve() for token in command if Path(token).name == 'register_stations.py')
    producer_project = script.parents[2]
    archived_sources = {}
    for path, expected in state['source_bindings'].items():
        file = Path(path).resolve()
        _require(file.is_relative_to(producer_project), 'failed source receipt escapes producer project')
        archived = Path(policy['parent_source_project']) / file.relative_to(producer_project)
        archived_sources[str(archived.resolve())] = checked_digest(archived, expected, 'archived failed-build source')
    _require(build['source_sha256'] == {str(Path(path).relative_to(producer_project / 'tools')): sha
             for path, sha in state['source_bindings'].items()}, 'failed report/state source identities differ')
    reused, frozen = {}, {}
    _merge_bindings(frozen, state['input_bindings'])
    for name in REUSED_STAGES:
        stage = state['stages'].get(name, {})
        _require(stage.get('status') == 'complete' and isinstance(stage.get('result'), dict),
                 'upstream stage is not complete: ' + name)
        _merge_bindings(frozen, stage['inputs']); _merge_bindings(frozen, stage['outputs'])
        reused[name] = stage
    _require(reused['merge_import']['result']['path'] == build['import_report'] and
             reused['candidate_cache']['result']['path'] == incremental_ref['path'] and
             reused['capture_segments']['result']['path'] == capture_ref['path'] and
             reused['gnss_anchors']['result']['path'] == build['gnss']['anchors'],
             'upstream stage receipt artifact differs from failed report')
    # Avoid rereading the same immutable clouds/raw arrays in this preparation.
    _verify_bindings(frozen, incremental['source_files_sha256'])
    receipt, unused = _scan_native(checkpoint['candidate_checkpoint'], checkpoint['checkpoint_binding_sha256'],
        incremental['stations'], incremental['old_station_count'], new_count)
    _merge_bindings(frozen, archived_sources)
    refs = dict(source_failed_build=build_binding, failed_state=state_binding,
                source_failure_report=failure_binding, compatibility_policy=policy_binding)
    for reference in refs.values():
        frozen[reference['path']] = reference['sha256']
    frozen[metadata_ref['path']] = metadata_ref['sha256']
    artifacts = _upstream_artifacts(build)
    for reference in artifacts.values():
        checked_digest(reference['path'], reference['sha256'], 'graph-only upstream artifact')
        _merge_bindings(frozen, {reference['path']: reference['sha256']})
    output = Path(output_dir).resolve()
    protected = [PROJECT, Path(policy['parent_source_project']), Path(build['output']),
                 Path(incremental_ref['path']).parent]
    protected.extend(Path(s['source_provenance']['bag']) for s in incremental['stations'])
    _require(not output.exists() and not any(output.is_relative_to(p.resolve()) for p in protected),
             'graph-only package requires a new output separate from all source evidence')
    manifest = dict(schema=SCHEMA, **refs, incremental_candidate_cache=incremental_ref,
        current_source_sha256=policy['current_source_sha256'], parent_source_sha256=policy['parent_source_sha256'],
        native_checkpoint=receipt, native_binding_sha256=checkpoint['checkpoint_binding_sha256'],
        registration_command=command, registration_parameters=native_binding['parameters'],
        registration_environment=native_binding['environment'], station_identities=native_binding['station_identities'],
        station_manifest_sha256=incremental['station_manifest_sha256'],
        stations=incremental['stations'], labels=incremental['labels'],
        old_station_count=incremental['old_station_count'], old_pair_count=old_count,
        new_pair_count=new_count, total_pair_count=old_count+new_count,
        original_auto_connectivity=automatic, reused_stages=reused, upstream_artifacts=artifacts,
        source_files_sha256=frozen, pair_measurement_sources_unchanged=True,
        new_pair_searches_permitted=False, graph_accepted=False, graph_and_final_raw_checks_required=True)
    return Path(_write(output / 'manifest.json', manifest)['path'])


def verify_graph_upgrade_cache(path, expected_sha256=None, current_project=None, verify_inputs=True,
                               verify_native_records=True):
    manifest, unused = _read(path, expected_sha256)
    _require(manifest.get('schema') == SCHEMA and manifest.get('graph_accepted') is False and
             manifest.get('new_pair_searches_permitted') is False and
             manifest.get('graph_and_final_raw_checks_required') is True,
             'unsupported/incomplete graph-upgrade cache')
    policy, bound = _policy(manifest['compatibility_policy']['path'], current_project or PROJECT)
    _require(bound == manifest['compatibility_policy'] and
             manifest['parent_source_sha256'] == policy['parent_source_sha256'] and
             manifest['current_source_sha256'] == policy['current_source_sha256'], 'graph-upgrade source approval changed')
    for name in ('source_failed_build', 'failed_state', 'source_failure_report'):
        ref = manifest[name]
        checked_digest(ref['path'], ref['sha256'], name)
    incremental, old = verify_incremental_cache(manifest['incremental_candidate_cache']['path'],
        manifest['incremental_candidate_cache']['sha256'], current_project=policy['parent_source_project'])
    if verify_inputs:
        _verify_bindings(manifest['source_files_sha256'], incremental['source_files_sha256'])
        if verify_native_records:
            checked_digest(Path(manifest['native_checkpoint']['path']) / 'candidates.jsonl',
                manifest['native_checkpoint']['records_sha256'], 'native exact candidate journal')
    native, metadata = _native_metadata(manifest['native_checkpoint']['path'], manifest['native_binding_sha256'])
    build, unused = _read(manifest['source_failed_build']['path'], manifest['source_failed_build']['sha256'])
    failure, unused = _read(manifest['source_failure_report']['path'], manifest['source_failure_report']['sha256'])
    source_state, unused = _read(manifest['failed_state']['path'], manifest['failed_state']['sha256'])
    _check_parent_authority(build, source_state)
    directory, command = _registration_source(build, source_state)
    _require(manifest['registration_command'] == command and
             Path(manifest['source_failure_report']['path']) == directory / 'registration_failure.json' and
             manifest['upstream_artifacts'] == _upstream_artifacts(build) and
             manifest['incremental_candidate_cache'] == build['incremental_candidate_cache'] and
             manifest['reused_stages'] == {key: source_state['stages'][key] for key in REUSED_STAGES},
             'graph-upgrade inherited commands/stages/artifacts differ from producer authority')
    required = dict(source_state['input_bindings'])
    for stage in manifest['reused_stages'].values():
        _require(stage['status'] == 'complete', 'graph-upgrade inherited stage is not complete')
        _merge_bindings(required, stage['inputs']); _merge_bindings(required, stage['outputs'])
    _require(all(manifest['source_files_sha256'].get(path) == sha for path, sha in required.items()),
             'graph-upgrade dropped an inherited input/output receipt')
    selection = failure['joint_selection']
    _require(selection['cached_pairs'] == manifest['old_pair_count'] and
             selection['additional_searches'] == manifest['new_pair_count'] and
             selection['scheduled_pairs'] == manifest['total_pair_count'] and
             selection['new_candidate_checkpoint']['checkpoint_complete'] is True and
             selection['new_candidate_checkpoint']['checkpointed_pairs'] == manifest['new_pair_count'] and
             selection['auto_connectivity']['searches_completed'] == 0,
             'graph-upgrade candidate completion differs from original failure')
    capture, unused = _read(manifest['upstream_artifacts']['capture_segments']['path'],
                            manifest['upstream_artifacts']['capture_segments']['sha256'])
    _check_native_binding(native, incremental, build, failure, policy, capture)
    _require(manifest['registration_parameters'] == native['parameters'] and
             manifest['registration_environment'] == native['environment'] and
             manifest['station_identities'] == native['station_identities'] and
             manifest['stations'] == incremental['stations'] and manifest['labels'] == incremental['labels'] and
             manifest['station_manifest_sha256'] == incremental['station_manifest_sha256'] and
             manifest['old_station_count'] == incremental['old_station_count'] and
             manifest['old_pair_count'] == incremental['old_pair_count'] and
             manifest['new_pair_count'] == len(native['schedule']) == manifest['native_checkpoint']['records'] and
             manifest['total_pair_count'] == manifest['old_pair_count'] + manifest['new_pair_count'] and
             manifest['native_checkpoint']['metadata_sha256'] == metadata['sha256'] and
             manifest['original_auto_connectivity'] == failure['joint_selection']['auto_connectivity'],
             'graph-upgrade manifest differs from immutable producer evidence')
    return manifest


def _check_runtime(manifest, incremental, args, nodes, labels):
    from incremental_candidate_cache import _check_runtime as check_incremental_runtime
    actual = _normal(vars(args)); expected = manifest['registration_parameters']
    # This single explicit alias restores the same SHA-bound old incremental
    # package in the comparison; it does not authorize a substitute package.
    actual['incremental_candidate_cache'] = manifest['incremental_candidate_cache']['path']
    actual['incremental_candidate_cache_sha256'] = manifest['incremental_candidate_cache']['sha256']
    for key in set(actual) | set(expected):
        if key not in LOCATION_FLAGS:
            _require(actual.get(key) == expected.get(key), 'graph-upgrade runtime parameter changed: ' + key)
    _require(_runtime_environment() == manifest['registration_environment'],
             'graph-upgrade numerical runtime/library/thread environment changed')
    adapted = copy.copy(args)
    for key in ('graph_upgrade_candidate_cache', 'graph_upgrade_candidate_cache_sha256'):
        vars(adapted).pop(key, None)
    adapted.incremental_candidate_cache = actual['incremental_candidate_cache']
    adapted.incremental_candidate_cache_sha256 = actual['incremental_candidate_cache_sha256']
    check_incremental_runtime(incremental, adapted, nodes, labels)
    for node, identity in zip(nodes, manifest['station_identities']):
        _require(node.capture_segment_id == identity['capture_segment_id'],
                 'graph-upgrade capture segment assignment changed')


def load_graph_upgrade_pairs(reg, nodes, labels, args, state, cache):
    path = Path(args.graph_upgrade_candidate_cache).resolve()
    pin = args.graph_upgrade_candidate_cache_sha256
    manifest = verify_graph_upgrade_cache(path, pin, verify_native_records=False)
    policy, unused = _read(manifest['compatibility_policy']['path'], manifest['compatibility_policy']['sha256'])
    incremental, unused = _read(manifest['incremental_candidate_cache']['path'],
        manifest['incremental_candidate_cache']['sha256'])
    old, unused = _read(incremental['parent_candidate_cache']['path'],
        incremental['parent_candidate_cache']['sha256'])
    _check_runtime(manifest, incremental, args, nodes, labels)
    protected = [PROJECT, path.parent, Path(policy['parent_source_project']),
                 Path(manifest['source_failed_build']['path']).parent,
                 Path(manifest['incremental_candidate_cache']['path']).parent,
                 Path(old['source_build_report']['path']).parent]
    protected.extend(Path(s['source_provenance']['bag']) for s in manifest['stations'])
    _require(not any(Path(args.output_dir).resolve().is_relative_to(p.resolve()) for p in protected),
             'graph-only registration output overlaps immutable evidence')
    count = manifest['old_station_count']
    rows, attempts = restore_migrated_pairs(reg, nodes[:count], {i: labels[i] for i in range(count)}, args, old)
    spec = manifest['native_checkpoint']
    receipt, new_rows = _scan_native(spec['path'], spec['binding_sha256'], manifest['stations'], count,
        manifest['new_pair_count'], expected_receipt=spec, collect=True)
    rows.extend(new_rows)
    _require(len(rows) == manifest['total_pair_count'], 'graph-only combined pair count changed')
    selection = state['joint_selection']
    selection.update(scheduled_pairs=len(rows), cached_pairs=len(rows), additional_searches=0,
        graph_upgrade_candidate_cache=dict(manifest=str(path), manifest_sha256=pin,
            old_pair_count=manifest['old_pair_count'], new_pair_count=manifest['new_pair_count'],
            total_pair_count=len(rows), restored_pair_count=len(rows), new_searches=0,
            original_old_attempts=attempts,
            exact_arrays_preserved=True, pair_measurement_sources_unchanged=True,
            new_pair_searches_permitted=False, graph_accepted=False,
            all_graph_and_final_raw_checks_recomputed=True))
    state['_graph_upgrade_cache_manifest'] = manifest
    original_verify = getattr(cache, 'verify_visibility', None)
    original_state_verify = state.get('_visibility_verifier')
    def verify():
        checked = verify_graph_upgrade_cache(path, pin)
        _check_runtime(checked, incremental, args, nodes, labels)
    def verify_visibility():
        if original_verify is not None:
            original_verify()
        verify()
    def final_verify():
        if original_state_verify is not None and original_state_verify != original_verify:
            original_state_verify()
        verify_visibility()
    cache.verify_visibility = verify_visibility
    state['_visibility_verifier'] = final_verify
    state['_graph_upgrade_cache_verifier'] = verify
    return rows


def check_cached_connectivity(nodes, rows, args, state):
    """Recompute the unchanged planner and prove that no measurement is needed."""
    from auto_connectivity import plan_connectivity_repairs
    manifest = state['_graph_upgrade_cache_manifest']
    previous = manifest['original_auto_connectivity']
    _require(args.auto_connectivity is True and previous['searches_completed'] == 0,
             'graph-only automatic connectivity policy differs')
    plan = plan_connectivity_repairs(nodes, rows, args, max_pairs=1,
        retry_height_yaw_candidates=max(96, args.height_yaw_candidates), attempted_pairs=(), neighbor_window=2,
        eligible_nodes=set(range(manifest['old_station_count'], len(nodes))))
    _require(not plan['pairs'] and plan == previous['final_diagnosis'],
             'graph-only recovery would require a new or changed automatic repair plan')
    state['joint_selection']['auto_connectivity'] = dict(previous,
        graph_only_recovery=True, measurements_reused=True, no_new_measurements_verified=True)
