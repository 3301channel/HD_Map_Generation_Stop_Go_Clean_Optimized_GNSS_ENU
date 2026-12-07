"""Append-only reuse of exact measured pairs, followed by ordinary joint validation.

The first version deliberately accepts only a completed removal-cache parent
whose registration added no further searches. It never decodes joint_candidates
JSON as measurement data. Source packages and interrupted checkpoints are read-only.
"""
from pathlib import Path
import os

from candidate_cache_migration import (
    PROJECT, RUNTIME_ARGUMENTS, _canonical_station, _label, _normal, _order,
    _read, _require, _runtime_environment, _source_import, _station_evidence,
    _write, restore_migrated_pairs, source_map, verify_cache_migration,
)
from validation_provenance import checked_digest, digest

SCHEMA = 'stop_go_incremental_candidate_cache_v1'
POLICY_SCHEMA = 'stop_go_incremental_cache_compatibility_v1'
LOCATION_ARGUMENTS = (RUNTIME_ARGUMENTS - {'registration_workers', 'cache_size'}) | {
    'incremental_candidate_cache', 'incremental_candidate_cache_sha256',
}


def _policy(path, current_project):
    policy, binding = _read(path)
    _require(policy.get('schema') == POLICY_SCHEMA, 'unsupported incremental compatibility policy')
    _require(isinstance(policy.get('approved_changes'), list) and policy['approved_changes'] and
             all(isinstance(v, str) and v.strip() for v in policy['approved_changes']),
             'incremental compatibility changes require an explicit approval record')
    archive = Path(policy.get('parent_source_project', ''))
    _require(archive.is_absolute(), 'incremental parent source archive must be absolute')
    _require(bool(policy.get('current_source_sha256')) and
             source_map(current_project) == policy['current_source_sha256'],
             'incremental current sources differ from pinned compatibility policy')
    _require(bool(policy.get('parent_source_sha256')) and
             source_map(archive) == policy['parent_source_sha256'],
             'incremental parent sources differ from pinned archive')
    return policy, binding


def validate_parent_compatibility(parent_build_report, compatibility_policy, current_project=None):
    """Cheap launch preflight; full cloud/raw/journal checks occur at preparation."""
    policy, policy_binding = _policy(compatibility_policy, current_project or PROJECT)
    parent, parent_binding = _read(parent_build_report)
    _require(parent.get('stage') == 'complete' and
             parent.get('status') in {'candidate_map_complete', 'georeferenced_candidate_map_complete'},
             'incremental parent must be a completed build')
    ref = parent.get('cache_migration')
    _require(isinstance(ref, dict) and not parent.get('incremental_candidate_cache'),
             'unsupported incremental parent: requires a completed removal-cache build')
    old, old_binding = _read(ref['path'], ref['sha256'])
    _require(old.get('schema') == 'stop_go_removal_candidate_cache_v1' and
             old.get('graph_accepted') is False and old.get('graph_and_final_raw_checks_required') is True,
             'incremental parent cache is not an exact removal package')
    environment = old.get('registration_environment', {})
    if 'thread_environment' in environment:
        _require(environment['thread_environment'] == {name: os.environ.get(name) for name in
                 ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                 'incremental launch thread environment differs from original measurements')
    if 'python' in environment:
        running = _runtime_environment()
        _require(all(running.get(key) == value for key, value in environment.items()
                     if key != 'open3d_max_threads'),
                 'incremental launch numerical runtime/library environment differs')
    _require(old.get('current_source_sha256') == policy['parent_source_sha256'],
             'incremental approved parent sources differ from package')
    old_policy, unused = _read(old['compatibility_policy']['path'], old['compatibility_policy']['sha256'])
    _require(old_policy.get('current_source_sha256') == policy['parent_source_sha256'],
             'original removal compatibility policy changed')
    _require(parent.get('source_sha256') and all(
        policy['parent_source_sha256'].get('tools/' + name) == sha
        for name, sha in parent['source_sha256'].items() if Path(name).suffix in {'.py', '.cu', '.so'}),
        'incremental parent build sources differ from approved archive')
    _require(parent.get('import_report') == old['filtered_import_report']['path'] and
             parent.get('import_report_sha256') == old['filtered_import_report']['sha256'] and
             parent.get('source_manifest_sha256') == old['station_manifest_sha256'],
             'incremental parent import/manifests differ from removal package')
    registration, registration_binding = _read(parent['registration_report'], parent['registration_report_sha256'])
    selection = registration.get('joint_selection', {})
    lineage = selection.get('cache_migration', {})
    _require(registration.get('optimizer_success') is True and
             registration.get('nodes') == len(old['labels']) == parent.get('stations') and
             lineage.get('manifest') == old_binding['path'] and
             lineage.get('manifest_sha256') == old_binding['sha256'] and
             selection.get('cached_pairs') == old['retained_pair_count'] and
             selection.get('scheduled_pairs') == old['retained_pair_count'] and
             selection.get('additional_searches') == 0 and
             selection.get('auto_connectivity', {}).get('searches_completed', 0) == 0,
             'parent contains unbound or additional measurements; this parent type is not supported')
    _require(registration.get('station_manifest_sha256') == old['station_manifest_sha256'],
             'parent registration manifests differ from package')
    return dict(parent_build_report=parent_binding, parent_candidate_cache=old_binding,
                registration_report=registration_binding, compatibility_policy=policy_binding)


def _combined_evidence(path, parent, old):
    imported, bound = _read(path)
    manifest_hashes = {str(Path(s['manifest']).resolve()): digest(s['manifest']) for s in imported['sessions']}
    # Reuse the established strict station/import/capture identity checks. The
    # synthetic build only supplies the historical helper's import bindings.
    build = dict(status='failed', stage='registration', import_report=bound['path'],
                 import_report_sha256=bound['sha256'], source_manifest_sha256=manifest_hashes)
    evidence = {bound['path']: bound['sha256']}
    imported, unused, capture, capture_bound, stations, manifests = _source_import(build, Path(path), evidence)
    count = len(old['retained_stations'])
    _require(len(stations) > count and stations[:count] == old['retained_stations'],
             'combined stations must preserve the entire old prefix exactly')
    old_sessions = {s['session'] for s in old['retained_stations']}
    _require(all(s['session'] not in old_sessions for s in stations[count:]),
             'incremental append requires complete new sessions')
    _require([_label(r) for r in imported['bags']] == [_label(s) for s in stations] and
             [_label(r) for r in capture['bags']] == [_label(s) for s in stations],
             'combined import/capture order differs from station order')
    _require(all(manifest_hashes.get(path) == sha for path, sha in parent['source_manifest_sha256'].items()),
             'old station manifest bytes changed')
    for station in stations:
        _station_evidence(station, evidence)
    return stations, manifest_hashes, evidence


def prepare_incremental_cache(parent_build_report, combined_import_report, output_dir, compatibility_policy):
    """Bind an immutable old prefix and new evidence without copying pair data."""
    refs = validate_parent_compatibility(parent_build_report, compatibility_policy)
    policy, unused = _read(refs['compatibility_policy']['path'], refs['compatibility_policy']['sha256'])
    parent, unused = _read(refs['parent_build_report']['path'], refs['parent_build_report']['sha256'])
    old = verify_cache_migration(refs['parent_candidate_cache']['path'],
        refs['parent_candidate_cache']['sha256'], current_project=policy['parent_source_project'])
    stations, manifests, evidence = _combined_evidence(combined_import_report, parent, old)
    output = Path(output_dir).resolve()
    protected = [PROJECT, Path(policy['parent_source_project']),
                 Path(refs['parent_candidate_cache']['path']).parent,
                 Path(refs['parent_build_report']['path']).parent]
    protected.extend(Path(s['source_provenance']['bag']) for s in stations)
    _require(not any(output.is_relative_to(p.resolve()) for p in protected),
             'incremental package output must be separate from source projects/results/bags')
    _require(not output.exists(), 'incremental package output already exists')
    for reference in refs.values():
        evidence[reference['path']] = reference['sha256']
    combined, combined_binding = _read(combined_import_report)
    result = dict(schema=SCHEMA, **refs, combined_import_report=combined_binding,
        current_source_sha256=policy['current_source_sha256'],
        parent_source_sha256=policy['parent_source_sha256'],
        station_manifest_sha256=manifests, stations=stations, labels=[_label(s) for s in stations],
        old_station_count=len(old['labels']), old_pair_count=old['retained_pair_count'],
        old_attempt_count=old['retained_attempts'], source_files_sha256=evidence,
        registration_parameters=old['registration_parameters'],
        registration_environment=old['registration_environment'],
        exact_arrays_preserved=True, original_labels_and_physical_ids_preserved=True,
        old_old_searches_permitted=False, graph_accepted=False, graph_and_final_raw_checks_required=True)
    return Path(_write(output / 'manifest.json', result)['path'])


def verify_incremental_cache(path, expected_sha256=None, current_project=None):
    manifest, bound = _read(path, expected_sha256)
    _require(manifest.get('schema') == SCHEMA and manifest.get('graph_accepted') is False and
             manifest.get('graph_and_final_raw_checks_required') is True and
             manifest.get('old_old_searches_permitted') is False,
             'unsupported/incomplete incremental package')
    refs = validate_parent_compatibility(manifest['parent_build_report']['path'],
        manifest['compatibility_policy']['path'], current_project=current_project)
    _require(all(manifest[key] == value for key, value in refs.items()), 'incremental parent lineage changed')
    policy, unused = _read(refs['compatibility_policy']['path'], refs['compatibility_policy']['sha256'])
    _require(manifest['current_source_sha256'] == policy['current_source_sha256'] and
             manifest['parent_source_sha256'] == policy['parent_source_sha256'], 'incremental source approval changed')
    for filename, expected in manifest['source_files_sha256'].items():
        checked_digest(filename, expected, 'incremental input evidence')
    _require(manifest['source_files_sha256'].get(manifest['combined_import_report']['path']) ==
             manifest['combined_import_report']['sha256'], 'unbound combined import report')
    old = verify_cache_migration(refs['parent_candidate_cache']['path'],
        refs['parent_candidate_cache']['sha256'], current_project=policy['parent_source_project'])
    _require(manifest['old_station_count'] == len(old['labels']) and
             manifest['old_pair_count'] == old['retained_pair_count'] and
             manifest['old_attempt_count'] == old['retained_attempts'] and
             manifest['stations'][:len(old['labels'])] == old['retained_stations'] and
             manifest['labels'] == [_label(s) for s in manifest['stations']] and
             len(manifest['stations']) > len(old['labels']) and
             manifest['registration_parameters'] == old['registration_parameters'] and
             manifest['registration_environment'] == old['registration_environment'],
             'incremental old prefix/measurement binding changed')
    return manifest, old


def _check_runtime(manifest, args, nodes, labels):
    _require(_runtime_environment() == manifest['registration_environment'],
             'incremental numerical runtime/library/thread environment changed')
    actual, expected = _normal(vars(args)), manifest['registration_parameters']
    for key in set(actual) | set(expected):
        if key not in LOCATION_ARGUMENTS:
            _require(actual.get(key) == expected.get(key), 'incremental registration parameter changed: ' + key)
    _require(labels == dict(enumerate(manifest['labels'])) and len(nodes) == len(manifest['stations']),
             'incremental runtime station labels/order changed')
    hashes = manifest['station_manifest_sha256']
    _require(actual.get('_station_manifest_sha256') == hashes and
             {str(Path(p).resolve()): digest(p) for name, p in actual['session']} == hashes,
             'incremental runtime station manifests changed')
    loaded = []
    for session, path in actual['session']:
        data, unused = _read(path, hashes[str(Path(path).resolve())])
        items = {s['station_id']: s for s in data['stations']}
        loaded.extend(dict(_canonical_station(items[sid], Path(path)), session=session) for sid in _order(data))
    _require(loaded == manifest['stations'], 'incremental runtime station geometry/provenance/order changed')
    for index, (node, station) in enumerate(zip(nodes, loaded)):
        _require(node.index == index and node.session == station['session'] and
                 node.station_id == station['station_id'] and
                 str(Path(node.cloud).resolve()) == station['cloud'] and
                 node.physical_station_id == station['physical_station_id'] and
                 _canonical_station(node.visibility_record, Path(node.manifest_dir) / 'unused') ==
                 {k: v for k, v in station.items() if k != 'session'},
                 'incremental runtime node geometry/physical ID/raw visibility changed')


def collect_incremental_pairs(reg, nodes, by_session, by_physical, cache, motion_priors,
                              labels, args, state, collector):
    from checkpoint_collection import collect_checkpointed
    from joint_registration import pair_schedule, pair_random_seed
    path = Path(args.incremental_candidate_cache).resolve()
    pin = args.incremental_candidate_cache_sha256
    manifest, old = verify_incremental_cache(path, pin)
    _check_runtime(manifest, args, nodes, labels)
    policy, unused = _read(manifest['compatibility_policy']['path'], manifest['compatibility_policy']['sha256'])
    protected = [PROJECT, Path(policy['parent_source_project']), path.parent,
        Path(manifest['parent_build_report']['path']).parent,
        Path(manifest['parent_candidate_cache']['path']).parent,
        Path(old['source_build_report']['path']).parent, Path(old['archived_source_project'])]
    protected.extend(Path(s['source_provenance']['bag']) for s in manifest['stations'])
    destinations = [Path(args.output_dir)]
    if getattr(args, 'candidate_checkpoint_dir', None):
        destinations.append(Path(args.candidate_checkpoint_dir))
    _require(not any(destination.resolve().is_relative_to(root.resolve())
                     for destination in destinations for root in protected),
             'incremental registration/checkpoint output must be separate from source evidence')
    old_count = manifest['old_station_count']
    rows, attempts = restore_migrated_pairs(reg, nodes[:old_count],
        {i: labels[i] for i in range(old_count)}, args, old)
    descriptors = {}
    for position, node in enumerate(nodes, 1):
        descriptors[node.index] = cache.descriptor(node.cloud)
        if position % 32 == 0 or position == len(nodes):
            print(f'incremental descriptors: stations={position}/{len(nodes)}', flush=True)
    full = pair_schedule(nodes, by_session, by_physical, descriptors, reg.descriptor_similarity, args)
    schedule = [row for row in full if row[0].index >= old_count or row[1].index >= old_count]
    tasks = [dict(target=str(a.cloud), source=str(b.cloud), similarity=similarity,
        motion_prior=motion_priors.get((labels[a.index], labels[b.index])),
        seed=pair_random_seed(getattr(args, 'random_seed', 0), labels[a.index], labels[b.index]))
        for a, b, kind, similarity in schedule]
    selection = state['joint_selection']
    phase_state = {'joint_selection': {}}
    selection.update(scheduled_pairs=len(rows) + len(tasks), cached_pairs=len(rows), additional_searches=len(tasks),
        incremental_candidate_cache=dict(manifest=str(path), manifest_sha256=pin,
            old_station_count=old_count, new_station_count=len(nodes)-old_count,
            cached_pairs=len(rows), retained_attempts=attempts,
            new_scheduled_pairs=len(tasks), omitted_old_only_schedule_pairs=len(full)-len(schedule),
            exact_arrays_preserved=True, old_old_searches_permitted=False, graph_accepted=False,
            all_graph_and_final_raw_checks_recomputed=True),
        new_candidate_checkpoint=phase_state['joint_selection'])
    original_verify = getattr(cache, 'verify_visibility', None)
    original_state_verify = state.get('_visibility_verifier')
    def verify():
        checked, unused = verify_incremental_cache(path, pin)
        _check_runtime(checked, args, nodes, labels)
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
    state['_incremental_cache_verifier'] = verify
    print(f'incremental cache: retained={len(rows)} pairs; new-incident searches={len(tasks)}', flush=True)
    yield from rows
    yield from collect_checkpointed(reg, cache, args, nodes, schedule, tasks, labels, phase_state, collector)
