"""Prepare the next removal cache without changing the pinned registration tools.

The original source journal remains the identity authority. Inherited exact
attempts and later completed repair journals keep their chronological phases;
only station indices are projected. This module never starts a mapping job.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys

BUILD_LOCATION_ARGUMENTS = {'bag_root', 'manifest', 'output_dir', 'gnss_config',
                            'cache_migration', 'cache_migration_sha256'}


def _core(project):
    project = Path(project).resolve()
    sys.path.insert(0, str(project / 'tools'))
    sys.path.insert(0, str(project / 'tools/stop_go'))
    module = importlib.import_module('candidate_cache_migration')
    if Path(module.__file__).resolve().parents[2] != project:
        raise ValueError('cache chain: a different project core is already imported')
    return module


def _require(condition, message):
    if not condition:
        raise ValueError('cache chain: ' + message)


def _same_parameters(actual, expected, ignored):
    for key in set(actual) | set(expected):
        if key not in ignored:
            _require(actual.get(key) == expected.get(key), 'numerical parameter changed: ' + key)


def _bound_file(core, bindings, reference):
    _require(isinstance(reference, dict) and core.valid_digest(reference.get('sha256')) and
             isinstance(reference.get('path'), str) and Path(reference['path']).is_absolute(),
             'missing absolute SHA256 file binding')
    data, actual = core._read(reference['path'], reference['sha256'])
    bindings[actual['path']] = actual['sha256']
    return data


def _rounds(core, build, failure, parent):
    selection = failure.get('joint_selection', {})
    inherited = selection.get('cache_migration', {})
    _require(inherited.get('manifest') == build['cache_migration']['path'] and
             inherited.get('manifest_sha256') == build['cache_migration']['sha256'] and
             inherited.get('cached_pairs') == parent['retained_pair_count'] and
             inherited.get('retained_attempts') == parent['retained_attempts'] and
             inherited.get('graph_accepted') is False,
             'failure report does not bind the complete inherited cache')
    _require(selection.get('cached_pairs') == parent['retained_pair_count'] and
             selection.get('initial_scheduled_pairs', parent['retained_pair_count']) == parent['retained_pair_count'],
             'failure report inherited pair inventory differs')
    automatic = selection.get('auto_connectivity')
    root = Path(build['output']).resolve() / 'registration/candidate_checkpoint/auto_connectivity'
    phases = []
    if automatic is not None:
        _require(automatic.get('status') == 'search_complete' and
                 automatic.get('quality_thresholds_changed') is False and
                 automatic.get('graph_acceptance_still_required') is True,
                 'automatic repair history is unfinished or has changed quality gates')
        for ordinal, item in enumerate(automatic.get('rounds', []), 1):
            plan = item.get('plan', {}).get('pairs')
            _require(isinstance(plan, list) and item.get('round') == ordinal and item.get('completed') == len(plan),
                     'automatic repair round is incomplete')
            if not plan:
                _require(ordinal == len(automatic['rounds']), 'empty repair round before the last round')
                continue
            checkpoint = item.get('checkpoint', {})
            path = root / ('round_' + str(ordinal))
            _require(Path(checkpoint.get('candidate_checkpoint', '')).resolve() == path and
                     checkpoint.get('checkpoint_complete') is True and
                     checkpoint.get('checkpointed_pairs') == len(plan) and
                     core.valid_digest(checkpoint.get('checkpoint_binding_sha256')),
                     'missing completed repair journal binding')
            phases.append(dict(path=path, records=len(plan), binding_sha256=checkpoint['checkpoint_binding_sha256'],
                               plan=plan, round=ordinal))
        _require(automatic.get('searches_completed') == sum(p['records'] for p in phases),
                 'completed repair attempt count differs')
    else:
        _require(not parent['registration_parameters'].get('auto_connectivity', False),
                 'enabled automatic repair has no completed history')
    _require((set(root.iterdir()) if root.exists() else set()) == {p['path'] for p in phases},
             'missing or unreported completed repair journal')
    # Migrated builds have no newly measured base journal. Refuse mixed modes.
    _require(not (root.parent / 'metadata.json').exists() and not (root.parent / 'candidates.jsonl').exists(),
             'unexpected fresh base journal in a migrated build')
    return phases, selection


def _project_attempt(core, entry, parent, mapping, seen, previous):
    _require(isinstance(entry, dict) and set(entry) ==
             {'row', 'source_phase', 'source_ordinal', 'original_indices', 'search'}, 'malformed inherited attempt')
    phase, ordinal = entry['source_phase'], entry['source_ordinal']
    _require(type(phase) is int and 0 <= phase < len(parent['source_journals']) and
             type(ordinal) is int and 0 <= ordinal < parent['source_journals'][phase]['records'] and
             (phase > previous[0] or phase == previous[0] and ordinal > previous[1]),
             'inherited source chronology is not strictly ordered')
    row, original = entry['row'], entry['original_indices']
    old_mapping = parent['old_to_new_node_indices']
    _require(isinstance(original, list) and len(original) == 2 and all(type(i) is int for i in original) and
             0 <= original[0] < original[1] and all(str(i) in old_mapping for i in original),
             'unknown or reversed original station identity')
    key = tuple(original)
    expected_indices = tuple(old_mapping[str(i)] for i in original)
    _require(isinstance(row, dict) and set(row) ==
             {'target', 'source', 'kind', 'target_label', 'source_label', 'metrics'} and
             (row['target'], row['source']) == expected_indices and
             row['target_label'] == parent['labels'][expected_indices[0]] and
             row['source_label'] == parent['labels'][expected_indices[1]],
             'inherited attempt direction or station labels differ')
    from joint_registration import pair_random_seed
    _require(row['metrics'].get('pair_random_seed') == pair_random_seed(
             parent['registration_parameters']['random_seed'], row['target_label'], row['source_label']),
             'inherited attempt seed differs')
    action = 'retry' if key in seen else 'add'
    if phase:
        search = entry['search']
        _require(isinstance(search, dict) and search.get('action') == action and search.get('original_indices') == original and
                 (search.get('target'), search.get('source')) == expected_indices and
                 type(search.get('height_yaw_candidates')) is int and
                 search['height_yaw_candidates'] >= parent['registration_parameters']['height_yaw_candidates'],
                 'inherited retry history is malformed')
    else:
        _require(action == 'add' and entry['search'] is None, 'duplicate or malformed inherited base pair')
    seen.add(key)
    if any(i not in mapping for i in original):
        return None, (phase, ordinal), key
    projected = dict(entry, row=dict(row, target=mapping[original[0]], source=mapping[original[1]]))
    if phase:
        projected['search'] = dict(entry['search'], target=mapping[original[0]], source=mapping[original[1]])
    return projected, (phase, ordinal), key


def prepare_next_migration(build_report_path, exclude_bags, output_dir, *, project):
    """Return a core-compatible manifest for an original or migrated failed build.

    Requires a complete failed registration report and all completed exact
    journal phases. Does not delete/move bags, run registration, or accept a map.
    """
    project = Path(project).expanduser().resolve()
    core = _core(project)
    build, build_binding = core._read(build_report_path)
    _require(build.get('status') == 'failed' and build.get('stage') == 'registration',
             'only a completed failed registration build can be chained')
    if not build.get('cache_migration'):
        return core.prepare_migration(build_report_path, exclude_bags, output_dir, current_project=project)
    package_ref = build['cache_migration']
    _require(isinstance(package_ref, dict) and core.valid_digest(package_ref.get('sha256')),
             'migrated build lacks pinned parent package')
    parent_path = Path(package_ref['path']).resolve()
    parent = core.verify_cache_migration(parent_path, package_ref['sha256'], current_project=project)
    _require(build.get('parameters', {}).get('cache_migration') == str(parent_path) and
             build['parameters'].get('cache_migration_sha256') == package_ref['sha256'],
             'build command parameters bind a different parent package')
    _same_parameters(build['parameters'], parent['build_parameters'], BUILD_LOCATION_ARGUMENTS)
    bindings = dict(parent['source_files_sha256'])
    bindings.update(parent['files_sha256'])
    bindings[str(parent_path)] = package_ref['sha256']
    bindings[build_binding['path']] = build_binding['sha256']
    policy, policy_binding = core._policy(parent['compatibility_policy']['path'], project)
    _require(policy_binding == parent['compatibility_policy'], 'source compatibility policy changed')
    for name, expected in build.get('source_sha256', {}).items():
        file = (project / 'tools' / name).resolve()
        _require(file.is_relative_to(project / 'tools'), 'unsafe build source path')
        bindings[str(file)] = core.checked_digest(file, expected, 'chained build source')
    _require('stop_go/register_stations.py' in build.get('source_sha256', {}),
             'chained build lacks bound numerical entry source')
    imported, import_binding, capture, capture_binding, stations, manifests = core._source_import(
        build, build_report_path, bindings)
    _require(import_binding == parent['filtered_import_report'] and
             capture_binding == parent['filtered_capture_manifest'] and
             build['source_manifest_sha256'] == parent['station_manifest_sha256'] and
             stations == parent['retained_stations'], 'chained build inputs differ from complete parent projection')
    failure, failure_binding = core._read(Path(build['output']) / 'registration/registration_failure.json')
    _require(failure.get('status') == 'failed' and failure.get('station_poses_exported') is False,
             'failure report is absent, incomplete, or exported poses')
    bindings[failure_binding['path']] = failure_binding['sha256']
    phases, selection = _rounds(core, build, failure, parent)
    # Bind fresh segmentation, which is regenerated from each projected import.
    if build.get('capture_segments'):
        ref = {key: build['capture_segments'][key] for key in ('path', 'sha256')}
        _bound_file(core, bindings, ref)
    excluded = [str(Path(bag).expanduser().resolve()) for bag in exclude_bags]
    bags = [str(Path(s['source_provenance']['bag']).resolve()) for s in stations]
    _require(excluded and len(excluded) == len(set(excluded)) and set(excluded) <= set(bags),
             'exclusions must be unique known currently retained bags')
    current_to_root = {new: int(old) for old, new in parent['old_to_new_node_indices'].items()}
    retained = [i for i, bag in enumerate(bags) if bag not in excluded]
    removed = [i for i, bag in enumerate(bags) if bag in excluded]
    _require(len(retained) >= 2 and current_to_root.get(0) == 0 and 0 in retained,
             'original root must remain and at least two stations must survive')
    mapping = {current_to_root[old]: new for new, old in enumerate(retained)}
    output = Path(output_dir).expanduser().resolve()
    protected = [project, parent_path.parent, Path(build['output']).resolve(), Path(parent['archived_source_project']),
                 Path(parent['source_build_report']['path']).parent]
    protected += [Path(bag) for bag in bags] + [Path(s['bag']) for s in parent['removed_stations']]
    _require(not output.exists() and not any(output.is_relative_to(p.resolve()) for p in protected),
             'output must be a new package outside source projects/results/packages/bags')
    output.mkdir(parents=True)
    # Existing core verification already checks all parent geometry/raw bytes;
    # validate current retained raw structure again before publishing a new subset.
    for count, index in enumerate(retained, 1):
        core._station_evidence(stations[index], bindings)
        if count % 64 == 0 or count == len(retained):
            print(f'cache chain: validated station evidence {count}/{len(retained)}', flush=True)
    evidence = core._filtered_evidence(output, imported, capture, stations, manifests, retained, bindings, build)
    labels = [core._label(stations[i]) for i in retained]
    package_binding = dict(schema=core.SCHEMA, labels=labels,
        old_to_new_node_indices={str(old): new for old, new in mapping.items()},
        source_build_report=parent['source_build_report'], source_import_report=parent['source_import_report'],
        compatibility_policy=parent['compatibility_policy'])
    writer = core._PackageWriter(output / 'candidate_journal', package_binding)
    receipts = copy.deepcopy(parent['source_journals'])
    counts = [dict(phase=i, records=0, retained=0, incident_removed=0) for i in range(len(receipts))]
    keys, surviving = set(), set()
    inherited_attempts, previous = 0, (-1, -1)
    first_new_binding = None
    try:
        spec = parent['candidate_journal']
        with core.BufferedJournal(spec['path'], spec['binding_sha256']) as journal:
            _require(journal.binding.get('schema') == core.SCHEMA and journal.binding.get('labels') == parent['labels'] and
                     journal.binding.get('old_to_new_node_indices') == parent['old_to_new_node_indices'] and
                     journal.binding.get('source_build_report') == parent['source_build_report'],
                     'parent exact journal identity binding differs')
            for ordinal, entry in journal:
                projected, previous, key = _project_attempt(core, entry, parent, mapping, keys, previous)
                phase = entry['source_phase']; counts[phase]['records'] += 1
                inherited_attempts += 1
                if projected is None:
                    counts[phase]['incident_removed'] += 1
                else:
                    writer.append(projected); surviving.add(key); counts[phase]['retained'] += 1
                if inherited_attempts % 1000 == 0:
                    print(f'cache chain: projected {inherited_attempts}/{parent["retained_attempts"]} inherited attempts', flush=True)
            _require(journal.receipt['records_sha256'] == spec['records_sha256'] and
                     journal.receipt['metadata_sha256'] == spec['metadata_sha256'] and
                     inherited_attempts == parent['retained_attempts'] and len(keys) == parent['retained_pair_count'],
                     'parent exact attempt count/checksum differs')
        for spec in phases:
            phase = len(receipts); seen = set(); kept = dropped = 0
            with core.BufferedJournal(spec['path'], spec['binding_sha256']) as journal:
                _require(len(journal.binding.get('schedule', [])) == spec['records'],
                         'repair journal differs from completed phase inventory')
                source_set = core._validate_journal_binding(journal.binding, stations, manifests, build,
                                                            policy, first_new_binding)
                if first_new_binding is None:
                    first_new_binding = journal.binding
                _same_parameters(journal.binding['parameters'], parent['registration_parameters'], core.RUNTIME_ARGUMENTS)
                _require(journal.binding.get('environment') == parent['registration_environment'],
                         'new repair numerical environment changed')
                params = journal.binding['parameters']
                _require(params.get('migrated_candidate_cache') == str(parent_path) and
                         params.get('migrated_candidate_cache_sha256') == package_ref['sha256'],
                         'repair journal does not bind the parent migration package')
                if build.get('capture_segments'):
                    ref = {key: build['capture_segments'][key] for key in ('path', 'sha256')}
                    _require(params.get('capture_segments') == ref['path'] and
                             params.get('capture_segments_sha256') == ref['sha256'] and
                             params.get('_capture_segments_binding') == ref,
                             'repair journal capture segmentation binding differs')
                for ordinal, row in journal:
                    scheduled = core._validate_scheduled_row(journal.binding, ordinal, row, stations)
                    current = row['target'], row['source']
                    key = tuple(current_to_root[i] for i in current)
                    _require(key not in seen, 'duplicate pair within new repair phase')
                    seen.add(key)
                    planned = spec['plan'][ordinal]
                    action = 'retry' if key in keys else 'add'
                    height = scheduled['task'].get('height_yaw_candidates')
                    _require(row['kind'] == 'auto_connectivity' and type(height) is int and
                             height >= parent['registration_parameters']['height_yaw_candidates'] and
                             (planned.get('target'), planned.get('source')) == current and
                             planned.get('action') == action and planned.get('height_yaw_candidates') == height,
                             'repair plan identity/search/retry chronology differs from checked journal')
                    keys.add(key)
                    if any(i not in mapping for i in key):
                        dropped += 1
                        continue
                    projected = dict(row, target=mapping[key[0]], source=mapping[key[1]])
                    search = dict(target=projected['target'], source=projected['source'], action=action,
                        height_yaw_candidates=height, original_indices=list(key), original_round=phase,
                        provenance='checked_chained_repair_journal_schedule')
                    writer.append(dict(row=projected, source_phase=phase, source_ordinal=ordinal,
                                       original_indices=list(key), search=search))
                    surviving.add(key); kept += 1
                _require(journal.receipt['records'] == spec['records'], 'new repair journal is incomplete')
                receipts.append(dict(journal.receipt, compatible_source_set=source_set))
                bindings[journal.metadata_binding['path']] = journal.metadata_binding['sha256']
                bindings[str(spec['path'] / 'candidates.jsonl')] = journal.receipt['records_sha256']
            counts.append(dict(phase=phase, records=kept + dropped, retained=kept, incident_removed=dropped))
        _require(len(keys) == selection.get('scheduled_pairs'),
                 'failed build unique pair inventory differs from inherited and new attempts')
        candidate = writer.finish()
    except BaseException:
        if not writer.stream.closed:
            writer.stream.close()
        raise
    files = {str(p.resolve()): core.digest(p) for p in output.rglob('*') if p.is_file() and
             p.name not in {'lock', 'candidates.jsonl'}}
    files[str(output / 'candidate_journal/candidates.jsonl')] = candidate['records_sha256']
    removed_rows = copy.deepcopy(parent['removed_stations']) + [dict(original_index=current_to_root[i],
        label=core._label(stations[i]), bag=bags[i], bag_content_sha256=stations[i]['source_provenance']['bag_content_sha256'],
        cloud_sha256=stations[i]['cloud_sha256']) for i in removed]
    removed_rows.sort(key=lambda row: row['original_index'])
    result = dict(parent)
    result.update(operation='remove_explicit_bags_preserve_chained_measured_attempts',
        source_files_sha256=bindings, files_sha256=files, candidate_journal=candidate, source_journals=receipts,
        old_to_new_node_indices={str(old): new for old, new in mapping.items()}, labels=labels,
        retained_stations=[stations[i] for i in retained], retained_input_bag_paths=[bags[i] for i in retained],
        removed_stations=removed_rows, phase_counts=counts, retained_attempts=candidate['records'],
        retained_pair_count=len(surviving), graph_accepted=False, graph_and_final_raw_checks_required=True,
        chain_lineage=list(parent.get('chain_lineage', [])) + [dict(parent_package=dict(path=str(parent_path),
            sha256=package_ref['sha256']), failed_build=build_binding, failure_report=failure_binding,
            new_source_phases=list(range(len(parent['source_journals']), len(receipts))),
            newly_removed_bags=excluded, independent_validation='must_rerun')], **evidence)
    # Core runtime verifies the lineage bytes through source_files_sha256. A
    # human-readable lineage field alone would not be an integrity guarantee.
    return Path(core._write(output / 'manifest.json', result)['path'])
