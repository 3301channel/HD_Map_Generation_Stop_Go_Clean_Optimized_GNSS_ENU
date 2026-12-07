#!/usr/bin/env python3
"""Refine a completed geometric map with training GNSS and build fresh ENU PCDs.

The completed build and an explicitly chosen, recalibrated georeference are
read-only inputs. Selected measured edges are reused, never re-registered. The
refiner exports ENU station poses; full geometric fusion consumes those poses.
The final georeference binds the optimizer's fixed result without another fit.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import build_incremental_map as common
from validation_provenance import checked_digest, read_bound_json, valid_digest

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCHEMA = 'stop_go_gnss_joint_build_v1'
ALLOWED_CHANGED_SOURCES = frozenset({'stop_go/pose_graph_optimizer.py'})
GEO_LIMITS = ('maximum_horizontal_rmse_m', 'maximum_horizontal_error_m',
              'maximum_vertical_rmse_m', 'maximum_vertical_error_m')
IDENTITY_FIELDS = ('node_id', 'session', 'station_id', 'physical_station_id', 'order_index', 'cloud')
GEO_REFERENCE_FIELDS = ('datum', 'datum_confirmed', 'ellipsoid', 'ellipsoid_parameters',
                        'datum_reference_epoch', 'datum_conversion_applied', 'height_reference',
                        'origin_lla', 'limits', 'minimum_fit_stations', 'minimum_check_stations',
                        'maximum_fit_outlier_fraction')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return read_bound_json(path)[0]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-build-report', type=Path, required=True)
    p.add_argument('--reference-georeference', type=Path, required=True,
                   help='accepted recalibrated artifact; fixes anchors, check stations, origin and limits')
    p.add_argument('--output-dir', type=Path, required=True,
                   help='separate new result directory; saved point clouds use ENU axes')
    p.add_argument('--lever-arm', nargs=3, type=float, required=True, metavar=('X', 'Y', 'Z'),
                   help='antenna minus LiDAR origin in LiDAR axes, metres; must match the reference')
    p.add_argument('--gnss-weight', type=float, default=1.)
    p.add_argument('--gnss-weight-policy', choices=('fixed', 'geometry-backoff'), default='fixed',
                   help='fixed weight, or bounded halving selected only by original full-pose edge gates')
    p.add_argument('--gnss-maximum-weight-attempts', type=int, default=4,
                   help='1 to 4; geometry-backoff halves the initial weight, never uses zero')
    p.add_argument('--gnss-horizontal-sigma', type=float, default=.05)
    p.add_argument('--gnss-vertical-sigma', type=float, default=.15)
    p.add_argument('--preflight', action='store_true',
                   help='read-only verification, including original measured edges; do not optimize or create outputs')
    p.add_argument('--resume', action='store_true',
                   help='resume only this new workflow with identical inputs, code and parameters')
    return p


def validate_parameters(args):
    require(len(args.lever_arm) == 3 and all(math.isfinite(x) for x in args.lever_arm),
            'lever arm must contain three finite values')
    for name in ('gnss_weight', 'gnss_horizontal_sigma', 'gnss_vertical_sigma'):
        require(math.isfinite(getattr(args, name)) and getattr(args, name) > 0,
                name + ' must be finite and positive')
    requested_weight_schedule(args)


def requested_weight_schedule(args):
    from gnss_joint_weight_policy import weight_schedule
    return list(weight_schedule(args.gnss_weight, policy=args.gnss_weight_policy,
                                maximum_attempts=args.gnss_maximum_weight_attempts))


def source_bindings():
    files = common.source_files()
    files.append(PROJECT / 'scripts' / 'build_gnss_joint_map.sh')
    runtime = PROJECT / 'runtime'
    if runtime.is_dir():
        files.extend(path for path in runtime.rglob('*') if path.is_file() and path.suffix in ('.py', '.so', '.cu'))
    return common.bindings(sorted(set(files)))


def source_compatibility(source):
    """Permit this workflow's optimizer change, never unrelated measurement edits."""
    original = source.get('source_sha256')
    require(isinstance(original, dict) and original, 'source build has no producer source hashes')
    current, changed = {}, {}
    for name, before in original.items():
        path = (PROJECT / 'tools' / name).resolve()
        require(path.is_relative_to(PROJECT / 'tools') and valid_digest(before),
                'invalid producer source binding: ' + name)
        after = common.build.digest(path)
        current[name] = after
        if before != after:
            require(name in ALLOWED_CHANGED_SOURCES,
                    'unrelated producer source changed: ' + name)
            changed[name] = {'before': before, 'after': after,
                             'reason': 'opt-in GNSS joint objective; original pair measurements are reused'}
    return {'original_source_sha256': copy.deepcopy(original), 'current_existing_source_sha256': current,
            'changed_existing_sources': changed,
            'old_cache_compatibility_policies_modified': False}


def pose_rows(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = set(IDENTITY_FIELDS) | {'x', 'y', 'z', 'roll', 'pitch', 'yaw'}
        require(required <= set(reader.fieldnames or ()), 'incomplete station pose table: ' + str(path))
        rows = list(reader)
    require(rows and [int(r['node_id']) for r in rows] == list(range(len(rows))),
            'station pose node IDs must be contiguous and ordered')
    labels = [common.label(row) for row in rows]
    require(len(labels) == len(set(labels)), 'duplicate station pose identity')
    for row in rows:
        require(all(math.isfinite(float(row[k])) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')),
                'nonfinite station pose: ' + common.label(row))
    return rows


def validate_output_location(args, source, frozen):
    output = args.output_dir.resolve()
    protected = [PROJECT, Path(source['output']).resolve(),
                 Path(source['registration_report']).resolve().parent,
                 Path(source['map_report']).resolve().parent,
                 Path(source['import_report']).resolve().parent]
    protected.extend(Path(source['gnss'][name]).resolve().parent for name in ('anchors', 'config'))
    protected.extend(Path(path).resolve().parent for path in source['source_manifest_sha256'])
    for directory in protected:
        require(not (output == directory or output.is_relative_to(directory) or directory.is_relative_to(output)),
                'new output overlaps source results or project: ' + str(directory))
    for path in frozen:
        require(not (Path(path).resolve() == output or Path(path).resolve().is_relative_to(output)),
                'new output would contain a read-only input: ' + path)
    require(not output.exists() or args.resume, 'output exists; choose a new directory or --resume this exact build')


def source_inputs(args):
    validate_parameters(args)
    source, imported, frozen = common.parent_inputs(args.source_build_report)
    require(source.get('gnss_used_for_registration') is not True,
            'source must be a completed geometry-only map, not an earlier GNSS joint experiment')
    reference, reference_sha = read_bound_json(args.reference_georeference)
    frozen[str(args.reference_georeference.resolve())] = reference_sha
    require(reference.get('accepted') is True and reference.get('status') == 'accepted' and
            reference.get('mode') == 'rigid3d' and reference.get('scale') == 1.,
            'reference georeference must be an accepted, unit-scale rigid association')
    require(reference.get('datum_confirmed') is True and reference.get('lever_arm_confirmed') is True,
            'reference datum and measured lever arm must be confirmed')
    require(reference.get('lever_arm_lidar_m') == list(args.lever_arm),
            'explicit lever arm differs from the recalibrated reference')
    expected = {'station_poses': (source['station_poses'], source['station_poses_sha256']),
                'anchors': (source['gnss']['anchors'], source['gnss']['anchors_sha256']),
                'static_map': (source['files']['static_map'], source['files_sha256']['static_map'])}
    for name, (path, sha) in expected.items():
        binding = reference.get('bindings', {}).get(name, {})
        require(Path(binding.get('path', '')).resolve() == Path(path).resolve() and binding.get('sha256') == sha,
                'reference georeference is bound to different ' + name)
        checked_digest(path, sha, 'reference ' + name)
    limits = reference.get('limits', {})
    for name in GEO_LIMITS:
        require(isinstance(limits.get(name), (int, float)) and math.isfinite(limits[name]) and limits[name] > 0,
                'reference acceptance limit is missing or invalid: ' + name)
    fit, check = reference.get('fit_station_keys'), reference.get('check_station_keys')
    require(isinstance(fit, list) and isinstance(check, list) and all(isinstance(k, str) for k in fit + check),
            'reference must contain explicit fit and check station lists')
    require(len(set(fit + check)) == len(fit + check) and
            len(fit) >= reference.get('minimum_fit_stations', 6) and
            len(check) >= reference.get('minimum_check_stations', 3),
            'reference fit/check partition is duplicated, overlapping or too small')
    original_rows = pose_rows(source['station_poses'])
    require([common.label(row) for row in original_rows] == [common.label(row) for row in imported['bags']],
            'source poses and imported station order differ')
    require(set(fit + check) <= {common.label(row) for row in original_rows},
            'reference partition contains a station absent from the completed map')
    registration, _ = read_bound_json(source['registration_report'], source['registration_report_sha256'])
    require(registration.get('station_manifest_sha256') == source['source_manifest_sha256'],
            'source registration station manifests differ from the build')
    selection = registration.get('joint_selection') or {}
    audit_path, audit_sha = selection.get('candidate_audit'), selection.get('candidate_audit_sha256')
    require(isinstance(audit_path, str) and audit_path and valid_digest(audit_sha),
            'source registration lacks a SHA-bound candidate audit for measured-edge authentication')
    checked_digest(audit_path, audit_sha, 'original candidate audit')
    frozen[str(Path(audit_path).resolve())] = audit_sha
    edges = Path(source['station_poses']).resolve().parent / 'registration_edges.csv'
    frozen.update(common.bindings([edges]))
    with edges.open(newline='') as stream:
        edge_pairs = [(int(row['target_node']), int(row['source_node'])) for row in csv.DictReader(stream)]
    require(edge_pairs and len(edge_pairs) == registration.get('edges') and len(set(edge_pairs)) == len(edge_pairs),
            'original edge inventory differs from the completed registration report')
    edge_thresholds = {name: (registration.get('thresholds') or {}).get(name) for name in
                       ('maximum_post_translation_m', 'maximum_post_rotation_deg')}
    require(all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                for value in edge_thresholds.values()), 'original geometric edge gates are missing or invalid')
    registration_arguments = common.recorded_arguments(source, 'register_stations.py')
    fusion_arguments = common.recorded_arguments(source, 'fuse_station_map.py')
    require(fusion_arguments and Path(fusion_arguments[0]).resolve() == Path(source['station_poses']).resolve(),
            'authoritative source fusion command consumed different station poses')
    for name in ('capture_segments', 'graph_upgrade_candidate_cache', 'incremental_candidate_cache'):
        binding = source.get(name)
        if isinstance(binding, dict) and binding.get('path') and valid_digest(binding.get('sha256')):
            checked_digest(binding['path'], binding['sha256'], name)
            frozen[str(Path(binding['path']).resolve())] = binding['sha256']
    compatibility = source_compatibility(source)
    validate_output_location(args, source, frozen)
    return dict(source=source, imported=imported, reference=reference, input_bindings=frozen,
                source_compatibility=compatibility, registration_arguments=registration_arguments,
                fusion_arguments=fusion_arguments, original_pose_rows=original_rows,
                registration_edges=common.bind(edges), candidate_audit=common.bind(audit_path),
                original_edge_pairs=edge_pairs, original_edge_thresholds=edge_thresholds)


def refinement_arguments(args, output):
    return ['--source-build-report', args.source_build_report.resolve(),
            '--reference-georeference', args.reference_georeference.resolve(),
            '--output-dir', output, '--lever-arm', *args.lever_arm,
            '--gnss-weight', args.gnss_weight, '--gnss-weight-policy', args.gnss_weight_policy,
            '--gnss-maximum-weight-attempts', args.gnss_maximum_weight_attempts,
            '--gnss-horizontal-sigma', args.gnss_horizontal_sigma,
            '--gnss-vertical-sigma', args.gnss_vertical_sigma]


def refinement_preflight(args):
    from refine_gnss_joint import preflight
    values = {name: getattr(args, name) for name in
              ('source_build_report', 'reference_georeference', 'lever_arm', 'gnss_weight',
               'gnss_weight_policy', 'gnss_maximum_weight_attempts',
               'gnss_horizontal_sigma', 'gnss_vertical_sigma')}
    return preflight(SimpleNamespace(**values, output_dir=args.output_dir.resolve() /
        'stages/registration/attempt_000/registration', preflight=True))


def enu_frame(reference):
    return {'type': 'ENU', 'ros_frame_id': 'map', 'axes': {'x': 'east', 'y': 'north', 'z': 'up'},
            'units': 'metres', 'ellipsoid': reference['ellipsoid'],
            'ellipsoid_parameters': copy.deepcopy(reference['ellipsoid_parameters']),
            'datum': reference['datum'], 'origin_lla': copy.deepcopy(reference['origin_lla']),
            'origin_order': ['latitude_deg', 'longitude_deg', 'ellipsoid_height_m'],
            'height_reference': reference.get('height_reference', 'ellipsoidal'),
            'datum_conversion_applied': reference.get('datum_conversion_applied', False)}


def request_parameters(args):
    result = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ('resume', 'preflight')}
    result['environment'] = {key: os.environ.get(key) for key in common.THREAD_KEYS}
    result['export_coordinate_axes'] = 'ENU'
    return result


def prepare_state(args, inputs):
    output, request = args.output_dir.resolve(), request_parameters(args)
    if args.resume:
        state = read(output / 'gnss_joint_state.json')
        require(state.get('schema') == SCHEMA and state.get('request') == request,
                'GNSS joint resume arguments/environment differ from the frozen request')
        require(state.get('source_input_bindings') == inputs['input_bindings'],
                'GNSS joint source inputs differ from the frozen build')
        common.verify_bindings(state['input_bindings'])
        require(source_bindings() == state.get('source_bindings'),
                'GNSS joint implementation changed since this build started')
        return state, read(output / 'build_report.json')
    require(not output.exists(), 'new GNSS joint output already exists')
    output.mkdir(parents=True, exist_ok=False)
    source, reference = inputs['source'], inputs['reference']
    state = dict(schema=SCHEMA, request=request, input_bindings=copy.deepcopy(inputs['input_bindings']),
                 source_input_bindings=copy.deepcopy(inputs['input_bindings']),
                 source_bindings=source_bindings(), stages={},
                 fusion_arguments=copy.deepcopy(inputs['fusion_arguments']),
                 reference_georeference=common.bind(args.reference_georeference))
    parameters = copy.deepcopy(source['parameters'])
    parameters.update(output_dir=str(output), gnss_joint={k: request[k] for k in
        ('lever_arm', 'gnss_weight', 'gnss_weight_policy', 'gnss_maximum_weight_attempts',
         'gnss_horizontal_sigma', 'gnss_vertical_sigma')})
    report = dict(schema_version=2, workflow='completed-map GNSS joint refinement and full ENU fusion',
        status='running', stage='registration', started_utc=common.utc(), output=str(output),
        parameters=parameters, commands=[], source_build_report=common.bind(args.source_build_report),
        reference_georeference=common.bind(args.reference_georeference),
        source_compatibility=inputs['source_compatibility'],
        source_sha256={str(Path(path).relative_to(HERE.parent)): sha for path, sha in state['source_bindings'].items()
                       if Path(path).is_relative_to(HERE.parent)},
        execution_environment=request['environment'], validation_backend=copy.deepcopy(source.get('validation_backend')),
        uses_imu=False, uses_vehicle_odometry=False, uses_gnss=True, gnss_used_for_registration=True,
        gnss_used_for_candidate_screening=source.get('gnss_used_for_candidate_screening', False),
        raw_navigation_topics_processed=False, raw_navigation_topics_reused_from_source_build=True,
        release_approved=False, independent_validation='not_run', online_localization_verified=False,
        coordinate_frame=enu_frame(reference),
        gnss_joint=dict(enabled=True, exported_map_axes='ENU',
            requested_gnss_weight=args.gnss_weight, gnss_weight_policy=args.gnss_weight_policy,
            gnss_maximum_weight_attempts=args.gnss_maximum_weight_attempts,
            weight_schedule=requested_weight_schedule(args),
            registration_edges=inputs['registration_edges'], candidate_audit=inputs['candidate_audit'],
            pair_measurements_recomputed=False, hypotheses_reselected=False,
            check_station_keys=copy.deepcopy(reference['check_station_keys']),
            fit_station_keys=copy.deepcopy(reference['fit_station_keys']),
            check_gnss_in_objective=False, independent_check_outliers_removed=False,
            source_candidate_planning_may_have_used_check_gnss=source.get('gnss_used_for_candidate_screening', False)),
        stage_reuse={'import': 'original station clouds and raw visibility evidence reused',
                     'gnss_anchors': 'original antenna observations reused; explicit measured lever arm',
                     'pair_measurements': 'selected completed edges authenticated against SHA-bound original candidate audit'},
        validation_stages={'registration': 'not_run', 'fusion': 'not_run', 'georeference': 'not_run'},
        limitations=['Selected original geometric edges are retained; no new pair search or alternative-hypothesis selection.',
                     'Fixed check stations are excluded from GNSS optimization; original GNSS candidate planning may have used them.',
                     'Passing build gates is not independent online-localization validation or release approval.'])
    for key in ('import_report', 'import_report_sha256', 'source_manifest_sha256', 'capture_segments', 'gnss'):
        if key in source:
            report[key] = copy.deepcopy(source[key])
    report['input'] = source['import_report']
    report['gnss']['scope'] = 'training antenna factors in joint pose optimization; fixed check stations; ENU map export'
    report['georeference_acceptance_policy'] = dict(lever_arm=list(args.lever_arm),
        limits=copy.deepcopy(reference['limits']), inherited_from=common.bind(args.reference_georeference))
    return state, report


class JointBuildRunner(common.StageRunner):
    def save(self):
        common.write_json(self.output / 'gnss_joint_state.json', self.state)
        common.write_json(self.output / 'build_report.json', self.report)


def verify_exported_identities(path, originals):
    actual = pose_rows(path)
    require([[row[name] for name in IDENTITY_FIELDS] for row in actual] ==
            [[row[name] for name in IDENTITY_FIELDS] for row in originals],
            'GNSS joint export changed station order, physical identity or source cloud')


def verify_weight_selection(joint_audit, args, inputs, directory):
    """Bind the chosen weight to the frozen schedule and every original edge gate."""
    schedule = requested_weight_schedule(args)
    actual = joint_audit.get('gnss_weight')
    require(joint_audit.get('requested_gnss_weight') == args.gnss_weight and
            isinstance(actual, (int, float)) and not isinstance(actual, bool) and
            math.isfinite(actual) and actual > 0 and actual in schedule,
            'reported actual GNSS weight differs from the frozen request/schedule')
    binding = joint_audit.get('weight_selection')
    require(isinstance(binding, dict) and isinstance(binding.get('path'), str) and
            Path(binding['path']).resolve() == (Path(directory) / 'gnss_joint_weight_selection.json').resolve() and
            valid_digest(binding.get('sha256')), 'missing or external GNSS weight selection receipt binding')
    receipt, _ = read_bound_json(binding['path'], binding['sha256'], 'GNSS weight selection receipt')
    require(receipt.get('requested_gnss_weight') == args.gnss_weight and
            receipt.get('policy') == args.gnss_weight_policy and
            receipt.get('maximum_weight_attempts') == args.gnss_maximum_weight_attempts and
            receipt.get('schedule') == schedule,
            'GNSS weight selection receipt changed the frozen policy or schedule')
    selected = receipt.get('selected_attempt')
    attempts = receipt.get('attempts')
    require(receipt.get('selected') is True and receipt.get('selected_gnss_weight') == actual and
            type(selected) is int and 1 <= selected <= len(schedule) and
            isinstance(attempts, list) and len(attempts) == selected and actual == schedule[selected - 1],
            'GNSS weight selection receipt has no consistent final selected attempt')
    require(receipt.get('new_pair_measurements') == 0 and receipt.get('measurements_pruned') is False,
            'GNSS weight selection changed original measurements')
    for name in ('check_observations_used_for_weight_selection', 'surface_holdouts_used_for_weight_selection',
                 'raw_ray_validation_used_for_weight_selection'):
        require(receipt.get(name) is False, 'held-out or final validation evidence influenced GNSS weight selection: ' + name)
    require(receipt.get('node_labels') == {str(int(row['node_id'])): common.label(row)
                                         for row in inputs['original_pose_rows']},
            'GNSS weight selection station identities differ from the source map')
    context = read(Path(directory) / 'gnss_joint_context.json')
    require(valid_digest(receipt.get('optimization_inputs_sha256')) and
            receipt['optimization_inputs_sha256'] == context.get('optimization_inputs_sha256'),
            'GNSS weight selection did not bind the frozen training context')
    expected_pairs, thresholds = inputs['original_edge_pairs'], inputs['original_edge_thresholds']
    for index, attempt in enumerate(attempts, 1):
        require(isinstance(attempt, dict) and attempt.get('attempt') == index and
                attempt.get('gnss_weight') == schedule[index - 1] and attempt.get('numerically_converged') is True and
                attempt.get('status') == ('selected' if index == selected else 'geometry_rejected'),
                'GNSS weight attempts skipped the schedule or retried a non-geometric failure')
        audit = attempt.get('edge_audit') or {}
        rows = audit.get('edges')
        require(isinstance(rows, list) and audit.get('count') == len(expected_pairs) == len(rows) and
                audit.get('thresholds') == thresholds,
                'GNSS weight attempt changed the original edge inventory or acceptance limits')
        require(all(isinstance(row, dict) for row in rows) and
                [(row.get('target'), row.get('source')) for row in rows] == expected_pairs,
                'GNSS weight attempt changed original measured edge endpoints/order')
        require(all(isinstance(row.get(name), (int, float)) and math.isfinite(row[name]) and row[name] >= 0
                    for row in rows for name in ('translation_m', 'rotation_deg')),
                'GNSS weight attempt contains invalid edge residuals')
        violations = [row for row in rows if row['translation_m'] > thresholds['maximum_post_translation_m'] or
                      row['rotation_deg'] > thresholds['maximum_post_rotation_deg']]
        require(audit.get('violation_count') == len(violations) and audit.get('violations') == violations and
                audit.get('passed') is (not violations) and
                audit.get('max_translation_m') == max(row['translation_m'] for row in rows) and
                audit.get('max_rotation_deg') == max(row['rotation_deg'] for row in rows),
                'GNSS weight attempt summary disagrees with its actual edge residuals')
        require(bool(violations) == (index < selected),
                'GNSS weight selection did not stop at the first original-edge-admissible solution')
    return {'path': str(Path(binding['path']).resolve()), 'sha256': binding['sha256']}


def verify_fixed_georeference(artifact, reference, lever_arm):
    require(artifact.get('accepted') is True and artifact.get('status') == 'accepted' and
            artifact.get('mode') == 'rigid3d' and artifact.get('map_frame') == 'map' and
            artifact.get('scale') == 1. and artifact.get('map_geometry_changed') is True,
            'refiner did not export an accepted rigid georeference for the new ENU map')
    require(artifact.get('lever_arm_lidar_m') == list(lever_arm) and artifact.get('lever_arm_confirmed') is True,
            'refiner used a different or unconfirmed lever arm')
    for name in GEO_REFERENCE_FIELDS:
        require(artifact.get(name) == reference.get(name), 'refiner changed frozen geographic reference: ' + name)
    for name in ('fit_station_keys', 'check_station_keys'):
        require(artifact.get(name) == reference.get(name), 'refiner changed fixed station partition: ' + name)
    require(artifact.get('check_outlier_removal') is False, 'independent check stations cannot be removed')
    require(artifact.get('transform_refitted_for_evaluation') is False,
            'geographic evaluation must use the optimized transform without another rigid fit')
    for name in ('T_enu_from_map', 'T_map_from_enu'):
        value = artifact.get(name)
        require(isinstance(value, list) and len(value) == 4 and
                all(isinstance(row, list) and len(row) == 4 for row in value),
                'invalid ENU identity matrix: ' + name)
        require(all(isinstance(value[r][c], (int, float)) and math.isfinite(value[r][c]) and
                    abs(value[r][c] - float(r == c)) <= 1e-12 for r in range(4) for c in range(4)),
                'saved ENU map must have an identity geographic transform: ' + name)
    require(not artifact.get('failures'), 'refiner reported geographic acceptance failures')
    for role in ('fit', 'check'):
        stats = artifact.get(role + '_statistics', {})
        for statistic, limit in (('horizontal_rmse_m', 'maximum_horizontal_rmse_m'),
                                 ('horizontal_max_m', 'maximum_horizontal_error_m'),
                                 ('vertical_rmse_m', 'maximum_vertical_rmse_m'),
                                 ('vertical_max_m', 'maximum_vertical_error_m')):
            value = stats.get(statistic)
            require(isinstance(value, (int, float)) and math.isfinite(value) and
                    0 <= value <= reference['limits'][limit],
                    'fixed-transform geographic gate failed: ' + role + '_' + statistic)


def annotate_fusion_report(path, reference):
    """Correct the old fusion tool's hard-coded frame label in new outputs only."""
    path = Path(path)
    original = path.with_name('map_report_fusion_original.json')
    require(not original.exists(), 'fusion coordinate annotation would overwrite an earlier receipt')
    original.write_bytes(path.read_bytes())
    report = read(path)
    report['coordinate_frame'] = enu_frame(reference)
    report['coordinate_frame_annotation'] = dict(
        source='build_gnss_joint_map.py; ENU station poses consumed directly by unchanged fusion',
        original_fusion_report=common.bind(original), pointcloud_coordinates_modified_after_fusion=False)
    common.write_json(path, report)
    checksum_paths = [*[Path(value) for value in report['files'].values()], path, original]
    (path.parent / 'checksums.sha256').write_text(''.join(
        f'{common.build.digest(item)}  {item.name}\n' for item in checksum_paths))
    return report


def execute_pipeline(args, inputs, state, report, runner):
    reference, source = inputs['reference'], inputs['source']
    common.verify_bindings(state['input_bindings'])
    require(source_bindings() == state['source_bindings'], 'implementation changed before GNSS joint build')

    def registration(work):
        target = work / 'registration'
        runner.run('registration', 'refine_gnss_joint.py', refinement_arguments(args, target), work)
        path = target / 'registration_report.json'
        result = read(path)
        require(result.get('optimizer_success') is True and result.get('nodes') == len(inputs['original_pose_rows']),
                'GNSS joint registration did not optimize every original station')
        require(result.get('station_manifest_sha256') == source['source_manifest_sha256'],
                'GNSS joint registration consumed different station manifests')
        audit = result.get('gnss_joint') or {}
        require(audit.get('new_pair_measurements') == 0 and audit.get('measurement_provenance'),
                'GNSS joint registration did not prove reuse of authenticated measured edges')
        selection = verify_weight_selection(audit, args, inputs, target)
        poses, local = target / 'station_poses.csv', target / 'station_poses_local.csv'
        verify_exported_identities(poses, inputs['original_pose_rows'])
        verify_exported_identities(local, inputs['original_pose_rows'])
        transform = target / 'optimized_local_to_enu.json'
        require(transform.is_file(), 'optimized local-to-ENU transform audit is missing')
        unbound = target / 'georeference_unbound.json'
        verify_fixed_georeference(read(unbound), reference, args.lever_arm)
        require(not read(unbound).get('bindings', {}).get('static_map'),
                'unbound optimized georeference must not claim a stale static map')
        outputs = [p for p in target.rglob('*') if p.is_file() and not p.name.endswith('.lock')]
        return dict(path=str(path), poses=str(poses), local_poses=str(local),
                    local_to_enu=str(transform), georeference_unbound=str(unbound),
                    gnss_weight=audit['gnss_weight'], weight_selection=selection), outputs

    registered = runner.phase('registration', [args.source_build_report, args.reference_georeference,
        source['registration_report'], source['station_poses'], inputs['registration_edges']['path'],
        inputs['candidate_audit']['path'], source['gnss']['anchors'], *source['source_manifest_sha256']], registration)
    report.update(registration_report=registered['path'], registration_report_sha256=common.build.digest(registered['path']),
        station_poses=registered['poses'], station_poses_sha256=common.build.digest(registered['poses']),
        station_poses_local=common.bind(registered['local_poses']), optimized_local_to_enu=common.bind(registered['local_to_enu']))
    report['gnss_joint']['registration_audit'] = copy.deepcopy(read(registered['path'])['gnss_joint'])
    report['gnss_joint'].update(gnss_weight=registered['gnss_weight'], weight_selection=registered['weight_selection'])
    # Freeze deep inputs discovered by the refiner (including every source
    # cloud), so skipping a completed registration during resume stays safe.
    deep_inputs = report['gnss_joint']['registration_audit'].get('input_bindings')
    require(isinstance(deep_inputs, dict) and deep_inputs, 'refiner did not bind its deep source evidence')
    for path, sha in deep_inputs.items():
        path = str(Path(path).resolve())
        require(valid_digest(sha) and state['input_bindings'].get(path, sha) == sha,
                'refiner consumed different frozen evidence: ' + path)
        checked_digest(path, sha, 'refiner input')
        state['input_bindings'][path] = sha
    report['validation_stages']['registration'] = 'passed'
    report['stage_reuse']['registration'] = 'joint GNSS optimization and final geometry/raw-ray checks rerun; zero new pair measurements'

    def fusion(work):
        target = work / 'maps'
        arguments = common.replace_arguments([registered['poses'], *state['fusion_arguments'][1:]],
                                             {'--output-dir': [target]})
        runner.run('fusion', 'fuse_station_map.py', arguments, work)
        path = target / 'map_report.json'
        maps = read(path)
        common.build.verify_station_pose_binding(report, maps)
        require(maps.get('status') == 'complete' and maps.get('quality_passed') is True and
                maps.get('station_nodes') == len(inputs['original_pose_rows']),
                'fresh ENU fusion did not pass all quality gates and retain all stations')
        require({'archive_map', 'static_map', 'ndt_map'} <= set(maps.get('files', {})),
                'fresh fusion did not export every required map')
        for value in maps['files'].values():
            require(Path(value).resolve().is_relative_to(target.resolve()) and Path(value).is_file(),
                    'fusion output must be a new file inside its stage')
        annotate_fusion_report(path, reference)
        return {'path': str(path)}, [p for p in target.rglob('*') if p.is_file() and not p.name.endswith('.lock')]

    fused = runner.phase('fusion', [registered['path'], registered['poses'], registered['georeference_unbound'],
                                   *source['source_manifest_sha256']], fusion)
    maps = read(fused['path'])
    report.update(map_report=fused['path'], map_report_sha256=common.build.digest(fused['path']),
        files=maps['files'], files_sha256={name: common.build.digest(path) for name, path in maps['files'].items()},
        stations=len(inputs['original_pose_rows']), sessions=len(inputs['imported']['sessions']))
    report['validation_stages']['fusion'] = 'passed'
    report['stage_reuse']['fusion'] = 'full fusion rerun using ENU station poses; no post-fusion coordinate transform'

    def geographic(work):
        result = read(registered['georeference_unbound'])
        verify_fixed_georeference(result, reference, args.lever_arm)
        result['bindings'] = dict(result.get('bindings', {}), station_poses=common.bind(registered['poses']),
            anchors=common.bind(source['gnss']['anchors']), static_map=common.bind(maps['files']['static_map']))
        result['static_map_binding_pending_fusion'] = False
        result['coordinate_frame'] = enu_frame(reference)
        result['joint_build_binding'] = dict(source_build_report=common.bind(args.source_build_report),
            reference_georeference=common.bind(args.reference_georeference),
            optimized_georeference=common.bind(registered['georeference_unbound']),
            optimized_local_to_enu=common.bind(registered['local_to_enu']), rigid_transform_refitted=False)
        path = work / 'georeference.json'
        common.write_json(path, result)
        common.build.attach_georeference(copy.deepcopy(report), path, 0)
        coordinate_path = work / 'map_coordinate_info.yaml'
        # JSON is valid YAML 1.2. This exact coordinate description is not an
        # Autoware projector configuration and never relabels CGCS2000 as WGS84.
        coordinate_info = dict(schema='stop_go_map_coordinate_info_v1',
            **enu_frame(reference), datum_confirmed=reference['datum_confirmed'],
            datum_reference_epoch=reference.get('datum_reference_epoch'),
            vertical_coordinate='local tangent Up relative to origin, not ellipsoidal altitude',
            map_artifact=common.bind(maps['files']['static_map']),
            pointcloud_artifacts={name: common.bind(value) for name, value in maps['files'].items()},
            station_poses=common.bind(registered['poses']), georeference=common.bind(path),
            autoware_projector_configuration=False)
        common.write_json(coordinate_path, coordinate_info)
        summary = dict(status='accepted', accepted=True, georeference=common.bind(path),
            coordinate_frame=enu_frame(reference), rigid_transform_refitted=False,
            map_coordinate_info=common.bind(coordinate_path),
            check_stations=len(reference['check_station_keys']), fit_statistics=result['fit_statistics'],
            check_statistics=result['check_statistics'], limits=result['limits'])
        summary_path = work / 'georeference_report.json'
        common.write_json(summary_path, summary)
        return {'path': str(path), 'map_coordinate_info': str(coordinate_path)}, [path, summary_path, coordinate_path]

    geo = runner.phase('georeference', [registered['georeference_unbound'], registered['poses'],
        registered['local_to_enu'], source['gnss']['anchors'], args.reference_georeference,
        maps['files']['static_map']], geographic)
    common.verify_bindings(state['input_bindings'])
    require(source_bindings() == state['source_bindings'], 'implementation changed during GNSS joint build')
    verify_fixed_georeference(read(geo['path']), reference, args.lever_arm)
    common.build.attach_georeference(report, geo['path'], 0)
    report['map_coordinate_info'] = common.bind(geo['map_coordinate_info'])
    report['coordinate_frame'] = enu_frame(reference)
    report['validation_stages']['georeference'] = 'fixed optimized transform; frozen checks and inherited limits passed'
    report['stage_reuse']['georeference'] = 'optimizer result bound to new ENU poses/map; no additional rigid fit'
    report.update(stage='complete', finished_utc=common.utc())
    report.pop('error', None)
    runner.save()


def main(argv=None):
    args = parser().parse_args(argv)
    runner = None
    try:
        inputs = source_inputs(args)
        if args.preflight:
            if args.resume:
                prepare_state(args, inputs)
            detail = refinement_preflight(args)
            common.verify_bindings(inputs['input_bindings'])
            print(json.dumps(dict(status='preflight_passed', output_created=False,
                output_dir=str(args.output_dir.resolve()), coordinate_frame=enu_frame(inputs['reference']),
                stations=len(inputs['original_pose_rows']),
                fit_stations=len(inputs['reference']['fit_station_keys']),
                check_stations=len(inputs['reference']['check_station_keys']),
                gnss_weight_policy=args.gnss_weight_policy, gnss_weight_schedule=requested_weight_schedule(args),
                source_compatibility=inputs['source_compatibility'], refinement=detail),
                ensure_ascii=False, indent=2, allow_nan=False), flush=True)
            return 0
        output = args.output_dir.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with (output.parent / ('.' + output.name + '.gnss_joint.lock')).open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            state, report = prepare_state(args, inputs)
            runner = JointBuildRunner(output, state, report)
            runner.lock_fd = lock.fileno()
            runner.save()
            def interrupted(signum, frame):
                raise KeyboardInterrupt(f'interrupted by signal {signum}')
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                execute_pipeline(args, inputs, state, report, runner)
            finally:
                signal.signal(signal.SIGTERM, previous)
        print(f'GNSS joint ENU candidate map complete: {output / "build_report.json"}', flush=True)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError, OverflowError, KeyboardInterrupt) as error:
        if runner is not None:
            runner.report.update(status='failed', error=str(error), finished_utc=common.utc())
            runner.save()
        print(f'GNSS joint build stopped: {error}', file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
