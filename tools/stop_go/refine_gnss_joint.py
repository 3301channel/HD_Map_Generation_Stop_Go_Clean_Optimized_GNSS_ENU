#!/usr/bin/env python3
"""Jointly refine a completed geometric graph and export ENU station poses.

Internally the original local root is fixed and map-to-ENU G is optimized.
Exported poses are G @ T_i. Fusion must consume these new ENU poses; the old
merged map cannot represent the changed relative station placements.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from gnss_georeference import read_pose_csv, rigid_matrix
from gnss_joint_evidence import (binding, load_source, read_pinned, require,
                                 verify_unchanged)
from gnss_joint_weight_policy import (audit_original_edges, select_joint_solution,
                                      weight_schedule)
from validation_provenance import checked_digest, digest, valid_digest


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source-build-report', required=True, type=Path)
    result.add_argument('--reference-georeference', required=True, type=Path)
    result.add_argument('--output-dir', required=True, type=Path)
    result.add_argument('--lever-arm', nargs=3, type=float, default=[-2.046, -.365, .03],
                        help='lidar origin to antenna phase center, in lidar XYZ metres')
    result.add_argument('--gnss-weight', type=float, default=1.)
    result.add_argument('--gnss-weight-policy', choices=('fixed', 'geometry-backoff'), default='fixed',
                        help='fixed weight or bounded retries selected only by original LiDAR edge gates')
    result.add_argument('--gnss-maximum-weight-attempts', type=int, default=4,
                        help='1..4 attempts; geometry-backoff halves the requested weight each time')
    result.add_argument('--gnss-horizontal-sigma', type=float, default=.05)
    result.add_argument('--gnss-vertical-sigma', type=float, default=.15)
    result.add_argument('--preflight', action='store_true', help='read-only input/measurement/split verification')
    return result


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def coordinate_metadata(context):
    return {'type': 'LocalCartesian_ENU', 'ros_frame_id': 'map',
            'axes': {'x': 'east', 'y': 'north', 'z': 'up'}, 'units': 'metres',
            'datum': context['datum'], 'ellipsoid': context['ellipsoid'],
            'height_reference': 'ellipsoidal', 'origin_lla': context['origin_lla'],
            'origin_order': ['latitude_deg', 'longitude_deg', 'ellipsoid_height_m'],
            'zero_elevation_flattening_applied': False}


def load_prepared(args):
    from gnss_joint_constraints import prepare_joint_context
    weight_schedule(args.gnss_weight, args.gnss_weight_policy, args.gnss_maximum_weight_attempts)
    data = load_source(args.source_build_report, args.reference_georeference)
    # A measured-lever reference also fixes a reproducible experiment. Changing
    # lever convention/value first requires producing the corresponding reference.
    require(np.array_equal(np.asarray(args.lever_arm, dtype=float),
                           np.asarray(data['reference']['lever_arm_lidar_m'], dtype=float)),
            'lever differs from explicitly selected measured-lever reference')
    context = prepare_joint_context(data['poses'], data['anchors'], data['reference'],
        lever_arm_lidar_m=args.lever_arm, horizontal_sigma_m=args.gnss_horizontal_sigma,
        vertical_sigma_m=args.gnss_vertical_sigma)
    data['context'] = context
    return data


def _surface_inputs(data):
    audit = data['registration'].get('stable_structure_constraints') or {}
    if not audit.get('applied'):
        return [], None, copy.deepcopy(audit)
    require(audit.get('artifact') and audit.get('artifact_sha256'),
            'applied directional surfaces lack their immutable factor artifact')
    artifact = read_pinned(audit['artifact'], audit['artifact_sha256'], data['inputs'])
    require(artifact.get('not_full_pose_edges') is True and artifact.get('constraints'),
            'invalid original directional surface factor receipt')
    expected_labels = {str(i): '/'.join(key) for i, key in enumerate(data['poses'])}
    require(artifact['labels'] == expected_labels, 'surface factor station identities changed')
    reference = np.asarray(artifact['reference_poses'], dtype=float)
    require(reference.shape == (len(data['poses']), 4, 4), 'surface reference pose count changed')
    for pose in reference:
        rigid_matrix(pose)
    return artifact['constraints'], reference, copy.deepcopy(audit)


def bind_visibility_inputs(node, inputs):
    """Freeze raw bytes as well as their parent receipt for resumed stages."""
    reference = node.visibility_record.get('visibility')
    if not reference:
        require(not node.visibility_required, 'hardware station lacks raw visibility reference')
        return
    path = Path(reference['manifest'])
    path = (path if path.is_absolute() else Path(node.manifest_dir) / path).resolve()
    manifest = read_pinned(path, reference['sha256'], inputs)
    frames = manifest.get('frames')
    require(isinstance(frames, list) and bool(frames), 'raw visibility manifest has no frame files')
    seen = set()
    for frame in frames:
        frame_path = (path.parent / frame['file']).resolve()
        require(frame_path.is_relative_to(path.parent) and frame_path != path and frame_path not in seen,
                'unsafe or duplicate raw visibility frame path')
        seen.add(frame_path)
        sha = frame.get('sha256')
        require(valid_digest(sha) and inputs.get(str(frame_path), sha) == sha,
                'invalid/conflicting raw visibility frame digest')
        # The active raw-ray reader and verify_unchanged check these bytes.
        # Persist their expected hashes so skipped stages cannot omit them.
        inputs[str(frame_path)] = sha


def _load_nodes(data):
    import register_stations as reg
    nodes, _, _ = reg.load_nodes(data['args'].session)
    require(len(nodes) == len(data['pose_rows']), 'station manifest node count changed')
    for node, row in zip(nodes, data['pose_rows']):
        require((node.index, node.session, node.station_id, node.physical_station_id, node.order_index,
                 str(node.cloud.resolve())) == (int(row['node_id']), row['session'], row['station_id'],
                 row['physical_station_id'], int(row['order_index']), str(Path(row['cloud']).resolve())),
                'source station pose and manifest identities differ')
        sha = node.visibility_record.get('cloud_sha256')
        checked_digest(node.cloud, sha, 'source station geometry')
        data['inputs'][str(node.cloud.resolve())] = sha
        bind_visibility_inputs(node, data['inputs'])
    return nodes


def preflight(args):
    """Read-only deep receipt and measurement validation for the build entry."""
    data = load_prepared(args)
    nodes = _load_nodes(data)
    surfaces, _, _ = _surface_inputs(data)
    verify_unchanged(data['inputs'])
    context = data['context']
    return {'status': 'preflight_passed', 'stations': len(nodes), 'edges': len(data['edges']),
            'fit_stations': len(context['fit_station_keys']), 'check_stations': len(context['check_station_keys']),
            'gnss_factors': len(context['factors']), 'directional_surface_factors': len(surfaces),
            'gnss_weight_policy': args.gnss_weight_policy,
            'gnss_weight_schedule': weight_schedule(args.gnss_weight, args.gnss_weight_policy,
                                                   args.gnss_maximum_weight_attempts),
            'check_observations_used_for_weight_selection': False,
            'lever_arm_lidar_m': args.lever_arm, 'coordinate_frame': coordinate_metadata(context),
            'measurement_provenance': data['measurement_provenance'],
            'writes_performed': False, 'optimization_run': False, 'raw_ray_and_fusion_gates_run': False,
            'source_bindings': data['inputs']}


def check_edge_residuals(poses, edges, args):
    """Enforce every inherited geometric edge without pruning any measurement."""
    audit = audit_original_edges(poses, edges, args)
    if not audit['passed']:
        first = audit['violations'][0]
        raise RuntimeError(f'GNSS joint result violates original edge {first["target"]}<-{first["source"]}: '
                           f'{first["translation_m"]:.6f} m, {first["rotation_deg"]:.6f} deg; '
                           f'{audit["violation_count"]}/{audit["count"]} edges violate inherited limits; '
                           'no edge removed and no limit relaxed')
    # Rejected candidates never alter the original edge receipt. Update output
    # metadata only after every measured edge passes the inherited thresholds.
    for edge, row in zip(edges, audit['edges']):
        edge.post_translation = row['translation_m']
        edge.post_rotation_deg = row['rotation_deg']
    return audit


def write_poses(path, rows, fields, matrices):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for original, matrix in zip(rows, matrices):
            row = dict(original)
            values = [*matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_euler('xyz')]
            row.update(zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), map(float, values)))
            writer.writerow(row)


def write_edges(path, rows, fields, edges):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for original, edge in zip(rows, edges):
            row = dict(original, post_translation_m=edge.post_translation,
                       post_rotation_deg=edge.post_rotation_deg)
            writer.writerow(row)


def refine(args):
    import register_stations as reg
    from gnss_joint_constraints import evaluate_joint_solution
    from joint_registration import make_ray_pose_validator
    from pose_graph_optimizer import optimize
    from stable_structure_constraints import validate_constraints
    from candidate_cache_migration import source_map
    data = load_prepared(args)
    output = Path(args.output_dir).expanduser().resolve()
    require(not output.exists(), 'registration output must be a new directory')
    protected = [Path(data['build']['output']).resolve(), Path(__file__).resolve().parents[2]]
    protected.extend(Path(p).parent for p in data['inputs'])
    require(not any(output == p or output.is_relative_to(p) for p in protected),
            'new registration output overlaps original evidence')
    output.mkdir(parents=True)
    current_sources = source_map(Path(__file__).resolve().parents[2])
    runtime = SimpleNamespace(**vars(data['args']))
    runtime.output_dir = output
    nodes = _load_nodes(data)
    edges = data['edges']
    initial = list(data['poses'].values())
    context = data['context']
    state = {}
    reg.enforce_graph_quality(nodes, edges, runtime, state)
    surfaces, surface_reference, surface_audit = _surface_inputs(data)
    cache = reg.CloudCache(runtime.coarse_voxel, runtime.fine_voxel, runtime.cache_size)
    # Only visibility validation runs here; initializing the GICP/normal backend
    # would allocate GPU registration machinery although no pair is remeasured.
    backend = reg.get_backend(runtime)
    cache.validation_backend = backend
    cache.configure_visibility(nodes, getattr(runtime, 'visibility_source', 'auto'))
    print(f'[gnss-joint] verifying raw visibility for {len(nodes)} stations', flush=True)
    for index, node in enumerate(nodes, 1):
        if node.visibility_required or node.visibility_record.get('visibility'):
            cache.rays(node.cloud)
        if index % 32 == 0 or index == len(nodes):
            print(f'[gnss-joint] visibility {index}/{len(nodes)}', flush=True)
    # Existing capture segmentation is historical candidate-screening evidence,
    # not a GNSS constraint. Verify its binding without recomputing/reselecting it.
    capture = data['build'].get('capture_segments')
    if capture:
        read_pinned(capture['path'], capture['sha256'], data['inputs'])
    write_json(output / 'gnss_joint_context.json', context)
    schedule = weight_schedule(args.gnss_weight, args.gnss_weight_policy,
                               args.gnss_maximum_weight_attempts)
    print(f'[gnss-joint] solving {len(initial)} poses, {len(edges)} fixed measured edges, '
          f'{len(context["factors"])} training GNSS factors; checks excluded', flush=True)
    print(f'[gnss-joint] weight policy={args.gnss_weight_policy}, schedule={schedule}; '
          'first candidate passing every original edge is selected', flush=True)
    weight_selection_path = output / 'gnss_joint_weight_selection.json'

    def record_weight_attempt(attempt, result, selection):
        selection['optimization_inputs_sha256'] = context['optimization_inputs_sha256']
        selection['node_labels'] = {str(node.index): f'{node.session}/{node.station_id}' for node in nodes}
        selection['new_pair_measurements'] = 0
        selection['measurements_pruned'] = False
        selection['surface_holdouts_used_for_weight_selection'] = False
        selection['raw_ray_validation_used_for_weight_selection'] = False
        write_json(weight_selection_path, selection)
        record = reg.optimizer_record(result)
        write_json(output / f'optimizer_diagnostics_attempt_{attempt["attempt"]:02d}.json', record)
        # On success this is the selected solution; on failure it is the last
        # completed attempt. The separate selection receipt makes this explicit.
        write_json(output / 'optimizer_diagnostics.json', record)
        edge_audit = attempt['edge_audit']
        details = (f'; {edge_audit["violation_count"]}/{edge_audit["count"]} edges rejected, '
                   f'max {edge_audit["max_translation_m"]:.6f} m / '
                   f'{edge_audit["max_rotation_deg"]:.6f} deg') if edge_audit is not None else ''
        print(f'[gnss-joint] weight attempt {attempt["attempt"]}/{len(schedule)} '
              f'w={attempt["gnss_weight"]:g}: {attempt["status"]}{details}', flush=True)

    optimized, result, weight_selection = select_joint_solution(
        initial, edges, runtime, surface_constraints=surfaces,
        gnss_constraints=context['factors'], initial_enu_from_map=context['initial_T_enu_from_map'],
        gnss_lever_arm_lidar_m=args.lever_arm, requested_weight=args.gnss_weight,
        weight_policy=args.gnss_weight_policy, maximum_weight_attempts=args.gnss_maximum_weight_attempts,
        optimizer=optimize, on_attempt=record_weight_attempt)
    selected_weight = weight_selection['selected_gnss_weight']
    check_edge_residuals(optimized, edges, runtime)
    # Independent validators run once, after weight selection. Their results
    # must never trigger a new solve or selection of a different GNSS weight.
    if surfaces:
        checked = validate_constraints(surfaces, surface_reference, optimized, runtime)
        surface_audit['gnss_joint_conditional_validation'] = checked
        write_json(output / 'surface_validation.json', checked)
        require(checked['passed'], 'original directional surface holdouts failed')
    G = rigid_matrix(result.T_enu_from_map)
    enu = [G @ pose for pose in optimized]
    # Evaluate the actual CSV serialization, including its Euler round trip.
    candidate = output / 'candidate_station_poses_ENU.csv'
    write_poses(candidate, data['pose_rows'], data['pose_fields'], enu)
    exported = read_pose_csv(candidate)
    final_poses = list(exported.values())
    final_edges = check_edge_residuals(final_poses, edges, runtime)
    geo = evaluate_joint_solution(exported, np.eye(4), context, map_frame='map',
                                  solver_success=True, solver_diagnostics=result.diagnostics)
    geo.update(coordinate_frame=coordinate_metadata(context),
               optimized_local_to_enu_transform=G.tolist(),
               T_enu_from_map=np.eye(4).tolist(), T_map_from_enu=np.eye(4).tolist(),
               map_geometry_changed=True, map_frame='map')
    geo['source_reference'] = binding(args.reference_georeference)
    geo['export_transform_semantics'] = 'PCD and exported station poses already ENU; geographic transform is identity'
    write_json(output / 'gnss_joint_evaluation.json', geo)
    require(geo['accepted'], 'final GNSS fit/check thresholds failed: ' + ', '.join(geo.get('failures', [])))
    final_graph = reg.enforce_graph_quality(nodes, edges, runtime, state)
    final_ray = None
    if getattr(runtime, 'ray_consistency', False):
        final_ray = make_ray_pose_validator(nodes, cache, runtime)(dict(enumerate(final_poses)))
        write_json(output / 'final_ray_validation.json', final_ray)
        require(final_ray['accepted'], 'optimized ENU station poses failed final observed-ray checks')
    cache.verify_visibility()
    verify_unchanged(data['inputs'])
    require(source_map(Path(__file__).resolve().parents[2]) == current_sources, 'code changed during optimization')
    poses_path = output / 'station_poses.csv'
    candidate.replace(poses_path)
    write_poses(output / 'station_poses_local.csv', data['pose_rows'], data['pose_fields'], optimized)
    write_edges(output / 'registration_edges.csv', data['edge_rows'], data['edge_fields'], edges)
    write_json(output / 'optimized_local_to_enu.json', {
        'schema_version': 1, 'T_enu_from_original_local_map': G.tolist(),
        'T_original_local_map_from_enu': np.linalg.inv(G).tolist(),
        'meaning': 'applied to jointly optimized LOCAL poses, not to the old fused PCD',
        'original_root_fixed_inside_optimizer': True, 'exported_root_pose': final_poses[0].tolist(),
        'coordinate_frame': coordinate_metadata(context)})
    geo['bindings'] = {'station_poses': binding(poses_path), 'anchors': binding(data['build']['gnss']['anchors'])}
    geo['static_map_binding_pending_fusion'] = True
    write_json(output / 'georeference_unbound.json', geo)
    motion = []
    for node, before, after in zip(nodes, initial, optimized):
        relative = np.linalg.inv(before) @ after
        motion.append({'session': node.session, 'station_id': node.station_id,
                       'local_position_change_m': float(np.linalg.norm(after[:3, 3] - before[:3, 3])),
                       'rotation_change_deg': float(np.degrees(Rotation.from_matrix(relative[:3, :3]).magnitude()))})
    joint = {'enabled': True, 'new_pair_measurements': 0, 'measurements_pruned': False,
             'measurement_provenance': data['measurement_provenance'],
             'gnss_factor_count': len(context['factors']), 'gnss_weight': selected_weight,
             'requested_gnss_weight': args.gnss_weight,
             'gnss_weight_policy': args.gnss_weight_policy,
             'weight_selection': binding(weight_selection_path),
             'check_observations_used_for_weight_selection': False,
             'lever_arm_lidar_m': args.lever_arm, 'lever_arm_optimized': False,
             'fit_station_keys': context['fit_station_keys'], 'check_station_keys': context['check_station_keys'],
             'holdout_used_for_optimization': False, 'origin_frozen_from_reference': True,
             'validation_scope': 'GNSS check observations excluded from this solve; original GNSS candidate screening inherited',
             'source_build_report': binding(args.source_build_report),
             'reference_georeference': binding(args.reference_georeference),
             'input_bindings': data['inputs'], 'source_changes': data['source_changes'],
             'exported_frame': 'ENU', 'coordinate_frame': coordinate_metadata(context),
             'internal_root_fixed': True, 'joint_local_to_enu_transform': G.tolist(),
             'relative_pose_changes': motion,
             'baseline_fit_statistics': data['reference']['fit_statistics'],
             'baseline_check_statistics': data['reference']['check_statistics'],
             'final_fit_statistics': geo['fit_statistics'], 'final_check_statistics': geo['check_statistics']}
    report = {'schema_version': 3, 'method': 'original measured LiDAR graph + lever-aware GNSS joint refinement',
              'initialization': runtime.initialization, 'graph_selection': 'joint',
              'original_geometric_selection_reused': True, 'nodes': len(nodes), 'edges': len(edges),
              'edge_types': dict(data['registration']['edge_types']), 'coordinate_frame': coordinate_metadata(context),
              'connected_to_first_station': True, 'graph_diagnostics': final_graph,
              'station_manifest_sha256': data['build']['source_manifest_sha256'],
              'uses_imu': False, 'uses_vehicle_odometry': False, 'uses_gnss': True,
              'gnss_used_for_registration': True, 'independent_validation_passed': False,
              'optimizer_success': True, 'optimizer_status': int(result.status),
              'optimizer_message': str(result.message), 'optimizer_cost': float(result.cost),
              'optimizer_runs': [reg.optimizer_record(result)], 'final_edge_residuals': final_edges,
              'final_ray_model': final_ray, 'ray_consistency_enabled': bool(runtime.ray_consistency),
              'visibility_evidence': cache.visibility_records,
              'stable_structure_constraints': surface_audit,
              'post_optimization_edges_pruned': 0, 'thresholds': data['registration']['thresholds'],
              'validation_backend': backend.describe() if backend is not None else {'backend': 'cpu'},
              'gnss_joint': joint, 'station_poses_sha256': digest(poses_path)}
    write_json(output / 'registration_report.json', report)
    print(json.dumps({'status': 'joint_registration_complete', 'station_poses': str(poses_path),
                      'coordinate_frame': 'ENU', 'fit_statistics': geo['fit_statistics'],
                      'check_statistics': geo['check_statistics']}, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.preflight:
            print(json.dumps(preflight(args), ensure_ascii=False, indent=2, allow_nan=False))
        else:
            refine(args)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError) as error:
        print(f'GNSS joint refinement stopped: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
