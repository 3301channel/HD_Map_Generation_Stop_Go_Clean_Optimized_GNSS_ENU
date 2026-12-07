#!/usr/bin/env python3
"""Validate frozen map geometry using provably disjoint recorded inputs.

This checks static scan alignment and local GICP recovery, not moving NDT
localization, surveyed map accuracy, or approval for vehicle deployment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_stations as registration
from validation_provenance import check_independence, digest, load_build_evidence, load_stations


def geometry_arguments(parser):
    parser.add_argument('--global-localization-method', choices=['fpfh', 'station-evidence'], default='fpfh',
                        help='station-evidence adds full-yaw hypotheses and checks original, hash-bound station observations')
    parser.add_argument('--global-height-yaw-candidates', type=int, default=24,
                        help='bounded full-yaw proposals for station-evidence global localization')
    parser.add_argument('--recovery-method', choices=['single-scale', 'multiscale'], default='single-scale',
                        help='localization algorithm under test; single-scale preserves the original acceptance meaning')
    parser.add_argument('--validation-role', choices=['development', 'heldout'], default='heldout',
                        help='declare whether these scans have already been used to develop/tune the method')
    for name, default in (
            ('coarse-voxel', .40), ('fine-voxel', .15), ('coarse-distance', 1.20),
            ('fine-distance', .40), ('minimum-fitness', .35), ('maximum-rmse', .25),
            ('minimum-overlap', .35), ('maximum-plane-p95', .15),
            ('minimum-observability-ratio', 1e-4), ('maximum-reciprocal-translation', .10),
            ('maximum-reciprocal-rotation', .50), ('perturb-translation', .5),
            ('perturb-yaw-deg', 5.), ('maximum-recovery-translation', .10),
            ('maximum-recovery-rotation', 1.), ('tile-size', 20.)):
        parser.add_argument('--' + name, type=float, default=default)
    return parser


def validate_geometry_args(args):
    if getattr(args, 'global_localization_method', 'fpfh') not in ('fpfh', 'station-evidence'):
        raise ValueError('unknown global localization method')
    candidates = getattr(args, 'global_height_yaw_candidates', 24)
    if isinstance(candidates, bool) or not isinstance(candidates, int) or not 1 <= candidates <= 128:
        raise ValueError('global_height_yaw_candidates must be an integer in [1,128]')
    if getattr(args, 'recovery_method', 'single-scale') not in ('single-scale', 'multiscale'):
        raise ValueError('unknown recovery method')
    if getattr(args, 'validation_role', 'heldout') not in ('development', 'heldout'):
        raise ValueError('unknown validation role')
    for name in ('coarse_voxel', 'fine_voxel', 'coarse_distance', 'fine_distance',
                 'maximum_rmse', 'maximum_plane_p95', 'minimum_observability_ratio',
                 'maximum_reciprocal_translation', 'maximum_reciprocal_rotation',
                 'perturb_translation', 'perturb_yaw_deg',
                 'maximum_recovery_translation', 'maximum_recovery_rotation', 'tile_size'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not 0 < args.minimum_fitness <= 1 or not 0 < args.minimum_overlap <= 1:
        raise ValueError('fitness and overlap thresholds must be in (0,1]')


def percentile(values, value):
    return float(np.percentile(values, value)) if len(values) else None


def point_to_plane(source, transformation, target_points, target_normals, target_tree, maximum_distance):
    values = np.asarray(source.points)
    transformed = values @ transformation[:3, :3].T + transformation[:3, 3]
    distance, indices = target_tree.query(transformed, workers=2)
    matched = distance <= maximum_distance
    delta = transformed[matched] - target_points[indices[matched]]
    normals = target_normals[indices[matched]]
    lengths = np.linalg.norm(normals, axis=1)
    valid_normals = np.isfinite(normals).all(axis=1) & (lengths > 1e-8)
    # A zero or NaN normal is missing evidence, never a zero plane residual.
    # NaN must subsequently fail the held-out check, not evade a `p95 > limit`
    # comparison (which is false for NaN).
    plane = np.full(len(delta), np.nan)
    plane[valid_normals] = np.abs(np.sum(
        delta[valid_normals] * normals[valid_normals] / lengths[valid_normals, None], axis=1))
    return plane, matched, distance


def recovery_trials(source, target, reference, args, method=None):
    """Only this grading harness knows reference; the localizer never receives it."""
    method = method or getattr(args, 'recovery_method', 'single-scale')
    if method not in ('single-scale', 'multiscale'):
        raise ValueError('unknown recovery method')
    trials = []
    localizer = None
    localizer_args = None
    setup_started = time.monotonic()
    if method == 'multiscale':
        from local_recovery import MultiscaleLocalizer, json_safe
        localizer = MultiscaleLocalizer(source, target, fine_voxel=args.fine_voxel,
            fine_distance=args.fine_distance, coarse_voxel=args.coarse_voxel,
            coarse_distance=args.coarse_distance, fine_is_preprocessed=True)
        # Whitelist only deployable geometric thresholds. Perturbation sizes,
        # grading limits, file paths and possible build-prior attributes are
        # evaluation metadata, not localization inputs.
        localizer_args = SimpleNamespace(**{name: getattr(args, name) for name in (
            'minimum_fitness', 'maximum_rmse', 'minimum_observability_ratio',
            'maximum_reciprocal_translation', 'maximum_reciprocal_rotation')})
    setup_seconds = time.monotonic() - setup_started
    offsets = [('x+', args.perturb_translation, 0., 0.), ('x-', -args.perturb_translation, 0., 0.),
               ('y+', 0., args.perturb_translation, 0.), ('y-', 0., -args.perturb_translation, 0.),
               ('yaw+', 0., 0., args.perturb_yaw_deg), ('yaw-', 0., 0., -args.perturb_yaw_deg)]
    for label, dx, dy, yaw in offsets:
        initial = reference.copy()
        initial[:2, 3] += [dx, dy]
        initial[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ reference[:3, :3]
        started = time.monotonic()
        if localizer is None:
            result = registration.refine(source, target, args.fine_distance, initial)
            transform = result.transformation
            fitness, rmse = float(result.fitness), float(result.inlier_rmse)
            algorithm_accepted = bool(np.isfinite(transform).all())
            diagnostics = {}
        else:
            result = json_safe(localizer.localize(initial, args=localizer_args))
            transform = np.asarray(result['transform'], dtype=float)
            fitness = float(result['fitness']) if result.get('fitness') is not None else float('nan')
            rmse = float(result['rmse']) if result.get('rmse') is not None else float('nan')
            algorithm_accepted = bool(result['accepted'])
            diagnostics = {'algorithm_rejection_reasons': result['rejection_reasons'],
                           'stages': result.get('stages', [])}
        finite = (transform.shape == (4, 4) and np.isfinite(transform).all() and
                  np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8) and
                  np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6) and
                  np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-6))
        error = np.linalg.inv(reference) @ transform if finite else np.eye(4)
        translation = float(np.linalg.norm(error[:3, 3]))
        rotation = registration.rotation_angle_deg(error)
        accepted = bool(algorithm_accepted and finite and np.isfinite([fitness, rmse]).all() and
                        fitness >= args.minimum_fitness and rmse <= args.maximum_rmse and
                        translation <= args.maximum_recovery_translation and rotation <= args.maximum_recovery_rotation)
        trials.append({'perturbation': label, 'method': method, 'accepted': accepted,
                       'fitness': fitness if math.isfinite(fitness) else None,
                       'rmse_m': rmse if math.isfinite(rmse) else None,
                       'recovery_translation_m': translation if finite else None,
                       'recovery_rotation_deg': rotation if finite else None,
                       'wall_seconds': time.monotonic() - started,
                       'shared_pyramid_setup_seconds': setup_seconds if not trials else 0.,
                       'initial_transform_row_major': initial.reshape(-1).tolist(),
                       'transform_row_major': transform.reshape(-1).tolist() if finite else None,
                       **diagnostics})
    return trials


def validation_status(report):
    if report.get('road_coverage') is not None and not report['road_coverage']['declared_coverage_passed']:
        return 'declared_road_coverage_failed'
    if not report['geometry_passed']:
        return 'geometry_failed'
    return ('development_static_geometry_passed' if report.get('validation_role') == 'development'
            else 'independent_static_geometry_passed')


def check_declared_validation_coverage(evidence, stations, report, accepted_labels=None):
    """Sampling labels are an additional inventory gate, never pose evidence."""
    network = evidence.get('road_network')
    if network is None:
        if any('coverage' in station or station.get('_road_network_binding') is not None for station in stations):
            raise ValueError('validation road assignments require a road network frozen in the build')
        return None
    for station in stations:
        declared_binding = station.get('_road_network_binding')
        if declared_binding is not None and (not isinstance(declared_binding, dict) or
                declared_binding.get('sha256') != evidence['road_network_binding']['sha256']):
            raise ValueError('validation station manifest declares a different road sampling plan')
    from road_network import audit_coverage
    audit = audit_coverage(network, stations, 'validation', accepted_labels=accepted_labels)
    report['road_network'] = evidence['road_network_binding']
    report['road_labels_used_for_localization'] = False
    report['road_coverage' if accepted_labels is not None else 'road_coverage_preflight'] = audit
    return audit


def evaluate_geometry(map_path, stations, args, reference_stations=None):
    """All hypotheses go through registration gates; every held-out station must pass."""
    validate_geometry_args(args)
    # Reverse fitness over the whole map is not a scan overlap fraction. Its
    # geometric residual and reciprocal checks still apply to matched points.
    args.coarse_max_correspondence = args.coarse_distance
    args.fine_max_correspondence = args.fine_distance
    args.minimum_information_ratio = 1e-6
    args.minimum_reverse_fitness = 0.0
    global_method = getattr(args, 'global_localization_method', 'fpfh')
    global_localizer = None
    if global_method == 'station-evidence':
        if not reference_stations:
            raise ValueError('station-evidence localization requires hash-bound original building poses and clouds')
        from global_localization import GlobalScanLocalizer
        # Evaluation perturbations, reference truth and build motion priors are
        # not inputs to the deployable global localization algorithm.
        localization_args = SimpleNamespace(**{name: getattr(args, name) for name in (
            'coarse_voxel', 'fine_voxel', 'coarse_max_correspondence', 'fine_max_correspondence',
            'minimum_fitness', 'maximum_rmse', 'minimum_observability_ratio',
            'maximum_reciprocal_translation', 'maximum_reciprocal_rotation',
            'minimum_information_ratio', 'minimum_reverse_fitness')})
        localization_args.global_height_yaw_candidates = getattr(args, 'global_height_yaw_candidates', 24)
        global_localizer = GlobalScanLocalizer(map_path, reference_stations, localization_args)
    cache = registration.CloudCache(args.coarse_voxel, args.fine_voxel, maximum_clouds=4)
    _, target, _, _ = cache.get(map_path)
    target_points = np.asarray(target.points)
    target_normals = np.asarray(target.normals)
    tree = cKDTree(target_points)
    rows = []
    method = getattr(args, 'recovery_method', 'single-scale')
    registration.o3d.utility.random.seed(0)
    for station in stations:
        label = f"{station.get('session', '')}/{station['station_id']}"
        row = {'station': label, 'accepted': False, 'rejection_reasons': [], 'recovery_trials': [],
               'baseline_single_scale_accepted': False, 'baseline_single_scale_trials': [],
               'recovery_method': method}
        try:
            # Build motion priors are intentionally unavailable to held-out
            # localization. Graph ambiguity resolution belongs to building;
            # this standalone match must pass on its own geometry.
            if global_localizer is None:
                metrics = registration.register_pair(cache, map_path, station['cloud'], args,
                                                     include_global=True, motion_prior=None)
            else:
                metrics = global_localizer.localize(station['cloud'])
            _, source, _, _ = cache.get(station['cloud'])
            plane, matched, nearest = point_to_plane(source, metrics['transform'], target_points,
                                                    target_normals, tree, args.fine_distance)
            overlap = float(np.mean(matched)) if len(matched) else 0.
            valid_plane = np.isfinite(plane)
            plane_p95 = percentile(plane[valid_plane], 95)
            reasons = list(metrics['rejection_reasons'])
            if not metrics.get('accepted', False) and not reasons:
                reasons.append('registration_rejected')
            if not valid_plane.all():
                reasons.append('invalid_target_normals')
            if overlap < args.minimum_overlap:
                reasons.append('heldout_overlap')
            if plane_p95 is None or plane_p95 > args.maximum_plane_p95:
                reasons.append('heldout_point_to_plane_p95')
            if not reasons:
                baseline = recovery_trials(source, target, metrics['transform'], args, method='single-scale')
                row['baseline_single_scale_trials'] = baseline
                row['baseline_single_scale_accepted'] = all(trial['accepted'] for trial in baseline)
                trials = (baseline if method == 'single-scale' else
                          recovery_trials(source, target, metrics['transform'], args, method=method))
                row['recovery_trials'] = trials
                if not all(trial['accepted'] for trial in trials):
                    reasons.append('local_gicp_recovery')
            row.update(accepted=not reasons, rejection_reasons=reasons,
                       hypothesis=metrics['hypothesis'], fine_fitness=metrics['fitness'],
                       registration_accepted=bool(metrics.get('accepted', False)),
                       candidate_diagnostics=metrics.get('candidate_diagnostics', []),
                       global_localization=metrics.get('global_localization', {}),
                       fine_rmse_m=metrics['rmse'], overlap_fraction=overlap,
                       point_to_plane_p50_m=percentile(plane[valid_plane], 50), point_to_plane_p95_m=plane_p95,
                       invalid_plane_normal_matches=int(np.count_nonzero(~valid_plane)),
                       nearest_neighbor_p95_m=percentile(nearest[matched], 95),
                       transform_row_major=metrics['transform'].reshape(-1).tolist(),
                       observability_ratio=metrics.get('observability_ratio'),
                       tile_x=int(np.floor(metrics['transform'][0, 3] / args.tile_size)),
                       tile_y=int(np.floor(metrics['transform'][1, 3] / args.tile_size)))
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            row['rejection_reasons'] = [str(error)]
        rows.append(row)
        print(f"{label}: accepted={row['accepted']} reasons={row['rejection_reasons']}", flush=True)
    accepted = [row for row in rows if row['accepted']]
    baseline_accepted = sum(row['baseline_single_scale_accepted'] for row in rows)
    return {'geometry_passed': bool(rows) and len(accepted) == len(rows),
            'stations': len(rows), 'accepted': len(accepted), 'station_results': rows,
            'capture_rate': len(accepted) / len(rows) if rows else 0.,
            'fine_rmse_p95_m': percentile([r['fine_rmse_m'] for r in accepted], 95),
            'point_to_plane_p95_m': percentile([r['point_to_plane_p95_m'] for r in accepted], 95),
            'method': f'independent static-scan global GICP geometry and six {method} local GICP recovery trials',
            'recovery_method': method,
            'global_localization_method': global_method,
            'baseline_single_scale_reference': 'same selected global estimate as the tested recovery method; not a comparison of global initializers',
            'baseline_single_scale_geometry_passed': bool(rows) and baseline_accepted == len(rows),
            'baseline_single_scale_accepted_stations': baseline_accepted,
            'baseline_single_scale_capture_rate': baseline_accepted / len(rows) if rows else 0.,
            'validation_role': getattr(args, 'validation_role', 'heldout'),
            'validation_role_is_operator_declaration': True,
            'scope_note': 'Source-content independence does not prove these scans were never used for method development. Recovery results apply only to the explicitly selected algorithm and perturbations.',
            'registration_initialization': ('global_geometry_only' if global_localizer is None else
                                            'full_yaw_geometry_with_frozen_station_observations'),
            'uses_build_motion_priors': False,
            'uses_independent_pose_truth': False,
            'thresholds': {name: getattr(args, name) for name in (
                'minimum_fitness', 'maximum_rmse', 'minimum_overlap', 'maximum_plane_p95',
                'minimum_observability_ratio', 'perturb_translation', 'perturb_yaw_deg',
                'maximum_recovery_translation', 'maximum_recovery_rotation')},
            'limitation': 'Static geometric consistency and algorithm-specific local GICP recovery only; no moving NDT localization, real-time throughput or absolute accuracy is certified.'}


def save_report(output, report):
    (output / 'validation_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    rows = report.get('station_results') or []
    if rows:
        fields = ['station', 'accepted', 'fine_fitness', 'fine_rmse_m', 'overlap_fraction',
                  'point_to_plane_p95_m', 'rejection_reasons']
        with (output / 'heldout_station_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: ';'.join(row[key]) if key == 'rejection_reasons' else row.get(key)
                                 for key in fields})
    title = '静态定位开发回归' if report.get('validation_role') == 'development' else '独立静态几何验收'
    (output / 'validation_report.md').write_text(
        f'# {title}\n\n'
        f'- 数据来源互斥验证：{report.get("independence_verified", False)}\n'
        f'- 静态几何检查通过：{report.get("geometry_passed", False)}\n'
        f'- 数据用途声明：{report.get("validation_role", "heldout")}\n'
        f'- 测试恢复方法：{report.get("recovery_method", "single-scale")}\n'
        f'- 测试全局定位方法：{report.get("global_localization_method", "fpfh")}\n'
        f'- 声明采样计划覆盖：{(report.get("road_coverage") or {}).get("declared_coverage_passed", "未配置")}\n'
        f'- 原单尺度方法检查通过：{report.get("baseline_single_scale_geometry_passed", False)}\n'
        f'- 结论：{report.get("status")}\n'
        '- 结果仅适用于所选恢复算法；来源互斥不证明数据从未用于调参。\n'
        '- 道路标签仅检查计划样本，不证明实际道路覆盖或通行方向正确。\n'
        '- 尚未验证移动 NDT 定位、绝对定位精度或自动驾驶发布条件。\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map_pcd', type=Path)
    parser.add_argument('heldout_station_clouds', type=Path)
    parser.add_argument('--build-report', type=Path,
                        help='required evidence binding the frozen map to all building captures')
    parser.add_argument('--output-dir', type=Path, required=True)
    geometry_arguments(parser)
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error('output directory already exists')
    output.mkdir(parents=True)
    report = {'schema_version': 5, 'status': 'failed', 'passed': False,
              'independence_verified': False, 'geometry_passed': False,
              'heldout_used_for_building': None, 'online_localization_verified': False,
              'release_approved': False, 'tested_map_kind': 'static_map',
              'map': str(args.map_pcd.resolve()), 'validation_role': args.validation_role,
              'recovery_method': args.recovery_method,
              'global_localization_method': args.global_localization_method,
              'validator_source_sha256': {str(path.relative_to(Path(__file__).resolve().parents[1])): digest(path)
                  for path in sorted([*Path(__file__).resolve().parent.glob('*.py'),
                      *(Path(__file__).resolve().parents[1] / 'hdmap_common').glob('*.py')])}}
    try:
        if not args.build_report:
            raise ValueError('--build-report is required to verify independence; the old unconditional heldout_used_for_building=false claim is no longer accepted')
        evidence = load_build_evidence(args.build_report, args.map_pcd)
        heldout_manifest_hash = digest(args.heldout_station_clouds)
        stations = load_stations(args.heldout_station_clouds, heldout_manifest_hash)
        independence = check_independence(evidence['stations'], stations, args.map_pcd)
        report['independence'] = independence
        if not independence['independence_verified']:
            report['heldout_used_for_building'] = bool(independence['overlaps'])
            if independence['overlaps']:
                raise ValueError('held-out data overlaps building inputs')
            raise ValueError('validation captures reuse recorded content; copies cannot fill different road sampling items')
        report.update(independence_verified=True, heldout_used_for_building=False,
                      build_report_sha256=evidence['build_report_sha256'], map_sha256=evidence['map_sha256'],
                      heldout_manifest_sha256=heldout_manifest_hash)
        preflight = check_declared_validation_coverage(evidence, stations, report)
        if preflight is not None and not preflight['declared_coverage_passed']:
            report['road_coverage'] = preflight
            raise ValueError('declared validation road/turn sampling is incomplete or inconsistent')
        references = None
        if args.global_localization_method == 'station-evidence':
            from localization_provenance import load_localization_references
            references, reference_audit = load_localization_references(evidence)
            report['localization_reference_evidence'] = reference_audit
        report.update(evaluate_geometry(args.map_pcd, stations, args, reference_stations=references)
                      if references is not None else evaluate_geometry(args.map_pcd, stations, args))
        check_declared_validation_coverage(evidence, stations, report,
            accepted_labels={row['station'] for row in report.get('station_results', []) if row['accepted']})
        final_evidence = load_build_evidence(args.build_report, args.map_pcd)
        if final_evidence['build_report_sha256'] != evidence['build_report_sha256']:
            raise ValueError('frozen build changed during validation')
        if references is not None:
            _, final_reference_audit = load_localization_references(final_evidence)
            if final_reference_audit != reference_audit:
                raise ValueError('frozen localization references changed during validation')
        load_stations(args.heldout_station_clouds, report['heldout_manifest_sha256'])
        report.update(passed=bool(report['geometry_passed'] and
                          (report.get('road_coverage') or {'declared_coverage_passed': True})['declared_coverage_passed']),
                      status=validation_status(report))
    except Exception as error:
        report['error'] = str(error)
        report['geometry_passed'] = False
        report['baseline_single_scale_geometry_passed'] = False
        report['passed'] = False
        print(f'Validation failed: {error}', file=sys.stderr)
    save_report(output, report)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
