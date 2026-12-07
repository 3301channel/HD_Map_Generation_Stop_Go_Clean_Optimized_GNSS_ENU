"""Completed-source receipt chain -> real joint solve -> validated ENU CSV.

This synthetic source explicitly has ray_consistency=False and no raw frames.
It exercises receipt authentication, optimizer integration and fail-closed
exports, without claiming raw-ray or fused-map validation.
"""
import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gnss_joint_evidence as evidence
import gnss_joint_constraints as constraints
import pose_graph_optimizer as optimizer
import refine_gnss_joint as refinement
from gnss_datum import datum_metadata, enu_to_lla
from gnss_georeference import fit_georeference, read_pose_csv
from validation_provenance import digest


LEVER = [-2.046, -.365, .03]
TOOLS = Path(__file__).resolve().parents[1]


def rigid(translation, angles):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, fields, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def make_completed_source(base):
    source = Path(base) / 'source'; source.mkdir()
    registration = source / 'registration'; registration.mkdir()
    imported = source / 'imported'; imported.mkdir()
    pose_path = registration / 'station_poses.csv'
    edge_path = registration / 'registration_edges.csv'
    manifest_path = imported / 'manifest.json'
    audit_path = registration / 'joint_candidates.json'
    report_path = registration / 'registration_report.json'
    anchors_path = source / 'anchors.json'
    map_path = source / 'static_map.pcd'
    reference_path = source / 'georeference_measured_lever.json'
    build_path = source / 'build_report.json'
    global_transform = rigid([32., -18., 4.], [.035, -.025, .71])
    origin = [30.4, 114.26, 27.3]
    poses, stations, pose_rows, anchors = {}, [], [], []
    pcd = ('VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
           'WIDTH 4\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 4\nDATA ascii\n'
           '0 0 0\n1 0 0\n0 1 0\n0 0 1\n')
    for index, angle in enumerate(np.linspace(0., 2. * np.pi, 10, endpoint=False)):
        key = ('run', f'S{index:04d}')
        truth = rigid([30. * np.cos(angle), 22. * np.sin(angle), 1.4 * np.sin(2. * angle)],
                      [.02 * np.cos(angle), .03 * np.sin(angle), angle])
        local = truth.copy()
        # Small, nonrigid baseline drift is still inside the old independent
        # georeference limits. It makes the new joint stage do actual work.
        local[:3, 3] += [.045 * np.sin(3. * angle), -.03 * np.cos(2. * angle), .015 * np.sin(angle)]
        cloud = imported / (key[1] + '.pcd'); cloud.write_text(pcd)
        physical = '/'.join(key)
        stations.append({'station_id': key[1], 'physical_station_id': physical,
                         'cloud': str(cloud), 'cloud_sha256': digest(cloud)})
        xyzrpy = [*local[:3, 3], *Rotation.from_matrix(local[:3, :3]).as_euler('xyz')]
        row = dict(node_id=index, session=key[0], station_id=key[1], physical_station_id=physical,
                   order_index=index, cloud=str(cloud))
        row.update(zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), map(float, xyzrpy)))
        pose_rows.append(row); poses[key] = local
        antenna_enu = (global_transform @ truth @ np.r_[LEVER, 1.])[:3]
        lla = enu_to_lla(antenna_enu, origin, 'WGS84')
        anchors.append(dict(session=key[0], station_id=key[1], eligible=True, reasons=[],
            datum='WGS84', datum_confirmed=True, height_reference='ellipsoidal',
            latitude_deg=float(lla[0]), longitude_deg=float(lla[1]), ellipsoid_height_m=float(lla[2]),
            horizontal_sigma_m=.05, vertical_sigma_m=.15))
    write_csv(pose_path, list(pose_rows[0]), pose_rows)
    # Bind measurements to the actual pose serialization, matching production.
    poses = read_pose_csv(pose_path)
    matrices = list(poses.values())
    save_json(manifest_path, {'stations': stations, 'station_order': [row['station_id'] for row in stations]})
    manifest_sha = {str(manifest_path): digest(manifest_path)}
    anchor_artifact = dict(schema_version=1, status='complete', datum_confirmed=True,
                           height_reference='ellipsoidal', stations=anchors, **datum_metadata('WGS84'))
    save_json(anchors_path, anchor_artifact)
    map_path.write_text(pcd)
    pairs = [(i, i + 1) for i in range(9)] + [(i, i + 2) for i in range(8)] + [(0, 9)]
    records, edge_rows, residual_rows = [], [], []
    for target, source_index in pairs:
        transform = np.linalg.inv(matrices[target]) @ matrices[source_index]
        information = np.diag([20., 20., 20., 4., 4., 4.])
        metrics = dict(transform=transform.tolist(), information=information.tolist(),
            accepted=True, rejection_reasons=[], hypothesis='synthetic_measured_pair',
            fitness=.9, rmse=.01, reverse_fitness=.88, reverse_rmse=.012,
            reciprocal_translation=.001, reciprocal_rotation_deg=.002,
            information_ratio=.1, descriptor_similarity=.8, observability_ratio=.1,
            weak_modes=[], ray_consistency={})
        records.append(dict(target=target, source=source_index, kind='synthetic', metrics=metrics))
        error = np.linalg.inv(transform) @ np.linalg.inv(matrices[target]) @ matrices[source_index]
        distance = float(np.linalg.norm(error[:3, 3]))
        rotation = float(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
        residual_rows.append(dict(target=target, source=source_index, translation_m=distance, rotation_deg=rotation))
        row = dict(target_node=target, source_node=source_index, kind='synthetic_joint_selected',
            fitness=.9, rmse_m=.01, reverse_fitness=.88, reverse_rmse_m=.012,
            reciprocal_translation_m=.001, reciprocal_rotation_deg=.002,
            information_eigenvalue_ratio=.1, descriptor_similarity=.8, observability_ratio=.1,
            uncertain=1, spanning_tree=0, hypothesis='synthetic_measured_pair', weak_modes_json='[]',
            ray_consistency_json='{}', post_translation_m=distance, post_rotation_deg=rotation)
        row.update({f't{r}{c}': float(transform[r, c]) for r in range(4) for c in range(4)})
        row.update({f'i{r}{c}': float(information[r, c]) for r in range(6) for c in range(6)})
        edge_rows.append(row)
    write_csv(edge_path, list(edge_rows[0]), edge_rows)
    parameters = dict(graph_selection='joint', initialization='overlap', output_dir=str(registration),
        session=[['run', str(manifest_path)]], _station_manifest_sha256=manifest_sha,
        require_cross_session_redundancy=True, maximum_post_translation=.30,
        maximum_post_rotation=1.50, robust_loss_scale=.35, level_prior_deg=0.,
        coarse_voxel=.4, fine_voxel=.15, cache_size=3, backend='cpu',
        validation_backend='cpu', visibility_source='auto', ray_consistency=False,
        stable_structure_constraints=False, motion_priors=None)
    save_json(audit_path, dict(schema_version=1, labels={str(i): '/'.join(key) for i, key in enumerate(poses)},
                               parameters=parameters, records=records))
    report = dict(optimizer_success=True, graph_selection='joint', initialization='overlap',
        nodes=len(poses), edges=len(edge_rows), edge_types=dict(Counter(row['kind'] for row in edge_rows)),
        station_manifest_sha256=manifest_sha, ray_consistency_enabled=False,
        stable_structure_constraints={'enabled': False, 'applied': False},
        joint_selection={'status': 'selected', 'candidate_audit': str(audit_path),
                         'candidate_audit_sha256': digest(audit_path)},
        thresholds={'maximum_post_translation_m': .30, 'maximum_post_rotation_deg': 1.50},
        optimizer_runs=[{'success': True, 'diagnostics': {'final_edge_residuals': {'edges': residual_rows}}}])
    save_json(report_path, report)
    build = dict(status='georeferenced_candidate_map_complete', output=str(source),
        gnss_used_for_registration=False, station_poses=str(pose_path), station_poses_sha256=digest(pose_path),
        registration_report=str(report_path), registration_report_sha256=digest(report_path),
        source_manifest_sha256=manifest_sha, files={'static_map': str(map_path)},
        files_sha256={'static_map': digest(map_path)}, gnss={'anchors': str(anchors_path), 'anchors_sha256': digest(anchors_path)},
        source_sha256={f'stop_go/{name}': digest(TOOLS / name)
                       for name in ('register_stations.py', 'pose_graph_optimizer.py')})
    save_json(build_path, build)
    reference = fit_georeference(poses, anchors, lever_arm_lidar_m=LEVER,
        lever_arm_confirmed=True, datum='WGS84', datum_confirmed=True, origin_lla=origin,
        lever_arm_source='synthetic_measured', held_out_keys=[('run', f'S{i:04d}') for i in (1, 4, 8)])
    if not reference['accepted']:
        raise AssertionError('synthetic completed source georeference failed: ' + str(reference['failures']))
    reference['bindings'] = {
        'station_poses': evidence.binding(pose_path), 'static_map': evidence.binding(map_path),
        'anchors': evidence.binding(anchors_path)}
    save_json(reference_path, reference)
    args = SimpleNamespace(source_build_report=build_path, reference_georeference=reference_path,
        output_dir=Path(base) / 'joint_registration', lever_arm=LEVER.copy(), gnss_weight=1.,
        gnss_weight_policy='fixed', gnss_maximum_weight_attempts=4,
        gnss_horizontal_sigma=.05, gnss_vertical_sigma=.15, preflight=False)
    return dict(args=args, build=build, reference=reference, poses=poses, edge_path=edge_path,
                source=source, report_path=report_path, audit_path=audit_path, build_path=build_path)


class GnssJointRefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='gnss-joint-test-')
        self.addCleanup(self.temp.cleanup)
        self.fixture = make_completed_source(Path(self.temp.name))
        self.args = self.fixture['args']

    def test_preflight_authenticates_completed_receipts_without_writing_or_solving(self):
        before = {str(path): digest(path) for path in self.fixture['source'].rglob('*') if path.is_file()}
        with patch.object(optimizer, 'optimize') as solve:
            report = refinement.preflight(self.args)
        solve.assert_not_called()
        self.assertEqual(report['status'], 'preflight_passed')
        self.assertEqual((report['stations'], report['fit_stations'], report['check_stations']), (10, 7, 3))
        self.assertEqual(report['measurement_provenance']['authenticated_edges'], 18)
        self.assertFalse(report['writes_performed'])
        self.assertFalse(self.args.output_dir.exists())
        for path, expected in before.items():
            self.assertEqual(digest(path), expected)

    def test_real_joint_solve_exports_enu_poses_and_identity_georeference(self):
        before = {str(path): digest(path) for path in self.fixture['source'].rglob('*') if path.is_file()}
        with patch.object(optimizer, 'optimize', wraps=optimizer.optimize) as solve, \
                contextlib.redirect_stdout(io.StringIO()):
            report = refinement.refine(self.args)
        self.assertEqual(solve.call_count, 1)
        supplied = solve.call_args.kwargs['gnss_constraints']
        self.assertEqual({row['node'] for row in supplied}, set(range(10)) - {1, 4, 8})
        self.assertNotIn('check_observations', solve.call_args.kwargs)
        output = self.args.output_dir
        local = read_pose_csv(output / 'station_poses_local.csv')
        enu = read_pose_csv(output / 'station_poses.csv')
        transform_file = json.loads((output / 'optimized_local_to_enu.json').read_text())
        transform = np.asarray(transform_file['T_enu_from_original_local_map'])
        first = next(iter(local))
        np.testing.assert_allclose(local[first], self.fixture['poses'][first], atol=1e-12, rtol=0.)
        for key in local:
            np.testing.assert_allclose(enu[key], transform @ local[key], atol=1e-10, rtol=0.)
        self.assertGreater(np.linalg.norm(enu[first][:3, 3] - local[first][:3, 3]), 10.)
        self.assertGreater(np.ptp(np.asarray(list(enu.values()))[:, 2, 3]), 1.)
        movement = [np.linalg.norm(local[key][:3, 3] - self.fixture['poses'][key][:3, 3]) for key in local]
        self.assertGreater(max(movement), 1e-4)
        geo = json.loads((output / 'georeference_unbound.json').read_text())
        self.assertTrue(geo['accepted'])
        self.assertTrue(geo['map_geometry_changed'])
        self.assertTrue(geo['static_map_binding_pending_fusion'])
        self.assertFalse(geo['transform_refitted_for_evaluation'])
        np.testing.assert_array_equal(geo['T_enu_from_map'], np.eye(4))
        np.testing.assert_array_equal(geo['T_map_from_enu'], np.eye(4))
        self.assertEqual(geo['check_station_keys'], self.fixture['reference']['check_station_keys'])
        self.assertEqual(geo['origin_lla'], self.fixture['reference']['origin_lla'])
        self.assertEqual(geo['bindings']['station_poses']['sha256'], digest(output / 'station_poses.csv'))
        self.assertEqual(report['gnss_joint']['exported_frame'], 'ENU')
        self.assertFalse(report['gnss_joint']['measurements_pruned'])
        self.assertFalse(report['ray_consistency_enabled'])
        self.assertIsNone(report['final_ray_model'])
        self.assertFalse((output / 'candidate_station_poses_ENU.csv').exists())
        # Geometry measurements remain unchanged; only final edge residual
        # metadata may differ after optimization and the ENU frame conversion.
        with self.fixture['edge_path'].open(newline='') as stream:
            old_rows = list(csv.DictReader(stream))
        with (output / 'registration_edges.csv').open(newline='') as stream:
            new_rows = list(csv.DictReader(stream))
        for old, new in zip(old_rows, new_rows):
            for key in set(old) - {'post_translation_m', 'post_rotation_deg'}:
                self.assertEqual(new[key], old[key])
        for path, expected in before.items():
            self.assertEqual(digest(path), expected)

    def test_edge_information_tamper_is_rejected_against_original_candidate_audit(self):
        evidence.load_source(self.args.source_build_report, self.args.reference_georeference)
        with self.fixture['edge_path'].open(newline='') as stream:
            reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
        rows[0]['i33'] = str(float(rows[0]['i33']) * 1.01)
        write_csv(self.fixture['edge_path'], fields, rows)
        with self.assertRaisesRegex(ValueError, 'unchanged original measured candidate'):
            refinement.preflight(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_candidate_audit_tamper_is_rejected_by_receipt_hash(self):
        with self.fixture['audit_path'].open('a') as stream:
            stream.write(' ')
        with self.assertRaises(ValueError):
            refinement.preflight(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_small_measured_rotation_roundoff_preserves_both_original_residual_conventions(self):
        # A measured rotation may legally retain slight nonorthogonality.
        # The old optimizer's transpose-based receipt and the registration
        # CSV's full-inverse post residual then differ. Authenticate each
        # against its own original convention, without repairing evidence.
        with self.fixture['edge_path'].open(newline='') as stream:
            reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
        audit = json.loads(self.fixture['audit_path'].read_text())
        report = json.loads(self.fixture['report_path'].read_text())
        poses = list(self.fixture['poses'].values())
        record = audit['records'][0]
        target, source = poses[record['target']], poses[record['source']]
        predicted = np.linalg.inv(target) @ source
        measurement = predicted.copy()
        measurement[:3, :3] = predicted[:3, :3] @ np.diag([1. + 4e-6, 1., 1.])
        measurement[:3, 3] += predicted[:3, :3] @ [.15, 0., 0.]
        orthogonality_error = np.max(np.abs(measurement[:3, :3].T @ measurement[:3, :3] - np.eye(3)))
        self.assertGreater(orthogonality_error, 1e-7)
        self.assertLess(orthogonality_error, 1e-5)
        optimizer._check_transform(measurement, 'synthetic accepted measured rotation roundoff')
        # Independently reproduce the source optimizer's diagnostic algebra;
        # do not call the new authentication helper to produce its oracle.
        measured_rt, target_rt = measurement[:3, :3].T, target[:3, :3].T
        translation_error = measured_rt @ (target_rt @ (source[:3, 3] - target[:3, 3]) - measurement[:3, 3])
        rotation_error = measured_rt @ target_rt @ source[:3, :3]
        optimizer_distance = float(np.linalg.norm(translation_error))
        optimizer_angle = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rotation_error).as_rotvec())))
        post_error = np.linalg.inv(measurement) @ np.linalg.inv(target) @ source
        csv_distance = float(np.linalg.norm(post_error[:3, 3]))
        csv_angle = float(np.degrees(Rotation.from_matrix(post_error[:3, :3]).magnitude()))
        self.assertFalse(np.allclose([optimizer_distance, optimizer_angle], [csv_distance, csv_angle],
                                    atol=1e-7, rtol=1e-7))
        rows[0].update({f't{r}{c}': float(measurement[r, c]) for r in range(4) for c in range(4)})
        rows[0].update(post_translation_m=csv_distance, post_rotation_deg=csv_angle)
        record['metrics']['transform'] = measurement.tolist()
        receipt = report['optimizer_runs'][-1]['diagnostics']['final_edge_residuals']['edges'][0]
        receipt.update(translation_m=optimizer_distance, rotation_deg=optimizer_angle)
        write_csv(self.fixture['edge_path'], fields, rows)
        save_json(self.fixture['audit_path'], audit)
        report['joint_selection']['candidate_audit_sha256'] = digest(self.fixture['audit_path'])
        save_json(self.fixture['report_path'], report)
        build = json.loads(self.fixture['build_path'].read_text())
        build['registration_report_sha256'] = digest(self.fixture['report_path'])
        save_json(self.fixture['build_path'], build)
        before = digest(self.fixture['edge_path'])
        accepted = refinement.preflight(self.args)
        self.assertEqual(accepted['status'], 'preflight_passed')
        self.assertEqual(accepted['measurement_provenance']['authenticated_edges'], 18)
        self.assertEqual(digest(self.fixture['edge_path']), before)
        self.assertFalse(self.args.output_dir.exists())
        # Reusing the optimizer's number for CSV post metrics is still wrong;
        # the precision accommodation must not relax or replace the CSV gate.
        rows[0]['post_translation_m'] = optimizer_distance
        write_csv(self.fixture['edge_path'], fields, rows)
        with self.assertRaisesRegex(ValueError, 'CSV post residual'):
            refinement.preflight(self.args)

    def test_symmetric_candidates_with_same_old_residual_receipt_cannot_prove_selected_edge(self):
        # The old build did not hash registration_edges.csv. Two different
        # candidates can have the same final residual NORM, so membership in
        # the candidate audit alone cannot authenticate which was selected.
        with self.fixture['edge_path'].open(newline='') as stream:
            reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
        audit = json.loads(self.fixture['audit_path'].read_text())
        report = json.loads(self.fixture['report_path'].read_text())
        poses = list(self.fixture['poses'].values())
        record = audit['records'][0]
        predicted = np.linalg.inv(poses[record['target']]) @ poses[record['source']]
        shift = np.eye(4); shift[0, 3] = .12
        chosen = predicted @ shift
        competitor = predicted @ np.linalg.inv(shift)
        row = rows[0]
        row.update({f't{r}{c}': float(chosen[r, c]) for r in range(4) for c in range(4)})
        error = np.linalg.inv(chosen) @ predicted
        distance = float(np.linalg.norm(error[:3, 3]))
        angle = float(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
        row['post_translation_m'], row['post_rotation_deg'] = distance, angle
        record['metrics']['transform'] = chosen.tolist()
        other = copy.deepcopy(record); other['metrics']['transform'] = competitor.tolist()
        audit['records'].append(other)
        old_receipt = report['optimizer_runs'][-1]['diagnostics']['final_edge_residuals']['edges'][0]
        old_receipt.update(translation_m=distance, rotation_deg=angle)
        write_csv(self.fixture['edge_path'], fields, rows)
        save_json(self.fixture['audit_path'], audit)
        report['joint_selection']['candidate_audit_sha256'] = digest(self.fixture['audit_path'])
        save_json(self.fixture['report_path'], report)
        build = json.loads(self.fixture['build_path'].read_text())
        build['registration_report_sha256'] = digest(self.fixture['report_path'])
        save_json(self.fixture['build_path'], build)
        with self.assertRaisesRegex(ValueError, 'receipt|ambiguous|selection'):
            refinement.preflight(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_original_geometry_gate_fails_closed_before_official_pose_export(self):
        original = optimizer.optimize
        def corrupted_placement(*args, **kwargs):
            values, result = original(*args, **kwargs)
            self.assertTrue(result.success, result.message)
            values[3] = values[3].copy()
            values[3][:3, 3] += [2., 0., 0.]
            return values, result
        with patch.object(optimizer, 'optimize', side_effect=corrupted_placement), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'violates original edge'):
                refinement.refine(self.args)
        self.assertFalse((self.args.output_dir / 'station_poses.csv').exists())
        self.assertFalse((self.args.output_dir / 'registration_report.json').exists())
        self.assertFalse((self.args.output_dir / 'georeference_unbound.json').exists())
        self.assertTrue((self.args.output_dir / 'optimizer_diagnostics.json').exists())
        receipt = json.loads((self.args.output_dir / 'gnss_joint_weight_selection.json').read_text())
        self.assertFalse(receipt['selected'])
        self.assertEqual(len(receipt['attempts']), 1)
        self.assertGreater(receipt['attempts'][0]['edge_audit']['violation_count'], 1)
        self.assertEqual(receipt['attempts'][0]['edge_audit']['count'], 18)

    def test_geometry_retry_uses_fixed_training_inputs_and_evaluates_checks_once(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        original = optimizer.optimize
        supplied = []

        def first_attempt_breaks_geometry(initial, edges, args, **kwargs):
            supplied.append(copy.deepcopy((initial, edges, args, kwargs)))
            poses, result = original(initial, edges, args, **kwargs)
            self.assertTrue(result.success, result.message)
            if len(supplied) == 1:
                poses[3] = poses[3].copy()
                poses[3][:3, 3] += [2., 0., 0.]
            return poses, result

        with patch.object(optimizer, 'optimize', side_effect=first_attempt_breaks_geometry) as solve, \
                patch.object(constraints, 'evaluate_joint_solution', wraps=constraints.evaluate_joint_solution) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            report = refinement.refine(self.args)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual([call[3]['gnss_weight'] for call in supplied], [1., .5])
        np.testing.assert_array_equal(supplied[0][0], supplied[1][0])
        for first, second in zip(supplied[0][1], supplied[1][1]):
            np.testing.assert_array_equal(first.transform, second.transform)
            np.testing.assert_array_equal(first.information, second.information)
        for key in ('gnss_constraints', 'initial_enu_from_map', 'gnss_lever_arm_lidar_m', 'surface_constraints'):
            self.assertEqual(supplied[0][3][key], supplied[1][3][key])
        self.assertEqual({factor['node'] for factor in supplied[0][3]['gnss_constraints']},
                         set(range(10)) - {1, 4, 8})
        self.assertEqual(report['gnss_joint']['gnss_weight'], .5)
        self.assertEqual(report['gnss_joint']['requested_gnss_weight'], 1.)
        receipt_path = self.args.output_dir / 'gnss_joint_weight_selection.json'
        self.assertEqual(report['gnss_joint']['weight_selection']['sha256'], digest(receipt_path))
        receipt = json.loads(receipt_path.read_text())
        self.assertEqual(receipt['schedule'], [1., .5, .25, .125])
        self.assertEqual(receipt['selected_attempt'], 2)
        self.assertEqual(receipt['selected_gnss_weight'], .5)
        self.assertEqual([row['status'] for row in receipt['attempts']], ['geometry_rejected', 'selected'])
        self.assertFalse(receipt['check_observations_used_for_weight_selection'])
        self.assertFalse(receipt['surface_holdouts_used_for_weight_selection'])
        self.assertFalse(receipt['raw_ray_validation_used_for_weight_selection'])
        self.assertTrue((self.args.output_dir / 'optimizer_diagnostics_attempt_01.json').exists())
        self.assertTrue((self.args.output_dir / 'optimizer_diagnostics_attempt_02.json').exists())
        self.assertFalse((self.args.output_dir / 'optimizer_diagnostics_attempt_03.json').exists())
        final = json.loads((self.args.output_dir / 'optimizer_diagnostics.json').read_text())
        second = json.loads((self.args.output_dir / 'optimizer_diagnostics_attempt_02.json').read_text())
        self.assertEqual(final, second)
        self.assertTrue((self.args.output_dir / 'station_poses.csv').exists())

    def test_all_backoff_attempts_fail_without_evaluating_checks_or_exporting_poses(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        original = optimizer.optimize

        def every_attempt_breaks_geometry(*args, **kwargs):
            poses, result = original(*args, **kwargs)
            poses[3] = poses[3].copy()
            poses[3][:3, 3] += [2., 0., 0.]
            return poses, result

        with patch.object(optimizer, 'optimize', side_effect=every_attempt_breaks_geometry) as solve, \
                patch.object(constraints, 'evaluate_joint_solution') as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                refinement.refine(self.args)
        self.assertEqual(solve.call_count, 4)
        evaluate.assert_not_called()
        receipt = json.loads((self.args.output_dir / 'gnss_joint_weight_selection.json').read_text())
        self.assertFalse(receipt['selected'])
        self.assertIsNone(receipt['selected_gnss_weight'])
        self.assertEqual([row['gnss_weight'] for row in receipt['attempts']], [1., .5, .25, .125])
        self.assertTrue(all(row['edge_audit']['violation_count'] > 0 for row in receipt['attempts']))
        self.assertFalse((self.args.output_dir / 'station_poses.csv').exists())
        self.assertFalse((self.args.output_dir / 'registration_report.json').exists())
        self.assertFalse((self.args.output_dir / 'gnss_joint_evaluation.json').exists())

    def test_final_check_failure_cannot_trigger_another_weight_attempt(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        original_evaluate = constraints.evaluate_joint_solution

        def reject_final_checks(*args, **kwargs):
            evaluated = original_evaluate(*args, **kwargs)
            evaluated['accepted'] = False
            evaluated['failures'] = ['synthetic held-out validation rejection']
            return evaluated

        with patch.object(optimizer, 'optimize', wraps=optimizer.optimize) as solve, \
                patch.object(constraints, 'evaluate_joint_solution', side_effect=reject_final_checks) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'final GNSS fit/check thresholds failed'):
                refinement.refine(self.args)
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(evaluate.call_count, 1)
        receipt = json.loads((self.args.output_dir / 'gnss_joint_weight_selection.json').read_text())
        self.assertTrue(receipt['selected'])
        self.assertEqual(receipt['selected_gnss_weight'], 1.)
        self.assertEqual(len(receipt['attempts']), 1)
        self.assertFalse((self.args.output_dir / 'station_poses.csv').exists())
        self.assertFalse((self.args.output_dir / 'registration_report.json').exists())


if __name__ == '__main__':
    unittest.main()
