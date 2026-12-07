import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_gnss_joint_map as joint

common = joint.common


class GNSSJointBuildTests(unittest.TestCase):
    """Exercise frozen evidence and orchestration, never mock numerical accuracy."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / 'completed'
        self.old.mkdir()
        self.regdir, self.mapdir = self.old / 'registration', self.old / 'maps'
        self.regdir.mkdir(); self.mapdir.mkdir()
        self.output = self.root / 'new_enu_build'
        self.marker = self.root / 'current_implementation.py'
        self.marker.write_text('joint optimizer and entry version one\n')
        self.patch_sources = patch.object(joint, 'source_bindings', side_effect=lambda: common.bindings([self.marker]))
        self.patch_compatibility = patch.object(joint, 'source_compatibility', return_value={
            'original_source_sha256': {}, 'changed_existing_sources': {},
            'old_cache_compatibility_policies_modified': False})
        self.patch_sources.start(); self.patch_compatibility.start()
        self.addCleanup(self.patch_sources.stop); self.addCleanup(self.patch_compatibility.stop)
        self.rows = []
        self.clouds = []
        for index in range(9):
            cloud = self.old / f'cloud_{index:04d}.pcd'
            cloud.write_text(f'original sensor cloud {index}\n'); self.clouds.append(cloud)
            self.rows.append(dict(node_id=str(index), session='run', station_id=f'S{index:04d}',
                physical_station_id=f'capture-{index}', order_index=str(index),
                x=str(index * 5), y=str((index % 3) * 4), z='1', roll='0', pitch='0', yaw='0', cloud=str(cloud)))
        self.poses = self.regdir / 'station_poses.csv'
        self.write_poses(self.poses, self.rows)
        self.edges = self.regdir / 'registration_edges.csv'
        self.edges.write_text('target_node,source_node,measurement\n0,1,original-measurement\n')
        self.audit = self.regdir / 'joint_candidates.json'
        common.write_json(self.audit, {'records': 'deep authentication belongs to refiner, not this mocked process'})
        self.manifest = self.old / 'station_clouds.json'
        common.write_json(self.manifest, {'session': 'run', 'stations': self.rows})
        self.capture = self.old / 'capture_manifest.json'
        common.write_json(self.capture, {'bags': self.rows})
        self.imported = self.old / 'import_report.json'
        common.write_json(self.imported, dict(status='complete', bags=self.rows,
            sessions=[{'session': 'run', 'stations': 9, 'manifest': str(self.manifest)}],
            capture_manifest=common.bind(self.capture)))
        self.anchors = self.old / 'anchors.json'
        common.write_json(self.anchors, {'datum': 'CGCS2000', 'datum_confirmed': True, 'stations': self.rows,
                                        'lever_arm_lidar_m': [-2.1, -.32, -.2]})
        self.config = self.old / 'gnss_config.json'
        common.write_json(self.config, {'lever_arm_lidar_m': [-2.1, -.32, -.2]})
        self.regreport = self.regdir / 'registration_report.json'
        common.write_json(self.regreport, dict(optimizer_success=True, nodes=9, edges=1,
            station_manifest_sha256=common.bindings([self.manifest]),
            thresholds={'maximum_post_translation_m': .3, 'maximum_post_rotation_deg': 1.5},
            joint_selection={'candidate_audit': str(self.audit), 'candidate_audit_sha256': common.build.digest(self.audit)}))
        self.mapfiles = {}
        for name in ('archive_map', 'static_map', 'ndt_map'):
            path = self.mapdir / (name + '.pcd'); path.write_text('original local ' + name + '\n')
            self.mapfiles[name] = str(path)
        self.mapreport = self.mapdir / 'map_report.json'
        common.write_json(self.mapreport, dict(status='complete', quality_passed=True, station_nodes=9,
            station_poses=str(self.poses), station_poses_sha256=common.build.digest(self.poses), files=self.mapfiles))
        self.source = dict(status='georeferenced_candidate_map_complete', stage='complete', output=str(self.old),
            parameters={'graph_selection': 'joint', 'auto_capture_segments': True, 'backend': 'gpu'},
            gnss_used_for_registration=False, gnss_used_for_candidate_screening=True,
            import_report=str(self.imported), import_report_sha256=common.build.digest(self.imported),
            registration_report=str(self.regreport), registration_report_sha256=common.build.digest(self.regreport),
            station_poses=str(self.poses), station_poses_sha256=common.build.digest(self.poses),
            map_report=str(self.mapreport), map_report_sha256=common.build.digest(self.mapreport),
            source_manifest_sha256=common.bindings([self.manifest]), files=self.mapfiles,
            files_sha256={name: common.build.digest(path) for name, path in self.mapfiles.items()},
            gnss={'anchors': str(self.anchors), 'anchors_sha256': common.build.digest(self.anchors),
                  'config': str(self.config), 'config_sha256': common.build.digest(self.config)},
            # The supplied recalibrated reference is authoritative, not this old
            # build's geographic artifact, which may still contain an old lever.
            georeference={'path': '/old/georeference_with_old_lever.json', 'sha256': '0' * 64},
            georeference_acceptance_policy={'lever_arm': [-2.1, -.32, -.2]},
            commands=[['python', 'register_stations.py', '--output-dir', str(self.regdir / 'failed_attempt')],
                      ['python', 'register_stations.py', '--output-dir', str(self.regdir), '--level-prior-deg', '0'],
                      ['python', 'fuse_station_map.py', str(self.poses), '--minimum-sessions', '2',
                       '--maximum-static-spread', '0.037', '--support-radius', '0.119',
                       '--output-dir', str(self.mapdir)]])
        self.source_path = self.old / 'build_report.json'; common.write_json(self.source_path, self.source)
        labels = [common.label(row) for row in self.rows]
        stats = dict(horizontal_rmse_m=.02, horizontal_max_m=.04, vertical_rmse_m=.03, vertical_max_m=.08)
        self.reference = dict(schema_version=1, accepted=True, status='accepted', mode='rigid3d', scale=1.,
            map_frame='map', geographic_frame='enu', map_geometry_changed=False,
            datum='CGCS2000', datum_confirmed=True, ellipsoid='CGCS2000',
            ellipsoid_parameters={'semi_major_axis_m': 6378137., 'inverse_flattening': 298.257222101},
            datum_reference_epoch=2000., datum_conversion_applied=False, height_reference='ellipsoidal',
            origin_lla=[30., 114., 16.], lever_arm_lidar_m=[-2.046, -.365, .03], lever_arm_confirmed=True,
            minimum_fit_stations=6, minimum_check_stations=3, maximum_fit_outlier_fraction=.2,
            fit_station_keys=labels[:6], check_station_keys=labels[6:], check_outlier_removal=False,
            fit_statistics=stats, check_statistics=stats, failures=[],
            limits=dict(minimum_baseline_m=10., minimum_second_spread_m=.5,
                ransac_horizontal_gate_m=1., ransac_vertical_gate_m=1.5,
                maximum_horizontal_rmse_m=.3, maximum_horizontal_error_m=.5,
                maximum_vertical_rmse_m=.3, maximum_vertical_error_m=.75),
            bindings={'station_poses': common.bind(self.poses), 'anchors': common.bind(self.anchors),
                      'static_map': common.bind(self.mapfiles['static_map'])})
        self.reference_path = self.root / 'measured_reference.json'
        common.write_json(self.reference_path, self.reference)
        self.args = SimpleNamespace(source_build_report=self.source_path, reference_georeference=self.reference_path,
            output_dir=self.output, lever_arm=[-2.046, -.365, .03], gnss_weight=1.,
            gnss_weight_policy='fixed', gnss_maximum_weight_attempts=4,
            gnss_horizontal_sigma=.05, gnss_vertical_sigma=.15, preflight=False, resume=False)
        self.source_before = common.bindings([p for p in self.old.rglob('*') if p.is_file()])
        self.calls = []; self.fail_once = None; self.bad_fusion = False; self.bad_geo = None
        self.selected_weight_attempt = 1; self.bad_weight_receipt = None; self.reported_actual_weight = None
        self.tamper_weight_receipt = False

    def write_poses(self, path, rows):
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def prepare(self):
        self.inputs = joint.source_inputs(self.args)
        self.state, self.report = joint.prepare_state(self.args, self.inputs)
        self.runner = joint.JointBuildRunner(self.output, self.state, self.report, execute=self.execute)
        self.runner.save()

    def pipeline(self):
        with contextlib.redirect_stdout(io.StringIO()):
            joint.execute_pipeline(self.args, self.inputs, self.state, self.report, self.runner)

    def execute(self, command, log):
        script, arguments = Path(command[3]).name, command[4:]
        self.calls.append(script); log.write_text('controlled process fixture\n')
        target = Path(arguments[arguments.index('--output-dir') + 1])
        target.mkdir()
        if self.fail_once == script:
            self.fail_once = None
            return 1
        if script == 'refine_gnss_joint.py':
            self.assertEqual(arguments[arguments.index('--source-build-report') + 1], str(self.source_path))
            self.assertEqual(arguments[arguments.index('--reference-georeference') + 1], str(self.reference_path))
            self.assertEqual(arguments[arguments.index('--gnss-weight-policy') + 1], self.args.gnss_weight_policy)
            self.assertEqual(arguments[arguments.index('--gnss-maximum-weight-attempts') + 1],
                             str(self.args.gnss_maximum_weight_attempts))
            rows = copy.deepcopy(self.rows)
            for row in rows:
                row['x'] = str(float(row['x']) + 100.)
            self.write_poses(target / 'station_poses.csv', rows)
            self.write_poses(target / 'station_poses_local.csv', self.rows)
            common.write_json(target / 'optimized_local_to_enu.json', {'audit': 'fixed local root; export moved into ENU'})
            provenance = dict(method='authenticated_candidate_audit', authenticated_edges=1,
                              original_array_dtype_bytes_certified=False)
            context_sha = common.build.digest(self.reference_path)
            common.write_json(target / 'gnss_joint_context.json', {'optimization_inputs_sha256': context_sha})
            schedule = joint.requested_weight_schedule(self.args)
            attempts = []
            for index in range(1, self.selected_weight_attempt + 1):
                selected = index == self.selected_weight_attempt
                edge = dict(target=0, source=1, translation_m=.05 if selected else .31, rotation_deg=.02)
                attempts.append(dict(attempt=index, gnss_weight=schedule[index - 1],
                    status='selected' if selected else 'geometry_rejected', numerically_converged=True,
                    function_evaluations=5, optimizer_status=1, optimizer_message='fixture converged',
                    failure_reasons=[] if selected else ['original_edge_gate_failed'],
                    edge_audit=dict(edges=[edge], violations=[] if selected else [edge], passed=selected,
                        thresholds={'maximum_post_translation_m': .3, 'maximum_post_rotation_deg': 1.5},
                        max_translation_m=edge['translation_m'], max_rotation_deg=edge['rotation_deg'],
                        count=1, violation_count=0 if selected else 1)))
            selection = dict(requested_gnss_weight=self.args.gnss_weight, schedule=schedule,
                policy=self.args.gnss_weight_policy, maximum_weight_attempts=self.args.gnss_maximum_weight_attempts,
                attempts=attempts, selected_gnss_weight=schedule[self.selected_weight_attempt - 1],
                selected_attempt=self.selected_weight_attempt, selected=True,
                selection_rule='first original-edge-admissible solution in the frozen schedule',
                check_observations_used_for_weight_selection=False, surface_holdouts_used_for_weight_selection=False,
                raw_ray_validation_used_for_weight_selection=False, optimization_inputs_sha256=context_sha,
                node_labels={str(int(row['node_id'])): common.label(row) for row in self.rows},
                new_pair_measurements=0, measurements_pruned=False)
            if self.bad_weight_receipt:
                self.bad_weight_receipt(selection)
            selection_path = target / 'gnss_joint_weight_selection.json'
            common.write_json(selection_path, selection)
            selection_binding = common.bind(selection_path)
            if self.tamper_weight_receipt:
                selection_path.write_text(selection_path.read_text() + ' ')
            actual = (schedule[self.selected_weight_attempt - 1] if self.reported_actual_weight is None
                      else self.reported_actual_weight)
            common.write_json(target / 'registration_report.json', dict(optimizer_success=True, nodes=9,
                station_manifest_sha256=self.source['source_manifest_sha256'],
                gnss_joint=dict(new_pair_measurements=0, measurement_provenance=provenance,
                               gnss_weight=actual, requested_gnss_weight=self.args.gnss_weight,
                               weight_selection=selection_binding,
                               input_bindings=common.bindings(self.clouds))))
            geo = copy.deepcopy(self.reference)
            identity = [[float(r == c) for c in range(4)] for r in range(4)]
            geo.update(T_enu_from_map=identity, T_map_from_enu=copy.deepcopy(identity),
                map_geometry_changed=True, transform_refitted_for_evaluation=False,
                static_map_binding_pending_fusion=True,
                bindings={'anchors': common.bind(self.anchors), 'station_poses': common.bind(target / 'station_poses.csv')})
            if self.bad_geo:
                self.bad_geo(geo)
            common.write_json(target / 'georeference_unbound.json', geo)
        elif script == 'fuse_station_map.py':
            self.assertEqual(arguments[arguments.index('--minimum-sessions') + 1], '2')
            self.assertEqual(arguments[arguments.index('--maximum-static-spread') + 1], '0.037')
            self.assertEqual(arguments[arguments.index('--support-radius') + 1], '0.119')
            consumed = Path(arguments[0])
            self.assertNotEqual(consumed, self.poses)
            self.assertEqual(float(joint.pose_rows(consumed)[0]['x']), 100.)
            files = {}
            for name in ('archive_map', 'static_map', 'ndt_map'):
                path = target / (name + '.pcd'); path.write_text('new ENU ' + name + '\n'); files[name] = str(path)
            common.write_json(target / 'map_report.json', dict(status='complete', quality_passed=True, station_nodes=9,
                station_poses=str(consumed), station_poses_sha256='bad' if self.bad_fusion else common.build.digest(consumed),
                coordinate_frame='local map frame anchored at the first input station', files=files))
        else:
            self.fail('unexpected process (including accidental post-hoc georeference fit): ' + script)
        return 0

    def test_completed_map_exports_enu_and_binds_fixed_georeference(self):
        self.prepare(); self.pipeline()
        self.assertEqual(self.calls, ['refine_gnss_joint.py', 'fuse_station_map.py'])
        self.assertEqual(self.report['status'], 'georeferenced_candidate_map_complete')
        self.assertEqual(self.report['stage'], 'complete')
        self.assertTrue(self.report['gnss_used_for_registration'])
        self.assertFalse(self.report['release_approved'])
        self.assertEqual(self.report['gnss_joint']['requested_gnss_weight'], 1.)
        self.assertEqual(self.report['gnss_joint']['gnss_weight'], 1.)
        self.assertEqual(self.report['gnss_joint']['gnss_weight_policy'], 'fixed')
        selection = joint.read(self.report['gnss_joint']['weight_selection']['path'])
        self.assertEqual(selection['schedule'], [1.])
        self.assertEqual(self.report['coordinate_frame']['axes'], {'x': 'east', 'y': 'north', 'z': 'up'})
        self.assertEqual(self.report['coordinate_frame']['datum'], 'CGCS2000')
        geo = joint.read(self.report['georeference']['path'])
        self.assertFalse(geo['static_map_binding_pending_fusion'])
        self.assertFalse(geo['joint_build_binding']['rigid_transform_refitted'])
        self.assertEqual(geo['map_frame'], 'map')
        self.assertEqual(geo['limits'], self.reference['limits'])
        self.assertEqual(geo['check_station_keys'], self.reference['check_station_keys'])
        self.assertEqual(geo['bindings']['station_poses'], common.bind(self.report['station_poses']))
        self.assertEqual(geo['bindings']['static_map'], common.bind(self.report['files']['static_map']))
        coordinate = joint.read(self.report['map_coordinate_info']['path'])
        self.assertEqual(coordinate['datum'], 'CGCS2000')
        self.assertEqual(coordinate['origin_lla'], self.reference['origin_lla'])
        self.assertEqual(coordinate['map_artifact'], common.bind(self.report['files']['static_map']))
        self.assertFalse(coordinate['autoware_projector_configuration'])
        self.assertNotIn('map_coordinate_info', self.report['files'])
        maps = joint.read(self.report['map_report'])
        original = joint.read(maps['coordinate_frame_annotation']['original_fusion_report']['path'])
        self.assertEqual(original['coordinate_frame'], 'local map frame anchored at the first input station')
        self.assertEqual(maps['coordinate_frame']['type'], 'ENU')
        checksums = Path(self.report['map_report']).with_name('checksums.sha256').read_text()
        self.assertIn(common.build.digest(self.report['map_report']) + '  map_report.json', checksums)
        common.verify_bindings(self.source_before)
        self.assertFalse((self.output / 'incremental_state.json').exists())
        self.assertFalse((self.output / 'graph_recovery_state.json').exists())

    def test_preflight_is_read_only_and_calls_deep_measurement_verification(self):
        before = {str(path) for path in self.root.rglob('*')}
        cli = ['--source-build-report', str(self.source_path), '--reference-georeference', str(self.reference_path),
               '--output-dir', str(self.output), '--lever-arm', '-2.046', '-.365', '.03',
               '--gnss-weight-policy', 'geometry-backoff', '--gnss-maximum-weight-attempts', '3', '--preflight']
        with patch.object(joint, 'refinement_preflight', return_value={'measurements_authenticated': True}) as deep:
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(joint.main(cli), 0)
        deep.assert_called_once()
        self.assertEqual(deep.call_args.args[0].gnss_weight_policy, 'geometry-backoff')
        self.assertEqual(deep.call_args.args[0].gnss_maximum_weight_attempts, 3)
        result = json.loads(stream.getvalue())
        self.assertEqual(result['check_stations'], 3)
        self.assertFalse(result['output_created'])
        self.assertEqual(result['gnss_weight_schedule'], [1., .5, .25])
        self.assertEqual({str(path) for path in self.root.rglob('*')}, before)
        common.verify_bindings(self.source_before)

    def test_backoff_records_selected_weight_and_fuses_once(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        self.selected_weight_attempt = 2
        self.prepare(); self.pipeline()
        self.assertEqual(self.calls, ['refine_gnss_joint.py', 'fuse_station_map.py'])
        self.assertEqual(self.state['request']['gnss_weight_policy'], 'geometry-backoff')
        self.assertEqual(self.state['request']['gnss_maximum_weight_attempts'], 4)
        self.assertEqual(self.report['parameters']['gnss_joint']['gnss_weight'], 1.)
        self.assertEqual(self.report['gnss_joint']['requested_gnss_weight'], 1.)
        self.assertEqual(self.report['gnss_joint']['gnss_weight'], .5)
        receipt_binding = self.report['gnss_joint']['weight_selection']
        self.assertEqual(receipt_binding, common.bind(receipt_binding['path']))
        receipt = joint.read(receipt_binding['path'])
        self.assertEqual(receipt['selected_attempt'], 2)
        self.assertEqual(receipt['schedule'], [1., .5, .25, .125])
        self.assertFalse(receipt['check_observations_used_for_weight_selection'])
        self.assertEqual(self.report['coordinate_frame']['type'], 'ENU')
        common.verify_bindings(self.source_before)

    def test_preflight_forwards_weight_policy_to_refiner(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        self.args.gnss_maximum_weight_attempts = 2
        captured = []
        def preflight(args):
            captured.append(args)
            return {'status': 'read_only'}
        with patch.dict(sys.modules, {'refine_gnss_joint': SimpleNamespace(preflight=preflight)}):
            self.assertEqual(joint.refinement_preflight(self.args), {'status': 'read_only'})
        self.assertEqual(captured[0].gnss_weight_policy, 'geometry-backoff')
        self.assertEqual(captured[0].gnss_maximum_weight_attempts, 2)
        self.assertFalse(self.output.exists())

    def test_builder_accepts_receipt_from_real_refiner(self):
        # This crosses the actual producer/consumer boundary. Numerical
        # behavior is tested by the refiner suite; no fake receipt schema here.
        from test_gnss_joint_refinement import make_completed_source
        import refine_gnss_joint as refinement
        directory = self.root / 'real_refiner_receipt'; directory.mkdir()
        fixture = make_completed_source(directory)
        args = fixture['args']
        args.gnss_weight_policy = 'geometry-backoff'
        with contextlib.redirect_stdout(io.StringIO()):
            produced = refinement.refine(args)
        with fixture['edge_path'].open(newline='') as stream:
            pairs = [(int(row['target_node']), int(row['source_node'])) for row in csv.DictReader(stream)]
        inputs = {'original_pose_rows': joint.pose_rows(fixture['build']['station_poses']),
                  'original_edge_pairs': pairs,
                  'original_edge_thresholds': joint.read(fixture['report_path'])['thresholds']}
        verified = joint.verify_weight_selection(produced['gnss_joint'], args, inputs, args.output_dir)
        self.assertEqual(verified, common.bind(args.output_dir / 'gnss_joint_weight_selection.json'))
        self.assertTrue(joint.read(verified['path'])['attempts'][-1]['edge_audit']['passed'])

    def test_weight_policy_validation_precedes_output_creation(self):
        cli = ['--source-build-report', str(self.source_path), '--reference-georeference', str(self.reference_path),
               '--output-dir', str(self.output), '--lever-arm', '-2.046', '-.365', '.03']
        defaults = joint.parser().parse_args(cli)
        self.assertEqual(defaults.gnss_weight_policy, 'fixed')
        self.assertEqual(defaults.gnss_maximum_weight_attempts, 4)
        for field, value in [('gnss_weight_policy', 'invalid'), ('gnss_maximum_weight_attempts', 0),
                             ('gnss_maximum_weight_attempts', 5), ('gnss_maximum_weight_attempts', True),
                             ('gnss_maximum_weight_attempts', 1.5)]:
            with self.subTest(field=field, value=value):
                invalid = copy.copy(self.args)
                setattr(invalid, field, value)
                with self.assertRaises(ValueError):
                    joint.source_inputs(invalid)
        self.assertFalse(self.output.exists())

    def test_resume_rejects_changed_weight_policy_and_attempt_budget(self):
        self.prepare(); self.pipeline()
        self.args.resume = True
        for field, value in [('gnss_weight_policy', 'geometry-backoff'), ('gnss_maximum_weight_attempts', 3)]:
            with self.subTest(field=field):
                changed = copy.copy(self.args)
                setattr(changed, field, value)
                with self.assertRaisesRegex(ValueError, 'arguments/environment'):
                    joint.prepare_state(changed, joint.source_inputs(changed))
        self.assertEqual(self.calls.count('refine_gnss_joint.py'), 1)
        common.verify_bindings(self.source_before)

    def test_fixed_policy_refuses_unrequested_actual_weight(self):
        self.reported_actual_weight = .5
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'actual GNSS weight'):
            self.pipeline()
        self.assertNotIn('fusion', self.state['stages'])

    def test_rejects_tampered_weight_selection_receipt(self):
        self.tamper_weight_receipt = True
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'weight selection receipt.*checksum mismatch'):
            self.pipeline()
        self.assertNotIn('fusion', self.state['stages'])

    def test_rejects_skipped_or_relaxed_weight_attempts_and_check_driven_selection(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        self.selected_weight_attempt = 2
        changes = [lambda r: r['schedule'].__setitem__(1, .25),
                   lambda r: r.update(selected_attempt=1),
                   lambda r: r['attempts'][0].update(status='numerical_failure'),
                   lambda r: r['attempts'][-1]['edge_audit']['thresholds'].update(maximum_post_translation_m=.4),
                   lambda r: r.update(check_observations_used_for_weight_selection=True),
                   lambda r: r.update(surface_holdouts_used_for_weight_selection=True),
                   lambda r: r['attempts'][-1]['edge_audit'].update(count=2),
                   lambda r: r['attempts'][-1]['edge_audit']['edges'][0].update(translation_m=.31)]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                self.output = self.root / f'bad_weight_receipt_{index}'
                self.args.output_dir = self.output
                self.bad_weight_receipt = change
                self.prepare()
                with self.assertRaises(ValueError):
                    self.pipeline()
                self.assertEqual(self.state['stages']['registration']['status'], 'failed')
                self.assertNotIn('fusion', self.state['stages'])
        common.verify_bindings(self.source_before)

    def test_all_weight_attempts_rejected_prevents_fusion(self):
        self.args.gnss_weight_policy = 'geometry-backoff'
        self.fail_once = 'refine_gnss_joint.py'
        self.prepare()
        with self.assertRaises(RuntimeError):
            self.pipeline()
        self.assertEqual(self.calls, ['refine_gnss_joint.py'])
        self.assertEqual(self.state['stages']['registration']['status'], 'failed')
        self.assertNotIn('fusion', self.state['stages'])
        self.assertNotIn('georeference', self.state['stages'])
        self.assertFalse((Path(self.state['stages']['registration']['attempts'][0]) /
                          'registration/station_poses.csv').exists())
        common.verify_bindings(self.source_before)

    def test_interrupted_fusion_reuses_registration_but_restarts_full_fusion(self):
        self.prepare(); self.fail_once = 'fuse_station_map.py'
        with self.assertRaises(RuntimeError):
            self.pipeline()
        self.args.resume = True
        self.prepare(); self.pipeline()
        self.assertEqual(self.calls, ['refine_gnss_joint.py', 'fuse_station_map.py', 'fuse_station_map.py'])
        attempts = self.state['stages']['fusion']['attempts']
        self.assertEqual(len(attempts), 2)
        self.assertNotEqual(attempts[0], attempts[1])
        self.assertIn('attempt_001', self.report['map_report'])
        common.verify_bindings(self.source_before)

    def test_resume_rejects_changed_parameters_sources_or_deep_clouds(self):
        self.prepare(); self.pipeline()
        self.args.resume = True
        self.args.gnss_weight = 2.
        with self.assertRaisesRegex(ValueError, 'arguments/environment'):
            joint.prepare_state(self.args, joint.source_inputs(self.args))
        self.args.gnss_weight = 1.
        self.marker.write_text('modified implementation\n')
        with self.assertRaisesRegex(ValueError, 'implementation changed'):
            joint.prepare_state(self.args, joint.source_inputs(self.args))
        self.marker.write_text('joint optimizer and entry version one\n')
        self.clouds[0].write_text('changed cloud, even though the manifest is unchanged\n')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            joint.prepare_state(self.args, joint.source_inputs(self.args))

    def test_rejects_reference_for_other_map_or_old_lever_before_creating_output(self):
        self.reference['bindings']['static_map']['sha256'] = '0' * 64
        common.write_json(self.reference_path, self.reference)
        with self.assertRaisesRegex(ValueError, 'different static_map'):
            joint.source_inputs(self.args)
        self.reference['bindings']['static_map'] = common.bind(self.mapfiles['static_map'])
        self.reference['lever_arm_lidar_m'] = [-2.1, -.32, -.2]
        common.write_json(self.reference_path, self.reference)
        with self.assertRaisesRegex(ValueError, 'lever arm differs'):
            joint.source_inputs(self.args)
        self.assertFalse(self.output.exists())

    def test_rejects_tampered_candidate_audit_and_overlapping_output(self):
        self.audit.write_text('{"modified": true}\n')
        with self.assertRaisesRegex(ValueError, 'candidate audit'):
            joint.source_inputs(self.args)
        self.audit.write_text(json.dumps({'records': 'deep authentication belongs to refiner, not this mocked process'},
                                        ensure_ascii=False, indent=2) + '\n')
        self.args.output_dir = self.old / 'would_corrupt_source'
        with self.assertRaisesRegex(ValueError, 'overlaps source'):
            joint.source_inputs(self.args)

    def test_refuses_refit_changed_checks_relaxed_limits_and_nonidentity_geo(self):
        changes = [lambda g: g.update(transform_refitted_for_evaluation=True),
                   lambda g: g['check_station_keys'].reverse(),
                   lambda g: g['limits'].update(maximum_horizontal_rmse_m=1.),
                   lambda g: g['T_enu_from_map'][0].__setitem__(3, 1.)]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                self.args.output_dir = self.root / f'rejected_{index}'; self.output = self.args.output_dir
                self.bad_geo = change
                self.prepare()
                with self.assertRaises(ValueError):
                    self.pipeline()
                self.assertEqual(self.state['stages']['registration']['status'], 'failed')
                self.assertNotIn('fusion', self.state['stages'])
        common.verify_bindings(self.source_before)

    def test_fusion_must_consume_new_pose_sha(self):
        self.bad_fusion = True
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'different pose table'):
            self.pipeline()
        self.assertEqual(self.state['stages']['fusion']['status'], 'failed')
        self.assertNotIn('georeference', self.state['stages'])
        common.verify_bindings(self.source_before)

    def test_refuses_changed_complete_stage_output_during_resume(self):
        self.prepare(); self.pipeline()
        Path(self.report['files']['static_map']).write_text('changed ENU map after completion\n')
        self.args.resume = True
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.pipeline()
        self.assertEqual(self.calls.count('refine_gnss_joint.py'), 1)


if __name__ == '__main__':
    unittest.main()
