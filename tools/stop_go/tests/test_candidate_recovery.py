import copy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candidate_recovery import load_recovery, merge_retry, restore_metrics, verify_source_binding
from joint_registration import candidate_components, recovery_pair_results, collect_and_select
from joint_hypotheses import solve_joint
import register_stations as reg


WORKER_FUNCTIONS = ('pair_random_seed', '_evaluate_pair', '_initialize_registration_worker',
                    '_registration_worker', 'collect_pair_metrics', 'pair_schedule')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return sha(path)


def metric(x=1.):
    transform = np.eye(4)
    transform[0, 3] = x
    return dict(transform=transform.tolist(), information=np.eye(6).tolist(),
                accepted=True, rejection_reasons=[], score=1., fitness=.8, rmse=.1,
                reverse_fitness=.8, reverse_rmse=.1, reciprocal_translation=.001,
                reciprocal_rotation_deg=.001, information_ratio=.1,
                descriptor_similarity=.8, hypothesis='test',
                candidate_diagnostics=[{'hypothesis': 'test', 'transform': transform.tolist(),
                                        'accepted': True}])


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old_tools = self.root / 'old/tools'
        self.new_tools = self.root / 'new/tools'
        self.hashes = {}
        names = ['stop_go/register_stations.py', 'stop_go/global_candidates.py',
                 'stop_go/motion_constraints.py', 'stop_go/ray_consistency.py',
                 'stop_go/ray_model_validation.py', 'stop_go/cycle_hypotheses.py',
                 'stop_go/visibility_evidence.py', 'stop_go/stable_structure_constraints.py',
                 'stop_go/joint_hypotheses.py', 'stop_go/joint_registration.py', 'stop_go/pose_graph_optimizer.py',
                 'hdmap_common/pcd_io.py', 'hdmap_common/poses.py']
        for name in names:
            for base in [self.old_tools, self.new_tools]:
                p = base / name
                p.parent.mkdir(parents=True, exist_ok=True)
                content = 'def numerical():\n    return 7\n\ndef main():\n    pass\n'
                if name == 'stop_go/joint_registration.py':
                    content += ''.join(f'\ndef {function}():\n    return 7\n'
                                       for function in WORKER_FUNCTIONS)
                    content += '\ndef make_model_refiner():\n    return 7\n'
                p.write_text(content)
            self.hashes[name] = sha(self.old_tools / name)
        self.output = self.root / 'failed'
        self.manifest = self.output / 'stations/station_clouds.json'
        self.import_path = self.output / 'stations/import_report.json'
        self.audit_path = self.output / 'registration/joint_candidates.json'
        self.failure_path = self.output / 'registration/registration_failure.json'
        self.build_path = self.output / 'build_report.json'
        self.nodes, stations = [], []
        for index in range(3):
            label = f'S{index:04}'
            cloud = self.root / (label + '.pcd')
            cloud.write_bytes(('unique point evidence ' + label).encode())
            self.nodes.append(SimpleNamespace(index=index, session='run01', station_id=label,
                                             physical_station_id='run01/' + label,
                                             cloud=cloud, order_index=index))
            stations.append({'station_id': label, 'physical_station_id': 'run01/' + label,
                             'cloud': str(cloud), 'cloud_sha256': sha(cloud),
                             'source_provenance': {'schema_version': 1, 'bag': '/capture/' + label,
                                 'storage_files_sha256': [{'sha256': sha(cloud)}],
                                 'pointcloud_frame_sha256': [sha(cloud)],
                                 'bag_content_sha256': sha(cloud),
                                 'frame_hash_scope': 'all_lidar_messages_before_trimming'}})
        self.labels = {node.index: node.session + '/' + node.station_id for node in self.nodes}
        manifest_hash = write_json(self.manifest, {'session': 'run01', 'stations': stations})
        import_hash = write_json(self.import_path, {'status': 'complete', 'sessions': [
            {'session': 'run01', 'manifest': str(self.manifest), 'stations': 3}]})
        self.args = SimpleNamespace(session=[('run01', self.manifest)],
                                    output_dir=self.root / 'recovery/registration',
                                    minimum_fitness=.35, height_yaw_candidates=24,
                                    graph_selection='joint', cache_size=144, registration_workers=8,
                                    ambiguity_translation=.5, ambiguity_rotation=5.)
        parameters = {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()}
        parameters['session'] = [['run01', str(self.manifest)]]
        records = [{'target': 0, 'source': 1, 'kind': 'sequential', 'metrics': metric()}]
        rows = [dict(records[0], target_label=self.labels[0], source_label=self.labels[1]),
                {'target': 1, 'source': 2, 'kind': 'sequential', 'target_label': self.labels[1],
                 'source_label': self.labels[2], 'metrics': dict(metric(), accepted=False,
                                                               rejection_reasons=['fitness'])}]
        audit_hash = write_json(self.audit_path, {'schema_version': 1, 'uses_ground_truth': False,
            'parameters': parameters, 'labels': self.labels, 'records': records, 'pair_results': rows})
        failure_hash = write_json(self.failure_path, {'status': 'failed', 'station_poses_exported': False,
            'joint_selection': {'candidate_audit': str(self.audit_path),
                                'candidate_audit_sha256': audit_hash, 'scheduled_pairs': 2}})
        build_hash = write_json(self.build_path, {'status': 'failed', 'stage': 'registration',
            'output': str(self.output), 'source_sha256': self.hashes,
            'commands': [['python3', '-u', str(self.old_tools / 'stop_go/register_stations.py')]],
            'import_report': str(self.import_path), 'import_report_sha256': import_hash,
            'source_manifest_sha256': {str(self.manifest): manifest_hash}})
        self.args.resume_candidates = self.audit_path
        self.args.resume_build_report = self.build_path
        self.args.resume_build_report_sha256 = build_hash
        self.args.resume_failure_report_sha256 = failure_hash
        self.args.resume_pair_plan = None
        self.args.resume_component = None

    def load(self):
        return load_recovery(self.args, self.nodes, self.labels, self.new_tools)

    def plan(self, pairs):
        path = self.root / 'plan.json'
        write_json(path, {'schema_version': 1, 'pairs': pairs})
        self.args.resume_pair_plan = path

    def component(self, indices, anchor=None):
        original = json.loads(self.manifest.read_text())
        subset = copy.deepcopy(original)
        subset['stations'] = [original['stations'][index] for index in indices]
        subset['station_order'] = [item['station_id'] for item in subset['stations']]
        path = self.root / 'subset/station_clouds.json'
        write_json(path, subset)
        old_labels = dict(self.labels)
        self.nodes = [SimpleNamespace(**dict(vars(self.nodes[old]), index=new, order_index=new))
                      for new, old in enumerate(indices)]
        self.labels = {new: old_labels[old] for new, old in enumerate(indices)}
        self.args.session = [('run01', path)]
        self.args.resume_component = anchor or old_labels[indices[0]]
        return path

    def test_verified_replay_keeps_failures_and_restores_matrices(self):
        rows, plans, provenance = self.load()
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[1]['metrics']['accepted'])
        self.assertIsInstance(rows[0]['metrics']['transform'], np.ndarray)
        self.assertIsInstance(rows[0]['metrics']['information'], np.ndarray)
        self.assertEqual(plans, [])
        self.assertEqual(provenance['verified_station_clouds'], 3)

    def test_restoration_keeps_diagnostics_and_history_json_serializable(self):
        original = metric()
        original['_accepted_hypotheses'] = [metric(2.)]
        original['recovery_attempts'] = [metric(3.)]
        restored = restore_metrics(original)
        self.assertIsInstance(restored['transform'], np.ndarray)
        self.assertIsInstance(restored['_accepted_hypotheses'][0]['information'], np.ndarray)
        self.assertIsInstance(restored['candidate_diagnostics'][0]['transform'], list)
        self.assertIsInstance(restored['recovery_attempts'][0]['transform'], list)
        json.dumps(restored['candidate_diagnostics'])
        json.dumps(restored['recovery_attempts'])
        record = reg.attempt_record(self.nodes[0], self.nodes[1], 'test', restored)
        self.assertEqual(json.loads(record['candidate_diagnostics_json']), original['candidate_diagnostics'])

    def test_bound_replay_through_real_collector_and_attempt_writer(self):
        # Keep the fixture source tree isolated, while running the actual
        # provenance verifier, loader, collector, solver and attempt writer.
        state = {'attempts': []}
        no_cloud_reads = SimpleNamespace(descriptor=Mock(side_effect=AssertionError('unexpected recompute')))
        source_check = lambda build, unused: verify_source_binding(build, self.new_tools)
        with patch('candidate_recovery.verify_source_binding', side_effect=source_check), \
                contextlib.redirect_stdout(io.StringIO()):
            poses, edges = collect_and_select(reg, self.nodes, {'run01': self.nodes}, {},
                                              no_cloud_reads, {}, self.labels, self.args, state)
        self.assertIsNone(poses)
        self.assertEqual(edges, [])
        self.assertEqual(state['joint_selection']['status'], 'session_disconnected')
        self.assertEqual(len(state['attempts']), 2)
        reg.write_attempts(self.args.output_dir, state['attempts'])
        self.assertTrue((self.args.output_dir / 'registration_attempts.csv').is_file())
        written = json.loads((self.args.output_dir / 'joint_candidates.json').read_text())
        self.assertIsInstance(written['pair_results'][0]['metrics']['candidate_diagnostics'][0]['transform'], list)
        self.assertEqual(len(written['records']), 1)

    def test_changed_cloud_rejected(self):
        self.nodes[0].cloud.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'station cloud: checksum mismatch'):
            self.load()

    def test_changed_manifest_import_and_candidates_rejected(self):
        for path in [self.manifest, self.import_path, self.audit_path]:
            with self.subTest(path=path):
                old = path.read_bytes()
                path.write_bytes(old + b' ')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    self.load()
                path.write_bytes(old)

    def test_pinned_build_and_failure_report_changes_rejected(self):
        for path in [self.build_path, self.failure_path]:
            with self.subTest(path=path):
                old = path.read_bytes()
                path.write_bytes(old + b' ')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    self.load()
                path.write_bytes(old)

    def test_old_source_and_current_numerics_must_match(self):
        for base in [self.old_tools, self.new_tools]:
            with self.subTest(base=base):
                path = base / 'stop_go/global_candidates.py'
                old = path.read_bytes()
                path.write_bytes(old + b'# changed\n')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    self.load()
                path.write_bytes(old)

    def test_old_cache_without_visibility_or_surface_source_binding_is_rejected(self):
        original = json.loads(self.build_path.read_text())
        for name, reason in [('stop_go/visibility_evidence.py', 'missing numerical source binding: '),
                             ('stop_go/stable_structure_constraints.py', 'missing original selection source binding: ')]:
            with self.subTest(module=name):
                build = copy.deepcopy(original)
                del build['source_sha256'][name]
                # Repin the build so rejection must come from the missing
                # required source binding, not an outer checksum mismatch.
                self.args.resume_build_report_sha256 = write_json(self.build_path, build)
                with self.assertRaisesRegex(ValueError, reason + name):
                    self.load()

    def test_current_visibility_numerics_must_match_cached_sources(self):
        path = self.new_tools / 'stop_go/visibility_evidence.py'
        path.write_text('def revised_visibility_evidence():\n    return 8\n')
        with self.assertRaisesRegex(ValueError, 'current numerical source: checksum mismatch'):
            self.load()

    def test_only_registration_cli_can_change(self):
        path = self.new_tools / 'stop_go/register_stations.py'
        path.write_text('def numerical():\n    return 7\n\ndef main():\n    return 3\n')
        self.load()
        path.write_text('def numerical():\n    return 8\n\ndef main():\n    return 3\n')
        with self.assertRaisesRegex(ValueError, 'registration functions differ'):
            self.load()

    def test_graph_and_surface_revisions_are_bound_to_pair_only_recovery(self):
        names = ['stop_go/joint_hypotheses.py', 'stop_go/joint_registration.py',
                 'stop_go/pose_graph_optimizer.py', 'stop_go/stable_structure_constraints.py']
        for name in names:
            path = self.new_tools / name
            path.write_text(path.read_text() + '\ndef revised_graph_stage():\n    return 8\n')
        rows, _, provenance = self.load()
        source = provenance['source']
        for name in names:
            with self.subTest(module=name):
                binding = source['graph_selection_source_sha256'][name]
                self.assertEqual(binding['original_sha256'], sha(self.old_tools / name))
                self.assertEqual(binding['current_sha256'], sha(self.new_tools / name))
                self.assertNotEqual(binding['original_sha256'], binding['current_sha256'])
        self.assertEqual(source['reuse_scope'], 'pair_measurements_only')
        self.assertFalse(source['cached_graph_conclusions_reused'])
        self.assertTrue(source['candidate_numerics_and_quality_gates_unchanged'])
        self.assertTrue(source['pair_worker_functions_unchanged'])
        self.assertEqual(source['pair_worker_functions'], list(WORKER_FUNCTIONS))
        self.assertTrue(source['graph_optimizer_implementation_may_differ'])
        self.assertTrue(source['graph_surface_constraints_implementation_may_differ'])
        self.assertEqual(source['recompute_required'],
                         ['graph_selection', 'surface_constraint_collection',
                          'pose_graph_optimization', 'surface_constraint_validation',
                          'post_optimization_validation'])
        # Pair measurements and failed attempts survive; no graph poses are
        # restored by the recovery loader after an optimizer revision.
        self.assertEqual(len(rows), 2)
        np.testing.assert_array_equal(rows[0]['metrics']['transform'], metric()['transform'])
        self.assertFalse(rows[1]['metrics']['accepted'])

    def test_pair_worker_function_changes_are_rejected(self):
        path = self.new_tools / 'stop_go/joint_registration.py'
        original = path.read_text()
        for name in WORKER_FUNCTIONS:
            with self.subTest(function=name):
                path.write_text(original.replace(f'def {name}():\n    return 7\n',
                                                 f'def {name}():\n    return 8\n'))
                with self.assertRaisesRegex(ValueError, 'pair worker function differs.*' + name):
                    self.load()
        path.write_text(original)

    def test_missing_or_duplicate_pair_worker_functions_fail_in_old_and_current_sources(self):
        module = 'stop_go/joint_registration.py'
        function = 'def _evaluate_pair():\n    return 7\n'
        original_build = json.loads(self.build_path.read_text())
        for base in (self.old_tools, self.new_tools):
            path = base / module
            original = path.read_text()
            for change in ('missing', 'duplicate'):
                with self.subTest(source=base.name, change=change):
                    path.write_text(original.replace(function, '') if change == 'missing'
                                    else original + '\n' + function)
                    build = copy.deepcopy(original_build)
                    # Bind the edited old fixture itself, to test function
                    # presence rather than merely the outer SHA256 guard.
                    build['source_sha256'][module] = sha(self.old_tools / module)
                    try:
                        with self.assertRaisesRegex(ValueError, 'must define exactly one _evaluate_pair'):
                            verify_source_binding(build, self.new_tools)
                    finally:
                        path.write_text(original)

    def test_graph_refiner_and_graph_import_can_change_with_intact_pair_workers(self):
        path = self.new_tools / 'stop_go/joint_registration.py'
        path.write_text('import math\n' + path.read_text().replace(
            'def make_model_refiner():\n    return 7\n',
            'def make_model_refiner():\n    return math.sqrt(64)\n'))
        _, _, provenance = self.load()
        source = provenance['source']
        self.assertTrue(source['pair_worker_functions_unchanged'])
        self.assertEqual(source['pair_worker_functions'], list(WORKER_FUNCTIONS))
        binding = source['graph_selection_source_sha256']['stop_go/joint_registration.py']
        self.assertNotEqual(binding['original_sha256'], binding['current_sha256'])

    def test_original_optimizer_and_surface_source_corruption_is_still_rejected(self):
        for name in ('stop_go/pose_graph_optimizer.py', 'stop_go/stable_structure_constraints.py'):
            with self.subTest(module=name):
                (self.new_tools / name).write_text('def revised_graph_stage():\n    return 8\n')
                path = self.old_tools / name
                original = path.read_bytes()
                path.write_text('def corrupted_original_graph_stage():\n    return 9\n')
                try:
                    with self.assertRaisesRegex(ValueError, 'original build source: checksum mismatch'):
                        self.load()
                finally:
                    path.write_bytes(original)

    def test_graph_revisions_do_not_allow_pair_worker_dependencies_to_change(self):
        for name in ('stop_go/pose_graph_optimizer.py', 'stop_go/stable_structure_constraints.py'):
            (self.new_tools / name).write_text('def revised_graph_stage():\n    return 8\n')
        for name in ('stop_go/global_candidates.py', 'stop_go/ray_consistency.py',
                     'stop_go/visibility_evidence.py', 'stop_go/motion_constraints.py',
                     'stop_go/ray_model_validation.py', 'hdmap_common/pcd_io.py',
                     'hdmap_common/poses.py'):
            with self.subTest(module=name):
                path = self.new_tools / name
                original = path.read_bytes()
                path.write_bytes(original + b'\n# changed pair or evidence numerics\n')
                try:
                    with self.assertRaisesRegex(ValueError, 'current numerical source: checksum mismatch'):
                        self.load()
                finally:
                    path.write_bytes(original)

    def test_quality_parameter_changes_rejected(self):
        self.args.minimum_fitness = .2
        with self.assertRaisesRegex(ValueError, 'registration parameters differ'):
            self.load()

    def test_station_label_changes_rejected(self):
        self.labels[0] = 'run01/renamed'
        with self.assertRaisesRegex(ValueError, 'labels/order differ'):
            self.load()

    def test_operational_options_can_change(self):
        self.args.registration_workers, self.args.cache_size = 1, 4
        self.load()

    def test_explicit_retry_and_add_only_expand_search(self):
        self.plan([{'target': self.labels[0], 'source': self.labels[1], 'action': 'retry',
                    'height_yaw_candidates': 96},
                   {'target': self.labels[0], 'source': self.labels[2], 'action': 'add'}])
        _, plans, provenance = self.load()
        self.assertEqual([item['height_yaw_candidates'] for item in plans], [96, 24])
        self.assertTrue(provenance['quality_parameters_unchanged'])
        self.assertEqual(provenance['pair_plan_sha256'], sha(self.args.resume_pair_plan))

    def test_plan_cannot_override_gate_reduce_search_or_relabel_cached_pair(self):
        for extra in [{'minimum_fitness': .1}, {'height_yaw_candidates': 12},
                      {'height_yaw_candidates': 129}, {'height_yaw_candidates': True},
                      {'action': 'add'}]:
            with self.subTest(extra=extra):
                item = {'target': self.labels[0], 'source': self.labels[1], 'action': 'retry'}
                item.update(extra)
                self.plan([item])
                with self.assertRaises(ValueError):
                    self.load()

    def test_retry_keeps_old_accepted_hypothesis_when_new_search_fails(self):
        previous = restore_metrics(metric())
        current = {'accepted': False, 'rejection_reasons': ['fitness']}
        merged = merge_retry(reg, previous, current, self.args, {'height_yaw_candidates': 96})
        self.assertTrue(merged['accepted'])
        self.assertEqual(len(merged['_accepted_hypotheses']), 1)
        self.assertEqual(len(merged['recovery_attempts']), 2)

    def test_distinct_retry_alternative_is_not_discarded(self):
        merged = merge_retry(reg, restore_metrics(metric(1.)), restore_metrics(metric(4.)),
                             self.args, {'height_yaw_candidates': 96})
        self.assertEqual(len(merged['_accepted_hypotheses']), 2)
        self.assertFalse(merged['accepted'])
        self.assertEqual(merged['rejection_reasons'], ['ambiguous_hypotheses'])

    def test_components_include_isolated_station_and_replay_does_not_invent_edge(self):
        rows, _, _ = self.load()
        records = [rows[0]]
        components = candidate_components(self.nodes, records, self.labels)
        self.assertEqual([item['size'] for item in components], [2, 1])
        self.assertEqual(components[-1]['candidate_pairs'], 0)
        poses, selected, diagnostic = solve_joint(self.nodes, records, self.args)
        self.assertIsNone(poses)
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'session_disconnected')

    def test_recovery_evaluates_only_planned_pair_and_preserves_gate_parameters(self):
        self.args.registration_workers = 1
        self.plan([{'target': self.labels[1], 'source': self.labels[2], 'action': 'retry',
                    'height_yaw_candidates': 96}])
        verified = self.load()
        actual_pair = Mock(return_value=restore_metrics(metric()))
        fake_reg = SimpleNamespace(register_pair=actual_pair,
                                   descriptor_similarity=lambda a, b: .8,
                                   select_hypotheses=reg.select_hypotheses)
        cache = SimpleNamespace(descriptor=lambda path: path)
        state = {'joint_selection': {}}
        with patch('candidate_recovery.load_recovery', return_value=verified):
            rows = recovery_pair_results(fake_reg, self.nodes, cache, {}, self.labels, self.args, state)
        actual_pair.assert_called_once()
        pair_args = actual_pair.call_args.args[3]
        self.assertEqual(pair_args.height_yaw_candidates, 96)
        self.assertEqual(pair_args.minimum_fitness, .35)
        self.assertEqual(self.args.height_yaw_candidates, 24)
        self.assertEqual(len(rows), 2)
        self.assertEqual(state['joint_selection']['scheduled_pairs'], 2)
        records = [dict(target=row['target'], source=row['source'], kind=row['kind'],
                        metrics=value) for row in rows for value in
                   (row['metrics'].get('_accepted_hypotheses') or [row['metrics']])]
        poses, selected, diagnostic = solve_joint(self.nodes, records, self.args)
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(len(poses), 3)
        self.assertEqual(len(selected), 2)

    def test_whole_component_projection_is_explicit_and_records_excluded_stations(self):
        path = self.component([0, 1])
        rows, plans, provenance = self.load()
        self.assertEqual(len(rows), 1)
        self.assertEqual(provenance['verified_station_clouds'], 3)
        selection = provenance['component']
        self.assertEqual(selection['selected_labels'], ['run01/S0000', 'run01/S0001'])
        self.assertEqual(selection['excluded_labels'], ['run01/S0002'])
        self.assertFalse(selection['relative_pose_to_other_components_known'])
        self.assertFalse(selection['complete_original_capture_map'])
        self.assertEqual(selection['component_manifest_sha256'][str(path)], sha(path))
        self.assertEqual(plans, [])

    def test_component_cannot_omit_node_add_node_mix_components_or_select_wrong_anchor(self):
        for indices, anchor in [([0], 'run01/S0000'), ([0, 1, 2], 'run01/S0000'),
                                ([1, 2], 'run01/S0001'), ([0, 1], 'run01/S0002')]:
            with self.subTest(indices=indices, anchor=anchor):
                original_nodes, original_labels = self.nodes, self.labels
                original_session = self.args.session
                self.component(indices, anchor)
                with self.assertRaisesRegex(ValueError, 'entire selected component'):
                    self.load()
                self.nodes, self.labels = original_nodes, original_labels
                self.args.session = original_session

    def test_component_station_metadata_and_manifest_metadata_cannot_change(self):
        path = self.component([0, 1])
        original = json.loads(path.read_text())
        for changed in ['station', 'manifest']:
            with self.subTest(changed=changed):
                subset = copy.deepcopy(original)
                if changed == 'station':
                    subset['stations'][0]['points'] = 99
                else:
                    subset['calibration_status'] = 'invented calibration'
                write_json(path, subset)
                with self.assertRaisesRegex(ValueError, '(station content|manifest metadata)'):
                    self.load()
        write_json(path, original)

    def test_component_order_and_physical_identity_cannot_change(self):
        path = self.component([0, 1])
        original = json.loads(path.read_text())
        subset = copy.deepcopy(original)
        subset['station_order'].reverse()
        write_json(path, subset)
        with self.assertRaisesRegex(ValueError, 'station_order differs'):
            self.load()
        subset = copy.deepcopy(original)
        subset['stations'][0]['physical_station_id'] = 'different_physical_stop'
        write_json(path, subset)
        with self.assertRaisesRegex(ValueError, 'station content'):
            self.load()

    def test_component_still_verifies_excluded_original_clouds(self):
        excluded_cloud = self.nodes[2].cloud
        self.component([0, 1])
        excluded_cloud.write_bytes(b'changed excluded capture')
        with self.assertRaisesRegex(ValueError, 'station cloud: checksum mismatch'):
            self.load()

    def test_subset_requires_explicit_component_mode(self):
        self.component([0, 1])
        self.args.resume_component = None
        with self.assertRaisesRegex(ValueError, 'registration parameters differ'):
            self.load()

    def test_component_cannot_plan_cross_component_search(self):
        self.component([0, 1])
        self.plan([{'target': 'run01/S0001', 'source': 'run01/S0002', 'action': 'retry'}])
        with self.assertRaisesRegex(ValueError, 'unknown station in pair plan'):
            self.load()

    def test_nonzero_old_indices_remap_without_changing_edge_direction_or_transform(self):
        audit = json.loads(self.audit_path.read_text())
        audit['pair_results'][0]['metrics'] = {'accepted': False, 'rejection_reasons': ['fitness']}
        audit['pair_results'][1]['metrics'] = metric(6.)
        audit['records'] = [dict(target=1, source=2, kind='sequential', metrics=metric(6.))]
        audit_hash = write_json(self.audit_path, audit)
        failure = json.loads(self.failure_path.read_text())
        failure['joint_selection']['candidate_audit_sha256'] = audit_hash
        self.args.resume_failure_report_sha256 = write_json(self.failure_path, failure)
        self.component([1, 2])
        rows, _, provenance = self.load()
        self.assertEqual([(row['target'], row['source']) for row in rows], [(0, 1)])
        self.assertEqual(rows[0]['target_label'], 'run01/S0001')
        self.assertEqual(rows[0]['source_label'], 'run01/S0002')
        self.assertEqual(rows[0]['metrics']['transform'][0, 3], 6.)
        self.assertEqual(provenance['component']['old_to_new_node_indices'], {'1': 0, '2': 1})


if __name__ == '__main__':
    unittest.main()
