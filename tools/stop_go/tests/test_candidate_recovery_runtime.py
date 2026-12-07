"""Component replay binds both runtime maps after strict manifest projection."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_candidate_recovery as fixture


RUNTIME = '_station_manifest_sha256'
ABSENT = object()


class RuntimeManifestRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.case = fixture.RecoveryTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def repin_audit(self, audit):
        case = self.case
        failure = json.loads(case.failure_path.read_text())
        failure['joint_selection']['candidate_audit_sha256'] = fixture.write_json(case.audit_path, audit)
        failure['joint_selection']['scheduled_pairs'] = len(audit['pair_results'])
        case.args.resume_failure_report_sha256 = fixture.write_json(case.failure_path, failure)

    def old_runtime(self, value):
        audit = json.loads(self.case.audit_path.read_text())
        if value is ABSENT:
            audit['parameters'].pop(RUNTIME, None)
        else:
            audit['parameters'][RUNTIME] = value
        self.repin_audit(audit)

    def prepare_component(self, indices=(0, 1)):
        case = self.case
        old = {str(case.manifest): fixture.sha(case.manifest)}
        self.old_runtime(old)
        subset = case.component(list(indices))
        current = {str(subset): fixture.sha(subset)}
        setattr(case.args, RUNTIME, current)
        return old, current, subset

    def test_runtime_maps_match_separately_verified_parent_and_component(self):
        old, current, subset = self.prepare_component()
        rows, searches, provenance = self.case.load()
        self.assertNotEqual(old, current)
        self.assertEqual(searches, [])
        self.assertEqual([(row['target'], row['source']) for row in rows], [(0, 1)])
        self.assertEqual(rows[0]['metrics']['transform'][0, 3], 1.)
        self.assertEqual(provenance['verified_station_clouds'], 3)
        component = provenance['component']
        self.assertEqual(component['excluded_labels'], ['run01/S0002'])
        self.assertFalse(component['complete_original_capture_map'])
        self.assertEqual(component['component_manifest_sha256'], {str(subset): fixture.sha(subset)})
        self.assertEqual(component['runtime_station_manifest_binding'], {
            'original': old, 'component': current, 'verified_after_component_projection': True})

    def test_actual_run_registration_inserts_component_runtime_map(self):
        case = self.case
        # Execute the real entry point through its manifest reads, load_nodes,
        # runtime hash insertion and joint dispatch. Geometry/cache operations
        # are stubs; recovery and provenance verification are real.
        case.args.coarse_voxel, case.args.fine_voxel = .5, .2
        audit = json.loads(case.audit_path.read_text())
        # The stub cache below has no thread_policy, so the real runtime
        # records the empty policy. Pin that same policy in the old audit.
        audit['parameters'].update(coarse_voxel=.5, fine_voxel=.2,
                                   _registration_thread_policy={})
        self.repin_audit(audit)
        old, current, _ = self.prepare_component()
        delattr(case.args, RUNTIME)
        recovered = []

        class FinishedBeforeGeometry(Exception):
            pass

        def collect(registration, nodes, sessions, physical, cache, priors, labels, args, state):
            self.assertEqual(getattr(args, RUNTIME), current)
            recovered.append(fixture.load_recovery(args, nodes, labels, case.new_tools))
            raise FinishedBeforeGeometry

        state = {}
        with patch.object(fixture.reg, 'CloudCache', return_value=SimpleNamespace()), \
                patch('joint_registration.collect_and_select', side_effect=collect), \
                self.assertRaises(FinishedBeforeGeometry):
            fixture.reg.run_registration(case.args, case.args.output_dir, state)
        self.assertEqual(state['station_manifest_sha256'], current)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0][2]['component']['runtime_station_manifest_binding']['original'], old)

    def test_parent_runtime_map_keeps_sessions_excluded_from_component(self):
        case = self.case
        original = json.loads(case.manifest.read_text())
        second_station = original['stations'].pop()
        second_station['physical_station_id'] = 'run02/S0002'
        second_path = case.root / 'run02/station_clouds.json'
        second_hash = fixture.write_json(second_path, {'session': 'run02', 'stations': [second_station]})
        first_hash = fixture.write_json(case.manifest, original)
        original_hashes = {str(case.manifest): first_hash, str(second_path): second_hash}
        case.nodes[2].session = 'run02'
        case.nodes[2].physical_station_id = 'run02/S0002'
        case.labels[2] = 'run02/S0002'
        imported = {'status': 'complete', 'sessions': [
            {'session': 'run01', 'manifest': str(case.manifest), 'stations': 2},
            {'session': 'run02', 'manifest': str(second_path), 'stations': 1}]}
        build = json.loads(case.build_path.read_text())
        build['import_report_sha256'] = fixture.write_json(case.import_path, imported)
        build['source_manifest_sha256'] = original_hashes
        case.args.resume_build_report_sha256 = fixture.write_json(case.build_path, build)
        audit = json.loads(case.audit_path.read_text())
        audit['parameters']['session'] = [['run01', str(case.manifest)], ['run02', str(second_path)]]
        audit['labels'] = case.labels
        audit['pair_results'][1]['source_label'] = case.labels[2]
        self.repin_audit(audit)
        subset = case.component([0, 1])
        self.old_runtime(original_hashes)
        setattr(case.args, RUNTIME, {str(subset): fixture.sha(subset)})
        _, _, provenance = case.load()
        self.assertEqual(provenance['component']['excluded_labels'], ['run02/S0002'])
        self.assertEqual(provenance['verified_station_clouds'], 3)
        self.assertEqual(provenance['component']['runtime_station_manifest_binding']['original'], original_hashes)
        # Dropping an entirely excluded session from the original runtime map
        # must still fail, even though no current node belongs to that session.
        self.old_runtime({str(case.manifest): first_hash})
        with self.assertRaisesRegex(ValueError, 'original runtime station manifest SHA256 binding differs'):
            case.load()

    def test_each_runtime_side_requires_complete_nonempty_exact_map(self):
        old, current, _ = self.prepare_component()
        for side, good in [('old', old), ('current', current)]:
            wrong_hash = {key: '0' * 64 for key in good}
            wrong_path = {str(self.case.root / 'wrong.json'): next(iter(good.values()))}
            extra = dict(good, unexpected='f' * 64)
            values = [ABSENT, None, {}, [], 'invalid', wrong_hash, wrong_path, extra]
            for value in values:
                with self.subTest(side=side, value=value):
                    self.old_runtime(value if side == 'old' else old)
                    if side == 'current' and value is ABSENT:
                        vars(self.case.args).pop(RUNTIME, None)
                    else:
                        setattr(self.case.args, RUNTIME, value if side == 'current' else current)
                    with self.assertRaisesRegex(ValueError, 'runtime station manifest SHA256 binding differs'):
                        self.case.load()
        self.old_runtime(old)
        setattr(self.case.args, RUNTIME, current)
        self.case.load()

    def test_rewritten_derived_manifest_requires_new_runtime_digest(self):
        _, _, subset = self.prepare_component()
        # Identical JSON meaning still represents different bound bytes.
        subset.write_text(subset.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'component runtime station manifest SHA256 binding differs'):
            self.case.load()
        setattr(self.case.args, RUNTIME, {str(subset): fixture.sha(subset)})
        self.case.load()

    def test_parent_manifest_digest_is_not_replaced_by_audit_runtime_map(self):
        self.prepare_component()
        self.case.manifest.write_text(self.case.manifest.read_text() + '\n')
        self.old_runtime({str(self.case.manifest): fixture.sha(self.case.manifest)})
        with self.assertRaisesRegex(ValueError, 'original station manifest: checksum mismatch'):
            self.case.load()

    def test_runtime_maps_cannot_authorize_partial_component(self):
        self.prepare_component(indices=(0,))
        with self.assertRaisesRegex(ValueError, 'entire selected component'):
            self.case.load()

    def test_other_parameters_are_still_identical(self):
        self.prepare_component()
        for name, changed in [('minimum_fitness', .1), ('height_yaw_candidates', 25),
                              ('graph_selection', 'greedy'), ('random_seed', 9)]:
            with self.subTest(parameter=name):
                original = vars(self.case.args).get(name, ABSENT)
                setattr(self.case.args, name, changed)
                with self.assertRaisesRegex(ValueError, 'registration parameters differ'):
                    self.case.load()
                if original is ABSENT:
                    delattr(self.case.args, name)
                else:
                    setattr(self.case.args, name, original)

    def test_runtime_component_still_verifies_excluded_cloud(self):
        excluded = self.case.nodes[2].cloud
        self.prepare_component()
        excluded.write_bytes(b'changed excluded original cloud')
        with self.assertRaisesRegex(ValueError, 'station cloud: checksum mismatch'):
            self.case.load()

    def test_runtime_component_cannot_rewrite_raw_evidence_or_station_identity(self):
        _, _, subset = self.prepare_component()
        original = json.loads(subset.read_text())
        for change in ['source_provenance', 'physical_station_id', 'visibility']:
            with self.subTest(change=change):
                value = copy.deepcopy(original)
                station = value['stations'][0]
                if change == 'source_provenance':
                    station[change]['pointcloud_frame_sha256'] = ['0' * 64]
                elif change == 'visibility':
                    station[change] = {'raw_frame_sha256': '0' * 64}
                else:
                    station[change] = 'different_stop'
                fixture.write_json(subset, value)
                setattr(self.case.args, RUNTIME, {str(subset): fixture.sha(subset)})
                with self.assertRaisesRegex(ValueError, 'component station content'):
                    self.case.load()

    def test_whole_connected_component_preserves_failed_pairs_and_alternatives(self):
        case = self.case
        audit = json.loads(case.audit_path.read_text())
        audit['pair_results'][0]['metrics']['_accepted_hypotheses'] = [fixture.metric(1.), fixture.metric(2.)]
        audit['pair_results'].append({'target': 0, 'source': 2, 'kind': 'loop',
            'target_label': case.labels[0], 'source_label': case.labels[2], 'metrics': fixture.metric(3.)})
        self.repin_audit(audit)
        self.prepare_component(indices=(0, 1, 2))
        rows, searches, provenance = case.load()
        self.assertEqual(len(rows), 3)
        self.assertFalse(rows[1]['metrics']['accepted'])
        self.assertEqual(rows[1]['metrics']['rejection_reasons'], ['fitness'])
        self.assertEqual([m['transform'][0, 3] for m in rows[0]['metrics']['_accepted_hypotheses']], [1., 2.])
        self.assertEqual(searches, [])
        self.assertEqual(provenance['component']['excluded_labels'], [])

    def test_noncomponent_runtime_comparison_keeps_original_contract(self):
        case = self.case
        runtime = {str(case.manifest): fixture.sha(case.manifest)}
        self.old_runtime(runtime)
        setattr(case.args, RUNTIME, runtime)
        _, _, provenance = case.load()
        self.assertNotIn('component', provenance)
        setattr(case.args, RUNTIME, {})
        with self.assertRaisesRegex(ValueError, 'registration parameters differ'):
            case.load()

    def test_legacy_component_without_either_runtime_map_is_unchanged(self):
        self.case.component([0, 1])
        _, _, provenance = self.case.load()
        self.assertNotIn('runtime_station_manifest_binding', provenance['component'])


if __name__ == '__main__':
    unittest.main()
