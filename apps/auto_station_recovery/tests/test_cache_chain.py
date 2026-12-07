"""Synthetic chained-cache tests; no mapping run and no production writes."""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

APP = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[3] / 'cache_migration_20261124/project'
# When installed, the real project is two directories above apps/auto_station_recovery.
if not (PROJECT / 'tools/stop_go').is_dir():
    PROJECT = APP.parents[1]
if not (PROJECT / 'tools/stop_go').is_dir():
    PROJECT = Path('/home/cnne/codex/cache_migration_20261124/project')
sys.path[:0] = [str(APP), str(PROJECT / 'tools/stop_go/tests'), str(PROJECT / 'tools/stop_go')]
import cache_chain
import candidate_cache_migration as core
from candidate_journal import CandidateJournal, CandidateJournalError
from test_candidate_cache_migration import MigrationTests, metrics, write
from joint_registration import pair_random_seed
from validation_provenance import digest
import register_stations as reg


class CacheChainTests(unittest.TestCase):
    def setUp(self):
        self.fixture = MigrationTests('test_unknown_exclusion_rejected_without_package')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.f = self.fixture
        self.root, self.project = self.f.root, self.f.project
        self.parent_path = self.f.prepare()
        self.parent = json.loads(self.parent_path.read_text())
        self.run = self.root / 'migrated-failed'
        self.build_path = self.run / 'build_report.json'
        self.build = dict(status='failed', stage='registration', output=str(self.run),
            parameters=dict(self.parent['build_parameters'], cache_migration=str(self.parent_path),
                            cache_migration_sha256=digest(self.parent_path)),
            cache_migration=dict(path=str(self.parent_path), sha256=digest(self.parent_path)),
            source_sha256=self.f.build['source_sha256'],
            import_report=self.parent['filtered_import_report']['path'],
            import_report_sha256=self.parent['filtered_import_report']['sha256'],
            source_manifest_sha256=self.parent['station_manifest_sha256'])
        self.args = copy.deepcopy(self.parent['registration_parameters'])
        self.args.update(session=[['run', next(iter(self.parent['station_manifest_sha256']))]],
            _station_manifest_sha256=self.parent['station_manifest_sha256'],
            migrated_candidate_cache=str(self.parent_path), migrated_candidate_cache_sha256=digest(self.parent_path))
        self.binding = dict(schema_version=1, parameters=self.args, source_sha256=self.f.sources,
            environment=self.f.environment, station_identities=[dict(index=i, label=self.parent['labels'][i],
                cloud=s['cloud'], capture_segment_id='new_segment',
                record={k: v for k, v in s.items() if k != 'session'}) for i, s in enumerate(self.parent['retained_stations'])],
            input_files_sha256=dict(self.parent['station_manifest_sha256']))
        for station in self.parent['retained_stations']:
            self.binding['input_files_sha256'][station['cloud']] = station['cloud_sha256']
            self.binding['input_files_sha256'][station['visibility']['manifest']] = station['visibility']['sha256']
        phases = [self.journal(1, [(0, 1, 40, True)]), self.journal(2, [(0, 1, 50, False)])]
        self.failure_path = self.run / 'registration/registration_failure.json'
        self.failure = dict(status='failed', station_poses_exported=False, joint_selection=dict(
            cached_pairs=self.parent['retained_pair_count'], initial_scheduled_pairs=self.parent['retained_pair_count'],
            scheduled_pairs=self.parent['retained_pair_count'],
            cache_migration=dict(manifest=str(self.parent_path), manifest_sha256=digest(self.parent_path),
                cached_pairs=self.parent['retained_pair_count'], retained_attempts=self.parent['retained_attempts'], graph_accepted=False),
            auto_connectivity=dict(status='search_complete', quality_thresholds_changed=False,
                graph_acceptance_still_required=True, searches_completed=2, rounds=phases)))
        write(self.failure_path, self.failure)
        write(self.build_path, self.build)

    def journal(self, number, specs):
        path = self.run / f'registration/candidate_checkpoint/auto_connectivity/round_{number}'
        schedule, rows, plan = [], [], []
        stations = self.parent['retained_stations']
        for a, b, x, accepted in specs:
            seed = pair_random_seed(0, self.parent['labels'][a], self.parent['labels'][b])
            task = dict(target=stations[a]['cloud'], source=stations[b]['cloud'], seed=seed,
                        similarity=.5, motion_prior=None, height_yaw_candidates=96)
            schedule.append(dict(target=a, source=b, kind='auto_connectivity', task=task))
            rows.append(dict(target=a, source=b, kind='auto_connectivity', target_label=self.parent['labels'][a],
                             source_label=self.parent['labels'][b], metrics=metrics(seed, x, accepted)))
            plan.append(dict(target=a, source=b, action='retry', height_yaw_candidates=96))
        with CandidateJournal(path, dict(self.binding, schedule=schedule)) as journal:
            for i, row in enumerate(rows):
                journal.append(i, row)
            binding_hash = journal.binding_sha256
        return dict(round=number, completed=len(rows), plan=dict(pairs=plan), checkpoint=dict(
            candidate_checkpoint=str(path), checkpoint_complete=True, checkpointed_pairs=len(rows),
            checkpoint_binding_sha256=binding_hash))

    def prepare(self, exclude=None, output=None):
        with patch.object(cache_chain, '_core', return_value=core):
            return cache_chain.prepare_next_migration(self.build_path,
                exclude or [self.f.stations[3]['source_provenance']['bag']], output or self.root / 'child',
                project=self.project)

    def load(self, path):
        data = core.verify_cache_migration(path, digest(path), current_project=self.project)
        args = argparse.Namespace(**copy.deepcopy(data['registration_parameters']))
        args.session = [('run', Path(next(iter(data['station_manifest_sha256']))))]
        args._station_manifest_sha256 = data['station_manifest_sha256']
        args.migrated_candidate_cache, args.migrated_candidate_cache_sha256 = path, digest(path)
        args.output_dir = self.root / 'future-build'
        nodes = [SimpleNamespace(index=i, session=s['session'], station_id=s['station_id'], cloud=s['cloud'],
            physical_station_id=s['physical_station_id'], manifest_dir=args.session[0][1].parent,
            visibility_record={k: v for k, v in s.items() if k != 'session'}) for i, s in enumerate(data['retained_stations'])]
        state, cache = {}, SimpleNamespace(verify_visibility=lambda: None)
        with patch.object(core, 'PROJECT', self.project), patch.object(core, '_runtime_environment', return_value=self.f.environment):
            rows = core.load_migrated_pairs(reg, nodes, dict(enumerate(data['labels'])), args, state, cache)
        return data, rows, state

    def test_chains_all_exact_attempts_and_keeps_root_parameters(self):
        path = self.prepare()
        data, rows, state = self.load(path)
        self.assertEqual(data['labels'], ['run/S0000', 'run/S0002'])
        self.assertEqual(data['old_to_new_node_indices'], {'0': 0, '2': 1})
        self.assertEqual([r['original_index'] for r in data['removed_stations']], [1, 3])
        self.assertEqual(data['retained_attempts'], 5)  # base + two inherited retries + two new retries
        self.assertEqual(data['retained_pair_count'], 1)
        self.assertEqual(len(data['source_journals']), 5)
        self.assertEqual(data['build_parameters'], self.parent['build_parameters'])
        self.assertEqual(data['registration_parameters'], self.parent['registration_parameters'])
        self.assertEqual(data['source_build_report'], self.parent['source_build_report'])
        self.assertEqual(data['chain_lineage'][0]['failed_build']['sha256'], digest(self.build_path))
        hypotheses = rows[0]['metrics']['_accepted_hypotheses']
        self.assertEqual([float(item['transform'][0, 3]) for item in hypotheses], [2., 20., 40.])
        self.assertTrue(all(item['transform'].dtype == np.dtype('float32') for item in hypotheses))
        self.assertTrue(all(np.signbit(item['transform'][1, 3]) for item in hypotheses))
        self.assertFalse(rows[0]['metrics']['recovery_attempts'][1]['accepted'])
        imported = json.loads(Path(data['filtered_import_report']['path']).read_text())
        self.assertEqual(imported['capture_manifest'], data['filtered_capture_manifest'])
        self.assertIn(str(self.failure_path), data['source_files_sha256'])
        self.assertIn(str(self.parent_path), data['source_files_sha256'])
        self.assertIn(str(self.run / 'registration/candidate_checkpoint/auto_connectivity/round_2/candidates.jsonl'),
                      data['source_files_sha256'])

    def test_new_retry_failure_and_incident_rows_both_preserved_or_removed(self):
        path = self.prepare(exclude=[self.f.stations[2]['source_provenance']['bag']])
        data, rows, unused = self.load(path)
        self.assertEqual(data['labels'], ['run/S0000', 'run/S0003'])
        self.assertEqual(data['retained_attempts'], 1)
        self.assertFalse(rows[0]['metrics']['accepted'])
        self.assertEqual(sum(p['incident_removed'] for p in data['phase_counts']), 6)

    def test_missing_completed_round_fails_without_complete_child(self):
        import shutil
        shutil.rmtree(self.run / 'registration/candidate_checkpoint/auto_connectivity/round_2')
        with self.assertRaisesRegex(ValueError, 'missing or unreported'):
            self.prepare()
        self.assertFalse((self.root / 'child/manifest.json').exists())

    def test_running_build_rejected(self):
        self.build['status'] = 'running'; write(self.build_path, self.build)
        with self.assertRaisesRegex(ValueError, 'completed failed registration'):
            self.prepare()

    def test_changed_numeric_gate_rejected(self):
        self.build['parameters']['minimum_fitness'] = .01; write(self.build_path, self.build)
        with self.assertRaisesRegex(ValueError, 'numerical parameter changed'):
            self.prepare()

    def test_unknown_already_removed_and_root_exclusions_rejected(self):
        for excluded in ['/unknown/bag', self.f.stations[1]['source_provenance']['bag'],
                         self.f.stations[0]['source_provenance']['bag']]:
            with self.assertRaises(ValueError):
                self.prepare([excluded])

    def test_new_journal_corruption_rejected(self):
        path = self.run / 'registration/candidate_checkpoint/auto_connectivity/round_1/candidates.jsonl'
        path.write_bytes(path.read_bytes().replace(b'"index":0', b'"index":1', 1))
        with self.assertRaisesRegex(CandidateJournalError, 'nonconsecutive'):
            self.prepare()
        self.assertFalse((self.root / 'child/manifest.json').exists())

    def test_lineage_late_mutation_rejected_by_existing_core_verifier(self):
        path = self.prepare()
        self.failure['unrelated_edit'] = True; write(self.failure_path, self.failure)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            core.verify_cache_migration(path, current_project=self.project)

    def test_parent_pin_mismatch_rejected(self):
        self.parent_path.write_text(self.parent_path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.prepare()

    def test_original_build_routes_to_existing_preparer(self):
        with patch.object(cache_chain, '_core', return_value=core):
            path = cache_chain.prepare_next_migration(self.f.build_path,
                [self.f.stations[2]['source_provenance']['bag']], self.root / 'original-route', project=self.project)
        data = core.verify_cache_migration(path, current_project=self.project)
        self.assertEqual(data['labels'], ['run/S0000', 'run/S0001', 'run/S0003'])


if __name__ == '__main__':
    unittest.main()
