"""Synthetic removal migration tests: no capture data or mapping run required."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import candidate_cache_migration as migration
from candidate_journal import CandidateJournal, CandidateJournalError, _encode, _hash, exact_json
from joint_registration import pair_random_seed
from visibility_evidence import object_sha256
from validation_provenance import digest
import register_stations as reg


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_encode(value) + b'\n')
    return digest(path)


def metrics(seed, x=1, accepted=True):
    transform = np.eye(4, dtype=np.float32)
    transform[0, 3] = x
    transform[1, 3] = np.float32(-0.0)
    return dict(accepted=accepted, rejection_reasons=[] if accepted else ['fitness'],
                transform=transform, information=np.eye(6, dtype=np.float64), score=.9,
                pair_random_seed=seed, hypothesis='synthetic',
                candidate_diagnostics=[{'attempt': 'unchanged', 'transform': transform.copy()}])


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'project'
        entry = self.project / 'tools/stop_go/register_stations.py'
        entry.parent.mkdir(parents=True)
        entry.write_text('def numerical():\n    return 1\n')
        self.sources = migration.source_map(self.project)
        self.policy = self.project / 'config/cache_migration_compatibility.json'
        write(self.policy, dict(schema_version=1, current_source_sha256=self.sources, approved_legacy_source_sets=[]))
        self.old = self.root / 'old'
        self.session = self.old / 'stations/session.json'
        self.import_path = self.old / 'stations/import_report.json'
        self.capture_path = self.root / 'captures.json'
        self.build_path = self.old / 'build_report.json'
        self.checkpoint = self.old / 'registration/candidate_checkpoint'
        self.stations, bags, captures = [], [], []
        for index in range(4):
            sid = f'S{index:04}'
            bag = str(self.root / 'bags' / sid)
            cloud = self.old / 'stations' / (sid + '.pcd')
            cloud.parent.mkdir(parents=True, exist_ok=True)
            cloud.write_bytes(('unique station geometry ' + sid).encode())
            hashes = [hashlib.sha256(f'{sid} raw frame {i}'.encode()).hexdigest() for i in range(5)]
            provenance = dict(schema_version=1, bag=bag,
                storage_files_sha256=[dict(name='storage.mcap', sha256=hashes[0])],
                bag_content_sha256=hashlib.sha256(('bag ' + sid).encode()).hexdigest(),
                frame_hash_scope='all_lidar_messages_before_trimming', pointcloud_frame_sha256=hashes)
            station = dict(station_id=sid, physical_station_id='run/' + sid, cloud=str(cloud),
                           cloud_sha256=digest(cloud), source_provenance=provenance)
            frames = []
            raw_dir = self.old / 'stations/visibility' / sid
            raw_dir.mkdir(parents=True)
            for frame in range(5):
                path = raw_dir / f'{frame}.npy'
                np.save(path, np.array([[2. + index, .1 * frame, 1.]], dtype=np.float32))
                frames.append(dict(file=path.name, sha256=digest(path), receipt_ns=frame * 10,
                    receipt_window=frame, raw_frame_digest=hashes[frame], serialized_payload_sha256=hashes[frame],
                    frame_id='lidar', header_stamp_ns=frame, valid_xyz_points=1))
            raw = dict(schema='stop_go_raw_visibility_v1', frame_count=5, frame_id='lidar',
                identity=dict(session='run', station_id=sid, physical_station_id='run/' + sid),
                geometry_sha256=station['cloud_sha256'], source_provenance_sha256=object_sha256(provenance),
                bag_content_sha256=provenance['bag_content_sha256'], receipt_window_ns=10,
                selected_receipt_interval_ns=[0, 40], range_filter_m=[1., 100.], frames=frames)
            path = raw_dir / 'visibility.json'
            station['visibility'] = dict(manifest=str(path), sha256=write(path, raw))
            self.stations.append(station)
            capture = dict(bag=bag, session='run', station_id=sid, physical_station_id=station['physical_station_id'])
            captures.append(capture)
            bags.append(dict(capture, source_provenance=provenance, processing=dict(source_provenance=provenance)))
        self.manifest_hash = write(self.session, dict(session='run', stations=self.stations,
            station_order=[station['station_id'] for station in self.stations]))
        capture_hash = write(self.capture_path, dict(schema_version=1, sessions={'run': 4}, bags=captures))
        import_hash = write(self.import_path, dict(status='complete', bags=bags,
            capture_manifest=dict(path=str(self.capture_path), sha256=capture_hash), manifest=str(self.capture_path),
            sessions=[dict(session='run', manifest=str(self.session), stations=4)]))
        self.parameters = dict(session=[['run', str(self.session)]], random_seed=0,
            height_yaw_candidates=24, minimum_fitness=.35, ambiguity_translation=.5, ambiguity_rotation=5.,
            _station_manifest_sha256={str(self.session): self.manifest_hash})
        self.environment = dict(test='same_environment')
        identities = [dict(index=index, label='run/' + s['station_id'], cloud=s['cloud'],
                          capture_segment_id='run:segment_1', record=s) for index, s in enumerate(self.stations)]
        files = {str(self.session): self.manifest_hash}
        for station in self.stations:
            files[station['cloud']] = station['cloud_sha256']
            files[station['visibility']['manifest']] = station['visibility']['sha256']
        self.binding = dict(schema_version=1, parameters=self.parameters, source_sha256=self.sources,
            station_identities=identities, input_files_sha256=files, environment=self.environment)
        # (2,3) appears only in repair; repeated (0,2) retry must not lose its accepted base alternative.
        self.base = [(0, 1, 1, True), (0, 2, 2, True), (0, 3, 3, False), (1, 2, 4, False), (1, 3, 5, True)]
        base_hash = self.make_journal(self.checkpoint, self.base)
        round1 = [(0, 2, 20, True), (2, 3, 23, False)]
        round2 = [(0, 2, 30, False)]
        r1 = self.make_journal(self.checkpoint / 'auto_connectivity/round_1', round1, repair=True)
        r2 = self.make_journal(self.checkpoint / 'auto_connectivity/round_2', round2, repair=True)
        rounds = []
        for index, (rows, sha) in enumerate([(round1, r1), (round2, r2)], 1):
            plans = [dict(target=a, source=b, action='add' if (a, b) == (2, 3) else 'retry',
                          height_yaw_candidates=96) for a, b, x, accepted in rows]
            rounds.append(dict(round=index, completed=len(rows), plan=dict(pairs=plans),
                checkpoint=dict(candidate_checkpoint=str(self.checkpoint / f'auto_connectivity/round_{index}'),
                    checkpoint_complete=True, checkpointed_pairs=len(rows), checkpoint_binding_sha256=sha)))
        write(self.old / 'registration/registration_failure.json', dict(status='failed', station_poses_exported=False,
            joint_selection=dict(checkpoint_complete=True, candidate_checkpoint=str(self.checkpoint),
                checkpoint_binding_sha256=base_hash, checkpointed_pairs=5, initial_scheduled_pairs=5, scheduled_pairs=6,
                auto_connectivity=dict(status='search_complete', quality_thresholds_changed=False,
                                       searches_completed=3, rounds=rounds))))
        self.build = dict(status='failed', stage='registration', output=str(self.old),
            parameters=dict(minimum_fitness=.35, height_yaw_candidates=24),
            source_sha256={'stop_go/register_stations.py': self.sources['tools/stop_go/register_stations.py']},
            import_report=str(self.import_path), import_report_sha256=import_hash,
            source_manifest_sha256={str(self.session): self.manifest_hash},
            commands=[['python', '-u', str(entry)]])
        write(self.build_path, self.build)

    def make_journal(self, path, specs, repair=False):
        schedule, rows = [], []
        for a, b, x, accepted in specs:
            seed = pair_random_seed(0, 'run/' + self.stations[a]['station_id'], 'run/' + self.stations[b]['station_id'])
            task = dict(target=self.stations[a]['cloud'], source=self.stations[b]['cloud'], seed=seed,
                        similarity=.5, motion_prior=None)
            if repair:
                task['height_yaw_candidates'] = 96
            kind = 'auto_connectivity' if repair else 'sequential'
            schedule.append(dict(target=a, source=b, kind=kind, task=task))
            rows.append(dict(target=a, source=b, kind=kind, target_label='run/' + self.stations[a]['station_id'],
                             source_label='run/' + self.stations[b]['station_id'], metrics=metrics(seed, x, accepted)))
        with CandidateJournal(path, dict(self.binding, schedule=schedule)) as journal:
            for index, row in enumerate(rows):
                journal.append(index, row)
            return journal.binding_sha256

    def prepare(self, excludes=None):
        return migration.prepare_migration(self.build_path,
            excludes or [self.stations[1]['source_provenance']['bag']], self.root / 'package',
            self.policy, current_project=self.project)

    def runtime(self, path):
        manifest = json.loads(path.read_text())
        args = argparse.Namespace(**copy.deepcopy(self.parameters))
        args.session = [('run', Path(next(iter(manifest['station_manifest_sha256']))))]
        args._station_manifest_sha256 = manifest['station_manifest_sha256']
        args.migrated_candidate_cache = path
        args.migrated_candidate_cache_sha256 = digest(path)
        args.output_dir = self.root / 'new-registration'
        nodes = [SimpleNamespace(index=index, session='run', station_id=s['station_id'],
                 physical_station_id=s['physical_station_id'], cloud=Path(s['cloud']),
                 visibility_record={k: v for k, v in s.items() if k != 'session'},
                 manifest_dir=Path(next(iter(manifest['station_manifest_sha256']))).parent,
                 order_index=index) for index, s in enumerate(manifest['retained_stations'])]
        return manifest, args, nodes, dict(enumerate(manifest['labels']))

    def load(self, path, args=None):
        manifest, default_args, nodes, labels = self.runtime(path)
        state, cache = {}, SimpleNamespace(verify_visibility=lambda: None)
        with patch.object(migration, 'PROJECT', self.project), patch.object(migration, '_runtime_environment', return_value=self.environment):
            rows = migration.load_migrated_pairs(reg, nodes, labels, args or default_args, state, cache)
        return rows, state, cache

    def test_exact_projection_retains_failed_rows_and_merges_repeated_retries(self):
        path = self.prepare()
        manifest = migration.verify_cache_migration(path, current_project=self.project)
        self.assertEqual(manifest['labels'], ['run/S0000', 'run/S0002', 'run/S0003'])
        self.assertEqual(manifest['retained_attempts'], 5)
        self.assertEqual(manifest['retained_pair_count'], 3)
        self.assertEqual([r['incident_removed'] for r in manifest['phase_counts']], [3, 0, 0])
        rows, state, unused = self.load(path)
        self.assertEqual([(row['target'], row['source']) for row in rows], [(0, 1), (0, 2), (1, 2)])
        retry = rows[0]['metrics']
        self.assertEqual(len(retry['_accepted_hypotheses']), 2)
        self.assertEqual([float(m['transform'][0, 3]) for m in retry['_accepted_hypotheses']], [2., 20.])
        for candidate in retry['_accepted_hypotheses']:
            self.assertEqual(candidate['transform'].dtype, np.dtype('float32'))
            self.assertTrue(np.signbit(candidate['transform'][1, 3]))
            self.assertEqual(candidate['information'].dtype, np.dtype('float64'))
        self.assertFalse(rows[1]['metrics']['accepted'])
        self.assertFalse(rows[2]['metrics']['accepted'])
        self.assertIn('recovery_search', rows[2]['metrics'])
        self.assertIn('recovery_attempts', retry['recovery_attempts'][0])
        self.assertEqual(state['joint_selection']['cached_pairs'], 3)
        imported = json.loads(Path(manifest['filtered_import_report']['path']).read_text())
        self.assertEqual(imported['capture_manifest'], manifest['filtered_capture_manifest'])

    def test_unknown_exclusion_rejected_without_package(self):
        with self.assertRaisesRegex(ValueError, 'unknown exclusion'):
            self.prepare(['/unknown/bag'])
        self.assertFalse((self.root / 'package').exists())

    def test_root_and_single_node_removal_rejected(self):
        for excludes in [[self.stations[0]['source_provenance']['bag']],
                         [s['source_provenance']['bag'] for s in self.stations[1:]]]:
            with self.assertRaises(ValueError):
                self.prepare(excludes)

    def test_missing_raw_frame_fails_closed(self):
        Path(self.stations[2]['visibility']['manifest']).with_name('2.npy').unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        self.assertFalse((self.root / 'package/manifest.json').exists())

    def test_changed_geometry_fails_closed(self):
        Path(self.stations[2]['cloud']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.prepare()

    def test_corrupt_complete_record_fails_closed(self):
        path = self.checkpoint / 'candidates.jsonl'
        raw = path.read_bytes().replace(b'"index":0', b'"index":1', 1)
        path.write_bytes(raw)
        with self.assertRaisesRegex(CandidateJournalError, 'nonconsecutive|checksum'):
            self.prepare()
        self.assertFalse((self.root / 'package/manifest.json').exists())

    def test_valid_checksum_swapped_direction_rejected(self):
        metadata = json.loads((self.checkpoint / 'metadata.json').read_text())
        raw = [json.loads(line) for line in (self.checkpoint / 'candidates.jsonl').read_text().splitlines()]
        raw[0]['row']['target'], raw[0]['row']['source'] = raw[0]['row']['source'], raw[0]['row']['target']
        previous = metadata['binding_sha256']
        output = []
        for index, record in enumerate(raw):
            payload = dict(index=index, row=record['row'], previous_sha256=previous)
            previous = _hash(payload)
            output.append(_encode(dict(payload, sha256=previous)) + b'\n')
        (self.checkpoint / 'candidates.jsonl').write_bytes(b''.join(output))
        with self.assertRaisesRegex(ValueError, 'identity/direction/seed'):
            self.prepare()

    def test_changed_numerical_parameter_rejected(self):
        path = self.prepare()
        unused, args, nodes, labels = self.runtime(path)
        args.minimum_fitness = .01
        with self.assertRaisesRegex(ValueError, 'numerical registration parameter'):
            self.load(path, args)

    def test_direct_loader_refuses_output_inside_package_or_original_bag(self):
        path = self.prepare()
        unused, args, nodes, labels = self.runtime(path)
        for output in [path.parent / 'nested-output',
                       Path(self.stations[2]['source_provenance']['bag']) / 'nested-output',
                       Path(self.stations[1]['source_provenance']['bag']) / 'nested-output']:
            args.output_dir = output
            with self.assertRaisesRegex(ValueError, 'registration output must be separate'):
                self.load(path, args)

    def test_changed_current_source_rejected(self):
        path = self.project / 'tools/stop_go/register_stations.py'
        path.write_text('def numerical():\n    return 2\n')
        with self.assertRaisesRegex(ValueError, 'current sources differ'):
            self.prepare()

    def test_edited_package_parameters_not_authority(self):
        path = self.prepare()
        data = json.loads(path.read_text())
        data['build_parameters']['minimum_fitness'] = .01
        write(path, data)
        with self.assertRaisesRegex(ValueError, 'parameters/environment differ'):
            migration.verify_cache_migration(path, current_project=self.project)

    def test_missing_completed_repair_round_rejected(self):
        import shutil
        shutil.rmtree(self.checkpoint / 'auto_connectivity/round_2')
        with self.assertRaisesRegex(ValueError, 'missing or unexpected completed'):
            self.prepare()

    def test_export_verifier_detects_late_geometry_change(self):
        path = self.prepare()
        rows, state, cache = self.load(path)
        Path(self.stations[2]['cloud']).write_bytes(b'changed after cache load')
        with patch.object(migration, 'PROJECT', self.project), patch.object(migration, '_runtime_environment', return_value=self.environment):
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                state['_visibility_verifier']()

    def test_buffered_reader_exclusive_lock_and_torn_tail(self):
        with migration.BufferedJournal(self.checkpoint) as first:
            with self.assertRaisesRegex(ValueError, 'locked'):
                with migration.BufferedJournal(self.checkpoint):
                    pass
            self.assertEqual(len(list(first)), 5)
        path = self.checkpoint / 'candidates.jsonl'
        with path.open('ab') as stream:
            stream.write(b'partial tail')
        before = path.read_bytes()
        with migration.BufferedJournal(self.checkpoint) as reader:
            self.assertEqual(len(list(reader)), 5)
            self.assertEqual(reader.receipt['torn_tail_bytes'], 12)
        self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
