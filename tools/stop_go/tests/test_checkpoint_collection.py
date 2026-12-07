import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint_collection as cc
import joint_registration as joint
from candidate_journal import CandidateJournalError


class CheckpointCollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.nodes = [NS(index=i, cloud=self.root / f'{i}.pcd', visibility_record={}) for i in range(2)]
        for node in self.nodes:
            node.cloud.write_text(str(node.index))
        self.labels = {0: 'run/S0', 1: 'run/S1'}
        self.schedule = [(self.nodes[0], self.nodes[1], f'kind{i}', 0.5) for i in range(3)]
        self.tasks = [dict(seed=i, target=str(self.nodes[0].cloud), source=str(self.nodes[1].cloud)) for i in range(3)]
        self.args = NS(output_dir=self.root / 'first', candidate_checkpoint_dir=None,
                       resume_candidate_checkpoint=None, session=[], fine_voxel=0.15)
        self.binding = dict(parameters=dict(fine_voxel=0.15), schedule=self.tasks)
        self.called = []
        self.closed = 0

    def collector(self, reg, cache, args, tasks):
        try:
            for task in tasks:
                self.called.append(task['seed'])
                yield dict(accepted=True, rejection_reasons=[], pair_random_seed=task['seed'],
                           transform=np.eye(4), information=np.eye(6), score=float(task['seed']))
        finally:
            self.closed += 1

    def run_collection(self, args=None, collector=None, state=None):
        return cc.collect_checkpointed(None, None, args or self.args, self.nodes,
            self.schedule, self.tasks, self.labels, state or {'joint_selection': {}},
            collector or self.collector)

    def test_interrupted_prefix_resumes_only_missing_pairs_without_changing_source(self):
        with patch.object(cc, 'make_binding', return_value=self.binding):
            it = self.run_collection()
            first = next(it)
            second = next(it)
            it.close()
            self.assertEqual(self.closed, 1)
            source = self.args.output_dir / 'candidate_checkpoint'
            before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()}
            args = copy.copy(self.args)
            args.output_dir = self.root / 'resumed'
            args.resume_candidate_checkpoint = source
            state = {'joint_selection': {}}
            actual = list(self.run_collection(args, state=state))
            self.assertEqual(self.called, [0, 1, 2])
            self.assertEqual([r['metrics']['pair_random_seed'] for r in actual], [0, 1, 2])
            np.testing.assert_array_equal(actual[0]['metrics']['transform'], first['metrics']['transform'])
            np.testing.assert_array_equal(actual[1]['metrics']['information'], second['metrics']['information'])
            self.assertEqual(state['joint_selection']['cached_pairs'], 2)
            self.assertTrue(state['joint_selection']['checkpoint_complete'])
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()})

    def test_invalid_binding_cannot_reuse_prefix(self):
        with patch.object(cc, 'make_binding', return_value=self.binding):
            list(self.run_collection())
        args = copy.copy(self.args)
        args.output_dir = self.root / 'different'
        args.resume_candidate_checkpoint = self.args.output_dir / 'candidate_checkpoint'
        changed = dict(self.binding, parameters=dict(fine_voxel=0.3))
        with patch.object(cc, 'make_binding', return_value=changed), self.assertRaises(CandidateJournalError):
            list(self.run_collection(args))
        self.assertEqual(self.called, [0, 1, 2])

    def test_short_collector_is_not_marked_complete(self):
        def short(*unused):
            yield dict(accepted=False, rejection_reasons=['synthetic'], pair_random_seed=0)
        state = {'joint_selection': {}}
        with patch.object(cc, 'make_binding', return_value=self.binding), self.assertRaisesRegex(ValueError, 'incomplete'):
            list(self.run_collection(collector=short, state=state))
        self.assertNotIn('checkpoint_complete', state['joint_selection'])

    def test_input_byte_change_changes_binding(self):
        before = cc.make_binding(self.args, self.nodes, self.schedule, self.tasks, self.labels)
        self.nodes[0].cloud.write_text('modified same path')
        after = cc.make_binding(self.args, self.nodes, self.schedule, self.tasks, self.labels)
        self.assertNotEqual(before['input_files_sha256'], after['input_files_sha256'])
        changed = copy.copy(self.args)
        changed.output_dir = self.root / 'other'
        changed.resume_candidate_checkpoint = self.root / 'earlier'
        self.assertEqual(after, cc.make_binding(changed, self.nodes, self.schedule, self.tasks, self.labels))

    def test_effective_tbb_limit_and_environment_are_checkpoint_bound(self):
        import open3d
        with patch.object(open3d.utility, 'get_max_threads', return_value=1, create=True), \
             patch.dict(os.environ, {'OMP_NUM_THREADS': '1'}):
            first = cc.make_binding(self.args, self.nodes, self.schedule, self.tasks, self.labels)
        with patch.object(open3d.utility, 'get_max_threads', return_value=2, create=True), \
             patch.dict(os.environ, {'OMP_NUM_THREADS': '2'}):
            second = cc.make_binding(self.args, self.nodes, self.schedule, self.tasks, self.labels)
        self.assertEqual(first['environment']['open3d_max_threads'], 1)
        self.assertEqual(second['environment']['open3d_max_threads'], 2)
        self.assertEqual(first['environment']['thread_environment']['OMP_NUM_THREADS'], '1')
        self.assertNotEqual(first['environment'], second['environment'])

    def test_new_output_must_not_be_source_checkpoint(self):
        args = copy.copy(self.args)
        args.resume_candidate_checkpoint = args.output_dir / 'candidate_checkpoint'
        with self.assertRaisesRegex(ValueError, 'NEW destination'):
            list(self.run_collection(args))

    def test_wrong_pair_seed_must_not_be_checkpointed(self):
        def wrong(*unused):
            yield dict(accepted=False, rejection_reasons=[], pair_random_seed=12)
        with patch.object(cc, 'make_binding', return_value=self.binding), self.assertRaisesRegex(ValueError, 'seed differs'):
            list(self.run_collection(collector=wrong))

    def test_valid_checksum_does_not_authorize_wrong_pair_seed(self):
        from candidate_journal import CandidateJournal
        source = self.root / 'wrong-source'
        row = cc._row(self.schedule, self.labels, 0, dict(accepted=False, pair_random_seed=12))
        with CandidateJournal(source, self.binding) as journal:
            journal.append(0, row)
        args = copy.copy(self.args)
        args.resume_candidate_checkpoint = source
        with patch.object(cc, 'make_binding', return_value=self.binding), self.assertRaisesRegex(ValueError, 'seed differs'):
            list(self.run_collection(args))
        self.assertEqual(self.called, [])

    def test_prepared_mismatch_is_fatal_not_an_ordinary_rejected_pair(self):
        class PreparedError(RuntimeError):
            pass
        def register(*args, **kwargs):
            raise PreparedError('coarse inputs changed')
        reg = NS(PreparedCandidateError=PreparedError, prepare_pair_candidates=lambda: None,
                 register_pair=register)
        task = dict(self.tasks[0], similarity=0.5, motion_prior=None)
        with self.assertRaises(PreparedError):
            joint._evaluate_pair(reg, None, NS(), task, prepared_candidates={})


if __name__ == '__main__':
    unittest.main()
