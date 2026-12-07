"""Small CPU-only regression cases identified by independent checkpoint review."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'project/tools/stop_go'))
import checkpoint_collection as cc
import joint_registration as joint


class CheckpointReview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.nodes = [NS(index=i, cloud=self.root / str(i), visibility_record={}) for i in range(2)]
        self.labels = {0: 'run/S0', 1: 'run/S1'}
        self.schedule = [(self.nodes[0], self.nodes[1], 'adjacent', .5)]
        self.tasks = [dict(seed=123, target=str(self.nodes[0].cloud), source=str(self.nodes[1].cloud))]
        self.args = NS(output_dir=self.root / 'new', candidate_checkpoint_dir=None,
                       resume_candidate_checkpoint=None, resume_candidates=None)

    def collect(self, collector):
        return cc.collect_checkpointed(None, None, self.args, self.nodes, self.schedule,
            self.tasks, self.labels, {'joint_selection': {}}, collector)

    def test_wrong_pair_seed_rejected_before_acknowledgment(self):
        def wrong(*unused):
            yield dict(accepted=False, rejection_reasons=[], pair_random_seed=124)
        with patch.object(cc, 'make_binding', return_value={'bound': True}):
            with self.assertRaises((ValueError, RuntimeError)):
                list(self.collect(wrong))

    def test_boolean_seed_is_not_an_integer_identity(self):
        self.tasks[0]['seed'] = 1
        def wrong(*unused):
            yield dict(accepted=False, rejection_reasons=[], pair_random_seed=True)
        with patch.object(cc, 'make_binding', return_value={'bound': True}):
            with self.assertRaises((ValueError, RuntimeError)):
                list(self.collect(wrong))

    def test_uncheckpointed_short_sequence_is_rejected(self):
        self.args.output_dir = None
        def short(*unused):
            return
            yield
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            list(self.collect(short))

    def test_consumer_failure_closes_producer_even_if_retained(self):
        closed = []
        def producer():
            try:
                yield dict(target=0, source=1, kind='adjacent',
                           metrics=dict(accepted=False, rejection_reasons=[]))
            finally:
                closed.append(True)
        retained = producer()
        self.addCleanup(retained.close)
        def fail(*unused):
            raise RuntimeError('synthetic consumer error')
        reg = NS(descriptor_similarity=lambda *unused: .5, attempt_record=fail)
        cache = NS(descriptor=lambda path: None)
        with patch.object(joint, 'pair_schedule', return_value=self.schedule), \
             patch.object(cc, 'collect_checkpointed', return_value=retained):
            with self.assertRaisesRegex(RuntimeError, 'synthetic consumer error'):
                joint.collect_and_select(reg, self.nodes, {}, {}, cache, {}, self.labels,
                                         self.args, {'attempts': []})
        self.assertEqual(closed, [True])


if __name__ == '__main__':
    unittest.main()
