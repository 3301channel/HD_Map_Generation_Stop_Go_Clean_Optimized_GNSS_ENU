import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint_registration as joint
import register_stations as reg


class MigratedRegistrationAdapterTests(unittest.TestCase):
    def test_cache_branch_bypasses_search_but_keeps_joint_rejection(self):
        nodes = [NS(index=i, session='run', station_id=f'S{i}', cloud=Path(f'{i}.pcd')) for i in range(2)]
        labels = {i: f'run/S{i}' for i in range(2)}
        metric = dict(accepted=True, rejection_reasons=[], transform=np.eye(4),
                      information=np.eye(6), fitness=.8, rmse=.04)
        row = dict(target=0, source=1, kind='cross_session_descriptor', metrics=metric)
        state = {'attempts': []}
        args = NS(migrated_candidate_cache=Path('manifest.json'), registration_workers=1,
                  coarse_workers=2, auto_connectivity=False, output_dir=None,
                  stable_structure_constraints=False, ray_consistency=False)
        cache = Mock()
        fake_reg = NS(attempt_record=lambda *a: {'pending': True})
        def loader(*_):
            state['joint_selection'].update(scheduled_pairs=1, cached_pairs=1)
            return [row]
        fake_module = NS(load_migrated_pairs=Mock(side_effect=loader))
        with patch.dict(sys.modules, candidate_cache_migration=fake_module), \
                patch.object(joint, 'collect_pair_metrics') as collector, \
                patch.object(joint, 'pair_schedule') as schedule, \
                patch.object(joint, 'make_model_refiner', return_value='refiner'), \
                patch('joint_hypotheses.solve_joint', return_value=(None, [], {'status': 'test_rejection'})) as solver:
            self.assertEqual(joint.collect_and_select(
                fake_reg, nodes, {}, {}, cache, {}, labels, args, state), (None, []))
        fake_module.load_migrated_pairs.assert_called_once()
        collector.assert_not_called()
        schedule.assert_not_called()
        cache.descriptor.assert_not_called()
        self.assertIs(solver.call_args.args[1][0]['metrics'], metric)
        self.assertEqual(state['joint_selection']['status'], 'test_rejection')
        self.assertEqual(set(state['pending']), {(0, 1)})

    def test_cli_requires_bound_manifest_and_independent_gates(self):
        base = ['register_stations.py', '--session', 'run=/missing/stations.json',
                '--output-dir', '/tmp/never_created_by_migration_cli_test',
                '--migrated-candidate-cache', '/missing/manifest.json']
        valid = ['--migrated-candidate-cache-sha256', '0' * 64,
                 '--graph-selection', 'joint', '--initialization', 'overlap',
                 '--visibility-source', 'raw-frames', '--ray-consistency']
        cases = [([], 'manifest and SHA256'),
                 (valid + ['--no-ray-consistency'], 'raw-frame ray consistency'),
                 (valid + ['--graph-selection', 'incremental'], 'joint overlap'),
                 (valid + ['--resume-candidate-checkpoint', '/old'], 'other recovery modes')]
        for extra, message in cases:
            with self.subTest(message=message), patch.object(sys, 'argv', base + extra):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_error:
                    reg.main()
                self.assertEqual(exit_error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
