import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervisor as s


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / 'build'
        self.project = self.root / 'project'
        self.data = self.root / 'data'
        self.excluded = self.root / 'excluded'
        self.calls = []
        self.fail_prepare = self.fail_verify = self.fail_move = False
        self.interrupt = False
        self.next_status = 'complete'
        self.proposals = [dict(status='proposed', station_count=100,
            selection=dict(label='run/S001', bag=str(self.data / 'run/bag')))]
        self.write_report(self.output, 'failed')
        self.patch = patch.object(s, 'assert_build_stopped')
        self.patch.start(); self.addCleanup(self.patch.stop)

    @staticmethod
    def write_report(output, status):
        output.mkdir(parents=True, exist_ok=True)
        (output / 'build_report.json').write_text(json.dumps(dict(
            status=status, stage='complete' if status == 'complete' else 'registration')))

    def plan(self, report, **kwargs):
        self.calls.append(('plan', kwargs))
        return self.proposals.pop(0)

    def prepare(self, report, exclude, package, **kwargs):
        self.calls.append(('prepare', exclude))
        if self.fail_prepare:
            raise ValueError('invalid journal')
        package.mkdir(parents=True)
        return package / 'manifest.json'

    def verify(self, package, output, **kwargs):
        self.calls.append(('verify', output))
        if self.fail_verify:
            raise ValueError('parameter mismatch')
        return [str(output)], {'ORIGINAL': 'unchanged'}

    def move(self, selection, **kwargs):
        self.calls.append(('move', selection))
        if self.fail_move:
            raise ValueError('raw checksum mismatch')
        return dict(status='quarantined', source=selection['bag'])

    def run_child(self, command, env):
        self.calls.append(('run', env))
        if self.interrupt:
            raise KeyboardInterrupt
        self.write_report(Path(command[0]), self.next_status)
        return 0 if self.next_status == 'complete' else 1

    def execute(self, **kwargs):
        return s.supervise(self.output, project=self.project, data_root=self.data,
            excluded_root=self.excluded,
            dependencies=(self.plan, self.move, self.prepare, self.verify),
            runner=self.run_child, **kwargs)

    def audit(self):
        return json.loads((self.root / 'build_auto_recovery/recovery_report.json').read_text())

    def test_verified_package_precedes_move_and_rerun(self):
        self.assertEqual(self.execute(), 0)
        self.assertEqual([c[0] for c in self.calls], ['plan', 'prepare', 'verify', 'move', 'run'])
        a = self.audit()
        self.assertEqual(a['final_output'], str(self.root / 'build_auto01'))
        self.assertTrue(a['coverage_changed'])
        self.assertFalse(a['quality_thresholds_changed'])
        self.assertEqual(a['independent_validation'], 'not_run')
        self.assertFalse(a['release_approved'])

    def test_chain_rejection_checks_cumulative_limit_before_second_move(self):
        self.next_status = 'failed'
        self.proposals.append(dict(status='blocked', reason='limit'))
        self.assertEqual(self.execute(), 1)
        kwargs = [c[1] for c in self.calls if c[0] == 'plan'][-1]
        self.assertEqual(kwargs['initial_station_count'], 100)
        self.assertEqual(len(kwargs['excluded_history']), 1)
        self.assertEqual(sum(c[0] == 'move' for c in self.calls), 1)

    def test_prepare_failure_leaves_bags_alone(self):
        self.fail_prepare = True
        self.assertEqual(self.execute(), 1)
        self.assertEqual([c[0] for c in self.calls], ['plan', 'prepare'])

    def test_runtime_verification_failure_leaves_bags_alone(self):
        self.fail_verify = True
        self.assertEqual(self.execute(), 1)
        self.assertNotIn('move', [c[0] for c in self.calls])

    def test_move_failure_never_launches_next_builder(self):
        self.fail_move = True
        self.assertEqual(self.execute(), 1)
        self.assertNotIn('run', [c[0] for c in self.calls])

    def test_ambiguous_diagnosis_stops(self):
        self.proposals = [dict(status='blocked', reason='ambiguous')]
        self.assertEqual(self.execute(), 1)
        self.assertEqual([c[0] for c in self.calls], ['plan'])

    def test_running_report_never_triggers_policy(self):
        self.write_report(self.output, 'running')
        self.assertEqual(self.execute(), 1)
        self.assertEqual(self.calls, [])

    def test_fusion_failure_never_triggers_policy(self):
        (self.output / 'build_report.json').write_text('{"status":"failed","stage":"fusion"}')
        self.assertEqual(self.execute(), 1)
        self.assertEqual(self.calls, [])

    def test_success_never_removes_more(self):
        self.write_report(self.output, 'complete')
        self.assertEqual(self.execute(), 0)
        self.assertEqual(self.calls, [])

    def test_initial_child_interruption_never_removes(self):
        (self.output / 'build_report.json').unlink(); self.output.rmdir()
        self.interrupt = True
        self.assertEqual(self.execute(initial_command=['unused']), 130)
        self.assertEqual([c[0] for c in self.calls], ['run'])
        self.assertEqual(self.audit()['status'], 'interrupted')

    def test_stop_after_prepare_never_removes(self):
        old = self.verify
        def verify(*args, **kwargs):
            command = old(*args, **kwargs)
            (self.root / 'build_auto_recovery/STOP').touch()
            return command
        self.verify = verify
        self.assertEqual(self.execute(), 130)
        self.assertNotIn('move', [c[0] for c in self.calls])

    def test_second_supervisor_cannot_restart_audit(self):
        self.execute()
        with self.assertRaisesRegex(ValueError, 'audit already exists'):
            self.execute()

    def test_lock_is_exclusive(self):
        with s.recovery_lock(self.root / 'lock'):
            with self.assertRaisesRegex(ValueError, 'another recovery'):
                with s.recovery_lock(self.root / 'lock'):
                    self.fail('second owner')

    def test_limits_cannot_be_relaxed_from_cli(self):
        for options in (dict(max_exclusions=6), dict(max_fraction=.1), dict(max_fraction=0)):
            with self.assertRaises(ValueError):
                self.execute(**options)

    def test_watch_signal_exit_never_triggers_policy(self):
        with patch.object(s, '_unit_state', return_value=dict(ActiveState='failed', Result='signal')):
            self.assertEqual(self.execute(wait_unit='example.service'), 1)
        self.assertEqual(self.calls, [])

    def test_watch_oom_never_triggers_policy(self):
        with patch.object(s, '_unit_state', return_value=dict(ActiveState='failed', Result='oom-kill')):
            self.assertEqual(self.execute(wait_unit='example.service'), 1)
        self.assertEqual(self.calls, [])

    def test_watch_success_with_stale_failure_never_triggers_policy(self):
        state = dict(ActiveState='inactive', Result='success', ExecMainCode='1',
                     ExecMainStatus='0', ExecStart='argv[]=build ' + str(self.output) + ' ;')
        with patch.object(s, '_unit_state', return_value=state):
            self.assertEqual(self.execute(wait_unit='example.service'), 1)
        self.assertEqual(self.calls, [])

    def test_watch_wrong_output_is_rejected(self):
        state = dict(ActiveState='failed', Result='exit-code', ExecMainCode='1',
                     ExecMainStatus='1', ExecStart='argv[]=build /another/output ;')
        with patch.object(s, '_unit_state', return_value=state):
            self.assertEqual(self.execute(wait_unit='example.service'), 1)
        self.assertEqual(self.calls, [])

    def test_watch_normal_failure_can_recover(self):
        state = dict(ActiveState='failed', Result='exit-code', ExecMainCode='1',
                     ExecMainStatus='1', ExecStart='argv[]=build ' + str(self.output) + ' ;')
        with patch.object(s, '_unit_state', return_value=state):
            self.assertEqual(self.execute(wait_unit='example.service'), 0)

    def test_owned_child_success_with_failed_report_cannot_delete(self):
        (self.output / 'build_report.json').unlink(); self.output.rmdir()
        def misleading(command, env):
            self.write_report(self.output, 'failed')
            return 0
        self.run_child = misleading
        self.assertEqual(self.execute(initial_command=['unused']), 1)
        self.assertEqual(self.calls, [])

    def test_worker_alive_blocks_before_planning(self):
        with patch.object(s, 'assert_build_stopped', side_effect=ValueError('still running')):
            self.assertEqual(self.execute(), 1)
        self.assertEqual(self.calls, [])


class BuildRunnerTests(unittest.TestCase):
    def test_signal_return_is_interruption(self):
        runner = s.BuildRunner()
        with self.assertRaises(KeyboardInterrupt):
            runner(['/bin/bash', '-c', 'exit 143'], os.environ.copy())

    def test_normal_failure_return_preserved(self):
        self.assertEqual(s.BuildRunner()(['/bin/bash', '-c', 'exit 1'], os.environ.copy()), 1)


if __name__ == '__main__':
    unittest.main()
