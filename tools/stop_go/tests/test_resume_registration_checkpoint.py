"""Resume command safety with tiny fake artifacts; never runs registration."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import resume_registration_checkpoint as resume


class ResumeRegistrationCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='resume_command_test_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tools = self.root/'project/tools'; (self.tools/'stop_go').mkdir(parents=True)
        sources = {}
        for name in ('candidate_journal.py', 'register_stations.py', 'joint_registration.py'):
            p = self.tools/'stop_go'/name; p.write_text('# fake source, never executed\n'+name)
            sources['stop_go/'+name] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.old_output = self.root/'original-build'; self.old_output.mkdir()
        self.registration = self.old_output/'registration'
        self.checkpoint = self.registration/'candidate_checkpoint'; self.checkpoint.mkdir(parents=True)
        for name in ('metadata.json', 'candidates.jsonl', 'lock'):
            (self.checkpoint/name).write_text('{}' if name == 'metadata.json' else '')
        self.bag = self.root/'raw-bag'; self.bag.mkdir(); (self.bag/'metadata.yaml').write_text('original raw metadata\n')
        self.command = ['/usr/bin/python3', '-u', str(self.tools/'stop_go/register_stations.py'),
                        '--output-dir', str(self.registration), '--backend', 'gpu',
                        '--graph-selection', 'joint', '--initialization', 'overlap',
                        '--registration-workers', '1', '--coarse-workers', '3', '--cache-size', '80',
                        '--maximum-rmse', '.07', '--no-closed', '--ray-consistency',
                        '--session', 'run01=/fake/station_manifest_one.json',
                        '--session', 'run02=/fake/station_manifest_two.json']
        self.data = dict(status='failed', stage='registration', output=str(self.old_output),
                         input=str(self.bag), source_sha256=sources, commands=[self.command])
        self.report = self.old_output/'build_report.json'
        self.save()
        self.new_output = self.root/'new-registration'

    def save(self):
        self.report.write_text(json.dumps(self.data))

    def call(self, output=None):
        return resume.resume_command(self.report, output or self.new_output, tools_dir=self.tools)

    def test_preserves_all_numeric_session_and_worker_options_without_source_writes(self):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in [self.report, *self.checkpoint.iterdir()]}
        command = self.call()
        expected = [sys.executable, '-B', '-u', str(self.tools/'stop_go/register_stations.py'),
                    *self.command[5:], '--output-dir', str(self.new_output),
                    '--resume-candidate-checkpoint', str(self.checkpoint)]
        self.assertEqual(command, expected)
        self.assertEqual({p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}, before)
        self.assertFalse(self.new_output.exists())
        self.assertNotIn('import_vehicle_bags.py', ' '.join(command))
        self.assertNotIn('fuse_station_map.py', ' '.join(command))

    def test_custom_checkpoint_and_previous_resume_flags_are_replaced_once(self):
        custom = self.root/'custom-checkpoint'; self.checkpoint.rename(custom)
        self.command += ['--candidate-checkpoint-dir', str(custom),
                         '--resume-candidate-checkpoint', '/unused/older-prefix']
        self.save()
        command = self.call()
        self.assertNotIn('--candidate-checkpoint-dir', command)
        self.assertEqual(command.count('--resume-candidate-checkpoint'), 1)
        self.assertEqual(command[-2:], ['--resume-candidate-checkpoint', str(custom)])

    def test_build_without_native_journal_binding_is_rejected(self):
        self.data['source_sha256'].pop('stop_go/candidate_journal.py'); self.save()
        with self.assertRaisesRegex(ValueError, 'predates native pair checkpoints'):
            self.call()

    def test_missing_journal_file_is_rejected(self):
        (self.checkpoint/'candidates.jsonl').unlink()
        with self.assertRaisesRegex(ValueError, 'missing pair checkpoint'):
            self.call()

    def test_source_change_and_outside_source_path_are_rejected(self):
        source = self.tools/'stop_go/joint_registration.py'; source.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'identical source code'):
            self.call()
        self.data['source_sha256'].pop('stop_go/joint_registration.py')
        self.data['source_sha256']['../outside.py'] = 'a'*64; self.save()
        with self.assertRaisesRegex(ValueError, 'identical source code'):
            self.call()

    def test_existing_output_is_rejected_without_mutation(self):
        self.new_output.mkdir(); note=self.new_output/'keep.txt'; note.write_text('keep')
        with self.assertRaisesRegex(ValueError, 'new registration output'):
            self.call()
        self.assertEqual(note.read_text(), 'keep')

    def test_new_output_cannot_be_inside_old_output_or_raw_bag(self):
        for unsafe in (self.old_output/'new-child', self.registration/'new-child', self.bag/'new-child'):
            with self.subTest(output=unsafe), self.assertRaises(ValueError):
                self.call(unsafe)
            self.assertFalse(unsafe.exists())

    def test_zero_or_multiple_recorded_registration_commands_are_rejected(self):
        for commands in ([], [self.command, list(self.command)]):
            self.data['commands'] = commands; self.save()
            with self.assertRaisesRegex(ValueError, 'exactly one recorded registration'):
                self.call()

    def test_print_command_only_never_launches_a_subprocess(self):
        command = self.call()
        argv = ['resume_registration_checkpoint.py', '--build-report', str(self.report),
                '--output-dir', str(self.new_output), '--print-command']
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(resume, 'resume_command', return_value=command), \
             mock.patch.object(resume.subprocess, 'call') as launch, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(resume.main(), 0)
        launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
