"""CPU-only import-worker CLI wiring; no bags or GPU work are executed."""
import contextlib
import io
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_mapping_backend_cli import BackendCliTests, PROJECT, build


class ImportWorkersCliTests(unittest.TestCase):
    def test_direct_cli_default_and_positive_integer(self):
        self.assertEqual(build.parser().parse_args(['--output-dir','unused']).import_workers,1)
        self.assertEqual(build.parser().parse_args(
            ['--output-dir','unused','--import-workers','3']).import_workers,3)
        for value in ('0','-1','1.5','nan','inf'):
            with self.subTest(value=value),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    build.parser().parse_args(['--output-dir','unused','--import-workers',value])
                self.assertEqual(failure.exception.code,2)

    def test_builder_forwards_workers_and_records_report_for_both_backends(self):
        original_parser=build.parser
        def parser_with_three_workers():
            parser=original_parser()
            parser.set_defaults(import_workers=3)
            return parser
        for backend in ('cpu','gpu'):
            with self.subTest(backend=backend):
                harness=BackendCliTests()
                self.addCleanup(harness.doCleanups)
                with patch.object(build,'parser',parser_with_three_workers):
                    commands,report=harness.simulated_build(backend)
                command=next(c for c in commands if Path(c[2]).name=='import_vehicle_bags.py')
                self.assertEqual(command[command.index('--import-workers')+1],'3')
                self.assertEqual(report['parameters']['import_workers'],3)
                registration=commands[-1]
                self.assertEqual(registration[registration.index('--registration-workers')+1],
                                 '1' if backend=='gpu' else '16')
                self.assertNotIn('--import-workers',registration)

    def print_script(self,script,backend,workers=None):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name)
        mock_env=root/'mock_metadata.sh'
        # Override only the scripts' metadata-verification Python subprocess.
        # Its here-document is discarded, so no /data scan or manifest write
        # occurs. The actual shell option parsing and COMMAND array run.
        mock_env.write_text(
            'function /usr/bin/python3() {\n'
            '  cat >/dev/null\n'
            '  printf "%s\\n" "$MOCK_MANIFEST"\n'
            '}\n')
        env=dict(os.environ)
        for key in ('IMPORT_WORKERS','REGISTRATION_WORKERS','GPU_CACHE_TARGETS'):
            env.pop(key,None)
        env.update(BACKEND=backend,BASH_ENV=str(mock_env),MOCK_MANIFEST=str(root/'manifest.json'))
        if workers is not None:env['IMPORT_WORKERS']=workers
        return subprocess.run(['bash',str(PROJECT/'scripts'/script),'--print-command',str(root/'new_output')],
            env=env,text=True,capture_output=True,check=False)

    def test_script_defaults_and_overrides_are_visible_in_print_command(self):
        for script in ('build_selected_four_runs.sh','build_campus_698.sh'):
            for backend in ('cpu','gpu'):
                for setting,expected in ((None,'2'),('3','3')):
                    with self.subTest(script=script,backend=backend,workers=setting):
                        result=self.print_script(script,backend,setting)
                        self.assertEqual(result.returncode,0,result.stderr)
                        command=shlex.split(result.stdout.splitlines()[-1])
                        self.assertEqual(command[command.index('--import-workers')+1],expected)
                        self.assertEqual(command[command.index('--registration-workers')+1],
                                         '1' if backend=='gpu' else '16')

    def test_scripts_reject_invalid_import_worker_count(self):
        for script in ('build_selected_four_runs.sh','build_campus_698.sh'):
            for count in ('0','-1','1.5','nan','inf'):
                with self.subTest(script=script,count=count):
                    result=self.print_script(script,'cpu',count)
                    self.assertEqual(result.returncode,2)
                    self.assertIn('IMPORT_WORKERS must be a positive integer',result.stderr)


if __name__=='__main__':
    unittest.main()
