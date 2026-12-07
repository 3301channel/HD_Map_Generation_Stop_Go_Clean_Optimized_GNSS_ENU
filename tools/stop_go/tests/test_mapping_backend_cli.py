"""CPU-only CLI/wiring checks. Child mapping commands are all simulated."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
PROJECT = TOOLS.parents[1]
sys.path.insert(0,str(TOOLS))
import build_vehicle_map as build


class BackendCliTests(unittest.TestCase):
    def test_cpu_defaults_and_cache_limit(self):
        args=build.parser().parse_args(['--output-dir','unused'])
        self.assertEqual(args.backend,'cpu')
        self.assertEqual(args.registration_workers,1)
        self.assertEqual(args.gpu_cache_targets,4)
        for invalid in ('0','-1','1.5','nan','inf'):
            with self.subTest(invalid=invalid),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    build.parser().parse_args(['--output-dir','unused','--gpu-cache-targets',invalid])
                self.assertEqual(result.exception.code,2)

    def test_invalid_backend(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            build.parser().parse_args(['--output-dir','unused','--backend','cuda'])

    def test_gpu_worker_guard_precedes_input_and_output_access(self):
        stderr=io.StringIO()
        argv=['build_vehicle_map.py','/not/a/bag','--output-dir','/not/an/output',
              '--backend','gpu','--registration-workers','16']
        with patch.object(sys,'argv',argv),contextlib.redirect_stderr(stderr),self.assertRaises(SystemExit) as result:
            build.main()
        self.assertEqual(result.exception.code,2)
        self.assertIn('--backend gpu requires --registration-workers 1',stderr.getvalue())
        self.assertNotIn('input does not exist',stderr.getvalue())

    def test_help_does_not_need_gpu_runtime(self):
        result=subprocess.run([sys.executable,'-B',str(TOOLS/'build_vehicle_map.py'),'--help'],
            text=True,capture_output=True,check=False)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--backend {cpu,gpu}',result.stdout)
        self.assertIn('--gpu-cache-targets',result.stdout)

    def test_cpu_master_rejects_hidden_cuda_override(self):
        stderr=io.StringIO()
        argv=['build_vehicle_map.py','/not/a/bag','--output-dir','/not/an/output',
              '--backend','cpu','--validation-backend','cuda-f64']
        with patch.object(sys,'argv',argv),contextlib.redirect_stderr(stderr),self.assertRaises(SystemExit) as result:
            build.main()
        self.assertEqual(result.exception.code,2)
        self.assertIn('GPU validation requires --backend gpu',stderr.getvalue())
        self.assertNotIn('input does not exist',stderr.getvalue())

    def simulated_build(self,backend,*,preflight_fails=False):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name)
        here=root/'tools'/'stop_go';here.mkdir(parents=True)
        common=root/'tools'/'hdmap_common';common.mkdir()
        for name in ('build_vehicle_map.py','ray_cuda.cu','libray_cuda.so','build_ray_kernel.sh'):
            (here/name).write_text('fixture only, never executed\n')
        (common/'poses.py').write_text('fixture only\n')
        manifest=root/'input.json';manifest.write_text('{}')
        output=root/'output'
        commands=[]
        class FakeProcess:
            def __init__(self,command,**kwargs):
                commands.append(command)
                script=Path(command[2]).name
                self.code=1 if script=='mapping_backend.py' and preflight_fails else 0
                self.stdout=iter(['simulated command; no points or CUDA processed\n'])
                if script=='import_vehicle_bags.py':
                    stage=Path(command[command.index('--output-dir')+1]);stage.mkdir()
                    stations=stage/'station_clouds.json'
                    stations.write_text(json.dumps({'stations':[
                        {'source_provenance':{'bag_content_sha256':'capture_a'}},
                        {'source_provenance':{'bag_content_sha256':'capture_b'}}]}))
                    (stage/'import_report.json').write_text(json.dumps({
                        'sessions':[{'session':'run_test','manifest':str(stations)}]}))
                elif script=='capture_segments.py':
                    imported=Path(command[command.index('--import-report')+1])
                    stage=Path(command[command.index('--output')+1])
                    stage.write_text(json.dumps({'bindings':{'import_report':{'path':str(imported),
                        'sha256':build.digest(imported)},'anchors':None},
                        'sessions':[{'planning_segments':1}],'boundaries':[]}))
                elif script=='register_stations.py':
                    stage=Path(command[command.index('--output-dir')+1]);stage.mkdir()
                    # Stop at the controlled registration fixture; fusion must
                    # never execute and no real registration is performed.
                    (stage/'registration_report.json').write_text(json.dumps(
                        {'optimizer_success':False,'nodes':2}))
                elif script not in ('mapping_backend.py',):
                    raise AssertionError('unexpected mapping subprocess')
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def wait(self,*args,**kwargs):return self.code
            def terminate(self):pass
            def kill(self):pass
        imports=types.ModuleType('import_vehicle_bags')
        imports.resolve_road_network=lambda *args:(None,None)
        imports.discover_bags=lambda *args,**kwargs: []
        road=types.ModuleType('road_network');road.audit_coverage=lambda *args:None
        argv=['build_vehicle_map.py','--manifest',str(manifest),'--output-dir',str(output),
              '--backend',backend,'--gpu-cache-targets','3',
              '--registration-workers','1' if backend=='gpu' else '16']
        with patch.object(build,'HERE',here),patch.object(sys,'argv',argv), \
             patch.dict(sys.modules,{'import_vehicle_bags':imports,'road_network':road}), \
             patch.object(build.subprocess,'Popen',FakeProcess), \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(build.main(),1)
        return commands,json.loads((output/'build_report.json').read_text())

    def test_gpu_preflight_forwarding_and_report_binding(self):
        commands,report=self.simulated_build('gpu')
        self.assertEqual([Path(c[2]).name for c in commands],
            ['mapping_backend.py','import_vehicle_bags.py','capture_segments.py','register_stations.py'])
        self.assertEqual(commands[0][3:],['--check-gpu'])
        registration=commands[-1]
        for option,value in [('--backend','gpu'),('--validation-backend','cuda-f64'),
                             ('--gpu-cache-targets','3'),('--registration-workers','1')]:
            self.assertEqual(registration[registration.index(option)+1],value)
        self.assertEqual(report['parameters']['backend'],'gpu')
        self.assertEqual(report['validation_backend']['gpu_cache_targets'],3)
        self.assertEqual(report['gpu_preflight']['status'],'passed')
        for name in ('ray_cuda.cu','libray_cuda.so','build_ray_kernel.sh'):
            self.assertIn('stop_go/'+name,report['source_sha256'])

    def test_cpu_remains_cpu_and_never_preflights_gpu(self):
        commands,report=self.simulated_build('cpu')
        self.assertEqual([Path(c[2]).name for c in commands],
            ['import_vehicle_bags.py','capture_segments.py','register_stations.py'])
        registration=commands[-1]
        self.assertEqual(registration[registration.index('--registration-workers')+1],'16')
        self.assertEqual(registration[registration.index('--backend')+1],'cpu')
        self.assertEqual(registration[registration.index('--validation-backend')+1],'cpu')
        self.assertEqual(report['validation_backend']['cuda_scope'],[])

    def test_missing_gpu_runtime_stops_before_import(self):
        commands,report=self.simulated_build('gpu',preflight_fails=True)
        self.assertEqual([Path(c[2]).name for c in commands],['mapping_backend.py'])
        self.assertEqual(report['status'],'failed')
        self.assertEqual(report['stage'],'gpu_preflight')
        self.assertIn('gpu_preflight failed',report['error'])

    def test_shell_rejects_invalid_backend_before_metadata_scan(self):
        for script in ('build_selected_four_runs.sh','build_campus_698.sh'):
            with self.subTest(script=script),tempfile.TemporaryDirectory() as temp:
                result=subprocess.run(['bash',str(PROJECT/'scripts'/script),'--print-command',str(Path(temp)/'new')],
                    env=dict(os.environ,BACKEND='bogus'),text=True,capture_output=True)
                self.assertEqual(result.returncode,2)
                self.assertIn('BACKEND must be cpu or gpu',result.stderr)
                self.assertNotIn('Pinned mapping code changed',result.stderr)

    def test_shell_gpu_worker_and_cache_guards(self):
        for env,error in [({'BACKEND':'gpu','REGISTRATION_WORKERS':'16'},'requires REGISTRATION_WORKERS=1'),
                          ({'BACKEND':'gpu','GPU_CACHE_TARGETS':'0'},'must be positive integers')]:
            for script in ('build_selected_four_runs.sh','build_campus_698.sh'):
                with self.subTest(script=script,env=env),tempfile.TemporaryDirectory() as temp:
                    result=subprocess.run(['bash',str(PROJECT/'scripts'/script),'--print-command',str(Path(temp)/'new')],
                        env=dict(os.environ,**env),text=True,capture_output=True)
                    self.assertEqual(result.returncode,2)
                    self.assertIn(error,result.stderr)


if __name__=='__main__':
    unittest.main()
