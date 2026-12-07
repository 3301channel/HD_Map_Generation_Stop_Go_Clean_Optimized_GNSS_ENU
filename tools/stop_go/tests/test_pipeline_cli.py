"""Lightweight CPU CLI tests; registration body and child commands are mocked."""
import argparse
import ast
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import build_vehicle_map as build
import test_mapping_backend_cli as backend_test_support


def registration_cli():
    # Execute the current entry-point function itself, without importing
    # Open3D/CUDA or its numerical implementation. No copied parser logic.
    tree = ast.parse((TOOLS/'register_stations.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('assignment', 'main')]
    namespace = dict(argparse=argparse, Path=Path, np=np, sys=sys,
        o3d=types.SimpleNamespace(utility=types.SimpleNamespace(random=types.SimpleNamespace(seed=mock.Mock()))),
        run_registration=mock.Mock(return_value=0))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(TOOLS/'register_stations.py'), 'exec'), namespace)
    return namespace


class PipelineCliTests(unittest.TestCase):
    def test_default_coarse_pipeline_is_disabled(self):
        self.assertEqual(build.parser().parse_args(['--output-dir', 'unused']).coarse_workers, 0)

    def test_registration_rejects_negative_noninteger_and_incompatible_pipeline(self):
        cases = [(['--coarse-workers', '-1'], 'nonnegative'),
                 (['--coarse-workers', '1.5'], 'invalid int value'),
                 (['--coarse-workers', '2', '--backend', 'cpu', '--graph-selection', 'joint'], 'requires --backend gpu'),
                 (['--coarse-workers', '2', '--backend', 'gpu', '--registration-workers', '2', '--graph-selection', 'joint'], 'requires --backend gpu'),
                 (['--coarse-workers', '2', '--backend', 'gpu', '--graph-selection', 'incremental'], 'requires --backend gpu')]
        for extra, message in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory:
                ns = registration_cli(); output = Path(directory)/'output'; errors = io.StringIO()
                argv = ['register_stations.py', '--session', 'run01=/fake/manifest.json', '--output-dir', str(output), *extra]
                with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
                    ns['main']()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(message, errors.getvalue())
                ns['run_registration'].assert_not_called()
                self.assertFalse(output.exists())

    def test_registration_accepts_gpu_one_worker_joint_and_cpu_disabled(self):
        for backend, coarse in [('gpu', 3), ('cpu', 0)]:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                ns = registration_cli()
                argv = ['register_stations.py', '--session', 'run01=/fake/manifest.json',
                        '--output-dir', str(Path(directory)/'output'), '--backend', backend,
                        '--registration-workers', '1', '--coarse-workers', str(coarse),
                        '--graph-selection', 'joint', '--initialization', 'overlap']
                with mock.patch.object(sys, 'argv', argv):
                    self.assertEqual(ns['main'](), 0)
                args = ns['run_registration'].call_args.args[0]
                self.assertEqual((args.backend, args.coarse_workers, args.registration_workers), (backend, coarse, 1))

    def test_build_rejects_incompatible_pipeline_before_creating_output(self):
        for backend, coarse, graph in [('cpu', 2, 'joint'), ('gpu', -1, 'joint'), ('gpu', 2, 'incremental')]:
            with self.subTest(backend=backend, coarse=coarse, graph=graph), tempfile.TemporaryDirectory() as directory:
                source = Path(directory)/'bags'; source.mkdir(); output=Path(directory)/'out'
                argv = ['build_vehicle_map.py', str(source), '--output-dir', str(output),
                        '--backend', backend, '--coarse-workers', str(coarse), '--graph-selection', graph]
                errors = io.StringIO()
                with mock.patch.object(sys, 'argv', argv), \
                     mock.patch('import_vehicle_bags.resolve_road_network', return_value=(None, None)), \
                     contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
                    build.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn('coarse-workers', errors.getvalue())
                self.assertFalse(output.exists())

    def test_build_forwards_pipeline_workers_to_registration_and_report(self):
        # Reuse the established simulated build harness; it never launches
        # native work and intentionally stops at a rejected registration report.
        fixture = backend_test_support.BackendCliTests(methodName='test_gpu_preflight_forwarding_and_report_binding')
        parser = build.parser(); parser.set_defaults(coarse_workers=3)
        try:
            with mock.patch.object(build, 'parser', return_value=parser):
                commands, report = fixture.simulated_build('gpu')
        finally:
            fixture.doCleanups()
        registration = commands[-1]
        self.assertEqual(Path(registration[2]).name, 'register_stations.py')
        self.assertEqual(registration[registration.index('--coarse-workers')+1], '3')
        self.assertEqual(registration[registration.index('--registration-workers')+1], '1')
        self.assertEqual(report['parameters']['coarse_workers'], 3)
        self.assertFalse(any(Path(command[2]).name == 'fuse_station_map.py' for command in commands))


if __name__ == '__main__':
    unittest.main()
