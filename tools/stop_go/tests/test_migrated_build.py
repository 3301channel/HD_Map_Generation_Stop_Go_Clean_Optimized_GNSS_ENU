"""CPU-only migration builder tests: all mapping child commands are simulated."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import build_vehicle_map as build
import resume_migrated_build as resume


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')
    return {'path': str(path), 'sha256': build.digest(path)}


class MigratedBuildTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.package = self.root / 'package'
        self.manifest = self.package / 'manifest.json'
        self.output = self.root / 'new-build'
        source = self.root / 'old-build' / 'build_report.json'
        capture = write(self.package / 'capture.json', {'bags': [
            {'bag': '/retained/bag0', 'station_id': 'S0000'},
            {'bag': '/retained/bag2', 'station_id': 'S0002'}]})
        stations = write(self.package / 'station_clouds.json', {'stations': [
            {'station_id': name, 'physical_station_id': 'run01/' + name,
             'source_provenance': {'bag_content_sha256': name},
             'raw_frames': {'source_frame_count': 100, 'retained_frame_indices': [0, 1]}}
            for name in ('S0000', 'S0002')]})
        imported = write(self.package / 'import_report.json', {'sessions': [
            {'session': 'run01', 'manifest': stations['path']}]})
        config = write(self.package / 'gnss_config.json', {'fixture': True})
        anchors = write(self.package / 'anchors.json', {
            'import_report': imported['path'], 'import_report_sha256': imported['sha256'],
            'config_path': config['path'], 'config_sha256': config['sha256'],
            'stations': [{'station_id': name, 'eligible': True} for name in ('S0000', 'S0002')]})
        parameters = vars(build.parser().parse_args([
            '--manifest', '/original/input.json', '--output-dir', str(source.parent),
            '--gnss-config', '/original/config.json', '--validation-backend', 'cpu',
            '--no-stable-structure-constraints', '--cache-size', '80',
            '--require-extended-fields', '--minimum-sessions', '1']))
        parameters = {key: str(value) if isinstance(value, Path) else value
                      for key, value in parameters.items() if not key.startswith('cache_migration')}
        self.migration = dict(filtered_capture_manifest=capture, filtered_import_report=imported,
            filtered_gnss_config=config, filtered_gnss_anchors=anchors,
            source_build_report=write(source, {'parameters': parameters}),
            retained_input_bag_paths=['/retained/bag0', '/retained/bag2'],
            candidate_journal={'path': str(self.package / 'candidates')}, build_parameters=parameters,
            registration_environment={'executable': sys.executable,
                'thread_environment': {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}})
        write(self.manifest, self.migration)
        self.verifier = mock.Mock(return_value=self.migration)
        self.migration_module = types.ModuleType('candidate_cache_migration')
        self.migration_module.verify_cache_migration = self.verifier

    def command(self):
        with mock.patch.dict(sys.modules, {'candidate_cache_migration': self.migration_module}):
            return resume.resume_command(self.manifest, self.output)

    def test_replay_preserves_all_original_parameters_and_only_replaces_inputs(self):
        command, env = self.command()
        parsed = build.parser().parse_args(command[4:])
        replaced = {'bag_root', 'manifest', 'output_dir', 'gnss_config'}
        for name, expected in self.migration['build_parameters'].items():
            if name not in replaced:
                value = getattr(parsed, name)
                self.assertEqual(str(value) if isinstance(value, Path) else value, expected, name)
        self.assertEqual(parsed.manifest, Path(self.migration['filtered_capture_manifest']['path']))
        self.assertEqual(parsed.cache_migration_sha256, build.digest(self.manifest))
        self.assertEqual(env['OMP_NUM_THREADS'], '1')
        self.assertEqual(env['OPENBLAS_NUM_THREADS'], '1')
        self.assertFalse(self.output.exists())
        self.assertNotIn('--extract-only', command)

    def test_print_command_never_starts_builder_or_creates_output(self):
        with mock.patch.dict(sys.modules, {'candidate_cache_migration': self.migration_module}), \
             mock.patch.object(resume.subprocess, 'call') as launch, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(resume.main(['--cache-migration', str(self.manifest),
                '--output-dir', str(self.output), '--print-command']), 0)
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_replay_rejects_missing_parameter_and_existing_output(self):
        del self.migration['build_parameters']['maximum_rmse']
        with self.assertRaisesRegex(ValueError, 'complete builder parameters'):
            self.command()
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'new complete-build'):
            self.command()

    def simulated_build(self, *, failed_stage=None):
        commands = []
        output = self.output

        class Process:
            def __init__(self, command, **kwargs):
                commands.append(command)
                script = Path(command[2]).name
                self.code = 1 if script == failed_stage else 0
                self.stdout = iter([])
                if self.code:
                    return
                argument = lambda flag: Path(command[command.index(flag) + 1])
                if script == 'capture_segments.py':
                    imported = argument('--import-report')
                    write(argument('--output'), {'bindings': {
                        'import_report': {'path': str(imported), 'sha256': build.digest(imported)},
                        'anchors': {'path': str(argument('--anchors'))}},
                        'sessions': [{'planning_segments': 1}], 'boundaries': []})
                elif script == 'register_stations.py':
                    write(argument('--output-dir') / 'registration_report.json',
                          {'optimizer_success': True, 'nodes': 2})
                    (argument('--output-dir') / 'station_poses.csv').write_text('fixture poses\n')
                elif script == 'fuse_station_map.py':
                    pose = Path(command[3])
                    map_path = argument('--output-dir') / 'map.pcd'
                    map_path.parent.mkdir(parents=True)
                    map_path.write_text('fixture map\n')
                    write(argument('--output-dir') / 'map_report.json', {
                        'status': 'complete', 'quality_passed': True,
                        'station_poses': str(pose), 'station_poses_sha256': build.digest(pose),
                        'files': {'static_map': str(map_path)}})
                elif script == 'gnss_georeference.py':
                    bindings = {name: {'path': str(argument(flag)), 'sha256': build.digest(argument(flag))}
                        for name, flag in [('station_poses', '--poses'), ('static_map', '--map-file'), ('anchors', '--anchors')]}
                    write(argument('--output'), {'accepted': True, 'status': 'accepted', 'bindings': bindings})
                else:
                    raise AssertionError('unexpected child command: ' + script)
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def wait(self, *args, **kwargs): return self.code
            def terminate(self): pass
            def kill(self): pass

        imports = types.ModuleType('import_vehicle_bags')
        imports.resolve_road_network = lambda *args: (None, None)
        imports.discover_bags = lambda *args, **kwargs: []
        road = types.ModuleType('road_network')
        road.audit_coverage = lambda *args: None
        gnss = types.ModuleType('gnss_station_anchors')
        gnss.validate_config = lambda *args: None
        command, _ = self.command()
        with mock.patch.dict(sys.modules, {'candidate_cache_migration': self.migration_module,
                'import_vehicle_bags': imports, 'road_network': road, 'gnss_station_anchors': gnss}), \
             mock.patch.object(sys, 'argv', [command[3], *command[4:]]), \
             mock.patch.object(build.subprocess, 'Popen', Process), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = build.main()
        return result, commands, json.loads((output / 'build_report.json').read_text())

    def test_reuses_import_and_anchors_then_runs_all_remaining_stages(self):
        source_before = {p: p.read_bytes() for p in self.package.iterdir() if p.is_file()}
        result, commands, report = self.simulated_build()
        self.assertEqual(result, 0)
        self.assertEqual([Path(c[2]).name for c in commands], [
            'capture_segments.py', 'register_stations.py', 'fuse_station_map.py', 'gnss_georeference.py'])
        registration = commands[1]
        self.assertEqual(registration[registration.index('--migrated-candidate-cache') + 1], str(self.manifest))
        self.assertIn('--require-cross-session-redundancy', registration)
        self.assertIn('--ray-consistency', registration)
        self.assertEqual(report['status'], 'georeferenced_candidate_map_complete')
        self.assertEqual(report['validation_stages'], dict(registration='passed', fusion='passed', georeference='passed'))
        self.assertFalse(report['release_approved'])
        self.assertEqual(report['independent_validation'], 'not_run')
        self.assertFalse(report['online_localization_verified'])
        self.assertFalse(report['raw_navigation_topics_processed'])
        self.assertEqual(report['stage_reuse']['capture_segments'], 'regenerated_from_filtered_evidence')
        for path, content in source_before.items():
            self.assertEqual(path.read_bytes(), content, str(path))
        retained = json.loads((self.package / 'station_clouds.json').read_text())['stations']
        self.assertEqual([row['station_id'] for row in retained], ['S0000', 'S0002'])
        self.assertEqual([row['physical_station_id'] for row in retained], ['run01/S0000', 'run01/S0002'])
        for row in retained:
            self.assertEqual(row['raw_frames']['source_frame_count'], 100)
            self.assertEqual(row['raw_frames']['retained_frame_indices'], [0, 1])

    def test_failed_registration_blocks_fusion_and_leaves_gates_not_run(self):
        result, commands, report = self.simulated_build(failed_stage='register_stations.py')
        self.assertEqual(result, 1)
        self.assertEqual([Path(c[2]).name for c in commands], ['capture_segments.py', 'register_stations.py'])
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['stage'], 'registration')
        self.assertEqual(report['validation_stages'], dict(registration='not_run', fusion='not_run', georeference='not_run'))
        self.assertNotIn('files', report)

    def test_failed_fusion_blocks_georeference(self):
        result, commands, report = self.simulated_build(failed_stage='fuse_station_map.py')
        self.assertEqual(result, 1)
        self.assertEqual(report['validation_stages'], dict(registration='passed', fusion='not_run', georeference='not_run'))
        self.assertFalse(any(Path(c[2]).name == 'gnss_georeference.py' for c in commands))

    def test_changed_parameters_and_arbitrary_manifest_are_rejected(self):
        command, _ = self.command()
        for flag, value in [('--maximum-rmse', '999'), ('--manifest', '/arbitrary/missing.json')]:
            parsed = build.parser().parse_args(command[4:])
            setattr(parsed, flag[2:].replace('-', '_'), Path(value) if flag == '--manifest' else float(value))
            with self.assertRaisesRegex(ValueError, 'preserve original|exact filtered'):
                build.verify_migrated_build_arguments(parsed, self.migration)

    def test_wrapper_rejects_output_inside_package_or_source_results(self):
        for directory in (self.package / 'new', Path(self.migration['source_build_report']['path']).parent / 'new'):
            with mock.patch.dict(sys.modules, {'candidate_cache_migration': self.migration_module}), \
                 self.assertRaisesRegex(ValueError, 'outside the source results'):
                resume.resume_command(self.manifest, directory)

    def test_edited_package_cannot_replace_original_fusion_gates(self):
        self.migration['build_parameters']['maximum_conflict_fraction'] = 1.0
        with self.assertRaisesRegex(ValueError, 'parameters differ from the bound source build'):
            self.command()


if __name__ == '__main__':
    unittest.main()
