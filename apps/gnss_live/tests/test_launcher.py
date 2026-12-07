"""Resolver and process-ownership tests; fake publishers, no ROS/GPU/bags."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

from launcher_fixture import make_display_fixture

APP = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('resolve_display', APP / 'resolve_display.py')
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


class ResolveDisplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='gnss-resolver-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'result with spaces'
        self.root.mkdir()
        self.paths = {}
        for name in ('static_map', 'station_poses', 'anchors'):
            path = self.root / (name + '.fixture')
            path.write_text(name)
            self.paths[name] = path
        self.geo = self.root / 'georeference_attempts' / 'correction' / 'georeference.json'
        self.geo.parent.mkdir(parents=True)
        self.data = dict(accepted=True, status='accepted', bindings={
            name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for name, path in self.paths.items()})
        self.geo.write_text(json.dumps(self.data))
        self.report = dict(status='georeferenced_candidate_map_complete',
            georeference=dict(path=str(self.geo.relative_to(self.root)), accepted=True,
                              status='accepted', sha256=R._sha256(self.geo)),
            files={'static_map': str(self.paths['static_map'].relative_to(self.root))},
            station_poses=str(self.paths['station_poses']), gnss={'anchors': str(self.paths['anchors'])})
        self.write_report()
        self.loaded = []

    def write_report(self):
        (self.root / 'build_report.json').write_text(json.dumps(self.report))

    def loader(self, path):
        self.loaded.append(path)
        return self.data

    def test_corrected_artifact_is_followed_and_bound_map_selected(self):
        result = R.resolve_display(self.root, loader=self.loader)
        self.assertEqual(self.loaded, [self.geo])
        self.assertEqual(result['georeference'], str(self.geo))
        self.assertEqual(result['static_map'], str(self.paths['static_map']))

    def test_explicit_georeference_needs_no_build_report(self):
        (self.root / 'build_report.json').unlink()
        result = R.resolve_display(self.geo, loader=self.loader)
        self.assertIsNone(result['build_report'])
        self.assertEqual(result['static_map'], str(self.paths['static_map']))

    def test_running_build_never_falls_back_to_existing_old_artifact(self):
        self.report['status'] = 'running'
        self.write_report()
        with self.assertRaisesRegex(ValueError, 'not complete and accepted'):
            R.resolve_display(self.root, loader=self.loader)
        self.assertFalse(self.loaded)

    def test_missing_reference_never_searches_directory(self):
        del self.report['georeference']
        self.write_report()
        with self.assertRaises(ValueError):
            R.resolve_display(self.root, loader=self.loader)
        self.assertFalse(self.loaded)

    def test_georeference_hash_mismatch_stops_before_loader(self):
        self.geo.write_text(self.geo.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            R.resolve_display(self.root, loader=self.loader)
        self.assertFalse(self.loaded)

    def test_map_from_another_build_rejected(self):
        self.report['files']['static_map'] = 'another-map.pcd'
        self.write_report()
        with self.assertRaisesRegex(ValueError, 'does not belong'):
            R.resolve_display(self.root, loader=self.loader)

    def test_original_acceptance_loader_is_used_by_default(self):
        self.geo.write_text('{"accepted": false}')
        with self.assertRaisesRegex(ValueError, 'accepted rigid3d'):
            R.resolve_display(self.geo)

    def test_small_synthetic_fixture_passes_original_loader(self):
        fixture = make_display_fixture(Path(self.temp.name) / 'fully-bound-synthetic')
        result = R.resolve_display(fixture)
        self.assertTrue(result['accepted'])
        self.assertEqual(Path(result['static_map']).name, 'static_map.pcd')

    def test_check_only_real_application_validates_synthetic_fixture_without_ros(self):
        fixture = make_display_fixture(Path(self.temp.name) / 'check-only-synthetic')
        result = subprocess.run(['bash', str(APP / 'start.sh'), '--check-only', str(fixture)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"ros_started": false', result.stdout)
        self.assertIn('no ROS processes started', result.stdout)
        self.assertIn(str(fixture / 'static_map.pcd'), result.stdout)


    def test_cgcs2000_check_only_passes_declared_frame_and_rejects_mismatch(self):
        fixture = make_display_fixture(Path(self.temp.name) / 'cgcs-synthetic', datum='CGCS2000')
        result = R.resolve_display(fixture)
        self.assertEqual(result['datum'], 'CGCS2000')
        self.assertEqual(result['datum_reference_epoch'], 2000.0)
        for arguments, expected in (([], 0), (['--input-datum', 'CGCS2000', '--input-reference-epoch', '2000'], 0),
                                    (['--input-datum', 'WGS84'], 2),
                                    (['--input-reference-epoch', '2005'], 2)):
            command = ['bash', str(APP / 'start.sh'), '--check-only', *arguments, str(fixture)]
            output = subprocess.run(command, capture_output=True, text=True, timeout=10)
            with self.subTest(arguments=arguments):
                self.assertEqual(output.returncode, expected, output.stderr)
                if expected == 0:
                    self.assertIn('"datum": "CGCS2000"', output.stdout)
                    self.assertIn('"ros_started": false', output.stdout)
                else:
                    self.assertIn('differs from map', output.stderr)
                    self.assertNotIn('no ROS processes started', output.stdout)


FAKE_NODE = r'''import json, os, pathlib, signal, sys, time
role = pathlib.Path(__file__).stem
log = pathlib.Path(os.environ['GNSS_TEST_LOG'])
def event(kind):
    with log.open('a') as stream:
        stream.write(json.dumps(dict(event=kind, role=role, pid=os.getpid(), argv=sys.argv[1:]))+'\n')
if '--check-only' in sys.argv:
    event('check')
    if '--stale-seconds' in sys.argv and sys.argv[sys.argv.index('--stale-seconds')+1] == '-1':
        raise SystemExit(2)
    raise SystemExit(0)
event('start')
def stop(signum, frame):
    event('stop'); raise SystemExit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
if os.environ.get('GNSS_TEST_FAIL') == role:
    time.sleep(.1); raise SystemExit(7)
while True: time.sleep(.1)
'''


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='gnss-launch-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.app = self.root / 'apps' / 'gnss_live'
        self.app.mkdir(parents=True)
        tools = self.root / 'tools' / 'stop_go'
        tools.mkdir(parents=True)
        self.setup = self.root / 'fake_humble_setup.bash'
        self.setup.write_text(': # mock setup; sources no ROS environment\n')
        text = (APP / 'start.sh').read_text().replace('/opt/ros/humble/setup.bash', str(self.setup))
        (self.app / 'start.sh').write_text(text)
        (self.app / 'node.py').write_text(FAKE_NODE)
        (tools / 'publish_pcd_map.py').write_text(FAKE_NODE)
        self.geo = self.root / 'chosen map' / 'corrected georeference.json'
        self.map = self.root / 'chosen map' / 'the bound map.pcd'
        (self.app / 'resolve_display.py').write_text(
            'import os,sys\nsys.stdout.buffer.write((os.environ["GNSS_TEST_GEO"]+"\\0"+'
            'os.environ["GNSS_TEST_MAP"]+"\\0").encode())\n')
        self.log = self.root / 'events.jsonl'
        self.env = dict(os.environ, GNSS_TEST_LOG=str(self.log), GNSS_TEST_GEO=str(self.geo), GNSS_TEST_MAP=str(self.map))
        self.command = ['bash', str(self.app / 'start.sh'), '--no-rviz']

    def events(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def run_check(self, *args):
        return subprocess.run([*self.command, *args, str(self.root)], env=self.env,
                              capture_output=True, text=True, timeout=10)

    def assert_children_gone(self):
        for event in self.events():
            if event['event'] == 'start':
                with self.assertRaises(ProcessLookupError):
                    os.kill(event['pid'], 0)

    def test_check_only_launches_no_publishers_and_forwards_whitelisted_options(self):
        result = self.run_check('--check-only', '--maximum-trail-points', '55', '--fix-topic', '/test/fix')
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events()
        self.assertEqual([e['event'] for e in events], ['check'])
        self.assertIn(str(self.geo), events[0]['argv'])
        self.assertIn('/test/fix', events[0]['argv'])
        self.assertIn('55', events[0]['argv'])

    def test_invalid_node_parameters_stop_before_publishers(self):
        result = self.run_check('--stale-seconds', '-1')
        self.assertEqual(result.returncode, 2)
        self.assertEqual([e['event'] for e in self.events()], ['check'])

    def test_forbidden_georeference_override_and_invalid_map_limit_rejected(self):
        for args in (('--georeference', '/other'), ('--maximum-map-points', '0')):
            result = self.run_check(*args)
            self.assertEqual(result.returncode, 2)
        self.assertFalse(self.events())

    def test_node_failure_stops_owned_map_publisher(self):
        self.env['GNSS_TEST_FAIL'] = 'node'
        result = self.run_check()
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn('Display process gnss', result.stderr)
        self.assert_children_gone()
        starts = [e for e in self.events() if e['event'] == 'start']
        self.assertEqual({e['role'] for e in starts}, {'node', 'publish_pcd_map'})
        map_args = next(e['argv'] for e in starts if e['role'] == 'publish_pcd_map')
        self.assertIn(str(self.map), map_args)

    def test_ctrl_c_stops_only_owned_display_processes(self):
        process = subprocess.Popen([*self.command, str(self.root)], env=self.env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while len([e for e in self.events() if e['event'] == 'start']) < 2:
                if time.monotonic() >= deadline:
                    self.fail('mock display children did not start')
                time.sleep(.02)
            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=8)
            self.assertEqual(process.returncode, 130, stderr)
            self.assert_children_gone()
        finally:
            if process.poll() is None:
                process.kill(); process.communicate()


if __name__ == '__main__':
    unittest.main()
