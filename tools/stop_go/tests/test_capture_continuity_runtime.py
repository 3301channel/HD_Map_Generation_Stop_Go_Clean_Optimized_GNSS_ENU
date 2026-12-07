import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_segments as capture
import capture_continuity_runtime as runtime
from build_vehicle_map import parser
from test_capture_segments import fixture
import test_mapping_backend_cli as backend_test_support


class ContinuityRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        report, anchors, config = fixture()
        manifest = config['station_manifests']['run01']
        self.nodes = []
        for i, row in enumerate(manifest['stations']):
            path = self.root / f'{i}.pcd'
            path.write_bytes(f'test {i}'.encode())
            row.update(cloud=str(path), cloud_sha256=runtime.sha256(path))
            self.nodes.append(SimpleNamespace(index=i, session='run01',
                station_id=row['station_id'], physical_station_id=row['physical_station_id'],
                cloud=path, order_index=i, visibility_record=copy.deepcopy(row), capture_segment_id=None))
        self.manifest = self.root / 'stations.json'
        self.manifest.write_text(json.dumps(manifest))
        report['sessions'][0]['manifest'] = str(self.manifest)
        self.imported = self.root / 'import.json'
        self.imported.write_text(json.dumps(report))
        anchors.update(import_report=str(self.imported), import_report_sha256=runtime.sha256(self.imported))
        self.anchors = self.root / 'anchors.json'
        self.anchors.write_text(json.dumps(anchors))
        self.report = capture.build_segments(*capture.load_inputs(self.imported, self.anchors))
        self.path = self.root / 'segments.json'
        self.path.write_text(json.dumps(self.report))
        self.args = SimpleNamespace(capture_segments=self.path, capture_segments_sha256=runtime.sha256(self.path),
            graph_selection='joint', session=[('run01', self.manifest)])
        self.state = {}

    def prepare(self):
        return runtime.prepare(self.args, self.nodes, self.state, self.root)

    def test_applies_only_segments_preserving_every_identity(self):
        identities = [(n.session, n.station_id, n.physical_station_id, n.order_index, n.cloud,
                       copy.deepcopy(n.visibility_record)) for n in self.nodes]
        verify = self.prepare()
        self.assertEqual(len(self.nodes), 4)
        self.assertEqual(len({n.capture_segment_id for n in self.nodes}), 2)
        self.assertEqual(identities, [(n.session, n.station_id, n.physical_station_id, n.order_index,
                                     n.cloud, n.visibility_record) for n in self.nodes])
        self.assertFalse(self.state['capture_segments']['independent_session_votes_added'])
        self.assertEqual(self.args._capture_segments_binding['sha256'], runtime.sha256(self.path))
        verify()

    def test_modified_assignment_rejected_even_with_recomputed_file_hash(self):
        self.report['stations'][0]['planning_segment_id'] = 'invented'
        self.path.write_text(json.dumps(self.report))
        self.args.capture_segments_sha256 = runtime.sha256(self.path)
        with self.assertRaisesRegex(ValueError, 'current bound import'):
            self.prepare()

    def test_mutated_cloud_rejected_before_scheduling(self):
        self.nodes[0].cloud.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'cloud changed'):
            self.prepare()

    def test_each_input_rechecked_before_final_export(self):
        verify = self.prepare()
        for path in (self.path, self.imported, self.anchors, self.manifest):
            with self.subTest(path=path.name):
                content = path.read_bytes()
                try:
                    path.write_bytes(content + b' ')
                    with self.assertRaisesRegex(ValueError, 'changed during registration'):
                        verify()
                finally:
                    path.write_bytes(content)

    def test_manifest_or_node_substitution_is_rejected(self):
        self.nodes[0].physical_station_id = 'another_view'
        with self.assertRaisesRegex(ValueError, 'node identity mismatch'):
            self.prepare()
        self.nodes[0].physical_station_id = 'physical-0'
        self.args.session = [('another_session', self.manifest)]
        with self.assertRaisesRegex(ValueError, 'manifest set mismatch'):
            self.prepare()

    def test_failed_or_unfinished_graph_cannot_confirm_boundaries(self):
        self.prepare()
        runtime.write_geometry_report(self.state, self.nodes,
            [SimpleNamespace(target=1, source=2)], self.root, final=False)
        actual = json.loads((self.root / 'capture_segments_geometry.json').read_text())
        self.assertEqual(actual['registration_status'], 'not_finally_validated')
        self.assertTrue(all(b['geometry_status'] == 'unknown' for b in actual['boundaries']))
        self.assertEqual(len(actual['stations']), 4)

    def test_final_links_preserve_gnss_conflict_without_deleting_stations(self):
        self.prepare()
        runtime.write_geometry_report(self.state, self.nodes,
            [SimpleNamespace(target=1, source=2)], self.root, final=True)
        actual = json.loads((self.root / 'capture_segments_geometry.json').read_text())
        self.assertEqual(actual['boundaries'][1]['geometry_status'], 'confirmed_connected')
        self.assertIn('gnss_geometry_evidence_conflict', actual['boundaries'][1]['reasons'])
        self.assertEqual(len(actual['stations']), 4)
        self.assertEqual(actual['boundaries'][0]['geometry_status'], 'unknown')

    def test_legacy_absent_metadata_and_incremental_mode_are_explicit(self):
        self.args.capture_segments = None
        self.prepare()()
        self.assertEqual(self.state, {})
        self.args.capture_segments = self.path
        self.args.graph_selection = 'incremental'
        with self.assertRaisesRegex(ValueError, 'requires.*joint'):
            self.prepare()

    def test_defaults_and_pipeline_forwarding_on_both_backends(self):
        self.assertTrue(parser().parse_args(['--output-dir', 'unused']).auto_capture_segments)
        self.assertFalse(parser().parse_args(['--output-dir', 'unused', '--no-auto-capture-segments']).auto_capture_segments)
        for backend in ('cpu', 'gpu'):
            harness = backend_test_support.BackendCliTests()
            try:
                commands, report = harness.simulated_build(backend)
            finally:
                harness.doCleanups()
            registration = commands[-1]
            self.assertEqual(registration[registration.index('--capture-segments')+1], report['capture_segments']['path'])
            self.assertEqual(registration[registration.index('--capture-segments-sha256')+1], report['capture_segments']['sha256'])


if __name__ == '__main__':
    unittest.main()
