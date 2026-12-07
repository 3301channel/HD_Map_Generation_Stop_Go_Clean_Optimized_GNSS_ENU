import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'capture_segments.py'
spec = importlib.util.spec_from_file_location('capture_segments_under_test', MODULE)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def fixture(times=(0, 20, 40, 60), distances=(0, 10, 1000, 1010)):
    records, stations, anchors = [], [], []
    for i, (time, metres) in enumerate(zip(times, distances)):
        key = {'session': 'run01', 'station_id': f'S{i:04d}', 'physical_station_id': f'physical-{i}'}
        processing = {'first_kept_time_ns': time*10**9, 'last_kept_time_ns': (time+5)*10**9}
        source = {'bag_content_sha256': hashlib.sha256(str(i).encode()).hexdigest()}
        record = dict(key, processing=processing, source_provenance=source, bag=f'/bags/{i}')
        records.append(record)
        stations.append({k: v for k, v in dict(key, cloud_sha256='a'*64,
                                             source_provenance=source).items() if k != 'session'})
        anchors.append(dict(key, bag=record['bag'], source_provenance=source, eligible=True, reasons=[],
                            processing_sha256=capture._digest(processing), selected_interval_ns=capture._interval(processing),
                            latitude_deg=0., longitude_deg=metres/111195.08))
    report = {'status': 'complete', 'bags': records,
              'sessions': [{'session': 'run01', 'manifest': '/unused/manifest.json'}]}
    binding = {'path': '/current/import_report.json', 'sha256': 'b'*64}
    gnss = {'status': 'complete', 'datum_confirmed': True, 'stations': anchors,
            'import_report': binding['path'], 'import_report_sha256': binding['sha256']}
    config = {'station_manifests': {'run01': {'session': 'run01', 'stations': stations}},
              'bindings': {'import_report': binding, 'anchors': None, 'station_manifests': []}}
    return report, gnss, config


def pair(selected=True, **updates):
    row = {'target': 'run01/S0000', 'source': 'run01/S0001', 'selected': selected,
           'all_gates_passed': True, 'unique': True,
           'metrics': {'accepted': True, 'rejection_reasons': []}}
    row.update(updates)
    return row


class CaptureSegmentsTests(unittest.TestCase):
    def test_jump_retains_every_station_and_identity(self):
        args = fixture()
        result = capture.build_segments(*args)
        self.assertEqual(len(result['stations']), 4)
        self.assertEqual(result['boundaries'][1]['status'], 'suspected_break')
        self.assertAlmostEqual(result['boundaries'][1]['gnss_jump_threshold_m'], 40., places=3)
        self.assertEqual(result['stations'][0]['physical_station_id'], 'physical-0')
        self.assertEqual(result['stations'][0]['session'], result['stations'][3]['session'])
        self.assertNotEqual(result['stations'][1]['planning_segment_id'], result['stations'][2]['planning_segment_id'])
        self.assertTrue(all(b['geometry_status'] == 'unknown' for b in result['boundaries']))
        self.assertNotIn('planning_segment_id', args[0]['bags'][0])

    def test_missing_or_failed_gnss_does_not_delete_or_connect(self):
        report, anchors, config = fixture()
        for source in (None, anchors):
            if source:
                for row in source['stations']:
                    row.update(eligible=False, reasons=['no_gnss_topics'])
            result = capture.build_segments(report, source, config)
            self.assertEqual(len(result['stations']), 4)
            self.assertTrue(all(b['status'] == 'evidence_insufficient' for b in result['boundaries']))

    def test_sparse_jumps_cannot_inflate_typical_spacing(self):
        for distances in ((0, 1000, 2000), (0, 1000, 2000, 2010)):
            with self.subTest(distances=distances):
                result = capture.build_segments(*fixture(tuple(range(0, len(distances)*20, 20)), distances))
                self.assertIsNone(result['sessions'][0]['typical_station_spacing_m'])
                self.assertTrue(all(b['gnss_jump_threshold_m'] == 40. for b in result['boundaries']))
                self.assertTrue(all(b['status'] == 'suspected_break' for b in result['boundaries'][:2]))
                self.assertTrue(all(b['geometry_status'] == 'unknown' for b in result['boundaries']))

    def test_supported_typical_spacing_excludes_large_jumps(self):
        result = capture.build_segments(*fixture((0, 20, 40, 60, 80), (0, 10, 30, 60, 1060)))
        self.assertAlmostEqual(result['sessions'][0]['typical_station_spacing_m'], 20., places=3)
        self.assertAlmostEqual(result['boundaries'][-1]['gnss_jump_threshold_m'], 80., places=3)
        self.assertEqual(result['boundaries'][-1]['status'], 'suspected_break')
        self.assertTrue(all(b['status'] == 'evidence_insufficient' for b in result['boundaries'][:-1]))

    def test_small_distance_is_not_confirmation_and_pause_is_not_motion(self):
        report, anchors, config = fixture((0, 400), (0, 0))
        result = capture.build_segments(report, anchors, config)
        boundary = result['boundaries'][0]
        self.assertEqual(boundary['status'], 'evidence_insufficient')
        self.assertEqual(boundary['geometry_status'], 'unknown')
        self.assertIn('time_pause', boundary['reasons'])
        self.assertIn('same_position_time_pause_does_not_prove_break', boundary['reasons'])
        confirmed = capture.classify_geometry(result, [pair()])
        self.assertEqual(confirmed['boundaries'][0]['status'], 'confirmed_geometric_connection')
        self.assertIn('time_pause_not_a_geometric_break', confirmed['boundaries'][0]['reasons'])
        self.assertEqual(result['stations'], confirmed['stations'])

    def test_import_order_not_silently_sorted_and_missing_time_is_unknown(self):
        report, anchors, config = fixture((40, 20, 60, 80))
        result = capture.build_segments(report, None, config)
        self.assertEqual([s['station_id'] for s in result['stations']], ['S0000', 'S0001', 'S0002', 'S0003'])
        self.assertIn('order_anomaly', result['boundaries'][0]['reasons'])
        self.assertEqual(result['boundaries'][0]['status'], 'evidence_insufficient')
        self.assertNotEqual(result['stations'][0]['planning_segment_id'], result['stations'][1]['planning_segment_id'])
        del report['bags'][1]['processing']['first_kept_time_ns']
        result = capture.build_segments(report, None, config)
        self.assertIsNone(result['boundaries'][0]['time_gap_s'])
        self.assertEqual(result['stations'][1]['time_status'], 'evidence_insufficient')

    def test_duplicate_wrong_missing_or_stale_anchor_rejected(self):
        mutations = [lambda r, a, c: a['stations'].append(a['stations'][0]),
                     lambda r, a, c: a['stations'].pop(),
                     lambda r, a, c: a['stations'][0].update(station_id='wrong'),
                     lambda r, a, c: a.update(import_report_sha256='c'*64),
                     lambda r, a, c: a.update(import_report='/old/import_report.json'),
                     lambda r, a, c: a['stations'][0].update(processing_sha256='c'*64),
                     lambda r, a, c: a['stations'][0].update(selected_interval_ns=[0, 1]),
                     lambda r, a, c: a['stations'][0].update(source_provenance={'bag_content_sha256': 'c'*64}),
                     lambda r, a, c: r['bags'].append(r['bags'][0]),
                     lambda r, a, c: c['station_manifests']['run01']['stations'].reverse()]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                args = fixture()
                mutate(*args)
                with self.assertRaises(ValueError):
                    capture.build_segments(*args)

    def test_geometry_requires_unique_all_gates_and_final_selection(self):
        report = capture.build_segments(*fixture())
        rejected = [pair(selected=False), pair(unique=False), pair(all_gates_passed=False),
                    pair(metrics={'accepted': False, 'rejection_reasons': ['failed']}),
                    pair(metrics={'accepted': True, 'rejection_reasons': ['ray_failed']}),
                    pair(gates={'ray': False})]
        for row in rejected:
            result = capture.classify_geometry(report, [row])
            self.assertEqual(result['geometry_links'][0]['geometry_status'], 'unknown')
            self.assertEqual(result['stations'], report['stations'])
        self.assertEqual(capture.classify_geometry(report, [pair(), pair()])['geometry_links'][0]['geometry_status'], 'unknown')
        result = capture.classify_geometry(report, [pair(selected=False)], [('run01/S0001', 'run01/S0000')])
        self.assertEqual(result['geometry_links'][0]['geometry_status'], 'confirmed_connected')
        self.assertEqual(capture.classify_geometry(report, [pair()], [])['geometry_links'][0]['geometry_status'], 'unknown')

    def test_geometry_jump_conflict_and_cross_segment_link(self):
        result = capture.build_segments(*fixture())
        row = pair(target='run01/S0001', source='run01/S0002')
        updated = capture.classify_geometry(result, [row])
        self.assertEqual(updated['boundaries'][1]['status'], 'suspected_break')
        self.assertEqual(updated['boundaries'][1]['geometry_status'], 'confirmed_connected')
        self.assertIn('gnss_geometry_evidence_conflict', updated['boundaries'][1]['reasons'])
        self.assertEqual(len(updated['stations']), 4)
        with self.assertRaises(ValueError):
            capture.classify_geometry(result, [pair(source='other/S0000')])

    def test_sessions_remain_distinct_and_cross_session_geometry_is_retained(self):
        report, _, config = fixture((0, 20), (0, 10))
        extra = copy.deepcopy(report['bags'])
        for row in extra:
            row['session'] = 'run02'
        report['bags'].extend(extra)
        manifest = copy.deepcopy(config['station_manifests']['run01'])
        manifest['session'] = 'run02'
        config['station_manifests']['run02'] = manifest
        result = capture.build_segments(report, None, config)
        self.assertEqual(len(result['boundaries']), 2)
        self.assertEqual({s['session'] for s in result['stations']}, {'run01', 'run02'})
        result = capture.classify_geometry(result, [pair(source='run02/S0000')])
        self.assertEqual(result['geometry_links'][0]['geometry_status'], 'confirmed_connected')
        self.assertEqual(len(result['stations']), 4)

    def test_cli_binds_current_files_and_rejects_changed_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, anchors, config = fixture()
            manifest = config['station_manifests']['run01']
            for i, station in enumerate(manifest['stations']):
                cloud = root / f'{i}.pcd'
                cloud.write_bytes(f'fixture cloud {i}'.encode())
                station.update(cloud=str(cloud), cloud_sha256=hashlib.sha256(cloud.read_bytes()).hexdigest())
            manifest_path, report_path, anchor_path = [root / name for name in ('station_clouds.json', 'import_report.json', 'anchors.json')]
            manifest_path.write_text(json.dumps(manifest))
            report['sessions'][0]['manifest'] = str(manifest_path)
            report_path.write_text(json.dumps(report))
            anchors.update(import_report=str(report_path), import_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())
            anchor_path.write_text(json.dumps(anchors))
            output = root / 'segments.json'
            capture.main(['--import-report', str(report_path), '--anchors', str(anchor_path), '--output', str(output)])
            result = json.loads(output.read_text())
            self.assertEqual(result['bindings']['import_report']['sha256'], anchors['import_report_sha256'])
            self.assertEqual(result['bindings']['station_manifests'][0]['path'], str(manifest_path))
            self.assertEqual(len(result['stations']), 4)
            with self.assertRaisesRegex(ValueError, 'overwrite a bound input'):
                capture.main(['--import-report', str(report_path), '--output', str(report_path)])
            (root / '0.pcd').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'cloud changed'):
                capture.load_inputs(report_path, anchor_path)


if __name__ == '__main__':
    unittest.main()
