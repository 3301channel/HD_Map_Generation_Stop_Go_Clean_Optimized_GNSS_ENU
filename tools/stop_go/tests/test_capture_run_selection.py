"""Metadata-only run selection tests; no real capture, ROS reader, or GPU."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture_run_selection as selection
from import_vehicle_bags import discover_bags


class CaptureRunSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='capture_run_selection_')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name) / 'captures'
        self.base.mkdir()

    def bag(self, relative, start=100, files=('part_0.mcap',), topic='/rslidar_points'):
        path = self.base / relative
        path.mkdir(parents=True, exist_ok=True)
        for name in files:
            (path / name).write_bytes(b'fixture storage; deliberately not a readable ROS bag')
        info = dict(storage_identifier='sqlite3' if files[0].endswith('.db3') else 'mcap',
                    relative_file_paths=list(files), starting_time={'nanoseconds_since_epoch': start},
                    duration={'nanoseconds': 1}, message_count=1,
                    topics_with_message_count=[dict(topic_metadata=dict(name=topic, type='sensor_msgs/msg/PointCloud2'), message_count=1)])
        (path / 'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information': info}))
        return path

    def identity(self, records):
        return [(r['bag'], r['session'], r['station_id'], r['physical_station_id'], r['lidar_topic']) for r in records]

    def test_unselected_empty_metadata_does_not_affect_selection_but_full_scan_fails(self):
        self.bag('run01/stop1')
        bad = self.base / 'run_bad/stop1'
        bad.mkdir(parents=True); (bad / 'metadata.yaml').write_text(' \n')
        original = selection.discover_bags
        with mock.patch.object(selection, 'discover_bags', wraps=original) as discover:
            records, runs = selection.discover_selected_runs(self.base, 'run01')
        self.assertEqual(runs, ['run01']); self.assertEqual(len(records), 1)
        discover.assert_called_once_with(self.base / 'run01', lidar_topic='/rslidar_points')
        with self.assertRaisesRegex(ValueError, 'empty.*metadata'):
            selection.discover_selected_runs(self.base, None)

    def test_unselected_orphan_is_ignored_but_full_scan_fails(self):
        self.bag('run01/stop1')
        bad = self.base / 'run_bad'; bad.mkdir(); (bad / 'orphan.mcap').write_bytes(b'orphan')
        self.assertEqual(len(selection.discover_selected_runs(self.base, 'run01')[0]), 1)
        with self.assertRaisesRegex(ValueError, 'unindexed storage'):
            selection.discover_selected_runs(self.base, None)

    def test_invalid_empty_duplicate_and_missing_names_fail_before_discovery(self):
        self.bag('run01/stop1')
        invalid = ('', ' \n\t ', 'run01 run01', 'runO1', '../run01', '/run01',
                   'run01/stop1', '.', '..', 'run01\\stop1', '*', 'run01;echo')
        for runs in invalid:
            with self.subTest(runs=runs), mock.patch.object(selection, 'discover_bags') as discover:
                with self.assertRaises(ValueError):
                    selection.discover_selected_runs(self.base, runs)
                discover.assert_not_called()

    def test_file_instead_of_run_fails(self):
        (self.base / 'run01').write_text('not a directory')
        with self.assertRaisesRegex(ValueError, 'not a directory'):
            selection.discover_selected_runs(self.base, 'run01')

    def test_selected_root_must_be_a_run_not_one_bag(self):
        self.bag('run04')
        with mock.patch.object(selection, 'discover_bags') as discover:
            with self.assertRaisesRegex(ValueError, 'not a single bag'):
                selection.discover_selected_runs(self.base, 'run04')
            discover.assert_not_called()

    def test_escaping_run_symlink_and_internal_alias_fail(self):
        self.bag('run01/stop1')
        outside = self.base.parent / 'outside'; outside.mkdir()
        (self.base / 'run_escape').symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'escapes capture root'):
            selection.discover_selected_runs(self.base, 'run_escape')
        (self.base / 'run_alias').symlink_to(self.base / 'run01', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'canonical direct-child'):
            selection.discover_selected_runs(self.base, 'run_alias')

    def test_nested_escape_symlink_fails_without_traversing_target(self):
        self.bag('run01/stop1')
        outside = self.base.parent / 'outside'; outside.mkdir()
        (self.base / 'run01/escape').symlink_to(outside, target_is_directory=True)
        with mock.patch.object(selection, 'discover_bags') as discover:
            with self.assertRaisesRegex(ValueError, 'escapes selected capture root'):
                selection.discover_selected_runs(self.base, 'run01')
            discover.assert_not_called()

    def test_natural_order_nested_bags_and_identity_match_filtered_full_discovery(self):
        self.bag('run10/stop1', start=1)
        self.bag('run2/nested/stop10', start=200)
        self.bag('run2/nested/stop2', start=200)
        self.bag('run2/other/stop99', start=100)
        self.bag('run01/stop1', start=5)
        full = discover_bags(self.base)
        records, runs = selection.discover_selected_runs(self.base, 'run10 run2')
        self.assertEqual(runs, ['run2', 'run10'])
        self.assertEqual(self.identity(records), self.identity([r for r in full if r['session'] in runs]))
        self.assertEqual([Path(r['bag']).name for r in records[:3]], ['stop99', 'stop2', 'stop10'])
        self.assertEqual([r['physical_station_id'] for r in records[:3]], ['run2/S0000', 'run2/S0001', 'run2/S0002'])

    def test_none_keeps_original_records_and_returns_none(self):
        self.bag('run01/stop1'); self.bag('run02_01/stop1')
        records, runs = selection.discover_selected_runs(self.base, None)
        self.assertIsNone(runs)
        self.assertEqual(records, discover_bags(self.base))

    def test_split_bag_has_one_record_and_custom_topic_is_forwarded(self):
        self.bag('run01/stop1', files=('part_0.mcap', 'part_1.mcap'), topic='/lidar')
        records, _ = selection.discover_selected_runs(self.base, 'run01', lidar_topic='/lidar')
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['storage_files'], ['part_0.mcap', 'part_1.mcap'])
        self.assertEqual(records[0]['lidar_topic'], '/lidar')

    def test_orphan_storage_inside_valid_bag_and_separate_folder_is_not_missed(self):
        bag = self.bag('run01/stop1', files=('part_0.db3', 'part_1.db3'))
        orphan = bag / 'unlisted.db3'; orphan.write_bytes(b'orphan')
        with self.assertRaisesRegex(ValueError, 'unlisted.db3'):
            selection.discover_selected_runs(self.base, 'run01')
        orphan.unlink()
        other = self.base / 'run01/nested'; other.mkdir()
        (other / 'unindexed.mcap').write_bytes(b'orphan')
        with self.assertRaisesRegex(ValueError, 'unindexed.mcap'):
            selection.discover_selected_runs(self.base, 'run01')

    def test_duplicate_real_bag_records_rejected(self):
        self.bag('run01/stop1')
        rows = discover_bags(self.base / 'run01')
        duplicate = dict(rows[0], bag=str(Path(rows[0]['bag']) / '..' / 'stop1'))
        with mock.patch.object(selection, 'discover_bags', return_value=[rows[0], duplicate]):
            with self.assertRaisesRegex(ValueError, 'duplicate real bag'):
                selection.discover_selected_runs(self.base, 'run01')

    def test_requested_five_run_names_are_supported_and_naturally_sorted(self):
        expected = ['run01', 'run02_01', 'run03_01', 'run04', 'run05_rtk']
        for run in expected:
            self.bag(f'{run}/stop1')
        records, runs = selection.discover_selected_runs(self.base, ' '.join(reversed(expected)))
        self.assertEqual(runs, expected)
        self.assertEqual([r['session'] for r in records], expected)

    def test_config_runs_list_and_explicit_null(self):
        config = self.base.parent / 'build_runs.json'
        config.write_text(json.dumps({'runs': ['run01', 'run02_01', 'run05_rtk']}))
        self.assertEqual(selection.resolve_runs_text(config), 'run01 run02_01 run05_rtk')
        config.write_text('{"runs":null}')
        self.assertIsNone(selection.resolve_runs_text(config))

    def test_config_missing_invalid_json_and_missing_key_fail(self):
        config = self.base.parent / 'missing.json'
        with self.assertRaisesRegex(ValueError, 'configuration'):
            selection.resolve_runs_text(config)
        for content in ('not json', '{}', '[]', 'null', '{"runz":["run01"]}'):
            config.write_text(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                selection.resolve_runs_text(config)

    def test_config_invalid_runs_types_and_names_fail(self):
        config = self.base.parent / 'build_runs.json'
        invalid = ('run01', [], {}, 1, False, [''], [' '], ['run01 run02_01'],
                   ['run01\trun02_01'], ['../run01'], ['/run01'], ['.'], ['run01/stop'],
                   ['run01', 'run01'], ['run01', None], [123], [False])
        for runs in invalid:
            config.write_text(json.dumps({'runs': runs}))
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                selection.resolve_runs_text(config)

    def test_explicit_override_skips_missing_or_bad_config_and_empty_is_not_fallback(self):
        config = self.base.parent / 'missing.json'
        self.assertEqual(selection.resolve_runs_text(config, 'run04'), 'run04')
        config.write_text('bad json')
        self.assertEqual(selection.resolve_runs_text(config, 'run01 run02_01'), 'run01 run02_01')
        self.assertEqual(selection.resolve_runs_text(config, ''), '')
        with self.assertRaisesRegex(ValueError, 'explicitly empty'):
            selection.discover_selected_runs(self.base, selection.resolve_runs_text(config, ''))


if __name__ == '__main__':
    unittest.main()
