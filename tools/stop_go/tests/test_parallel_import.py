"""CPU-only station import concurrency contracts; no bags, ROS or GPU needed."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import import_vehicle_bags as bags


def fake_station_worker(task):
    """Top-level/pickleable function, executed in real spawned processes."""
    index, record, args, output = task
    record = copy.deepcopy(record)
    if record.get('marker_dir'):
        marker = Path(record['marker_dir']) / str(index)
        marker.write_text(str(os.getpid()))
        if record.get('barrier'):
            until = time.monotonic()+20
            while len(list(marker.parent.iterdir())) < 2:
                if time.monotonic() > until:
                    raise RuntimeError('two-worker rendezvous timed out')
                time.sleep(.01)
    if record.get('fail'):
        raise ValueError('deliberate malformed bag')
    time.sleep(record.get('delay', 0.))
    provenance = {'bag_content_sha256': record['station_id'], 'immutable_metadata': ['a', 5]}
    record['processing'] = dict(messages=7, points=3, has_extended_fields=True,
                                source_provenance=provenance)
    record['source_provenance'] = provenance
    station = dict(station_id=record['station_id'], physical_station_id=record['physical_station_id'],
                   points=3, cloud=str(Path(output)/(record['station_id']+'.pcd')),
                   source_provenance=provenance, worker_pid=os.getpid(),
                   worker_start_method=multiprocessing.get_start_method(),
                   worker_thread_env={key: os.environ.get(key) for key in
                                      ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    return index, record, station


class ParallelImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='parallel_import_unit_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def args(self, **overrides):
        value = bags.build_parser().parse_args(['--output-dir', str(self.root/'output')])
        for key, item in overrides.items():
            setattr(value, key, item)
        return value

    def record(self, index, **extra):
        return dict(bag=str(self.root/f'bag_{index}'), session='run01',
                    station_id=f'S{index:03}', physical_station_id=f'physical_{index}',
                    coverage=dict(road='lane_A', direction='forward', extra=[1, 2]), **extra)

    def tasks(self, count, **extra):
        args = self.args()
        return [(i, self.record(i, **extra), args, self.root/'session') for i in range(count)]

    def test_default_single_worker_and_explicit_worker_parameter(self):
        self.assertEqual(self.args().import_workers, 1)
        parsed = bags.build_parser().parse_args(['--output-dir', 'unused', '--import-workers', '2'])
        self.assertEqual(parsed.import_workers, 2)

    def test_invalid_workers_are_rejected_before_any_import(self):
        for invalid in (0, -1, 1.5, True, float('nan'), float('inf')):
            with self.subTest(workers=invalid), mock.patch.object(bags, 'import_station') as worker:
                with self.assertRaises((ValueError, TypeError)):
                    list(bags.iter_imported_stations([], invalid))
                worker.assert_not_called()

    def test_validate_args_rejects_invalid_workers_before_discovery(self):
        for invalid in (0, -1, 1.5, True, float('nan'), float('inf')):
            with self.subTest(workers=invalid), self.assertRaises(ValueError):
                bags.validate_args(self.args(import_workers=invalid))

    def test_default_path_stays_in_parent_and_preserves_record_metadata(self):
        tasks = self.tasks(3)
        before = copy.deepcopy([task[1] for task in tasks])
        with mock.patch.object(bags, 'import_station', fake_station_worker):
            actual = list(bags.iter_imported_stations(tasks, 1))
        self.assertEqual([row[0] for row in actual], [0, 1, 2])
        self.assertEqual({row[2]['worker_pid'] for row in actual}, {os.getpid()})
        self.assertEqual([task[1] for task in tasks], before)
        for _, record, station in actual:
            self.assertEqual(record['coverage'], before[0]['coverage'])
            self.assertEqual(record['source_provenance'], station['source_provenance'])

    def test_real_spawn_two_workers_complete_out_of_order_without_orphans(self):
        markers = self.root/'markers'; markers.mkdir()
        tasks = self.tasks(2, marker_dir=str(markers), barrier=True)
        tasks[0][1]['delay'] = .5
        children_before = {p.pid for p in multiprocessing.active_children()}
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '7', 'OPENBLAS_NUM_THREADS': '5'}):
            os.environ.pop('MKL_NUM_THREADS', None)
            before_env = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
            with mock.patch.object(bags, 'import_station', fake_station_worker):
                actual = list(bags.iter_imported_stations(tasks, 2))
            self.assertEqual({key: os.environ.get(key) for key in before_env}, before_env)
        self.assertEqual([row[0] for row in actual], [1, 0])
        pids = {row[2]['worker_pid'] for row in actual}
        self.assertEqual(len(pids), 2)
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual({row[2]['worker_start_method'] for row in actual}, {'spawn'})
        self.assertTrue(all(set(row[2]['worker_thread_env'].values()) == {'1'} for row in actual))
        self.assertFalse({p.pid for p in multiprocessing.active_children()}-children_before)

    def test_worker_failure_does_not_submit_later_stations_and_joins_children(self):
        markers = self.root/'markers'; markers.mkdir()
        tasks = self.tasks(5, marker_dir=str(markers))
        tasks[0][1].update(fail=True)
        tasks[1][1].update(delay=.5)
        children_before = {p.pid for p in multiprocessing.active_children()}
        before_env = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
        with mock.patch.object(bags, 'import_station', fake_station_worker):
            with self.assertRaisesRegex(Exception, 'bag_0'):
                list(bags.iter_imported_stations(tasks, 2))
        self.assertTrue((markers/'0').exists())
        self.assertFalse(any((markers/str(i)).exists() for i in range(2, 5)))
        self.assertFalse({p.pid for p in multiprocessing.active_children()}-children_before)
        self.assertEqual({key: os.environ.get(key) for key in before_env}, before_env)

    def test_early_consumer_close_cancels_unsubmitted_work_and_joins(self):
        markers = self.root/'markers'; markers.mkdir()
        tasks = self.tasks(4, marker_dir=str(markers), barrier=True)
        tasks[1][1]['delay'] = .3
        children_before = {p.pid for p in multiprocessing.active_children()}
        with mock.patch.object(bags, 'import_station', fake_station_worker):
            iterator = bags.iter_imported_stations(tasks, 2)
            self.assertEqual(next(iterator)[0], 0)
            iterator.close()
        self.assertFalse(any((markers/str(i)).exists() for i in (2, 3)))
        self.assertFalse({p.pid for p in multiprocessing.active_children()}-children_before)

    def test_import_station_writes_owned_files_preserves_coverage_and_provenance(self):
        record = self.record(7)
        source = Path(record['bag']); source.mkdir()
        metadata = source/'metadata.yaml'; metadata.write_text('fixture for source identity checks\n')
        stat = metadata.stat()
        record['source_file_snapshot'] = {'metadata.yaml': {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}}
        before = copy.deepcopy(record)
        output = self.root/'station'; output.mkdir()
        cloud = np.array([(1., 2., 3.), (4., 5., 6.)], dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
        provenance = dict(bag_content_sha256='a'*64, nested=dict(original=['keep', 3]))
        detail = dict(messages=9, points=len(cloud), has_extended_fields=True, source_provenance=provenance)
        visibility = dict(manifest='visibility/manifest.json', sha256='b'*64)
        with mock.patch.object(bags, 'import_bag', return_value=(cloud, copy.deepcopy(detail))), \
             mock.patch('visibility_evidence.export_station_visibility', return_value=visibility) as export:
            index, updated, station = bags.import_station((12, record, self.args(), output))
        self.assertEqual(index, 12)
        self.assertEqual(record, before)
        self.assertEqual(updated['processing'], detail)
        self.assertEqual(updated['source_provenance'], provenance)
        self.assertEqual(station['source_provenance'], provenance)
        self.assertEqual(station['coverage'], record['coverage'])
        self.assertEqual(station['visibility'], visibility)
        self.assertTrue(Path(station['cloud']).is_file())
        self.assertEqual(station['cloud_sha256'], bags.sha256_file(station['cloud']))
        self.assertEqual(export.call_args.kwargs['session'], record['session'])
        self.assertEqual(export.call_args.args[0]['source_provenance'], provenance)

    def test_parent_assembles_original_order_after_reversed_completions(self):
        records = [self.record(i) for i in (10, 2, 1)]
        original = copy.deepcopy(records)
        context = dict(manifest=None, road_network=None)
        output = self.root/'complete'
        def reversed_results(tasks, workers):
            for task in reversed(list(tasks)):
                yield fake_station_worker(task)
        with mock.patch.object(bags, 'discover_bags', return_value=(records, context)), \
             mock.patch.object(bags, 'verify_capture_inputs'), \
             mock.patch.object(bags, 'iter_imported_stations', side_effect=reversed_results), \
             contextlib.redirect_stdout(io.StringIO()):
            result = bags.main(['unused-bag-root', '--output-dir', str(output), '--import-workers', '2'])
        self.assertEqual(result, 0)
        report = json.loads((output/'import_report.json').read_text())
        self.assertEqual(report['status'], 'complete')
        self.assertEqual([r['station_id'] for r in report['bags']], [r['station_id'] for r in original])
        manifest = json.loads(Path(report['sessions'][0]['manifest']).read_text())
        self.assertEqual(manifest['station_order'], [r['station_id'] for r in original])
        self.assertEqual([r['station_id'] for r in manifest['stations']], manifest['station_order'])
        for item in report['bags']:
            self.assertIn('processing', item)
            self.assertEqual(item['coverage'], original[0]['coverage'])

    def test_parent_reports_failure_never_complete_when_worker_raises(self):
        records = [self.record(0), self.record(1)]
        output = self.root/'failed'
        def failed_results(tasks, workers):
            tasks = list(tasks)
            yield fake_station_worker(tasks[0])
            raise RuntimeError(f'{tasks[1][1]["bag"]}: deliberate import failure')
        with mock.patch.object(bags, 'discover_bags', return_value=(records, dict(manifest=None, road_network=None))), \
             mock.patch.object(bags, 'verify_capture_inputs'), \
             mock.patch.object(bags, 'iter_imported_stations', side_effect=failed_results), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as caught:
            bags.main(['unused-bag-root', '--output-dir', str(output), '--import-workers', '2'])
        self.assertEqual(caught.exception.code, 1)
        report = json.loads((output/'import_report.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertIn('bag_1', report['error'])
        self.assertFalse((output/'sessions/run01/station_clouds.json').exists())


if __name__ == '__main__':
    unittest.main()
