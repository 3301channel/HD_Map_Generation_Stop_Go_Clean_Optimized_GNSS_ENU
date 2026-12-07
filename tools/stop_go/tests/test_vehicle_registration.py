#!/usr/bin/env python3
"""Registration regression tests: real geometry plus controlled graph topology."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_stations as reg
from hdmap_common.pcd_io import make_structured, write_pcd


class DescriptorCache:
    def __init__(self, *args):
        pass

    def descriptor(self, path):
        return np.ones((20, 60), dtype=np.float32)


class VehicleRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='vehicle_registration_test_')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def graph_case(self, sessions, accepted, *, optimizer=None):
        manifests = []
        expected = {}
        for session, ids in sessions.items():
            directory = self.root / session
            directory.mkdir()
            records = []
            for station in ids:
                index = int(station[1:])
                path = directory / f'{station}.pcd'
                path.write_bytes(b'fixture read is replaced by DescriptorCache')
                records.append({'station_id': station, 'physical_station_id': f'{session}/{station}',
                                'cloud': path.name})  # Exercise manifest-relative paths.
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler('xyz', [0.01 * index, 0.02 * index,
                                                                         0.10 * index]).as_matrix()
                pose[:3, 3] = [3 * index, 0.5 * index, 0.1 * index]
                expected[station] = pose
            manifest = directory / 'station_clouds.json'
            manifest.write_text(json.dumps({'stations': records, 'station_order': ids}))
            manifests += ['--session', f'{session}={manifest}']

        def pair(cache, target, source, args, **kwargs):
            target, source = Path(target).stem, Path(source).stem
            ok = frozenset((target, source)) in {frozenset(x) for x in accepted}
            return {
                'accepted': ok, 'transform': np.linalg.inv(expected[target]) @ expected[source],
                'information': np.eye(6), 'fitness': 1.0 if ok else 0.0,
                'rmse': 0.0, 'reverse_fitness': 1.0 if ok else 0.0, 'reverse_rmse': 0.0,
                'reciprocal_translation': 0.0, 'reciprocal_rotation_deg': 0.0,
                'information_ratio': 1.0, 'descriptor_similarity': kwargs.get('descriptor_similarity_value', 0.0),
                'hypothesis': 'controlled_geometry', 'rejection_reasons': [] if ok else ['no_overlap'],
            }

        output = self.root / 'output'
        argv = ['register_stations.py', *manifests, '--output-dir', str(output),
                '--initialization', 'overlap', '--level-prior-deg', '0', '--no-closed',
                '--descriptor-top-k', '0']
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', argv))
            stack.enter_context(patch.object(reg, 'CloudCache', DescriptorCache))
            stack.enter_context(patch.object(reg, 'register_pair', pair))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            if optimizer:
                stack.enter_context(patch.object(reg, 'optimize', optimizer))
            status = reg.main()
        return status, output, expected

    def assert_poses(self, output, expected):
        with (output / 'station_poses.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('xyz', [float(row[key]) for key in
                                                                  ('roll', 'pitch', 'yaw')]).as_matrix()
            pose[:3, 3] = [float(row[key]) for key in ('x', 'y', 'z')]
            np.testing.assert_allclose(pose, expected[row['station_id']], atol=1e-6)

    def test_multiple_sessions_without_shared_station_ids(self):
        status, output, expected = self.graph_case(
            {'run01': ['S0', 'S1'], 'run02': ['S2', 'S3']},
            [('S0', 'S1'), ('S2', 'S3'), ('S1', 'S3'), ('S0', 'S2')])
        self.assertEqual(status, 0)
        self.assert_poses(output, expected)
        report = json.loads((output / 'registration_report.json').read_text())
        self.assertTrue(report['optimizer_success'])
        self.assertEqual(report['edge_types']['overlap_bridge'], 1)
        self.assertEqual(report['graph_diagnostics']['cross_session_bridges'], [])
        self.assertGreaterEqual(report['graph_diagnostics']['cycle_rank'], 1)

    def test_single_cross_session_bridge_is_rejected(self):
        status, output, _ = self.graph_case(
            {'run01': ['S0', 'S1'], 'run02': ['S2', 'S3']},
            [('S0', 'S1'), ('S2', 'S3'), ('S1', 'S3')])
        self.assertEqual(status, 1)
        self.assertFalse((output / 'station_poses.csv').exists())
        report = json.loads((output / 'registration_failure.json').read_text())
        self.assertIn('independent alternative path', report['error'])
        self.assertEqual(len(report['graph_diagnostics']['cross_session_bridges']), 1)
        self.assertEqual(report['graph_diagnostics']['cycle_rank'], 0)

    def test_local_second_neighbour_creates_cycle(self):
        status, output, _ = self.graph_case(
            {'run01': ['S0', 'S1', 'S2']}, [('S0', 'S1'), ('S1', 'S2'), ('S0', 'S2')])
        self.assertEqual(status, 0)
        report = json.loads((output / 'registration_report.json').read_text())
        self.assertEqual(report['edge_types']['local_redundancy'], 1)
        self.assertEqual(report['graph_diagnostics']['cycle_rank'], 1)
        self.assertEqual(report['graph_diagnostics']['bridges'], [])
        with (output / 'registration_edges.csv').open() as stream:
            self.assertTrue(all(row['uncertain'] == '1' for row in csv.DictReader(stream)))

    def test_later_stop_bridges_failed_adjacent_pair(self):
        status, output, expected = self.graph_case(
            {'run01': ['S0', 'S1', 'S2']}, [('S1', 'S2'), ('S0', 'S2')])
        self.assertEqual(status, 0)
        self.assert_poses(output, expected)
        with (output / 'registration_attempts.csv').open() as stream:
            attempts = list(csv.DictReader(stream))
        self.assertTrue(any(row['accepted'] == '0' for row in attempts))

    def test_disconnected_station_failure_keeps_diagnostics(self):
        status, output, _ = self.graph_case(
            {'run01': ['S0', 'S1'], 'run02': ['S2', 'S3']},
            [('S0', 'S1'), ('S2', 'S3')])
        self.assertEqual(status, 1)
        self.assertFalse((output / 'station_poses.csv').exists())
        self.assertTrue((output / 'registration_attempts.csv').is_file())
        report = json.loads((output / 'registration_failure.json').read_text())
        self.assertEqual(report['uninitialized_stations'], ['run02/S2', 'run02/S3'])
        self.assertIn('no verified overlap bridge', report['error'])

    def test_optimizer_nonconvergence_is_not_exported(self):
        def fail(poses, edges, args):
            return poses, SimpleNamespace(success=False, message='forced nonconvergence')
        status, output, _ = self.graph_case(
            {'run01': ['S0', 'S1']}, [('S0', 'S1')], optimizer=fail)
        self.assertEqual(status, 1)
        self.assertFalse((output / 'station_poses.csv').exists())
        self.assertIn('did not converge', json.loads(
            (output / 'registration_failure.json').read_text())['error'])

    def test_final_residual_is_rechecked_after_loop_pruning(self):
        calls = []

        def change_after_pruning(poses, edges, args):
            calls.append(len(edges))
            result = SimpleNamespace(success=True, status=1, cost=0.0, message='fixture')
            if len(calls) == 1:
                # Add a conflicting optional loop. The first solve leaves its
                # spanning tree correct and therefore prunes this loop.
                loop = reg.Edge(0, 2, np.eye(4), np.eye(6), 'test_loop',
                                1.0, 0.0, 0.0, 0.0, 1.0, 1.0, True, 'fixture')
                edges.append(loop)
                return poses, result
            invalid = [pose.copy() for pose in poses]
            invalid[1][0, 3] += 2.0
            return invalid, result

        status, output, _ = self.graph_case(
            {'run01': ['S0', 'S1', 'S2']}, [('S0', 'S1'), ('S1', 'S2')],
            optimizer=change_after_pruning)
        self.assertEqual(status, 1)
        self.assertEqual(len(calls), 2)
        self.assertFalse((output / 'station_poses.csv').exists())
        self.assertIn('after pruning', json.loads(
            (output / 'registration_failure.json').read_text())['error'])

    def test_actual_registration_recovers_known_rigid_transform(self):
        rng = np.random.default_rng(4)
        # Asymmetric facades, ground, and columns: several surface directions,
        # different scales, sufficient points for FPFH at 40 cm.
        planes = []
        for axis, offset, bounds, count in [
            (2, -1.5, [(-12, 18), (-8, 16)], 10000),
            (0, 13.0, [(-8, 7), (-1.5, 7)], 5000),
            (1, 11.0, [(-5, 17), (-1.5, 4)], 5000),
            (0, -7.0, [(2, 12), (-1.5, 3)], 3000)]:
            points = np.empty((count, 3))
            points[:, axis] = offset
            other = [dim for dim in range(3) if dim != axis]
            for dim, limits in zip(other, bounds):
                points[:, dim] = rng.uniform(*limits, count)
            planes.append(points)
        target = np.concatenate(planes)
        target += rng.normal(0.0, 0.003, target.shape)
        expected = np.eye(4)
        expected[:3, :3] = Rotation.from_euler('xyz', [0.02, -0.03, 0.25]).as_matrix()
        expected[:3, 3] = [4.2, -2.1, 0.4]
        source = (target - expected[:3, 3]) @ expected[:3, :3]
        paths = []
        for name, points in [('target', target), ('source', source)]:
            path = self.root / f'{name}.pcd'
            write_pcd(path, make_structured({axis: points[:, i].astype('<f4')
                                            for i, axis in enumerate(('x', 'y', 'z'))}))
            paths.append(path)
        args = SimpleNamespace(coarse_max_correspondence=1.2, fine_max_correspondence=0.4,
                               minimum_fitness=0.35, maximum_rmse=0.25,
                               maximum_reciprocal_translation=0.1, maximum_reciprocal_rotation=0.5,
                               minimum_information_ratio=1e-6)
        reg.o3d.utility.random.seed(0)
        result = reg.register_pair(reg.CloudCache(0.4, 0.15, 2), *paths, args, include_global=True)
        self.assertTrue(result['accepted'], result['rejection_reasons'])
        error = np.linalg.inv(expected) @ result['transform']
        self.assertLess(np.linalg.norm(error[:3, 3]), 0.05)
        self.assertLess(reg.rotation_angle_deg(error), 0.2)
        self.assertGreater(result['reverse_fitness'], 0.9)

    def pair_args(self):
        return SimpleNamespace(coarse_max_correspondence=1.2, fine_max_correspondence=0.4,
                               minimum_fitness=0.35, maximum_rmse=0.25,
                               maximum_reciprocal_translation=0.1, maximum_reciprocal_rotation=0.5,
                               minimum_information_ratio=1e-6, minimum_observability_ratio=1e-4)

    def test_featureless_plane_rejected_despite_perfect_fit(self):
        x, y = np.meshgrid(np.linspace(7, 35, 141), np.linspace(-10, 10, 101))
        points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.5)))
        path = write_pcd(self.root / 'plane.pcd', make_structured({
            name: points[:, index].astype('<f4') for index, name in enumerate('xyz')}))
        reg.o3d.utility.random.seed(0)
        result = reg.register_pair(reg.CloudCache(.4, .15), path, path, self.pair_args(), include_global=True)
        self.assertFalse(result['accepted'])
        self.assertIn('degenerate_geometry', result['rejection_reasons'])
        self.assertGreater(result['fitness'], .99)
        self.assertGreater(result['information_ratio'], 1e-6)
        self.assertLess(result['observability_ratio'], 1e-10)
        self.assertEqual(len(result['weak_modes']), 3)

    def test_observability_is_invariant_to_common_rigid_coordinate_change(self):
        rng = np.random.default_rng(31)
        points = rng.uniform(-10, 10, (3000, 3))
        normals = np.eye(3)[np.arange(len(points)) % 3]
        def value(xyz, n):
            cloud = reg.o3d.geometry.PointCloud(reg.o3d.utility.Vector3dVector(xyz))
            cloud.normals = reg.o3d.utility.Vector3dVector(n)
            return reg.geometric_observability(cloud, cloud, np.eye(4), .1)
        a = value(points, normals)
        rotation = Rotation.from_euler('xyz', [.8, -.6, 1.1]).as_matrix()
        b = value(points @ rotation.T + [100, -320, 7], normals @ rotation.T)
        np.testing.assert_allclose(a['observability_eigenvalues'], b['observability_eigenvalues'], atol=1e-12)

    def test_empty_descriptor_cells_never_become_positive_features(self):
        angle = np.linspace(-np.pi / 3, np.pi / 3, 300)
        floor = np.column_stack((20 * np.cos(angle), 20 * np.sin(angle), np.full(len(angle), -1.5)))
        descriptor = reg.scan_context(floor)
        self.assertGreater(np.count_nonzero(descriptor.observed), 0)
        self.assertTrue(np.all(descriptor.heights[~descriptor.observed] == 0))
        self.assertTrue(np.all(descriptor.heights == 0))
        self.assertEqual(reg.descriptor_similarity(descriptor, descriptor), 0)
        # Observe real features and check that rotation of a masked descriptor
        # does not add information from the unobserved two thirds of the FoV.
        floor[::10, 2] = np.linspace(0, 3, len(floor[::10]))
        descriptor = reg.scan_context(floor)
        rotated = reg.ScanDescriptor(np.roll(descriptor.heights, 9, axis=1),
                                     np.roll(descriptor.observed, 9, axis=1))
        self.assertGreater(reg.descriptor_similarity(descriptor, rotated), .99)

    def fake_pair(self, reverse_failure=True, fgr_failure=False):
        # Isolate candidate selection while exercising the actual forward,
        # reverse and reciprocal gates in evaluate_candidate.
        source = SimpleNamespace(points=np.zeros((600, 3)))
        target = SimpleNamespace(points=np.ones((600, 3)))
        class Cache:
            def get(self, path):
                cloud = target if path == 'target' else source
                return cloud, cloud, None, None
        def matrix(x):
            result = np.eye(4); result[0, 3] = x
            return result
        def refinement(src, dst, distance, initial):
            pose = initial.copy()
            is_fgr = abs(abs(pose[0, 3]) - 1) < .01
            if src is target and is_fgr and reverse_failure:
                pose[0, 3] += .3
            return SimpleNamespace(transformation=pose, fitness=.95 if is_fgr else .92, inlier_rmse=.02)
        geometry = {'information': np.eye(6), 'observability_ratio': .1,
                    'weak_modes': [], 'observability_eigenvalues': [1] * 6}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(reg, 'fgr', side_effect=RuntimeError('bad FGR') if fgr_failure else None,
                                             return_value=matrix(1)))
            stack.enter_context(patch.object(reg, 'ransac', return_value=matrix(2)))
            stack.enter_context(patch.object(reg, 'refine', refinement))
            stack.enter_context(patch.object(reg, 'geometric_observability', return_value=geometry))
            stack.enter_context(patch.object(reg.o3d.pipelines.registration,
                                            'get_information_matrix_from_point_clouds', return_value=np.eye(6)))
            return reg.register_pair(Cache(), 'target', 'source', self.pair_args(), include_global=True)

    def test_lower_scoring_valid_candidate_survives_best_candidate_rejection(self):
        result = self.fake_pair()
        self.assertTrue(result['accepted'])
        self.assertEqual(result['hypothesis'], 'fpfh_ransac')
        self.assertEqual(len(result['candidate_diagnostics']), 2)
        self.assertIn('reciprocal_translation', result['candidate_diagnostics'][0]['rejection_reasons'])

    def test_fgr_exception_does_not_suppress_ransac(self):
        result = self.fake_pair(fgr_failure=True)
        self.assertTrue(result['accepted'])
        self.assertEqual(result['hypothesis'], 'fpfh_ransac')

    def test_competing_credible_but_different_transforms_are_rejected(self):
        result = self.fake_pair(reverse_failure=False)
        self.assertFalse(result['accepted'])
        self.assertIn('ambiguous_hypotheses', result['rejection_reasons'])

    def test_information_strength_survives_common_graph_scale(self):
        information = np.diag([1., 2, 3, 4, 5, 6])
        low = reg.information_sqrt(information, common_scale=100)
        high = reg.information_sqrt(100 * information, common_scale=100)
        np.testing.assert_allclose(high, 10 * low)

    def test_large_map_coordinate_does_not_fail_legacy_information_ratio(self):
        rng = np.random.default_rng(63)
        points = rng.uniform(-8, 8, (2000, 3)) + [10000, -8000, 100]
        cloud = reg.o3d.geometry.PointCloud(reg.o3d.utility.Vector3dVector(points))
        cloud.normals = reg.o3d.utility.Vector3dVector(np.eye(3)[np.arange(len(points)) % 3])
        result = SimpleNamespace(transformation=np.eye(4), fitness=1., inlier_rmse=0.)
        checked = reg.evaluate_candidate(cloud, cloud, result, self.pair_args(), 'coordinate_probe')
        self.assertTrue(checked['accepted'], checked['rejection_reasons'])
        self.assertLess(checked['information_ratio'], 1e-6)
        self.assertGreater(checked['observability_ratio'], 1e-4)

    def test_removing_bridge_cannot_silently_detach_stations(self):
        nodes = [reg.Node(i, 'run01', str(i), str(i), self.root / 'unused', i) for i in range(3)]
        edge = reg.Edge(0, 1, np.eye(4), np.eye(6), 'fixture', 1, 0, 0, 0, 1, 1, True, 'fixture')
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            reg.enforce_graph_quality(nodes, [edge], SimpleNamespace(initialization='overlap',
                                        require_cross_session_redundancy=True), {})

    def test_partial_fov_8m_turn_occlusion_and_independent_noise(self):
        rng = np.random.default_rng(22)
        planes = []
        for count, axis, value, low, high in [
                (18000, 2, -1.5, [2, -18, 0], [50, 18, 1]),
                (14000, 0, 40, [0, -15, -1.5], [1, 16, 5]),
                (12000, 1, -12, [4, 0, -1.5], [37, 1, 4]),
                (9000, 1, 14, [10, 0, -1.5], [30, 1, 4]),
                (6000, 0, 16, [0, 2, -1.5], [1, 6, 2])]:
            points = rng.uniform(low, high, (count, 3))
            points[:, axis] = value
            planes.append(points)
        world = np.vstack(planes)
        expected = np.eye(4)
        expected[:3, :3] = Rotation.from_euler('xyz', [.006, .01, np.deg2rad(15)]).as_matrix()
        expected[:3, 3] = [8, .3, .03]
        paths = []
        selected = []
        for name, pose in [('target', np.eye(4)), ('source', expected)]:
            local = (world - pose[:3, 3]) @ pose[:3, :3]
            azimuth = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
            elevation = np.degrees(np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1)))
            visible = ((abs(azimuth) <= 60) & (elevation >= -12) & (elevation <= 8) &
                       (np.linalg.norm(local, axis=1) < 60))
            # An actual ray/rectangle occlusion test, not an arbitrary crop.
            denominator = world[:, 0] - pose[0, 3]
            t = np.divide(16 - pose[0, 3], denominator, out=np.full(len(world), 2.),
                          where=abs(denominator) > 1e-8)
            intersection = pose[:3, 3] + t[:, None] * (world - pose[:3, 3])
            occluded = ((t > 0) & (t < .999) & (intersection[:, 1] > 2) &
                        (intersection[:, 1] < 6) & (intersection[:, 2] > -1.5) &
                        (intersection[:, 2] < 2))
            visible &= ~occluded
            selected.append(visible)
            local = local[visible]
            local = local[rng.random(len(local)) > .1]
            local += rng.normal(0, .003, local.shape)
            paths.append(write_pcd(self.root / f'{name}.pcd', make_structured({
                axis: local[:, i].astype('<f4') for i, axis in enumerate('xyz')})))
        self.assertFalse(np.array_equal(*selected))
        reg.o3d.utility.random.seed(0)
        result = reg.register_pair(reg.CloudCache(.4, .15), *paths, self.pair_args(), include_global=True)
        self.assertTrue(result['accepted'], result['rejection_reasons'])
        error = np.linalg.inv(expected) @ result['transform']
        self.assertLess(np.linalg.norm(error[:3, 3]), .05)
        self.assertLess(reg.rotation_angle_deg(error), .2)
        self.assertLess(result['reverse_fitness'], .9)  # genuinely partial overlap

    def test_opposite_fixed_fov_without_bridge_does_not_export_a_map(self):
        rng = np.random.default_rng(29)
        floor = rng.uniform([-40, -25, -1.5], [40, 25, -1.5], (40000, 3))
        front_wall = rng.uniform([20, -10, -1.5], [20, 10, 4], (8000, 3))
        world = np.vstack([floor, front_wall])
        inputs, visible_sets = [], []
        for name, yaw in [('run01', 0), ('run02', np.pi)]:
            rotation = Rotation.from_euler('z', yaw).as_matrix()
            local = world @ rotation
            azimuth = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
            elevation = np.degrees(np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1)))
            visible = (abs(azimuth) < 60) & (elevation >= -12) & (elevation <= 8)
            visible_sets.append(visible)
            points = local[visible]
            cloud = write_pcd(self.root / f'{name}.pcd', make_structured({
                axis: points[:, i].astype('<f4') for i, axis in enumerate('xyz')}))
            manifest = self.root / f'{name}.json'
            manifest.write_text(json.dumps({'stations': [{'station_id': 'S0',
                'physical_station_id': name + '/S0', 'cloud': str(cloud)}]}))
            inputs += ['--session', name + '=' + str(manifest)]
        self.assertEqual(np.count_nonzero(visible_sets[0] & visible_sets[1]), 0)
        output = self.root / 'opposite_failure'
        argv = ['register_stations.py', *inputs, '--output-dir', str(output),
                '--initialization', 'overlap', '--level-prior-deg', '0', '--no-closed']
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(reg.main(), 1)
        self.assertFalse((output / 'station_poses.csv').exists())
        failure = json.loads((output / 'registration_failure.json').read_text())
        self.assertEqual(failure['uninitialized_stations'], ['run02/S0'])

    def test_repeated_structures_reject_two_real_geometric_solutions(self):
        rng = np.random.default_rng(39)
        surfaces = []
        for axis in range(3):
            for value in ([6, 12], [-4, 4], [-1, 5])[axis]:
                points = rng.uniform([6, -4, -1], [12, 4, 5], (2000, 3))
                points[:, axis] = value
                surfaces.append(points)
        source = np.vstack(surfaces)
        target = np.vstack([source, source + [15, 0, 0]])
        paths = []
        for name, points in [('repeated_target', target), ('one_structure', source)]:
            paths.append(write_pcd(self.root / f'{name}.pcd', make_structured({
                axis: points[:, i].astype('<f4') for i, axis in enumerate('xyz')})))
        alternate = np.eye(4); alternate[0, 3] = 15
        # Supply both real geometric hypotheses explicitly, then exercise actual
        # GICP, reciprocal, observability and ambiguity checks on repeated data.
        with patch.object(reg, 'fgr', return_value=np.eye(4)), patch.object(reg, 'ransac', return_value=alternate):
            result = reg.register_pair(reg.CloudCache(.4, .15), *paths, self.pair_args(), include_global=True)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['rejection_reasons'], ['ambiguous_hypotheses'])
        self.assertEqual(sum(item['accepted'] for item in result['candidate_diagnostics']), 2)


if __name__ == '__main__':
    unittest.main()
