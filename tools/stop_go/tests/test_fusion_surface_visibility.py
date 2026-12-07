#!/usr/bin/env python3
"""Focused finite-patch/raw-ray tests outside the frozen source directory."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_visibility import (CandidateSpool, MeasuredRayFrame, frame_patch_masks,
    patch_interior_radii, verify_candidates, verify_patch_frames)


def plane(x=5., extent=.08, step=.04):
    a = np.arange(-extent, extent + step / 2, step)
    y, z = np.meshgrid(a, a)
    return np.column_stack((np.full(y.size, x), y.ravel(), z.ravel()))


class FootprintTests(unittest.TestCase):
    def setUp(self):
        self.points = plane()
        self.normals = np.tile([1., 0., 0.], (len(self.points), 1))
        self.piece = {'points': self.points, '_normals': self.normals}
        self.tree = cKDTree(self.points)

    def test_interior_has_finite_circle_but_edge_does_not(self):
        radii = patch_interior_radii(np.array([[5., 0., 0.], [5., .08, 0.]]),
            np.array([[1., 0., 0.], [1., 0., 0.]]), self.piece, self.tree)
        self.assertGreater(radii[0], .02)
        self.assertEqual(radii[1], 0.)

    def test_scan_line_is_not_a_surface(self):
        xyz = np.column_stack((np.full(9, 5.), np.linspace(-.08, .08, 9), np.zeros(9)))
        piece = {'points': xyz, '_normals': np.tile([1., 0., 0.], (9, 1))}
        radius = patch_interior_radii(np.array([[5., 0., 0.]]), np.array([[1., 0., 0.]]),
                                      piece, cKDTree(xyz))
        self.assertEqual(radius[0], 0.)

    def test_unknown_normals_or_parallel_layer_cannot_supply_footprint(self):
        self.piece['_normals'][:] = np.nan
        radius = patch_interior_radii(np.array([[5., 0., 0.]]), np.array([[1., 0., 0.]]), self.piece, self.tree)
        self.assertEqual(radius[0], 0.)
        self.piece['_normals'][:] = [1., 0., 0.]
        radius = patch_interior_radii(np.array([[5.06, 0., 0.]]), np.array([[1., 0., 0.]]), self.piece, self.tree)
        self.assertEqual(radius[0], 0.)


class RayTests(unittest.TestCase):
    center = np.array([[5., 0., 0.]])
    normal = np.array([[1., 0., 0.]])
    radius = np.array([.06])

    def check(self, points, **kwargs):
        return frame_patch_masks(MeasuredRayFrame(np.asarray(points, dtype=float)),
                                self.center, self.normal, self.radius, **kwargs)

    def test_actual_ray_crossing_finite_patch_is_conflict(self):
        conflict, blocked, observed, _ = self.check([[5.2, 0., 0.]])
        self.assertTrue(conflict[0]); self.assertFalse(blocked[0]); self.assertTrue(observed[0])

    def test_foreground_and_real_two_layers_remain_unknown(self):
        conflict, blocked, observed, _ = self.check([[4.8, 0., 0.]])
        self.assertFalse(conflict[0]); self.assertTrue(blocked[0]); self.assertTrue(observed[0])
        conflict, blocked, observed, _ = self.check([[5., 0., 0.]])
        self.assertFalse(conflict[0]); self.assertFalse(blocked[0]); self.assertTrue(observed[0])

    def test_neighbor_foreground_vetoes_background_crossing(self):
        conflict, blocked, _, _ = self.check([[5.2, 0., 0.], [4.8, .01, 0.]])
        self.assertFalse(conflict[0]); self.assertTrue(blocked[0])

    def test_same_surface_return_vetoes_background_crossing(self):
        conflict, blocked, observed, _ = self.check([[5.2, 0., 0.], [5., .01, 0.]])
        self.assertFalse(conflict[0]); self.assertFalse(blocked[0]); self.assertTrue(observed[0])

    def test_uncovered_or_boundary_rays_do_not_extrapolate(self):
        for frame in ([[5.2, 2., 0.]], [[10., .12, 0.]]):
            conflict, _, observed, _ = self.check(frame)
            self.assertFalse(conflict[0]); self.assertFalse(observed[0])

    def test_grazing_and_density_cap_remain_unknown(self):
        result = frame_patch_masks(MeasuredRayFrame(np.array([[5.2, 0., 0.]])),
            self.center, np.array([[0., 1., 0.]]), self.radius)
        self.assertFalse(result[0][0]); self.assertFalse(result[2][0])
        result = self.check([[5.2, 0., 0.], [5.3, 0., 0.]], maximum_rays_per_patch=1)
        self.assertFalse(result[0][0]); self.assertTrue(result[3][0])

    def test_three_of_five_frames_required(self):
        hit = np.array([[5.2, 0., 0.]])
        unknown = np.array([[5.2, 2., 0.]])
        for good, expected in [(2, False), (3, True)]:
            checked = verify_patch_frames([hit] * good + [unknown] * (5-good),
                self.center, self.normal, self.radius, origin=np.zeros(3), rotation=np.eye(3))
            self.assertEqual(bool(checked['contradicted'][0]), expected)
        checked = verify_patch_frames([hit] * 2, self.center, self.normal, self.radius,
                                     origin=np.zeros(3), rotation=np.eye(3))
        self.assertFalse(checked['contradicted'][0])

    def test_actual_acquisition_pose_transforms_rays(self):
        origin = np.array([2., -1., .5])
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        local_hit = ((self.center-origin) @ rotation) * 1.04
        checked = verify_patch_frames([local_hit] * 5, self.center, self.normal, self.radius,
                                     origin=origin, rotation=rotation)
        self.assertTrue(checked['contradicted'][0])


class IntegrationTests(unittest.TestCase):
    def scene(self):
        pieces = []
        for i, origin in enumerate(([0., 0., 0.], [0., 0., 0.], [0., 2., 0.])):
            xyz = plane(x=5. if i == 0 else 5.2)
            pieces.append({'points': xyz, '_normals': np.tile([1., 0., 0.], (len(xyz), 1)),
                'node_code': i, 'session_code': i, 'physical_code': i,
                'sensor_origin': np.array(origin), 'origin': np.array(origin), 'rotation': np.eye(3),
                'station_visibility_station': {'station_id': str(i)},
                'visibility_session': str(i), 'visibility_base_dir': '.'})
        points = np.concatenate([p['points'] for p in pieces])
        normals = np.concatenate([p['_normals'] for p in pieces])
        nodes = np.repeat(np.arange(3), len(pieces[0]['points']))
        trees = [cKDTree(p['points']) for p in pieces]
        query_index = int(np.argmin(np.linalg.norm(pieces[0]['points'] - [5., 0., 0.], axis=1)))
        return pieces, points, normals, nodes, trees, query_index

    @staticmethod
    def evidence(piece):
        raw = ((np.array([[5., 0., 0.]]) - piece['sensor_origin']) @ piece['rotation']) * 1.04
        frames = [raw.copy() for _ in range(5)]
        return SimpleNamespace(raw_frames=frames, frame_windows=list(range(5)),
            frame_digests=[str(i) for i in range(5)], audit={'test_only': True},
            _rays=[MeasuredRayFrame(frame) for frame in frames])

    def run_scene(self, variation=None):
        pieces, points, normals, nodes, trees, query_index = self.scene()
        if variation:
            variation(pieces)
        with tempfile.TemporaryDirectory() as directory:
            spool = CandidateSpool(directory, len(pieces))
            spool.append(1, np.array([query_index, query_index], dtype=np.uint32))
            spool.append(2, np.array([query_index], dtype=np.uint32))
            with patch('visibility_evidence.load_station_visibility',
                       side_effect=lambda station, **kw: self.evidence(pieces[int(station['station_id'])])):
                output, report = verify_candidates(spool, points, normals, nodes, pieces, trees, SimpleNamespace())
            spool.cleanup()
        return output[query_index], report, query_index

    def test_independent_sources_confirm_and_duplicates_do_not_add_votes(self):
        conflict, report, index = self.run_scene()
        self.assertTrue(conflict)
        self.assertTrue(report['complete'])
        self.assertEqual(report['confirmed'], 1)
        self.assertEqual(report['tested'], 2)
        self.assertEqual(report['ray_source_candidate_count'][index], 2)

    def test_session_physical_or_baseline_independence_missing_is_unknown(self):
        variations = [lambda p: p[2].update(session_code=p[1]['session_code']),
                      lambda p: p[2].update(physical_code=p[1]['physical_code']),
                      lambda p: p[2].update(origin=np.array([0., .5, 0.]))]
        for variation in variations:
            conflict, report, _ = self.run_scene(variation)
            self.assertFalse(conflict)
            self.assertEqual(report['unconfirmed_temporal_points'], 1)

    def test_same_physical_query_is_excluded(self):
        conflict, report, _ = self.run_scene(lambda p: p[1].update(physical_code=p[0]['physical_code']))
        self.assertFalse(conflict)
        self.assertEqual(report['tested'], 1)

    def test_raw_binding_missing_raises(self):
        with self.assertRaisesRegex(ValueError, 'raw visibility binding'):
            self.run_scene(lambda p: p[1].pop('station_visibility_station'))

    def test_empty_spool_never_loads_raw(self):
        pieces, points, normals, nodes, trees, _ = self.scene()
        with tempfile.TemporaryDirectory() as directory:
            spool = CandidateSpool(directory, len(pieces))
            with patch('visibility_evidence.load_station_visibility', side_effect=AssertionError('must not load')):
                conflict, report = verify_candidates(spool, points, normals, nodes, pieces, trees, SimpleNamespace())
        self.assertFalse(np.any(conflict)); self.assertTrue(report['complete']); self.assertEqual(report['tested'], 0)

    def test_threaded_spool_deduplicates_single_observer(self):
        with tempfile.TemporaryDirectory() as directory:
            spool = CandidateSpool(directory, 2)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: spool.append(1, np.arange(i, i + 5, dtype=np.uint32)), range(10)))
            spool.close()
            np.testing.assert_array_equal(spool.indices(1), np.arange(14))
            self.assertEqual(spool.counts[1], 50)
            spool.cleanup()
            self.assertFalse(any(Path(directory).iterdir()))


if __name__ == '__main__':
    unittest.main()
