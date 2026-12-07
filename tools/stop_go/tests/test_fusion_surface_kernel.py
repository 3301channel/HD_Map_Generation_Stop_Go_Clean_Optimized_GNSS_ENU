"""Focused surface-metric regressions, kept outside the releasable source tree."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('surface_kernel_under_test', SOURCE / 'fusion_support.py')
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)


class RecordingSpool:
    def __init__(self, directory=None, node_count=None):
        self.records = []
        self.lock = threading.Lock()
        self.cleaned = False
        self.directory = directory

    def append(self, observer_index, indices):
        assert indices.dtype == np.uint32
        with self.lock:
            self.records.append((observer_index, indices.copy()))

    def cleanup(self):
        self.cleaned = True

    def canonical(self):
        return sorted((observer, int(index)) for observer, indices in self.records for index in indices)


def arguments(**changes):
    values = dict(conflict_radius=.30, support_radius=.12, maximum_static_spread=.05,
        support_normal_angle_deg=30., minimum_sessions=2, minimum_physical_stations=2,
        minimum_viewpoint_baseline=1., static_voxel=.001, tile_size=20.,
        fusion_workers=1, normal_workers=1)
    values.update(changes)
    return SimpleNamespace(**values)


def scene(base, offsets, normals=(0., 0., 1.)):
    base = np.asarray(base, dtype=float).reshape(-1, 3)
    result = []
    for index, offset in enumerate(offsets):
        points = base + np.asarray(offset)
        normal = np.tile(np.asarray(normals, dtype=float), (len(points), 1))
        result.append(dict(points=points, normals=normal,
            intensity=np.arange(len(points), dtype=float) + index,
            observations=np.full(len(points), 3., dtype=float), node_code=index,
            session_code=index, physical_code=index, origin=np.array([2. * index, 0., 2.])))
    return result


def vote(pieces, workers=1):
    args = arguments(fusion_workers=workers)
    args.surface_spool = RecordingSpool()
    for piece in pieces:
        piece['_normals'] = piece['normals']
        piece['_lower'] = piece['points'].min(axis=0) - args.conflict_radius
        piece['_upper'] = piece['points'].max(axis=0) + args.conflict_radius
    trees = [cKDTree(piece['points']) for piece in pieces]
    points = np.concatenate([piece['points'] for piece in pieces])
    normals = np.concatenate([piece['normals'] for piece in pieces])
    arrays = fusion._geometric_vote_arrays(points, normals, pieces, trees, args)
    assert len(arrays) == 12
    return arrays, args


def run_with_verifier(pieces, verifier=None, args=None):
    captured = {}
    def verify(spool, points, normals, nodes, sources, trees, args):
        captured['spool'] = spool
        captured['directory'] = spool.directory
        captured['trees_usable'] = all(np.isfinite(tree.query(piece['points'][0])[0])
                                       for tree, piece in zip(trees, sources))
        count = np.zeros(len(points), dtype=np.uint16)
        for observer, indices in spool.records:
            count[indices] += 1
        conflict = np.zeros(len(points), dtype=bool)
        if verifier is not None:
            verifier(spool, conflict, count)
        return conflict, dict(ray_source_candidate_count=count,
            confirmed_conflict_points=int(conflict.sum()),
            candidate_source_query_pairs=int(count.sum()))
    module = SimpleNamespace(CandidateSpool=RecordingSpool, verify_candidates=verify)
    with mock.patch.dict(sys.modules, {'fusion_visibility': module}):
        result = fusion.geometric_fusion(copy.deepcopy(pieces), args or arguments())
    assert captured['spool'].cleaned
    assert not Path(captured['directory']).exists()
    assert captured['trees_usable']
    return result, captured


class SurfaceKernelTests(unittest.TestCase):
    def test_coplanar_shifted_sampling_retained_with_zero_normal_spread(self):
        pieces = scene([[0., 0., 0.], [1., 1., 0.]], [(0., 0., 0.), (.07, 0., 0.), (-.07, 0., 0.)])
        arrays, args = vote(pieces)
        np.testing.assert_array_equal(arrays[0], np.concatenate([p['points'] for p in pieces]))
        np.testing.assert_array_equal(arrays[3], 0.)
        self.assertEqual(args.surface_spool.canonical(), [])
        self.assertGreater(args.surface_vote_diagnostics['tangential_sampling_rms_m'], .03)
        result, _ = run_with_verifier(pieces)
        self.assertEqual(result['supported_points'], 6)
        self.assertEqual(result['kept_voxels'], 6)
        self.assertEqual(result['rejected_spread'], 0)
        np.testing.assert_array_equal(result['spread_m'], 0.)
        self.assertEqual(set(map(tuple, result['points'])), set(map(tuple, np.concatenate([p['points'] for p in pieces]))))

    def test_six_centimetre_parallel_layers_never_cross_support(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., 0.), (0., 0., .06), (0., 0., .06)])
        arrays, args = vote(pieces)
        np.testing.assert_array_equal(arrays[4], 2)
        np.testing.assert_array_equal(arrays[11], 2)
        np.testing.assert_array_equal(arrays[3], 0.)
        np.testing.assert_array_equal(arrays[8], False)
        self.assertEqual(args.surface_spool.canonical(), [(0, 2), (0, 3), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)])
        self.assertEqual(args.surface_vote_diagnostics['normal_error_counts']['support_source_query_pairs'], 8)
        self.assertEqual(args.surface_vote_diagnostics['ray_candidate_source_query_pairs'], 8)

    def test_same_physical_observer_does_not_nominate_independent_candidate(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., .06)])
        pieces[1]['physical_code'] = pieces[0]['physical_code']
        arrays, args = vote(pieces)
        self.assertEqual(args.surface_spool.canonical(), [])
        np.testing.assert_array_equal(arrays[4], 1)

    def test_supporting_source_cannot_also_nominate_conflict(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., 0.)])
        for key in ('points', 'normals'):
            value = [0., 0., .20] if key == 'points' else [0., 0., 1.]
            pieces[1][key] = np.vstack([pieces[1][key], value])
        for key in ('intensity', 'observations'):
            pieces[1][key] = np.r_[pieces[1][key], 1.]
        arrays, args = vote(pieces)
        self.assertNotIn((1, 0), args.surface_spool.canonical())
        self.assertEqual(arrays[4][0], 2)
        self.assertEqual(arrays[11][0], 2)
        self.assertFalse(arrays[8].any())

    def test_normal_offsets_use_noncentred_rms(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., .04), (0., 0., .04)])
        arrays, args = vote(pieces)
        self.assertAlmostEqual(arrays[3][0], np.sqrt((.04 ** 2 + .04 ** 2) / 3), places=15)
        self.assertGreater(arrays[3][0], .03)
        self.assertEqual(args.surface_spool.canonical(), [])

    def test_both_normals_constrain_support(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.10, 0., .02)])
        pieces[1]['normals'][:] = [np.sin(np.radians(25.)), 0., np.cos(np.radians(25.))]
        arrays, args = vote(pieces)
        np.testing.assert_array_equal(arrays[4], 1)
        self.assertEqual(len(args.surface_spool.canonical()), 2)

    def test_unknown_normals_use_nonzero_euclidean_error(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.10, 0., 0.)], normals=(np.nan, np.nan, np.nan))
        arrays, args = vote(pieces)
        np.testing.assert_allclose(arrays[3], .10 / np.sqrt(2.))
        np.testing.assert_array_equal(arrays[11], 0)
        np.testing.assert_array_equal(arrays[9], True)
        self.assertIsNone(args.surface_vote_diagnostics['normal_residual_rms_m'])
        self.assertIsNone(args.surface_vote_diagnostics['tangential_sampling_rms_m'])
        self.assertEqual(args.surface_spool.canonical(), [])
        result, _ = run_with_verifier(pieces)
        self.assertEqual(result['kept_voxels'], 0)
        self.assertEqual(result['rejected_spread'], 2)

    def test_mixed_unknown_support_cannot_fake_surface_precision(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.10, 0., 0.)])
        pieces[1]['normals'][:] = np.nan
        arrays, args = vote(pieces)
        np.testing.assert_allclose(arrays[3], .10 / np.sqrt(2.))
        self.assertEqual(args.surface_vote_diagnostics['normal_error_counts']['known_normal_support_pairs'], 1)
        self.assertEqual(args.surface_vote_diagnostics['normal_error_counts']['unknown_normal_support_pairs'], 3)

    def test_retained_unknown_support_is_not_precision_confirmation(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.07, 0., 0.)])
        pieces[1]['normals'][:] = np.nan
        result, _ = run_with_verifier(pieces)
        self.assertEqual(result['kept_voxels'], 2)
        self.assertTrue(np.all(result['normal_support_count'] < 2))
        self.assertEqual(result['evidence']['distance_only_supported_points'], 2)

    def test_sloped_road_retains_original_xyz(self):
        slope = .2
        normal = np.array([-slope, 0., 1.]) / np.sqrt(1. + slope ** 2)
        pieces = scene([[0., 0., 1.], [1., 0., 1.2], [2., 0., 1.4]],
                       [(0., 0., 0.), (.07, 0., .07 * slope)], normal)
        arrays, _ = vote(pieces)
        expected = np.concatenate([piece['points'] for piece in pieces])
        self.assertEqual(arrays[0].tobytes(), expected.tobytes())
        np.testing.assert_allclose(arrays[3], 0., atol=1e-15)
        result, _ = run_with_verifier(pieces)
        self.assertEqual(set(map(tuple, result['points'])), set(map(tuple, expected)))
        self.assertGreater(np.ptp(result['points'][:, 2]), .4)

    def test_one_and_four_workers_are_byte_identical_across_blocks(self):
        base = np.c_[np.arange(2100, dtype=float), np.zeros(2100), np.zeros(2100)]
        pieces = scene(base, [(0., 0., 0.), (.07, 0., 0.), (0., 0., .06), (.07, 0., .06)])
        one, a = vote(copy.deepcopy(pieces), 1)
        four, b = vote(copy.deepcopy(pieces), 4)
        for lhs, rhs in zip(one, four):
            self.assertEqual(lhs.dtype, rhs.dtype)
            self.assertEqual(lhs.shape, rhs.shape)
            self.assertEqual(lhs.tobytes(), rhs.tobytes())
        self.assertEqual(a.surface_vote_diagnostics, b.surface_vote_diagnostics)
        self.assertEqual(a.surface_spool.canonical(), b.surface_spool.canonical())
        self.assertTrue(a.surface_spool.canonical())

    def test_only_verifier_can_reject_conflict_and_counts_stay_separate(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., 0.), (0., 0., .06), (0., 0., .06)])
        def confirm(spool, conflict, count):
            self.assertEqual(len(spool.canonical()), 8)
            np.testing.assert_array_equal(count, 2)
            conflict[:2] = True
        result, _ = run_with_verifier(pieces, confirm)
        self.assertEqual(result['rejected_surface_conflicts'], 2)
        self.assertEqual(result['supported_points'], 2)
        self.assertEqual(result['kept_voxels'], 1)
        np.testing.assert_array_equal(result['node_count'], 2)
        np.testing.assert_array_equal(result['normal_support_count'], 2)
        np.testing.assert_array_equal(result['ray_source_candidate_count'], 2)
        np.testing.assert_array_equal(result['points'][:, 2], .06)
        self.assertNotIn('ray_source_candidate_count', result['evidence']['raw_ray_verification'])
        json.dumps(result['evidence'], allow_nan=False)

    def test_verifier_failure_cleans_temporary_spool_and_restores_args(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., .06)])
        created = []
        class Spool(RecordingSpool):
            def __init__(self, *args):
                super().__init__(*args)
                created.append(self)
        def fail(*args):
            raise ValueError('raw scans missing')
        args = arguments()
        prior = object()
        args.surface_spool = prior
        with tempfile.TemporaryDirectory() as directory:
            args.surface_work_dir = directory
            module = SimpleNamespace(CandidateSpool=Spool, verify_candidates=fail)
            with mock.patch.dict(sys.modules, {'fusion_visibility': module}):
                with self.assertRaisesRegex(ValueError, 'raw scans missing'):
                    fusion.geometric_fusion(pieces, args)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertIs(args.surface_spool, prior)
        self.assertTrue(created[0].cleaned)

    def test_real_verifier_needs_no_raw_binding_without_candidates(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.07, 0., 0.)])
        result = fusion.geometric_fusion(pieces, arguments())
        self.assertEqual(result['kept_voxels'], 2)
        self.assertTrue(result['evidence']['raw_ray_verification']['complete'])
        np.testing.assert_array_equal(result['ray_source_candidate_count'], 0)

    def test_real_verifier_refuses_candidate_without_raw_binding(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (0., 0., .06)])
        with self.assertRaisesRegex(ValueError, 'missing verified raw visibility binding'):
            fusion.geometric_fusion(pieces, arguments())

    def test_existing_session_and_baseline_gates_are_unchanged(self):
        pieces = scene([[0., 0., 0.]], [(0., 0., 0.), (.07, 0., 0.)])
        pieces[1]['session_code'] = pieces[0]['session_code']
        result, _ = run_with_verifier(pieces)
        self.assertEqual(result['kept_voxels'], 0)
        self.assertEqual(result['rejected_sessions'], 2)
        pieces[1]['session_code'] = 1
        pieces[1]['origin'] = pieces[0]['origin'].copy()
        result, _ = run_with_verifier(pieces)
        self.assertEqual(result['kept_voxels'], 0)
        self.assertEqual(result['rejected_baseline'], 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
