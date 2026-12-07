"""Conservative broad-phase proofs cannot supply measured ray/coverage evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_consistency import RayEvidence
from visibility_evidence import TemporalRayEvidence
from ray_model_validation import (summarize_ray_bounds, validate_pose_rays,
                                   _world_bound, _no_contradiction_bound)
from joint_registration import make_ray_pose_validator


def poses_at(*positions):
    poses = {}
    for i, position in enumerate(positions):
        pose = np.eye(4)
        pose[:3, 3] = position
        poses[i] = pose
    return poses


def plane_layers(reverse=False):
    z = np.linspace(-2., 2., 65)
    patches = []
    for side, ys in enumerate((np.linspace(-4., -.5, 65), np.linspace(.5, 4., 65))):
        y, zz = np.meshgrid(ys, z)
        x = 8. if bool(side) != reverse else 10.
        patches.append(np.column_stack([np.full(y.size, x), y.ravel(), zz.ravel()]))
    return np.concatenate(patches)


def temporal(geometry, frame_points):
    frames = [np.asarray(frame_points, dtype=float) + [0., 0., k * 1.e-7] for k in range(5)]
    return TemporalRayEvidence(geometry, frames, frame_windows=list(range(5)),
        frame_digests=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames])


class RayBoundTests(unittest.TestCase):
    def test_no_bounds_keeps_legacy_api_and_all_unknown_counts(self):
        evidence = {i: RayEvidence(np.array([[1., 0., 0.]])) for i in range(2)}
        result = validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0)), evidence.__getitem__, {0: 'a', 1: 'b'})
        self.assertTrue(result['all_pairs_checked'])
        self.assertEqual(result['checked_pairs'], 1)
        self.assertEqual(result['unknown_pairs'], 1)
        self.assertEqual(result['unknown_directions'], 2)
        self.assertNotIn('bounded_pairs', result)
        self.assertNotIn('all_pairs_assessed', result)

    def test_far_pair_has_certificate_without_fake_measured_support(self):
        evidence = {i: RayEvidence(np.array([[1., 0., 0.]])) for i in range(2)}
        bounds = {i: summarize_ray_bounds(e) for i, e in evidence.items()}
        def forbidden(index):
            self.fail('mathematically excluded pair performed ray query')
        result = validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0)), forbidden,
                                    {0: 'a', 1: 'b'}, bounds_getter=bounds.__getitem__)
        self.assertEqual(result['bounded_pairs'], 1)
        self.assertEqual(result['checked_pairs'], 0)
        self.assertEqual(result['checked_directions'], 0)
        self.assertFalse(result['all_pairs_checked'])
        self.assertTrue(result['all_pairs_assessed'])
        self.assertEqual(result['coverage_unevaluated_directions'], 2)
        self.assertEqual(result['unknown_counts_scope'], 'explicit_ray_queries_only')
        for key in ('supported', 'fraction', 'coverage', 'contradictions'):
            self.assertNotIn(key, result['bounded_pair_certificates'][0])
        self.assertFalse(result['bounds_are_visibility_or_accuracy_evidence'])
        json.dumps(result, allow_nan=False)

    def test_far_origin_does_not_hide_a_nearby_return(self):
        evidence = {0: RayEvidence(np.array([[10., 0., 0.], [10., 1., 0.]])),
                    1: RayEvidence(np.array([[-295., 0., 0.], [-290., 1., 0.]]))}
        bounds = {i: summarize_ray_bounds(e) for i, e in evidence.items()}
        result = validate_pose_rays(poses_at((0, 0, 0), (300, 0, 0)), evidence.__getitem__,
                                    {0: 'a', 1: 'b'}, bounds_getter=bounds.__getitem__)
        self.assertEqual(result['bounded_pairs'], 0)
        self.assertEqual(result['checked_pairs'], 1)

    def test_world_aabb_encloses_rotated_full_geometry(self):
        rng = np.random.default_rng(31)
        points = rng.uniform([-9., -4., -2.], [8., 7., 3.], (1000, 3))
        pose = np.eye(4)
        angle = .73
        pose[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        pose[:3, 3] = [100., -20., 6.]
        bound = _world_bound(summarize_ray_bounds(RayEvidence(points)), pose)
        world = points @ pose[:3, :3].T + pose[:3, 3]
        self.assertTrue(np.all(world >= bound['lower']))
        self.assertTrue(np.all(world <= bound['upper']))
        self.assertGreaterEqual(bound['padding'], 1.e-6)

    def test_boundary_roundoff_cannot_manufacture_separation(self):
        summary = summarize_ray_bounds(RayEvidence(np.array([[1., 0., 0.]])))
        target = _world_bound(summary, np.eye(4))
        for offset in (-1.e-6, -1.e-12, 0., 1.e-12, 1.e-6):
            with self.subTest(offset=offset):
                pose = np.eye(4); pose[0, 3] = offset
                self.assertIsNone(_no_contradiction_bound(target, _world_bound(summary, pose)))
        pose = np.eye(4); pose[0, 3] = .001
        self.assertIsNotNone(_no_contradiction_bound(target, _world_bound(summary, pose)))

    def test_nearly_rigid_rotation_uses_operator_norm_for_target_radius(self):
        summary = summarize_ray_bounds(RayEvidence(np.array([[100., 0., 0.]])))
        pose = np.eye(4); pose[0, 0] += 2.e-6
        bound = _world_bound(summary, pose)
        self.assertGreater(bound['target_radius'], 100.0002)

    def test_nearly_homogeneous_last_row_keeps_legacy_acceptance_but_has_no_bound(self):
        evidence = RayEvidence(np.array([[1., 0., 0.]]))
        summary = summarize_ray_bounds(evidence)
        poses = poses_at((0, 0, 0), (1000, 0, 0))
        poses[0][3, 0] = 1.e-9
        self.assertIsNone(_world_bound(summary, poses[0]))
        baseline = validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'})
        bounded = validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'}, bounds_getter=lambda i: summary)
        self.assertTrue(baseline['accepted'])
        self.assertEqual(bounded['bounded_pairs'], 0)
        self.assertEqual(bounded['checked_pairs'], baseline['checked_pairs'])
        self.assertEqual(bounded['unknown_directions'], baseline['unknown_directions'])

    def test_raw_target_ranges_are_not_replaced_by_filtered_geometry_range(self):
        evidence = temporal(np.array([[1., 0., 0.]]), np.array([[100., 0., 0.]]))
        summary = summarize_ray_bounds(evidence)
        self.assertGreaterEqual(summary['target_max_range_m'], 100.)
        self.assertEqual(summary['source_upper'], [1., 0., 0.])
        result = validate_pose_rays(poses_at((0, 0, 0), (50, 0, 0)), lambda i: evidence,
                                    {0: 'a', 1: 'b'}, bounds_getter=lambda i: summary)
        self.assertEqual(result['bounded_pairs'], 0)
        self.assertEqual(result['checked_pairs'], 1)

    def test_missing_evidence_cannot_be_hidden_by_far_poses(self):
        summary = summarize_ray_bounds(RayEvidence(np.array([[1., 0., 0.]])))
        seen = []
        def broken(index):
            seen.append(index)
            if index == 2:
                raise ValueError('visibility raw frame file SHA mismatch')
            return summary
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0), (2000, 0, 0)),
                lambda i: None, dict(enumerate('abc')), bounds_getter=broken)
        self.assertEqual(seen, [0, 1, 2])

    def test_invalid_options_are_rejected_even_if_every_pair_would_be_bounded(self):
        summary = summarize_ray_bounds(RayEvidence(np.array([[1., 0., 0.]])))
        options = [{'maximum_fraction': 1.1}, {'maximum_fraction': np.nan}, {'minimum_support': 0},
                   {'minimum_contradictions': 1.5}, {'minimum_support': np.inf}, {'other': True}]
        for option in options:
            with self.subTest(option=option), self.assertRaises((ValueError, TypeError)):
                validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0)), lambda i: None,
                    {0: 'a', 1: 'b'}, ray_options=option, bounds_getter=lambda i: summary)

    def test_invalid_summary_or_pose_fails_closed(self):
        summary = summarize_ray_bounds(RayEvidence(np.array([[1., 0., 0.]])))
        cases = []
        for field in ('source_lower', 'target_frame_max_ranges_m', 'schema'):
            value = copy.deepcopy(summary); del value[field]; cases.append(value)
        for field, changed in [('source_upper', [np.nan, 0, 0]), ('target_max_range_m', 0.),
                               ('source_points', 0), ('source_lower', [2., 0., 0.])]:
            value = copy.deepcopy(summary); value[field] = changed; cases.append(value)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0)), lambda i: None,
                    {0: 'a', 1: 'b'}, bounds_getter=lambda i: value)
        poses = poses_at((0, 0, 0), (1000, 0, 0)); poses[1][0, 0] = -1.
        with self.assertRaises(ValueError):
            validate_pose_rays(poses, lambda i: None, {0: 'a', 1: 'b'}, bounds_getter=lambda i: summary)

    def test_unknown_evidence_implementation_preserves_explicit_unknowns(self):
        class Unknown:
            points = np.array([[1., 0., 0.]])
            def check(self, *args, **kwargs):
                return {'status': 'unknown', 'rejected': False}
        evidence = Unknown()
        self.assertIsNone(summarize_ray_bounds(evidence))
        result = validate_pose_rays(poses_at((0, 0, 0), (1000, 0, 0)), lambda i: evidence,
                {0: 'a', 1: 'b'}, bounds_getter=lambda i: summarize_ray_bounds(evidence),
                short_circuit_nonrejected=True)
        self.assertEqual(result['unknown_directions'], 2)
        self.assertEqual(result['bounded_pairs'], 0)
        self.assertTrue(result['all_pairs_checked'])

    def test_two_real_independent_conflicts_match_unbounded_decision_and_evidence(self):
        evidence = {i: RayEvidence(plane_layers(bool(i % 2))) for i in range(4)}
        poses = poses_at((0, 0, 0), (0, 0, 0), (1000, 0, 0), (1000, 0, 0))
        ids = dict(enumerate('abcd'))
        original = validate_pose_rays(poses, evidence.__getitem__, ids)
        summary = {i: summarize_ray_bounds(e) for i, e in evidence.items()}
        bounded = validate_pose_rays(poses, evidence.__getitem__, ids, bounds_getter=summary.__getitem__)
        self.assertFalse(original['accepted'], original)
        self.assertEqual(original['accepted'], bounded['accepted'])
        self.assertEqual(original['independent_contradiction_pairs'], [[0, 1], [2, 3]])
        self.assertEqual(original['independent_contradiction_pairs'], bounded['independent_contradiction_pairs'])
        self.assertEqual(original['bidirectional_conflicts'], bounded['bidirectional_conflicts'])
        self.assertEqual(bounded['checked_pairs'], 2)
        self.assertEqual(bounded['bounded_pairs'], 4)
        self.assertTrue(bounded['all_pairs_assessed'])
        self.assertFalse(bounded['all_pairs_checked'])

    def test_all_geometry_points_bound_the_deterministic_20k_sample(self):
        points = np.tile(np.array([[100., 0., 0.]]), (21000, 1))
        points[1] = [-100., 0., 0.]
        summary = summarize_ray_bounds(RayEvidence(points))
        self.assertEqual(summary['source_points'], 21000)
        self.assertEqual(summary['source_lower'][0], -100.)

    def test_graph_wiring_builds_small_summaries_once_and_does_not_retain_evidence(self):
        nodes = [SimpleNamespace(index=i, cloud=str(i), physical_station_id=f'p{i}') for i in range(3)]
        class Cache:
            calls = []
            def rays(self, path):
                self.calls.append(int(path))
                return RayEvidence(np.array([[1., 0., 0.]]))
        cache = Cache()
        validator = make_ray_pose_validator(nodes, cache, SimpleNamespace())
        poses = poses_at((0, 0, 0), (1000, 0, 0), (2000, 0, 0))
        first, second = validator(poses), validator(poses)
        self.assertEqual(cache.calls, [0, 1, 2])
        self.assertEqual(first['bounded_pairs'], 3)
        self.assertEqual(first, second)


class NonrejectedDirectionTests(unittest.TestCase):
    def test_clear_forward_does_not_invent_reverse_measurements(self):
        evidence = RayEvidence(plane_layers())
        poses = poses_at((0, 0, 0), (0, 0, 0))
        baseline = validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'})
        result = validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'},
                                    short_circuit_nonrejected=True)
        self.assertEqual(result['accepted'], baseline['accepted'])
        self.assertEqual(result['checked_pairs'], 0)
        self.assertEqual(result['checked_directions'], 1)
        self.assertEqual(result['oneway_excluded_pairs'], 1)
        self.assertEqual(result['coverage_unevaluated_directions'], 1)
        self.assertEqual(result['oneway_excluded_forward_status_counts'], {'no_contradiction_detected': 1})
        self.assertEqual(result['validation_only_direction_checks'], 1)
        self.assertFalse(result['all_pairs_checked'])
        self.assertTrue(result['all_pairs_assessed'])
        self.assertEqual(result['oneway_pair_examples'][0]['reverse_measurement'], 'not_evaluated')

    def test_unknown_forward_remains_unknown_and_reverse_coverage_is_unevaluated(self):
        evidence = RayEvidence(np.array([[1., 0., 0.]]))
        result = validate_pose_rays(poses_at((0, 0, 0), (0, 0, 0)), lambda i: evidence,
                                    {0: 'a', 1: 'b'}, short_circuit_nonrejected=True)
        self.assertEqual(result['unknown_pairs'], 1)
        self.assertEqual(result['unknown_directions'], 1)
        self.assertEqual(result['coverage_unevaluated_directions'], 1)
        self.assertEqual(result['oneway_excluded_forward_status_counts'], {'unknown': 1})
        self.assertFalse(result['geometric_accuracy_certified'])

    def test_forward_contradiction_always_requires_the_reverse_measurement(self):
        target, source = plane_layers(), plane_layers()
        target[:, 0], source[:, 0] = 10., 8.
        evidence = {0: RayEvidence(target), 1: RayEvidence(source)}
        result = validate_pose_rays(poses_at((0, 0, 0), (0, 0, 0)), evidence.__getitem__,
                                    {0: 'a', 1: 'b'}, short_circuit_nonrejected=True)
        forward = evidence[0].check(evidence[1].points, np.eye(4))
        self.assertTrue(forward['rejected'], forward)
        self.assertTrue(result['accepted'])
        self.assertEqual(result['checked_pairs'], 1)
        self.assertEqual(result['checked_directions'], 2)
        self.assertEqual(result['oneway_excluded_pairs'], 0)
        self.assertEqual(result['validation_only_direction_checks'], 0)

    def test_two_real_independent_conflicts_survive_both_shortcuts(self):
        evidence = {i: temporal(plane_layers(bool(i % 2)), plane_layers(bool(i % 2))) for i in range(4)}
        poses = poses_at((0, 0, 0), (0, 0, 0), (1000, 0, 0), (1000, 0, 0))
        identities = dict(enumerate('abcd'))
        baseline = validate_pose_rays(poses, evidence.__getitem__, identities)
        bounds = {i: summarize_ray_bounds(e) for i, e in evidence.items()}
        result = validate_pose_rays(poses, evidence.__getitem__, identities,
                    bounds_getter=bounds.__getitem__, short_circuit_nonrejected=True)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['independent_contradiction_pairs'], [[0, 1], [2, 3]])
        self.assertEqual(result['bidirectional_conflicts'], baseline['bidirectional_conflicts'])
        self.assertEqual(result['bounded_pairs'], 4)
        self.assertEqual(result['checked_pairs'], 2)
        self.assertEqual(result['oneway_excluded_pairs'], 0)

    def test_bounded_oneway_and_explicit_counts_cover_each_assessed_pair_once(self):
        evidence = RayEvidence(plane_layers())
        summary = summarize_ray_bounds(evidence)
        result = validate_pose_rays(poses_at((0, 0, 0), (0, 0, 0), (1000, 0, 0)), lambda i: evidence,
            dict(enumerate('abc')), bounds_getter=lambda i: summary, short_circuit_nonrejected=True)
        self.assertEqual(result['bounded_pairs'], 2)
        self.assertEqual(result['oneway_excluded_pairs'], 1)
        self.assertEqual(result['checked_pairs'], 0)
        self.assertEqual(result['assessed_pairs'], 3)
        self.assertEqual(result['checked_directions'] + result['coverage_unevaluated_directions'], 6)

    def test_inverse_transform_error_cannot_be_hidden_by_either_shortcut(self):
        evidence = RayEvidence(np.array([[1., 0., 0.]]))
        summary = summarize_ray_bounds(evidence)
        poses = poses_at((0, 0, 0), (1000, 0, 0))
        poses[1][0, 0] = np.sqrt(1. - 1.99999e-5)
        # Each pose and the forward transform pass the ORIGINAL tolerances;
        # the inverse is just outside that same tolerance.
        evidence.check(evidence.points, poses[1])
        for options in ({}, {'short_circuit_nonrejected': True},
                        {'bounds_getter': lambda i: summary},
                        {'bounds_getter': lambda i: summary, 'short_circuit_nonrejected': True}):
            with self.subTest(options=list(options)), self.assertRaisesRegex(ValueError, 'rigid SE'):
                validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'}, **options)

    def test_composed_transform_error_is_checked_before_bound_exclusion(self):
        evidence = RayEvidence(np.array([[1., 0., 0.]]))
        summary = summarize_ray_bounds(evidence)
        poses = poses_at((0, 0, 0), (1000, 0, 0))
        poses[0][0, 0] = np.sqrt(1. - 1.5e-5)
        poses[1][0, 0] = np.sqrt(1. + 1.5e-5)
        for options in ({}, {'bounds_getter': lambda i: summary}):
            with self.subTest(options=list(options)), self.assertRaisesRegex(ValueError, 'rigid SE'):
                validate_pose_rays(poses, lambda i: evidence, {0: 'a', 1: 'b'}, **options)


if __name__ == '__main__':
    unittest.main()
