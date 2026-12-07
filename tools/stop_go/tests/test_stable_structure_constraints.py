"""Geometric counterexamples for conditional, directional surface factors."""
from collections import Counter
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_structure_constraints import collect_constraints, validate_constraints, _residuals


def wall(x0=3.2, x1=52., y=4.2):
    x, z = np.meshgrid(np.arange(x0, x1, .08), np.arange(-1.8, 1.85, .08))
    return np.column_stack([x.ravel(), np.full(x.size, y), z.ravel()])


def transform(x=0., y=0., reverse=False):
    T = np.eye(4)
    if reverse:
        T[:3, :3] = np.diag([-1., -1., 1.])
    T[:3, 3] = [x, y, 0.]
    return T


def local(points, T):
    return (points - T[:3, 3]) @ T[:3, :3]


class RawCache:
    def __init__(self, frames):
        self.frames = frames

    def raw_frames(self, path):
        return self.frames[path]


def scene(points=None, origin=None, error=-.25):
    points = wall() if points is None else points
    origin = transform(12., -6.) if origin is None else origin
    true = np.asarray([np.eye(4), origin])
    before = true.copy()
    before[1, 1, 3] += error
    nodes = [SimpleNamespace(index=i, cloud=f'cloud{i}', session='run', order_index=i*10)
             for i in range(2)]
    frames = {f'cloud{i}': [local(points, true[i]).copy() for _ in range(5)] for i in range(2)}
    return nodes, RawCache(frames), before, true


class StableStructureConstraintTests(unittest.TestCase):
    def test_same_side_stable_wall_replicates_without_claiming_full_pose(self):
        nodes, cache, before, after = scene()
        factors, audit = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(len(factors), 1)
        f = factors[0]
        self.assertFalse(audit['establishes_connectivity'])
        self.assertFalse(audit['resolves_graph_ambiguity'])
        self.assertEqual(f['normal_information']['normal_rank'], 1)
        self.assertFalse(f['normal_information']['six_dof_accuracy_proven'])
        self.assertAlmostEqual(float(np.sum(f['weights']**2)), 1.)
        self.assertGreaterEqual(f['sigma_m'], .05)
        validation = validate_constraints(factors, before, after, SimpleNamespace())
        self.assertTrue(validation['passed'], validation)
        self.assertFalse(validation['independent_validation'])
        self.assertFalse(validation['six_dof_accuracy_proven'])

    def test_source_target_coordinates_with_reverse_heading(self):
        nodes, cache, before, after = scene(origin=transform(48., -6., reverse=True))
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(len(factors), 1)
        factor = factors[0]
        np.testing.assert_allclose(np.median(_residuals(factor, before, 0, 1)), -.25, atol=1.e-8)
        np.testing.assert_allclose(_residuals(factor, after, 0, 1), 0., atol=1.e-8)
        self.assertTrue(validate_constraints(factors, before, after, SimpleNamespace())['passed'])

    def test_opposite_side_wall_faces_not_used_as_drift_constraint(self):
        nodes, cache, before, _ = scene(origin=transform(12., 8.))
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])

    def test_target_surface_changes_within_capture_rejected(self):
        nodes, cache, before, _ = scene()
        cache.frames['cloud0'][0][:, 1] += .15
        cache.frames['cloud0'][4][:, 1] -= .15
        factors, audit = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])
        self.assertEqual(audit['stations'][0]['stable_target_patches'], 0)

    def test_one_small_spatial_patch_cannot_create_constraint(self):
        nodes, cache, before, _ = scene(points=wall(10.1, 11.8))
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])

    def test_observed_overlap_not_sensor_distance_selects_return_pair(self):
        nodes, cache, before, after = scene(origin=transform(70., -6.))
        self.assertGreater(np.linalg.norm(before[1, :3, 3]), 20.)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(len(factors), 1)
        self.assertTrue(validate_constraints(factors, before, after, SimpleNamespace())['passed'])

    def test_source_endpoints_cannot_select_favorable_candidate_and_can_veto(self):
        nodes, cache, before, after = scene()
        factors_a, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        # The wall moves in source first/last snapshots, but the middle stays fixed.
        cache.frames['cloud1'][0][:, 1] += .4
        cache.frames['cloud1'][4][:, 1] += .4
        factors_b, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(len(factors_a), 1)
        self.assertEqual(len(factors_b), 1)
        np.testing.assert_array_equal(factors_a[0]['source_points'], factors_b[0]['source_points'])
        self.assertFalse(factors_b[0]['uses_source_endpoint_residuals_for_selection'])
        validation = validate_constraints(factors_b, before, after, SimpleNamespace())
        self.assertFalse(validation['passed'])
        self.assertIn('heldout_frame_worsened', validation['pairs'][0]['rejection_reasons'])

    def test_missing_endpoint_overlap_vetoes_refinement(self):
        nodes, cache, before, after = scene()
        cache.frames['cloud1'][0][:, 1] += 2.
        factors, audit = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])
        self.assertEqual(audit['status'], 'no_complete_holdout_constraints')
        self.assertEqual(audit['rejected_pairs'][0]['reason'], 'preselected_holdout_patch_missing_or_insufficient')
        self.assertTrue(audit['rejected_pairs'][0]['whole_pair_removed_before_optimizer'])

    def test_one_preselected_patch_disappearing_cannot_hide_behind_surviving_patches(self):
        # Both a proposed improvement and an already-compatible pair must retain
        # every middle-frame holdout patch. Surviving surfaces are not permission
        # to discard a changed/occluded held-out surface.
        for error in (-.25, 0.):
            with self.subTest(initial_error=error):
                nodes, cache, before, after = scene(error=error)
                original, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
                required = original[0]['required_holdout_patch_ids']
                self.assertGreater(len(required), 3)
                selected_id = required[len(required)//2]
                selected = next(patch for patch in original[0]['patches'] if patch['patch_id'] == selected_id)
                key = np.asarray(selected['key'])
                source = cache.frames['cloud1'][0]
                predicted = source @ before[1, :3, :3].T + before[1, :3, 3]
                # Remove the observed surface and a fixed correspondence-radius
                # border; leave most other held-out spatial patches observable.
                removed = np.all((predicted >= key*3.-.85) & (predicted <= (key+1)*3.+.85), axis=1)
                cache.frames['cloud1'][0] = source[~removed]
                factors, audit = collect_constraints(nodes, before, cache, SimpleNamespace())
                self.assertEqual(factors, [])
                rejected = audit['rejected_pairs'][0]
                self.assertEqual(rejected['required_holdout_patch_ids'], required)
                self.assertIn(selected_id, rejected['endpoint_missing_patch_ids'][0])
                # Defense in depth: even a previously cached factor losing a
                # held-out patch cannot pass final validation of surviving data.
                incomplete = copy.deepcopy(original)
                endpoint = incomplete[0]['holdout'][0]
                kept = endpoint['patch_ids'] != selected_id
                for field in ('source_points', 'target_points', 'target_normals', 'target_observed_points', 'weights', 'patch_ids'):
                    endpoint[field] = endpoint[field][kept]
                validation = validate_constraints(incomplete, before, after, SimpleNamespace())
                row = validation['pairs'][0]
                self.assertGreaterEqual(len(row['endpoints'][0]['patches']), 3)
                self.assertFalse(validation['passed'])
                self.assertIn('preselected_holdout_patch_missing_or_insufficient', row['rejection_reasons'])
                self.assertIn(selected_id, row['endpoints'][0]['missing_or_insufficient_patch_ids'])
                self.assertLess(row['endpoints'][0]['preselected_patch_retention_fraction'], 1.)

    def test_coverage_rejection_keeps_valid_pair_without_lower_rank_refill(self):
        points = wall(3.2, 70.)
        ns = [SimpleNamespace(index=i, cloud=f'cloud{i}', session='run', order_index=i*10)
              for i in range(6)]
        truth = [transform(i*7., 0.) for i in range(6)]
        cache = RawCache({f'cloud{i}': [local(points, truth[i]).copy() for _ in range(3)] for i in range(6)})
        poses = np.asarray(truth)
        poses[:, 1, 3] = -.04*np.arange(6)
        args = SimpleNamespace(maximum_structure_pairs=2, maximum_structure_pairs_per_station=1)
        original, old_audit = collect_constraints(ns, poses, cache, args)
        self.assertEqual([(f['target'], f['source']) for f in original], [(0, 5), (1, 4)])
        # This source is never a target for an earlier pair. Removing its first
        # frame coverage cannot affect any geometric proposal or its ranking.
        cache.frames['cloud5'][0][:, 1] += 2.
        factors, audit = collect_constraints(ns, poses, cache, args)
        self.assertEqual(audit['shortlisted_pairs'], old_audit['shortlisted_pairs'])
        self.assertEqual([(f['target'], f['source']) for f in factors], [(1, 4)])
        self.assertEqual([(r['target'], r['source']) for r in audit['rejected_pairs']], [(0, 5)])
        self.assertEqual(audit['shortlisted_count'], 2)
        self.assertFalse(audit['coverage_rejections_refilled_from_lower_ranks'])
        self.assertFalse(audit['rejected_pairs'][0]['replacement_from_lower_rank'])
        # (2,3) is geometrically supported and would fill the freed quota if the
        # implementation mistakenly kept searching until two accepted factors.
        self.assertTrue(any(r['target']==2 and r['source']==3 and r['status']=='proposed'
                            for r in audit['candidate_pairs']))
        self.assertNotIn((2, 3), [(f['target'], f['source']) for f in factors])

    def test_parallel_planes_cannot_measure_tangential_pose_error(self):
        nodes, cache, before, after = scene()
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        tangential = after.copy()
        tangential[1, 0, 3] += 2.
        # Point-to-plane factors must not manufacture a tangential measurement.
        np.testing.assert_allclose(_residuals(factors[0], after, 0, 1),
                                   _residuals(factors[0], tangential, 0, 1), atol=1.e-8)
        validation = validate_constraints(factors, before, tangential, SimpleNamespace())
        self.assertFalse(validation['passed'])
        self.assertIn('training_fixed_observation_support_failed', validation['pairs'][0]['rejection_reasons'])
        self.assertIn('holdout_fixed_observation_support_failed', validation['pairs'][0]['rejection_reasons'])
        self.assertFalse(validation['six_dof_accuracy_proven'])
        self.assertEqual(validation['pairs'][0]['normal_information']['normal_rank'], 1)

    def test_zero_plane_residual_cannot_license_a_pure_tangential_slide(self):
        nodes, cache, before, after = scene(error=0.)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        after[1, 0, 3] += 2.
        np.testing.assert_allclose(_residuals(factors[0], before, 0, 1), 0., atol=1.e-10)
        np.testing.assert_allclose(_residuals(factors[0], after, 0, 1), 0., atol=1.e-10)
        result = validate_constraints(factors, before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        checks = result['pairs'][0]['finite_observation_support']
        for check in [checks['training'], *checks['holdout']]:
            self.assertFalse(check['passed'])
            self.assertEqual(check['initial_insufficient_patch_ids'], [])
            self.assertTrue(check['final_insufficient_patch_ids'])
            self.assertGreater(check['final_over_distance_points'], 0)
            self.assertFalse(check['reassociated'])
            self.assertFalse(check['used_as_optimizer_residual'])

    def test_real_small_normal_correction_retains_fixed_measured_support(self):
        nodes, cache, before, after = scene(error=-.25)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        result = validate_constraints(factors, before, after, SimpleNamespace())
        self.assertTrue(result['passed'], result)
        checks = result['pairs'][0]['finite_observation_support']
        for check in [checks['training'], *checks['holdout']]:
            self.assertTrue(check['passed'])
            self.assertEqual(check['maximum_correspondence_m'], .8)
            self.assertEqual(check['minimum_source_points_per_patch'], 30)
            self.assertTrue(all(patch['initial_supported_points']>=30 and patch['final_supported_points']>=30
                                for patch in check['patches']))

    def test_training_and_each_endpoint_support_are_checked_separately(self):
        nodes, cache, before, after = scene(error=0.)
        base, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        after[1, 2, 3] += .04  # Tangential to the vertical plane; normal residual stays zero.
        for branch in ('training', 0, 1):
            with self.subTest(branch=branch):
                factors = copy.deepcopy(base)
                item = factors[0] if branch=='training' else factors[0]['holdout'][branch]
                group = 'train' if branch=='training' else 'holdout'
                patch_id = next(patch['patch_id'] for patch in factors[0]['patches']
                                if patch['spatial_group']==group and patch['key'][2]==-1)
                selected = item['patch_ids']==patch_id
                relative = np.linalg.inv(before[0])@before[1]
                query = item['source_points']@relative[:3,:3].T+relative[:3,3]
                # Analytic sparse-observation fixture: a fixed target witness
                # is 0.79 m away within the same vertical patch. The 4 cm slide
                # leaves its 0.8 m neighborhood; other observations stay close.
                item['target_observed_points'][selected] = query[selected]-[0.,0.,.79]
                result = validate_constraints(factors, before, after, SimpleNamespace())
                self.assertFalse(result['passed'])
                checks = result['pairs'][0]['finite_observation_support']
                checked = [checks['training'], *checks['holdout']]
                failed_index = 0 if branch=='training' else branch+1
                for index, check in enumerate(checked):
                    self.assertEqual(check['initial_insufficient_patch_ids'], [])
                    self.assertEqual(check['passed'], index!=failed_index)
                self.assertEqual(checked[failed_index]['final_insufficient_patch_ids'], [patch_id])

    def test_conditional_audit_is_strict_json_serializable_on_success_and_failure(self):
        nodes, cache, before, after = scene()
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        good = validate_constraints(factors, before, after, SimpleNamespace())
        after[1, 0, 3] += 2.
        bad = validate_constraints(factors, before, after, SimpleNamespace())
        self.assertTrue(good['passed'])
        self.assertFalse(bad['passed'])
        for audit in (good, bad):
            restored = json.loads(json.dumps(audit, allow_nan=False))
            self.assertEqual(restored['passed'], audit['passed'])
            self.assertIsInstance(restored['pairs'][0]['normal_information']['normal_gram'], list)

    def test_no_change_is_not_positive_refinement_evidence(self):
        nodes, cache, before, _ = scene()
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertFalse(validate_constraints(factors, before, before, SimpleNamespace())['passed'])

    def test_correct_unchanged_poses_are_compatible_not_improved(self):
        nodes, cache, before, after = scene(error=0.)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        result = validate_constraints(factors, before, after, SimpleNamespace())
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['compatible_pair_count'], 1)
        self.assertEqual(result['improved_pair_count'], 0)
        self.assertEqual(result['pairs'][0]['evidence_status'], 'already_compatible')
        self.assertEqual(result['pairs'][0]['replicated_improving_patch_ids'], [])
        self.assertFalse(result['independent_validation'])

    def test_unchanged_noise_scale_bias_uses_sigma_compatibility_bounds(self):
        nodes, cache, before, _ = scene(error=-.03)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        result = validate_constraints(factors, before, before, SimpleNamespace())
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['pairs'][0]['validation_mode'], 'compatibility')
        self.assertEqual(result['improved_pair_count'], 0)

    def test_small_orthogonal_patch_worsening_cannot_hide_in_global_median(self):
        y, z = np.meshgrid(np.arange(27.2, 29.8, .08), np.arange(.2, 1.8, .08))
        orthogonal = np.column_stack([np.full(y.size, 20.2), y.ravel(), z.ravel()])
        nodes, cache, before, after = scene(points=np.vstack([wall(), orthogonal]), error=0.)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(len(factors), 1)
        after[1, 0, 3] += .03
        result = validate_constraints(factors, before, after, SimpleNamespace())
        row = result['pairs'][0]
        self.assertFalse(result['passed'])
        self.assertEqual(row['validation_mode'], 'compatibility')
        self.assertIn('heldout_patch_worsened', row['rejection_reasons'])
        self.assertNotIn('heldout_frame_worsened', row['rejection_reasons'])
        self.assertTrue(all(endpoint['after_noise_compatible'] for endpoint in row['endpoints']))

    def test_compatibility_keeps_absolute_bounds_even_with_large_relative_tolerance(self):
        nodes, cache, before, after = scene(error=0.)
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        after[1, 1, 3] += .08
        result = validate_constraints(factors, before, after,
                                      SimpleNamespace(maximum_structure_holdout_worsening=.2))
        self.assertFalse(result['passed'])
        self.assertIn('compatible_pair_exceeded_absolute_noise_bounds', result['pairs'][0]['rejection_reasons'])

    def test_pair_budget_and_station_degree_are_bounded(self):
        points = wall()
        nodes = [SimpleNamespace(index=i, cloud=f'cloud{i}', session='run', order_index=i*10)
                 for i in range(4)]
        true = [transform(i*10., 0.) for i in range(4)]
        frames = {f'cloud{i}': [local(points, true[i]).copy() for _ in range(3)] for i in range(4)}
        poses = np.asarray(true)
        poses[:, 1, 3] = [0., -.1, -.2, -.3]
        args = SimpleNamespace(maximum_structure_pairs=2, maximum_structure_pairs_per_station=1)
        factors, _ = collect_constraints(nodes, poses, RawCache(frames), args)
        self.assertGreater(len(factors), 0)
        self.assertLessEqual(len(factors), 2)
        self.assertEqual((factors[0]['target'], factors[0]['source']), (0, 3))
        counts = Counter(index for f in factors for index in (f['target'], f['source']))
        self.assertLessEqual(max(counts.values()), 1)

    def test_short_sequential_baseline_is_not_return_constraint(self):
        nodes, cache, before, _ = scene()
        nodes[1].order_index = 1
        factors, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])


class BilateralSurfaceCorrespondenceTests(unittest.TestCase):
    """Middle-geometry selection, including false near-plane correspondences."""

    @staticmethod
    def surface(x0=6.1, x1=8.9, y=4.2, z0=.1, z1=2.9):
        x, z = np.meshgrid(np.arange(x0, x1, .12), np.arange(z0, z1, .12))
        return np.column_stack([x.ravel(), np.full(x.size, y), z.ravel()])

    def matches(self, source, target=None, relative=None):
        from stable_structure_constraints import _config, _station, _fixed_matches
        target = self.surface() if target is None else target
        config = _config(SimpleNamespace())
        station = _station([target.copy() for _ in range(3)], config)
        audit = {}
        owners, ids = _fixed_matches(station, source, np.eye(4) if relative is None else relative,
                                     set(range(len(station['patches']))), config, audit=audit)
        return owners, ids, station, audit

    def test_perpendicular_surface_inside_distance_gate_is_not_wall_support(self):
        y, z = np.meshgrid(np.arange(3.7, 4.8, .12), np.arange(.1, 2.9, .12))
        source = np.column_stack([np.full(y.size, 7.5), y.ravel(), z.ravel()])
        owners, _, _, audit = self.matches(source)
        self.assertGreater(audit['distance_and_side_support'], 30)
        self.assertGreater(audit['bilateral_local_planarity_and_interior_support'], 30)
        self.assertEqual(audit['bilateral_normal_agreement'], 0)
        self.assertFalse(np.any(owners >= 0))

    def test_adjacent_parallel_face_is_not_extrapolated_into_target_patch(self):
        source = self.surface(9.1, 11.9, y=4.45)
        owners, _, _, audit = self.matches(source)
        self.assertGreater(audit['distance_and_side_support'], 30)
        self.assertEqual(audit['finite_target_footprint_interior'], 0)
        self.assertFalse(np.any(owners >= 0))

    def test_two_close_parallel_layers_are_not_a_local_single_plane(self):
        source = np.concatenate([self.surface(y=4.2), self.surface(y=4.35)])
        owners, _, _, audit = self.matches(source)
        self.assertGreater(audit['distance_and_side_support'], 100)
        self.assertEqual(audit['bilateral_local_planarity_and_interior_support'], 0)
        self.assertFalse(np.any(owners >= 0))

    def test_real_plane_normal_bias_survives_geometric_selection(self):
        source = self.surface(y=3.95)
        owners, _, _, audit = self.matches(source)
        self.assertGreater(np.count_nonzero(owners >= 0), 200)
        self.assertLess(audit['finite_target_footprint_interior'], len(source))
        # A shifted, overlapping parallel face is geometrically indistinguishable
        # here; no correspondence filter is allowed to call this map accuracy.
        self.assertEqual(audit['bilateral_normal_agreement'],
                         audit['bilateral_local_planarity_and_interior_support'])

    def test_target_edge_points_removed_but_observed_interior_retained(self):
        source = self.surface()
        owners, _, _, _ = self.matches(source)
        boundary = ((source[:, 0] == source[:, 0].min()) |
                    (source[:, 0] == source[:, 0].max()) |
                    (source[:, 2] == source[:, 2].min()) |
                    (source[:, 2] == source[:, 2].max()))
        self.assertTrue(np.all(owners[boundary] < 0))
        self.assertGreater(np.count_nonzero(owners >= 0), 200)

    def test_narrow_fov_overlap_cannot_supply_interior_support(self):
        source = self.surface(8.7, 10.9)
        owners, _, _, audit = self.matches(source)
        self.assertGreater(audit['distance_and_side_support'], 30)
        self.assertFalse(np.any(owners >= 0))

    def test_source_normals_are_transformed_to_target_coordinates(self):
        target = self.surface()
        relative = transform(15., 2., reverse=True)
        source = local(target, relative)
        owners, _, _, _ = self.matches(source, target, relative)
        self.assertGreater(np.count_nonzero(owners >= 0), 200)

    def test_middle_selection_does_not_cache_or_read_source_endpoints(self):
        from stable_structure_constraints import _config, _station, _propose
        config = _config(SimpleNamespace())
        nodes, cache, before, _ = scene()
        target = _station(cache.frames[nodes[0].cloud], config)
        source = _station(cache.frames[nodes[1].cloud], config)
        proposal = _propose(target, source, before[1], config)
        self.assertIsNotNone(proposal)
        self.assertIsNone(source['local_geometry'][0])
        self.assertIsNone(source['local_geometry'][2])
        self.assertIsNotNone(source['local_geometry'][1])


class MiddleVerifiabilityTests(unittest.TestCase):
    """Only frozen, initial middle-frame evidence determines this pre-screen."""

    @staticmethod
    def evidence(train_bias, holdout_bias, **parameters):
        from stable_structure_constraints import _config, _middle_verifiability
        patches, packed = [], {}
        for group, biases in (('train', train_bias), ('holdout', holdout_bias)):
            points, centers, normals, ids = [], [], [], []
            for bias in biases:
                patch_id = len(patches)
                center = np.array([patch_id*6., 4., 0.])
                plane = {'center': center, 'normal': np.array([0., 1., 0.])}
                patches.append({'patch_id': patch_id, 'planes': [plane]*3, 'spatial_group': group})
                point = np.repeat(center[None, :], 40, axis=0)
                point[:, 1] += bias
                points.append(point)
                centers.append(np.repeat(center[None, :], 40, axis=0))
                normals.append(np.repeat(plane['normal'][None, :], 40, axis=0))
                ids.append(np.full(40, patch_id))
            packed[group] = {'source_points': np.concatenate(points), 'target_points': np.concatenate(centers),
                             'target_normals': np.concatenate(normals), 'patch_ids': np.concatenate(ids)}
        return _middle_verifiability(packed['train'], packed['holdout'], patches, np.eye(4),
                                     _config(SimpleNamespace(**parameters)))

    def test_one_or_two_biased_spatial_patches_do_not_make_correction_evidence(self):
        for count in (1, 2):
            for sparse_group in ('train', 'holdout'):
                with self.subTest(count=count, group=sparse_group):
                    sparse = [.2]*count + [.01]*(3-count)
                    result = self.evidence(sparse if sparse_group=='train' else [.2]*3,
                                           sparse if sparse_group=='holdout' else [.2]*3)
                    self.assertFalse(result['passed'])
                    self.assertFalse(result['biased_patches_spatially_separated'][sparse_group])

    def test_bias_near_noise_is_neither_compatibility_nor_correction(self):
        for bias in (.051, .06, .069, .07):
            with self.subTest(bias=bias):
                result = self.evidence([bias]*3, [bias]*3)
                self.assertFalse(result['passed'])
                self.assertEqual(result['mode'], 'insufficient_evidence')
                self.assertEqual(result['biased_patch_ids'], {'train': [], 'holdout': []})

    def test_tail_only_noise_violation_is_not_a_correction_witness(self):
        tail = np.r_[np.full(32, .02), np.full(8, .15)]
        result = self.evidence([tail]*3, [tail]*3)
        self.assertFalse(result['passed'])
        self.assertFalse(result['all_preselected_patches_noise_compatible'])
        self.assertEqual(result['biased_patch_ids'], {'train': [], 'holdout': []})
        self.assertTrue(all(row['before']['median_abs_m'] < .05 and row['before']['p90_abs_m'] > .1
                            for row in result['patches']))

    def test_three_bias_witnesses_need_sufficient_spatial_extent(self):
        # Each group spans 12 m; three counts cannot replace the prescribed
        # spatial distribution when the requested minimum extent is 13 m.
        result = self.evidence([.2]*3, [.2]*3, minimum_structure_extent=13.)
        self.assertFalse(result['passed'])
        self.assertEqual({group: len(ids) for group, ids in result['biased_patch_ids'].items()},
                         {'train': 3, 'holdout': 3})
        self.assertEqual(result['biased_patches_spatially_separated'], {'train': False, 'holdout': False})

    def test_strong_spatial_bias_is_verifiable_but_not_yet_validated(self):
        result = self.evidence([.2, -.2, .3], [-.2, .2, -.3])
        self.assertTrue(result['passed'])
        self.assertEqual(result['mode'], 'correction')
        self.assertEqual(result['required_bias_strictly_greater_than_m'], .07)
        self.assertFalse(result['uses_source_endpoint_correspondences_or_residuals'])
        self.assertFalse(result['uses_optimized_poses'])
        self.assertFalse(result['changes_final_validation_thresholds'])
        json.dumps(result, allow_nan=False)

    def test_all_compatible_can_be_kept_without_claiming_improvement(self):
        result = self.evidence([0., .02, -.03], [.01, -.02, .03])
        self.assertTrue(result['passed'])
        self.assertEqual(result['mode'], 'compatibility')
        self.assertTrue(result['all_preselected_patches_noise_compatible'])
        self.assertEqual(result['biased_patch_ids'], {'train': [], 'holdout': []})

    def test_sigma_and_original_improvement_parameter_control_bias_margin(self):
        result = self.evidence([.13]*3, [.13]*3, structure_sigma=.1)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['required_bias_strictly_greater_than_m'], .14)
        result = self.evidence([.09]*3, [.09]*3, minimum_structure_holdout_improvement=.05)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['required_bias_strictly_greater_than_m'], .1)

    def test_source_endpoints_do_not_change_or_run_before_middle_rejection(self):
        from unittest.mock import patch
        import stable_structure_constraints as module
        nodes, cache, before, _ = scene(error=-.06)
        seen = []
        original = module._frame_geometry
        def traced(station, frame, config):
            seen.append(frame)
            return original(station, frame, config)
        with patch.object(module, '_frame_geometry', side_effect=traced):
            factors, first = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])
        self.assertEqual(set(seen), {1})
        cache.frames['cloud1'][0][:, 1] += 3.
        cache.frames['cloud1'][4][:, 1] -= 3.
        factors, second = collect_constraints(nodes, before, cache, SimpleNamespace())
        self.assertEqual(factors, [])
        self.assertEqual(first['shortlisted_pairs'], second['shortlisted_pairs'])
        self.assertEqual(first['rejected_pairs'], second['rejected_pairs'])
        self.assertFalse(first['rejected_pairs'][0]['source_endpoint_correspondences_evaluated'])

    def test_role_and_witness_ids_are_preregistered_from_middle_only(self):
        for error, role in ((0., 'compatibility'), (-.25, 'correction')):
            with self.subTest(role=role):
                nodes, cache, before, _ = scene(error=error)
                factors, audit = collect_constraints(nodes, before, cache, SimpleNamespace())
                preregistered = factors[0]['validation_preregistration']
                self.assertEqual(preregistered, audit['selected_pairs'][0]['validation_preregistration'])
                self.assertEqual(preregistered['role'], role)
                self.assertEqual(preregistered['correction_holdout_patch_ids'],
                                 factors[0]['middle_verifiability']['biased_patch_ids']['holdout'])
                self.assertTrue(preregistered['witnesses_frozen_before_optimization'])
                self.assertFalse(preregistered['compatibility_may_upgrade_to_correction'])
                cache.frames['cloud1'][0][:, 1] += .1
                cache.frames['cloud1'][4][:, 1] -= .1
                changed, _ = collect_constraints(nodes, before, cache, SimpleNamespace())
                self.assertEqual(changed[0]['validation_preregistration'], preregistered)

    def test_middle_rejection_reserves_shortlist_and_degree_without_refill(self):
        points = wall(3.2, 70.)
        nodes = [SimpleNamespace(index=i, cloud=f'cloud{i}', session='run', order_index=i*10)
                 for i in range(6)]
        true = np.asarray([transform(i*8., 0.) for i in range(6)])
        frames = {node.cloud: [local(points, true[node.index]).copy() for _ in range(3)] for node in nodes}
        poses = true.copy()
        poses[:, 1, 3] = [0., 0., 0., -.2, -.2, -.06]
        args = SimpleNamespace(maximum_structure_pairs=2, maximum_structure_pairs_per_station=1)
        factors, audit = collect_constraints(nodes, poses, RawCache(frames), args)
        self.assertEqual([(p['target'], p['source']) for p in audit['shortlisted_pairs']], [(0, 5), (1, 4)])
        self.assertEqual([(f['target'], f['source']) for f in factors], [(1, 4)])
        self.assertEqual(audit['rejected_pairs'][0]['reason'], 'middle_evidence_insufficient_for_conditional_validation')
        self.assertFalse(audit['rejected_pairs'][0]['replacement_from_lower_rank'])
        self.assertFalse(audit['middle_evidence_rejections_refilled_from_lower_ranks'])
        self.assertTrue(any(p['target']==2 and p['source']==3 and p['status']=='proposed'
                            for p in audit['candidate_pairs']))
        self.assertNotIn((2, 3), [(f['target'], f['source']) for f in factors])


if __name__ == '__main__':
    unittest.main()
