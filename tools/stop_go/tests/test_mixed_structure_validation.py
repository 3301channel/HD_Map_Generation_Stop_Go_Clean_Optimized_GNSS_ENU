"""Analytic mixed-plane counterexamples for conditional surface validation.

These fixtures use fixed observations and one common 4 cm pose update. They do
not fit a transform, inspect real captures, or change any production threshold.
"""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_structure_constraints import validate_constraints


def patch(normal=(1., 0., 0.), residual=.12, count=40, last_residual=None):
    return {'normal': np.asarray(normal, dtype=float), 'residual': residual,
            'last_residual': residual if last_residual is None else last_residual,
            'count': count}


def mixed_patches(biased_count=3):
    # The unchanged compatible majority holds the pooled median at 1 cm,
    # while three separated x-facing patches improve from 12 cm to 8 cm.
    return ([patch() for _ in range(biased_count)] +
            [patch(normal=(0., 1., 0.), residual=.01, count=80) for _ in range(4)])


def packed(specs, ids, endpoint=0):
    values = {'source_points': [], 'target_points': [], 'target_normals': [],
              'target_observed_points': [], 'patch_ids': []}
    for index, (item, patch_id) in enumerate(zip(specs, ids)):
        normal = item['normal']
        np.testing.assert_allclose(np.linalg.norm(normal), 1.)
        count = item['count']
        center = np.array([12., 8. + 5. * index, 0.])
        tangent = np.array([-normal[1], normal[0], 0.])
        offsets = np.linspace(-.25, .25, count)
        points = center + offsets[:, None] * tangent
        points[:, 2] = .1 * (np.arange(count) % 5 - 2)
        residual = np.broadcast_to(item['residual' if endpoint == 0 else 'last_residual'], (count,))
        values['source_points'].append(points + residual[:, None] * normal)
        values['target_points'].append(points)
        values['target_observed_points'].append(points.copy())
        values['target_normals'].append(np.tile(normal, (count, 1)))
        values['patch_ids'].append(np.full(count, patch_id, dtype=int))
    result = {key: np.concatenate(items) for key, items in values.items()}
    result['weights'] = np.full(len(result['patch_ids']), 1. / np.sqrt(len(result['patch_ids'])))
    return result


def scenario(specs):
    ids = list(range(len(specs)))
    training = [patch() for _ in range(3)]
    training_ids = [100, 101, 102]
    factor = dict(target=0, source=1, sigma_m=.05,
                  normal_information={'normal_rank': 1, 'six_dof_accuracy_proven': False},
                  required_holdout_patch_ids=ids,
                  holdout_support_policy={'minimum_source_points_per_patch': 30},
                  finite_observation_support_policy={'maximum_correspondence_m': .8,
                                                     'minimum_source_points_per_patch': 30},
                  **packed(training, training_ids))
    factor['holdout'] = []
    for endpoint, frame_index in enumerate((0, 4)):
        factor['holdout'].append(dict(packed(specs, ids, endpoint), frame_index=frame_index,
                                      target_frame_index=frame_index, required_patch_ids=ids))
    factor['patches'] = []
    for group, items, group_ids in [('holdout', specs, ids), ('train', training, training_ids)]:
        for index, (item, patch_id) in enumerate(zip(items, group_ids)):
            factor['patches'].append({'patch_id': patch_id, 'spatial_group': group,
                                      'center': np.array([12., 8. + 5. * index, 0.]),
                                      'normal': item['normal'].copy()})
    before = np.repeat(np.eye(4)[None], 2, axis=0)
    after = before.copy()
    after[1, 0, 3] = -.04
    return factor, before, after


def preregister(factor, role='correction', witnesses=(0, 1, 2)):
    holdout = list(witnesses) if role == 'correction' else []
    training = [100, 101, 102] if role == 'correction' else []
    factor['validation_preregistration'] = {
        'role': role, 'correction_holdout_patch_ids': holdout.copy(),
        'correction_training_patch_ids': training.copy(),
        'reference': 'initial_middle_fixed_correspondences',
        'compatibility_may_upgrade_to_correction': False,
    }
    factor['middle_verifiability'] = {
        'passed': True, 'mode': role,
        'biased_patch_ids': {'holdout': holdout.copy(), 'train': training.copy()},
    }
    return factor


class MixedStructureValidationTests(unittest.TestCase):
    def validate(self, specs):
        factor, before, after = scenario(specs)
        return validate_constraints([factor], before, after, SimpleNamespace())

    def test_mixed_planes_pass_without_requiring_pooled_median_to_drop(self):
        factor, before, after = scenario(mixed_patches())
        frozen = copy.deepcopy(factor)
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertTrue(result['passed'], result)
        row = result['pairs'][0]
        self.assertEqual(row['replicated_improving_patch_ids'], [0, 1, 2])
        for endpoint in row['endpoints']:
            self.assertAlmostEqual(endpoint['before']['median_abs_m'], .01)
            self.assertAlmostEqual(endpoint['after']['median_abs_m'], .01)
        self.assertFalse(result['independent_validation'])
        self.assertFalse(result['six_dof_accuracy_proven'])
        self.assertFalse(result['establishes_connectivity'])
        for actual, expected in zip(factor['holdout'], frozen['holdout']):
            for field in ('source_points', 'target_points', 'target_normals',
                          'target_observed_points', 'patch_ids'):
                np.testing.assert_array_equal(actual[field], expected[field])

    def test_one_or_two_improving_patches_cannot_replace_spatial_replication(self):
        for count in (1, 2):
            with self.subTest(improving_patches=count):
                result = self.validate(mixed_patches(count))
                self.assertFalse(result['passed'])
                self.assertIn('insufficient_spatially_separated_replicated_improvement',
                              result['pairs'][0]['rejection_reasons'])

    def test_spatially_clustered_improvements_do_not_pass(self):
        factor, before, after = scenario(mixed_patches())
        # A common tangential translation moves the third biased patch close
        # to the first two without changing any point-to-plane residual.
        for item in [factor, *factor['holdout']]:
            selected = item['patch_ids'] == 2
            for field in ('source_points', 'target_points', 'target_observed_points'):
                item[field][selected, 1] -= 8.
        factor['patches'][2]['center'][1] -= 8.
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        self.assertIn('insufficient_spatially_separated_replicated_improvement',
                      result['pairs'][0]['rejection_reasons'])

    def test_one_bad_patch_cannot_hide_behind_many_compatible_points(self):
        specs = mixed_patches() + [patch(residual=-.01)]
        result = self.validate(specs)
        self.assertFalse(result['passed'])
        row = result['pairs'][0]
        # Most samples still retain the same small pooled median.
        for endpoint in row['endpoints']:
            self.assertAlmostEqual(endpoint['before']['median_abs_m'], .01)
            self.assertAlmostEqual(endpoint['after']['median_abs_m'], .01)
        self.assertIn('heldout_patch_worsened', row['rejection_reasons'])

    def test_compatible_patch_must_remain_absolutely_compatible_even_for_small_worsening(self):
        # This normal sees a 4 mm residual increase: below the existing 5 mm
        # non-worsening allowance, but the median crosses the 5 cm noise bound.
        specs = mixed_patches() + [patch(normal=(-.1, np.sqrt(.99), 0.), residual=.048)]
        result = self.validate(specs)
        self.assertFalse(result['passed'])
        endpoint_patch = result['pairs'][0]['endpoints'][0]['patches'][-1]
        self.assertLess(endpoint_patch['after']['median_abs_m'] - endpoint_patch['before']['median_abs_m'], .005)
        self.assertIn('compatible_patch_exceeded_absolute_noise_bounds',
                      endpoint_patch['noise_class_rejection_reasons'])

    def test_unchanged_biased_patch_is_not_excused_by_three_other_improvements(self):
        result = self.validate(mixed_patches() + [patch(normal=(0., 1., 0.), residual=.12)])
        self.assertFalse(result['passed'])
        endpoint_patch = result['pairs'][0]['endpoints'][0]['patches'][-1]
        self.assertIn('biased_patch_metric_not_improved', endpoint_patch['noise_class_rejection_reasons'])

    def test_tail_only_bias_cannot_hide_behind_compatible_median(self):
        tail = np.r_[np.full(32, .01), np.full(8, .14)]
        result = self.validate(mixed_patches() + [patch(normal=(0., 1., 0.), residual=tail)])
        self.assertFalse(result['passed'])
        endpoint_patch = result['pairs'][0]['endpoints'][0]['patches'][-1]
        self.assertAlmostEqual(endpoint_patch['before']['median_abs_m'], .01)
        self.assertGreater(endpoint_patch['before']['p90_abs_m'], .1)
        self.assertIn('biased_patch_metric_not_improved', endpoint_patch['noise_class_rejection_reasons'])

    def test_improving_median_cannot_hide_a_worsened_tail(self):
        residuals = np.r_[np.full(32, .12), np.full(8, -.13)]
        result = self.validate(mixed_patches() + [patch(residual=residuals)])
        self.assertFalse(result['passed'])
        endpoint_patch = result['pairs'][0]['endpoints'][0]['patches'][-1]
        self.assertGreater(endpoint_patch['before']['median_abs_m'] - endpoint_patch['after']['median_abs_m'], .02)
        self.assertGreater(endpoint_patch['after']['p90_abs_m'], endpoint_patch['before']['p90_abs_m'] + .01)
        self.assertIn('heldout_patch_worsened', result['pairs'][0]['rejection_reasons'])

    def test_improving_one_metric_cannot_push_a_previously_compatible_metric_over_its_limit(self):
        cases = [
            # The 4 cm update improves the biased median, but a small existing
            # negative tail crosses the P90 bound within its 1 cm allowance.
            ('p90_abs_m', .1, .01,
             np.r_[np.full(24, .08), np.full(8, .099), np.full(8, -.065)]),
            # Conversely, P90 improves by 4 cm while the median crosses 5 cm
            # by only 3 mm, with a 4 mm relative increase (below 5 mm).
            ('median_abs_m', .05, .005,
             np.r_[np.full(16, .049), np.full(16, -.013), np.full(8, .14)]),
        ]
        for metric, absolute_limit, worsening_allowance, residuals in cases:
            with self.subTest(newly_exceeded_metric=metric):
                result = self.validate(mixed_patches() + [patch(residual=residuals)])
                self.assertFalse(result['passed'])
                row = result['pairs'][0]
                # The other original safety checks do not explain this veto:
                # three other patches improve, and this patch's relative
                # worsening is within the existing tolerance.
                self.assertEqual(row['replicated_improving_patch_ids'][:3], [0, 1, 2])
                self.assertNotIn('heldout_patch_worsened', row['rejection_reasons'])
                for endpoint in row['endpoints']:
                    observed = endpoint['patches'][-1]
                    old, new = observed['before'][metric], observed['after'][metric]
                    self.assertLessEqual(old, absolute_limit)
                    self.assertGreater(new, absolute_limit)
                    self.assertLess(new - old, worsening_allowance)
                    self.assertIn(metric, observed['newly_exceeded_metrics'])
                    self.assertIn('previously_compatible_metric_exceeded_absolute_noise_bounds',
                                  observed['noise_class_rejection_reasons'])

    def test_improvement_in_only_one_source_endpoint_is_not_replication(self):
        specs = mixed_patches()
        for item in specs[:3]:
            # The other endpoint has equal 2 cm absolute residual before/after;
            # it remains compatible but supplies no independent improvement.
            item['last_residual'] = .02
        result = self.validate(specs)
        self.assertFalse(result['passed'])
        self.assertEqual(result['pairs'][0]['replicated_improving_patch_ids'], [])

    def test_improving_previously_compatible_patches_cannot_supply_bias_witnesses(self):
        specs = [patch()] + [patch(residual=.045) for _ in range(3)]
        specs += [patch(normal=(0., 1., 0.), residual=.01, count=80) for _ in range(4)]
        result = self.validate(specs)
        self.assertFalse(result['passed'])
        # Four patches improve by 4 cm, but only one was biased beforehand.
        self.assertEqual(result['pairs'][0]['replicated_improving_patch_ids'], [0])
        self.assertIn('insufficient_spatially_separated_replicated_improvement',
                      result['pairs'][0]['rejection_reasons'])

    def test_three_tail_only_repairs_do_not_prove_replicated_pose_bias_correction(self):
        residuals = np.r_[np.full(32, .045), np.full(8, .14)]
        specs = [patch(residual=residuals) for _ in range(3)]
        specs += [patch(normal=(0., 1., 0.), residual=.01, count=80) for _ in range(4)]
        result = self.validate(specs)
        self.assertFalse(result['passed'])
        row = result['pairs'][0]
        # Median and P90 both improve by 4 cm at both endpoints, but all three
        # old medians were already within noise: they are not pose-bias votes.
        for endpoint in row['endpoints']:
            for observed in endpoint['patches'][:3]:
                self.assertLess(observed['before']['median_abs_m'], .05)
                self.assertGreater(observed['before']['p90_abs_m'], .1)
                self.assertGreater(observed['median_absolute_improvement_m'], .02)
                self.assertEqual(observed['noise_class_rejection_reasons'], [])
        self.assertEqual(row['replicated_improving_patch_ids'], [])
        self.assertEqual(row['noise_partition']['median_biased_patch_ids'], [])
        self.assertEqual(row['noise_partition']['tail_only_biased_patch_ids'], [0, 1, 2])

    def test_tail_repair_can_coexist_with_three_genuine_median_bias_witnesses(self):
        residuals = np.r_[np.full(32, .045), np.full(8, .14)]
        result = self.validate(mixed_patches() + [patch(residual=residuals)])
        self.assertTrue(result['passed'], result)
        row = result['pairs'][0]
        self.assertEqual(row['replicated_improving_patch_ids'], [0, 1, 2])
        self.assertEqual(row['noise_partition']['tail_only_biased_patch_ids'], [7])

    def test_mixed_acceptance_still_requires_finite_observed_support(self):
        factor, before, after = scenario(mixed_patches())
        endpoint = factor['holdout'][0]
        selected = endpoint['patch_ids'] == 3
        endpoint['target_observed_points'][selected] = endpoint['source_points'][selected] + [.79, 0., 0.]
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        self.assertIn('holdout_fixed_observation_support_failed', result['pairs'][0]['rejection_reasons'])
        support = result['pairs'][0]['finite_observation_support']['holdout'][0]
        self.assertEqual(support['initial_insufficient_patch_ids'], [])
        self.assertIn(3, support['final_insufficient_patch_ids'])

    def test_all_noise_compatible_patches_keep_compatibility_mode(self):
        specs = [patch(normal=(0., 1., 0.), residual=.01) for _ in range(4)]
        result = self.validate(specs)
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['pairs'][0]['validation_mode'], 'compatibility')
        self.assertEqual(result['pairs'][0]['replicated_improving_patch_ids'], [])

    def test_preregistered_correction_accepts_the_original_three_witnesses(self):
        factor, before, after = scenario(mixed_patches())
        preregister(factor)
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['pairs'][0]['replicated_improving_patch_ids'], [0, 1, 2])
        self.assertEqual(result['pairs'][0]['validation_preregistration'],
                         factor['validation_preregistration'])

    def test_other_improving_patches_cannot_replace_preregistered_witnesses(self):
        specs = ([patch(residual=.02) for _ in range(3)] +
                 [patch() for _ in range(3)] +
                 [patch(normal=(0., 1., 0.), residual=.01, count=80) for _ in range(4)])
        factor, before, after = scenario(specs)
        # With no preregistration, endpoint-only selection would find witnesses
        # 3/4/5 and pass, even though the preselected 0/1/2 did not improve.
        unregistered = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertTrue(unregistered['passed'], unregistered)
        self.assertEqual(unregistered['pairs'][0]['replicated_improving_patch_ids'], [3, 4, 5])
        preregister(factor, witnesses=(0, 1, 2))
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        row = result['pairs'][0]
        self.assertEqual(row['replicated_improving_patch_ids'], [])
        self.assertIn('insufficient_spatially_separated_replicated_improvement', row['rejection_reasons'])
        self.assertNotIn('invalid_middle_validation_preregistration', row['rejection_reasons'])

    def test_preregistered_compatibility_cannot_upgrade_to_correction(self):
        factor, before, after = scenario(mixed_patches())
        self.assertTrue(validate_constraints([factor], before, after, SimpleNamespace())['passed'])
        preregister(factor, role='compatibility')
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        self.assertIn('preregistered_compatibility_not_replicated_at_endpoints',
                      result['pairs'][0]['rejection_reasons'])
        self.assertNotIn('invalid_middle_validation_preregistration', result['pairs'][0]['rejection_reasons'])

    def test_preregistered_correction_cannot_downgrade_to_compatibility(self):
        specs = ([patch(residual=.02) for _ in range(3)] +
                 [patch(normal=(0., 1., 0.), residual=.01) for _ in range(4)])
        factor, before, after = scenario(specs)
        unregistered = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertTrue(unregistered['passed'], unregistered)
        self.assertEqual(unregistered['pairs'][0]['validation_mode'], 'compatibility')
        preregister(factor)
        result = validate_constraints([factor], before, after, SimpleNamespace())
        self.assertFalse(result['passed'])
        self.assertIn('insufficient_spatially_separated_replicated_improvement',
                      result['pairs'][0]['rejection_reasons'])
        self.assertNotIn('invalid_middle_validation_preregistration', result['pairs'][0]['rejection_reasons'])

    def test_missing_or_inconsistent_preregistration_is_rejected(self):
        missing_paths = [
            ('validation_preregistration',), ('middle_verifiability',),
            ('validation_preregistration', 'role'),
            ('validation_preregistration', 'reference'),
            ('validation_preregistration', 'compatibility_may_upgrade_to_correction'),
            ('validation_preregistration', 'correction_holdout_patch_ids'),
            ('validation_preregistration', 'correction_training_patch_ids'),
            ('middle_verifiability', 'passed'), ('middle_verifiability', 'mode'),
            ('middle_verifiability', 'biased_patch_ids'),
            ('middle_verifiability', 'biased_patch_ids', 'holdout'),
            ('middle_verifiability', 'biased_patch_ids', 'train'),
        ]
        changed = [
            (('validation_preregistration', 'role'), 'other'),
            (('validation_preregistration', 'reference'), 'optimized_endpoint_correspondences'),
            (('validation_preregistration', 'compatibility_may_upgrade_to_correction'), True),
            (('validation_preregistration', 'correction_holdout_patch_ids'), [0, 1]),
            (('validation_preregistration', 'correction_training_patch_ids'), [100, 101]),
            (('middle_verifiability', 'passed'), False),
            (('middle_verifiability', 'mode'), 'other'),
            (('middle_verifiability', 'biased_patch_ids', 'holdout'), [3, 4, 5]),
            (('middle_verifiability', 'biased_patch_ids', 'train'), [200, 201, 202]),
        ]
        for role in ('correction', 'compatibility'):
            specs = mixed_patches() if role == 'correction' else [
                patch(normal=(0., 1., 0.), residual=.01) for _ in range(4)]
            baseline, before, after = scenario(specs)
            preregister(baseline, role=role)
            self.assertTrue(validate_constraints([baseline], before, after, SimpleNamespace())['passed'])
            for path, value in [(path, None) for path in missing_paths] + changed:
                with self.subTest(role=role, path=path, value=value):
                    factor = copy.deepcopy(baseline)
                    parent = factor
                    for key in path[:-1]:
                        parent = parent[key]
                    if value is None:
                        del parent[path[-1]]
                    else:
                        parent[path[-1]] = value
                    result = validate_constraints([factor], before, after, SimpleNamespace())
                    self.assertFalse(result['passed'], result['pairs'][0]['rejection_reasons'])
                    self.assertIn('invalid_middle_validation_preregistration',
                                  result['pairs'][0]['rejection_reasons'])
        for group, key, ids in [
            ('holdout', 'correction_holdout_patch_ids', [0, 1]),
            ('train', 'correction_training_patch_ids', [100, 101]),
            ('holdout', 'correction_holdout_patch_ids', [0, 1, 999]),
            ('train', 'correction_training_patch_ids', [100, 101, 999]),
        ]:
            with self.subTest(matching_but_invalid_group=group, ids=ids):
                factor, before, after = scenario(mixed_patches())
                preregister(factor)
                # Matching the two metadata copies is necessary but does not
                # establish enough witnesses or their actual presence.
                factor['validation_preregistration'][key] = ids.copy()
                factor['middle_verifiability']['biased_patch_ids'][group] = ids.copy()
                result = validate_constraints([factor], before, after, SimpleNamespace())
                self.assertFalse(result['passed'], result['pairs'][0]['rejection_reasons'])
                self.assertIn('invalid_middle_validation_preregistration',
                              result['pairs'][0]['rejection_reasons'])


if __name__ == '__main__':
    unittest.main()
